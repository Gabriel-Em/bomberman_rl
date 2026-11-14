"""Sudden death: a scheduled fill of the board that forces a decisive end.

Tick convention: a tile with fill tick ``f`` is filled in the state whose ``tick`` equals ``f`` (the physics step
that takes ``tick`` from ``f - 1`` to ``f`` fills it), so ``f - tick`` is the number of steps left before the
fill, like a bomb's fuse.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest
import torch

from bomberman_rl.engine.config import GRID_SIZE, MAX_TICKS, MoveAction, PowerUpType, TileType
from bomberman_rl.engine.env import BombermanEnv
from bomberman_rl.engine.physics import BombermanPhysics
from bomberman_rl.engine.state import BombState, GameState
from bomberman_rl.rl.action_filter import (
    SafetyActionFilter,
    explosion_ticks_from_danger,
    prune_committed_fatal_actions,
)
from bomberman_rl.rl.observation import compute_danger_map, flip_action_to_world
from bomberman_rl.rl.threats import seat_doomed
from bomberman_rl.training.diagnostics import BehaviorDiagnostics, MatchStats
from bomberman_rl.training.vec_env import BombermanMatchEnv as _RealMatchEnv

K = 8
NOOP_ACTION = (0, 0)

# First tile of every fill event, in order (each event also fills its 180-degree mirror image; the last one is the centre).
EXPECTED_FIRST_TILES: list[tuple[int, int]] = (
    [(0, c) for c in range(9)]
    + [(r, 8) for r in range(1, 8)]
    + [(1, 2), (1, 4), (1, 6), (2, 7), (4, 7), (6, 7)]
    + [(2, 2), (2, 3), (2, 4), (2, 5), (2, 6), (3, 6), (4, 6), (5, 6)]
    + [(3, 4), (4, 5)]
    + [(4, 4)]
)


def _pillars_only_state(seed: int = 0) -> GameState:
    """Standard map with every brick removed; default player stats; no bombs or power-ups."""
    state = GameState.create_initial(seed=seed)
    state.grid[state.grid == TileType.BRICK] = TileType.EMPTY
    return state


def _sd_state(tick: int, start: int = 2400) -> GameState:
    """Pillars-only map at ``tick`` with sudden death armed and both players parked on tiles that fill late."""
    state = _pillars_only_state()
    state.tick = tick
    state.sudden_death_start = start
    state.players[0].r, state.players[0].c = 4.5, 3.5
    state.players[1].r, state.players[1].c = 6.5, 4.5
    return state


def _place(state: GameState, pid: int, tile: tuple[int, int]) -> None:
    state.players[pid].r, state.players[pid].c = tile[0] + 0.5, tile[1] + 0.5


def _bomb(state: GameState, owner: int, tile: tuple[int, int], timer: int, radius: int = 1) -> None:
    state.bombs.append(BombState(
        id=state.next_bomb_id, owner_id=owner, r=tile[0] + 0.5, c=tile[1] + 0.5, timer=timer, blast_radius=radius))
    state.next_bomb_id += 1


def _advance(state: GameState, ticks: int, actions=None) -> None:
    acts = [NOOP_ACTION, NOOP_ACTION] if actions is None else actions
    for _ in range(ticks):
        BombermanPhysics.step(state, acts)


def _masks(state: GameState, pid: int):
    danger = compute_danger_map(state)
    base = SafetyActionFilter().get_action_mask(state, pid, ego_perspective=True, danger_map=danger)
    pruned_masks, pruned, doomed = prune_committed_fatal_actions(state, pid, base, danger, K)
    return base, pruned_masks, pruned, doomed


# ---------------------------------------------------------------------------
# 1. The schedule
# ---------------------------------------------------------------------------

def test_fill_order_is_point_symmetric_and_covers_every_free_tile_once() -> None:
    """Contract: 33 events (32 mirror pairs, then the centre), event i at start + 30 * i, the first four being
    {(0,0),(8,8)}, {(0,1),(8,7)}, {(0,2),(8,6)}, {(0,3),(8,5)} at ticks 2400, 2430, 2460, 2490; every non-pillar
    tile appears exactly once and no pillar appears; the last event is (4,4) at tick 3360."""
    from bomberman_rl.engine.config import (
        FILL_EVENTS,
        FILL_TICK_OFFSET,
        SUDDEN_DEATH_INTERVAL,
        SUDDEN_DEATH_START_TICK,
    )

    assert SUDDEN_DEATH_START_TICK == 2400 and SUDDEN_DEATH_INTERVAL == 30
    assert len(FILL_EVENTS) == 33
    first_four = [{(0, 0), (8, 8)}, {(0, 1), (8, 7)}, {(0, 2), (8, 6)}, {(0, 3), (8, 5)}]
    assert [set(e) for e in FILL_EVENTS[:4]] == first_four
    assert [2400 + 30 * i for i in range(4)] == [2400, 2430, 2460, 2490]

    for i, event in enumerate(FILL_EVENTS):
        first = EXPECTED_FIRST_TILES[i]
        expected = {first} if first == (4, 4) else {first, (8 - first[0], 8 - first[1])}
        assert set(event) == expected, f"event {i}"
        assert set(event) == {(8 - r, 8 - c) for r, c in event}, f"event {i} is not point symmetric"

    seen = [tile for event in FILL_EVENTS for tile in event]
    assert len(seen) == len(set(seen)) == 65
    pillars = {(r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE) if r % 2 == 1 and c % 2 == 1}
    assert not pillars & set(seen)
    assert FILL_EVENTS[32] == ((4, 4),)

    assert FILL_TICK_OFFSET.shape == (9, 9) and FILL_TICK_OFFSET.dtype == np.int32
    for i, event in enumerate(FILL_EVENTS):
        for r, c in event:
            assert FILL_TICK_OFFSET[r, c] == 30 * i
    assert 2400 + FILL_TICK_OFFSET[4, 4] == 3360 < MAX_TICKS
    for r, c in pillars:
        assert FILL_TICK_OFFSET[r, c] > 100_000


# ---------------------------------------------------------------------------
# 2-5. The rule in the engine
# ---------------------------------------------------------------------------

def test_fill_turns_tile_into_pillar_on_exact_tick() -> None:
    """Contract: tile (0,0) is untouched in the state at tick 2399 and a pillar in the state at tick 2400 (its
    mirror (8,8) with it, (0,1) only at 2430); a brick there becomes a pillar without a power-up roll, a power-up
    there is removed, and its flame timer and owner mask are cleared."""
    state = _sd_state(2398)
    _advance(state, 1)
    assert state.tick == 2399 and state.grid[0, 0] == TileType.EMPTY and state.grid[8, 8] == TileType.EMPTY
    _advance(state, 1)
    assert state.tick == 2400
    assert state.grid[0, 0] == TileType.PILLAR and state.grid[8, 8] == TileType.PILLAR
    assert state.grid[0, 1] == TileType.EMPTY
    _advance(state, 29)
    assert state.tick == 2429 and state.grid[0, 1] == TileType.EMPTY
    _advance(state, 1)
    assert state.tick == 2430 and state.grid[0, 1] == TileType.PILLAR and state.grid[8, 7] == TileType.PILLAR

    state = _sd_state(2398)
    state.grid[0, 0] = TileType.BRICK
    state.powerups[8, 8] = PowerUpType.BLAST_UP
    state.flame_timer[8, 8] = 8
    state.flame_owner_mask[8, 8] = 2
    rng_before = state.rng.bit_generator.state
    _advance(state, 1)
    assert state.flame_timer[8, 8] == 7 and state.flame_owner_mask[8, 8] == 2 and state.powerups[8, 8] == PowerUpType.BLAST_UP
    _advance(state, 1)
    assert state.grid[0, 0] == TileType.PILLAR and state.grid[8, 8] == TileType.PILLAR
    assert not state.powerups.any()
    assert state.flame_timer[8, 8] == 0 and state.flame_owner_mask[8, 8] == 0
    assert state.rng.bit_generator.state == rng_before


def test_player_on_filled_tile_dies_even_with_shield() -> None:
    """Contract: a player whose centre is on the tile that fills dies on that tick whatever its shield; the other
    player wins (+1 / -1)."""
    env = BombermanEnv(seed=1)
    state = _sd_state(2398)
    _place(state, 0, (0, 0))
    state.players[0].shield_timer = 100
    env.state = state
    _, _, terminated, truncated, info = env.step([NOOP_ACTION, NOOP_ACTION])
    assert env.state.tick == 2399 and state.players[0].alive and not terminated
    _, rewards, terminated, truncated, info = env.step([NOOP_ACTION, NOOP_ACTION])
    assert env.state.tick == 2400
    assert not state.players[0].alive and state.players[1].alive
    assert terminated and not truncated and info["winner"] == 1
    assert rewards == {"player_0": -1.0, "player_1": 1.0}


def test_bomb_on_filled_tile_detonates_with_owner_bit() -> None:
    """Contract: a bomb with 50 ticks of fuse left on (0,1) explodes in the step that fills (0,1) (tick 2430, 20
    ticks early) with its own radius and owner bit, and chains into a second bomb in range; the filled tile
    itself carries no flame."""
    state = _sd_state(2410)
    state.grid[0, 0] = TileType.PILLAR
    state.grid[8, 8] = TileType.PILLAR
    _bomb(state, 0, (0, 1), 50, radius=2)
    _bomb(state, 0, (0, 3), 50, radius=1)
    _advance(state, 19)
    assert state.tick == 2429 and len(state.bombs) == 2 and not state.flame_timer.any()
    _advance(state, 1)
    assert state.tick == 2430 and state.bombs == []
    assert state.grid[0, 1] == TileType.PILLAR
    burning = {(r, c) for r in range(9) for c in range(9) if state.flame_timer[r, c] > 0}
    assert burning == {(0, 2), (0, 3), (0, 4)}
    for tile in burning:
        assert state.flame_owner_mask[tile] == 1
    assert state.flame_timer[0, 1] == 0 and state.flame_owner_mask[0, 1] == 0
    assert all(p.alive for p in state.players)


def test_partial_overlap_player_survives_and_can_leave() -> None:
    """Contract: a player centred on (1,0) whose box overlaps (0,0) survives the fill of (0,0); the filled tile
    blocks it (UP does not move it into the pillar) and DOWN takes it clear of the tile within 8 ticks."""
    state = _sd_state(2399)
    state.players[0].r, state.players[0].c = 1.2, 0.5
    _advance(state, 1)
    assert state.tick == 2400 and state.grid[0, 0] == TileType.PILLAR
    assert state.players[0].alive
    up = state.clone()
    _advance(up, 4, [(int(MoveAction.UP), 0), NOOP_ACTION])
    assert up.players[0].alive and up.players[0].r >= 1.2 - 1e-9
    for tick in range(8):
        if not BombermanPhysics.player_overlaps_tile(state.players[0], 0, 0):
            break
        _advance(state, 1, [(int(MoveAction.DOWN), 0), NOOP_ACTION])
    assert not BombermanPhysics.player_overlaps_tile(state.players[0], 0, 0)
    assert state.players[0].alive and state.players[0].tile == (1, 0)


def test_idle_players_at_spawn_double_ko_at_first_event() -> None:
    """Contract: two idle players on their spawn tiles both die at tick 2400: a double KO with rewards 0 / 0 and
    no timeout."""
    env = BombermanEnv(seed=3)
    env.state.sudden_death_start = 2400
    for _ in range(2399):
        _, _, terminated, truncated, _ = env.step([NOOP_ACTION, NOOP_ACTION])
        assert not terminated and not truncated
    _, rewards, terminated, truncated, info = env.step([NOOP_ACTION, NOOP_ACTION])
    assert env.state.tick == 2400
    assert terminated and not truncated and info["draw"] and info["winner"] is None
    assert not info["p0_alive"] and not info["p1_alive"]
    assert rewards == {"player_0": 0.0, "player_1": 0.0}


def test_sudden_death_off_never_changes_the_grid() -> None:
    """Contract: sudden death is off by default: the field is None, it is copied by clone, and a seeded
    3600-tick match of idle players keeps its 16 pillars and truncates at 3600."""
    state = GameState.create_initial(seed=5)
    assert state.sudden_death_start is None and state.clone().sudden_death_start is None
    state.sudden_death_start = 2400
    assert state.clone().sudden_death_start == 2400

    env = BombermanEnv(seed=5)
    assert env.state.sudden_death_start is None
    truncated = False
    for step in range(1, MAX_TICKS + 1):
        _, _, terminated, truncated, info = env.step([NOOP_ACTION, NOOP_ACTION])
        assert not terminated
        if step % 600 == 0:
            assert int(np.count_nonzero(env.state.grid == TileType.PILLAR)) == 16
    assert truncated and env.state.tick == MAX_TICKS and info["p0_alive"] and info["p1_alive"]


def test_library_defaults_leave_sudden_death_off() -> None:
    """Contract: every library entry point defaults to no sudden death (only the command-line tools default to
    2400), so no default leaks into the engine."""
    import dataclasses
    import inspect

    from bomberman_rl.training.evaluation import evaluate_policy
    from bomberman_rl.training.ppo_trainer import PPOTrainer
    from bomberman_rl.training.vec_env import AsyncVectorEnv, SyncVectorEnv

    assert {f.name: f.default for f in dataclasses.fields(GameState)}["sudden_death_start"] is None
    for target in (
        GameState.create_initial, BombermanEnv.__init__, _RealMatchEnv.__init__, SyncVectorEnv.__init__,
        AsyncVectorEnv.__init__, PPOTrainer.__init__, evaluate_policy,
    ):
        assert inspect.signature(target).parameters["sudden_death_start"].default is None, target


# ---------------------------------------------------------------------------
# 8. The danger map
# ---------------------------------------------------------------------------

def test_danger_map_includes_scheduled_fill() -> None:
    """Contract: a tile that fills in n <= 60 ticks has danger max(1 - n / 60, 1 / 60) (decoded back to n by
    explosion_ticks_from_danger), a tile 90 ticks away has 0, a filled tile (a pillar) has 0, and bomb danger and
    fill danger combine by max; a bomb standing on a tile that fills before its fuse ends explodes at the fill."""
    state = _sd_state(2370)
    danger = compute_danger_map(state)
    assert danger[0, 0] == pytest.approx(0.5) and danger[8, 8] == pytest.approx(0.5)
    assert danger[0, 1] == pytest.approx(1.0 / 60.0)
    assert danger[0, 2] == 0.0
    assert explosion_ticks_from_danger(danger)[0, 0] == 30

    late = _sd_state(2410)
    late.grid[0, 0] = TileType.PILLAR
    assert compute_danger_map(late)[0, 0] == 0.0

    state = _sd_state(2370)
    _bomb(state, 1, (0, 1), 10, radius=1)
    assert compute_danger_map(state)[0, 0] == pytest.approx(1.0 - 10.0 / 60.0)

    state = _sd_state(2370)
    _bomb(state, 1, (0, 1), 50, radius=1)
    assert compute_danger_map(state)[0, 0] == pytest.approx(0.5)

    state = _sd_state(2370)
    _bomb(state, 1, (0, 0), 50, radius=1)
    danger = compute_danger_map(state)
    assert danger[0, 1] == pytest.approx(0.5) and danger[1, 0] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 9-11. The filter, the doom bits and the engine oracle
# ---------------------------------------------------------------------------

def _pocket_state(tick: int, filled: tuple[tuple[int, int], ...]) -> GameState:
    """P0 on (0,2). (0,3)-(0,4) is a dead-end pocket sealed by bricks at (0,5) and (1,4) whose only exit is (0,2).
    (0,2) fills at 2460, (0,3) at 2490 and (0,4) at 2520; (1,2) leads out. ``filled`` are the tiles already filled."""
    state = _sd_state(tick)
    for tile in filled:
        state.grid[tile] = TileType.PILLAR
    state.grid[0, 5] = TileType.BRICK
    state.grid[1, 4] = TileType.BRICK
    _place(state, 0, (0, 2))
    return state


def test_filter_prunes_entry_into_closing_pocket() -> None:
    """Contract: at tick 2450, with (0,2) filling in 10 ticks, (0,3) in 40 and (0,4) in 70, stepping into the
    sealed pocket (0,3)-(0,4) is pruned (it cannot be left before (0,2) fills and its tiles fill later), staying
    is pruned, DOWN is kept; the same RIGHT move 200 ticks earlier is kept."""
    state = _pocket_state(2450, ((0, 0), (0, 1), (8, 8), (8, 7)))
    base, pruned, was_pruned, doomed = _masks(state, 0)
    assert base["move_mask"].tolist() == [True, False, True, False, True]
    assert pruned["move_mask"].tolist() == [False, False, True, False, False]
    assert not pruned["bomb_mask"][1]
    assert was_pruned and not doomed

    early = _pocket_state(2250, ())
    base, pruned, was_pruned, doomed = _masks(early, 0)
    assert base["move_mask"].tolist() == [True, False, True, True, True]
    assert pruned["move_mask"].tolist() == [True, False, True, True, True]
    assert not was_pruned and not doomed


def test_timed_escape_refuge_needs_a_quiet_minute_after_arrival() -> None:
    """Contract: a tile the player reaches at tick a is a refuge only if it is left alone for more than 60 ticks
    after a. P0 on (0,4) (lethal at tick 40 of the decision) can only go right, to (0,5), which is lethal at
    tick 90; the walk takes 4 ticks, so arrival bound is t0 + 5: refuge from t0 = 0 and 24 (90 - 29 = 61 > 60),
    none from t0 = 25 (60) and 30."""
    from bomberman_rl.rl.action_filter import NO_EXPLOSION_TICK, has_timed_escape

    state = _pillars_only_state()
    state.grid[1, 4] = TileType.BRICK
    _place(state, 0, (0, 4))
    ticks = np.full((GRID_SIZE, GRID_SIZE), NO_EXPLOSION_TICK, dtype=np.int32)
    ticks[0, 4], ticks[0, 3], ticks[0, 5], ticks[0, 6] = 40, 3, 90, 2
    results = {t0: has_timed_escape(state, state.players[0], ticks, t0) for t0 in (0, 24, 25, 30)}
    assert results == {0: True, 24: True, 25: False, 30: False}


def test_filter_keeps_moves_whose_only_refuge_fills_beyond_the_danger_window() -> None:
    """Contract: in a closed row (0,3)-(0,6) filling at ticks 2490, 2520, 2550 and 2580, a player on (0,3) at tick
    2470 reaches (0,5) at decision tick 16 (fill 64 ticks later) and (0,6) at 32 (78 ticks later): both are
    refuges, so no action is fatal and the decision is not doomed (the mask of a doomed decision would be
    returned unchanged, so the masks themselves are compared too)."""
    state = _sd_state(2470)
    for tile in ((0, 0), (0, 1), (0, 2), (8, 8), (8, 7), (8, 6)):
        state.grid[tile] = TileType.PILLAR
    state.grid[1, 4] = TileType.BRICK
    state.grid[1, 6] = TileType.BRICK
    state.grid[0, 7] = TileType.BRICK
    _place(state, 0, (0, 3))
    base, pruned, was_pruned, doomed = _masks(state, 0)
    assert base["move_mask"].tolist() == [True, False, False, False, True]
    assert not doomed and not was_pruned
    assert pruned["move_mask"].tolist() == [True, False, False, False, True]


def test_shield_does_not_protect_in_the_filter() -> None:
    """Contract: with a fill pending the filter treats a shielded player like an unshielded one. On (0,2) at tick
    2455 (filled in 5 ticks, (0,0)-(0,1) already pillars), stepping DOWN or RIGHT clears the tile in 4 ticks and is
    kept; standing still, UP and LEFT (blocked) are pruned, whatever the shield (the unfiltered mask of a shielded
    player allows every move)."""
    for shield in (0, 50):
        state = _sd_state(2455)
        for tile in ((0, 0), (0, 1), (8, 8), (8, 7)):
            state.grid[tile] = TileType.PILLAR
        _place(state, 0, (0, 2))
        state.players[0].shield_timer = shield
        base, pruned, was_pruned, doomed = _masks(state, 0)
        assert base["move_mask"].tolist() == ([True, False, True, False, True] if shield == 0 else [True] * 5)
        assert pruned["move_mask"].tolist() == [False, False, True, False, True], shield
        assert was_pruned and not doomed


def _plus_endgame_state(speed: float) -> GameState:
    """Tick 3232 with only nine tiles left: (3,2), (3,4), (4,2)-(4,6), (5,4), (5,6). The centre (4,4) fills at 3360,
    (3,4) and (5,4) at 3300, (4,3) and (4,5) at 3330. P0 stands on (3,4)."""
    state = _sd_state(3232)
    state.grid[:] = TileType.PILLAR
    for tile in ((3, 2), (3, 4), (4, 2), (4, 3), (4, 4), (4, 5), (4, 6), (5, 4), (5, 6)):
        state.grid[tile] = TileType.EMPTY
    state.players[0].r, state.players[0].c = 3.5, 4.5
    state.players[0].speed = speed
    state.players[1].r, state.players[1].c = 4.5, 5.5
    return state


def test_tile_filled_beyond_the_row_horizon_is_no_refuge_late_in_the_search() -> None:
    """Contract: a tile whose fill is further away than the rows reach (the centre, 128 ticks away) is a refuge
    only at decision boundaries up to 60 ticks ahead. P0 on (3,4) (filled in 68 ticks) at speed 4.0 moves 1.6
    tiles per decision and is never at the centre of (4,4) at a boundary, so every move is fatal and the decision is
    doomed, as the engine rollout confirms; at speed 2.5 one decision lands exactly on the centre (120 ticks before
    its fill) and moving down is kept."""
    from bomberman_rl.rl.lookahead import inert_opponent_survives

    state = _plus_endgame_state(4.0)
    base, pruned, was_pruned, doomed = _masks(state, 0)
    assert base["move_mask"].tolist() == [True, False, True, False, False]
    assert doomed and seat_doomed(state, 0, SafetyActionFilter())
    assert not inert_opponent_survives(state, 0, int(MoveAction.NOOP), False, K)
    assert not inert_opponent_survives(state, 0, int(MoveAction.DOWN), False, K)

    state = _plus_endgame_state(2.5)
    base, pruned, was_pruned, doomed = _masks(state, 0)
    assert not doomed
    assert pruned["move_mask"][int(MoveAction.DOWN)]
    assert inert_opponent_survives(state, 0, int(MoveAction.DOWN), False, K)


def _sealed_state(shield: int = 0) -> GameState:
    """P0 on (0,2) at tick 2440: (0,1) is already a pillar, bricks seal (0,3) and (1,2), and (0,2) fills at 2460."""
    state = _sd_state(2440)
    for tile in ((0, 0), (0, 1), (8, 8), (8, 7)):
        state.grid[tile] = TileType.PILLAR
    state.grid[0, 3] = TileType.BRICK
    state.grid[1, 2] = TileType.BRICK
    _place(state, 0, (0, 2))
    state.players[0].shield_timer = shield
    return state


def test_seat_doomed_when_fill_traps() -> None:
    """Contract: a player walled in on a tile that fills in 20 ticks is doomed, shielded or not (the shield does
    not protect against the fill); with one wall removed it is not, and the opponent is unaffected."""
    filt = SafetyActionFilter()
    state = _sealed_state()
    assert seat_doomed(state, 0, filt) is True
    assert seat_doomed(state, 1, filt) is False
    assert seat_doomed(_sealed_state(shield=100), 0, filt) is True
    state.grid[1, 2] = TileType.EMPTY
    assert seat_doomed(state, 0, filt) is False


_POWERED_SPEEDS = (2.5, 3.0, 3.5, 4.0, 4.5)


def _fill_corpus(minimum: int) -> list[tuple[GameState, int, dict]]:
    """Decision states (state, seat, pruned masks) between ticks 2380 and 3360 from seeded random play on maps
    with bricks. Player 0 always has speed and kick; player 1 draws its stats; either may hold a partial shield."""
    rng = np.random.default_rng(11)
    corpus: list[tuple[GameState, int, dict]] = []
    seed = 100
    while len(corpus) < minimum:
        env = _RealMatchEnv(seed=seed, opponent_mix=(1.0, 0.0, 0.0), max_episode_ticks=MAX_TICKS)
        env.reset(seed=seed)
        seed += 1
        state = env.env.state
        state.tick = 2380
        state.sudden_death_start = 2400
        free = [(r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE) if state.grid[r, c] == TileType.EMPTY]
        picks = rng.choice(len(free), size=2, replace=False)
        for pid, pick in enumerate(picks):
            _place(state, pid, free[int(pick)])
            player = state.players[pid]
            player.shield_timer = 0 if rng.random() < 0.8 else int(rng.integers(1, 41))
        state.players[0].speed = float(rng.choice((3.5, 4.0, 4.5)))
        state.players[0].can_kick = True
        state.players[1].speed = float(rng.choice(_POWERED_SPEEDS))
        state.players[1].can_kick = bool(rng.random() < 0.5)
        state.players[1].blast_radius = int(rng.choice((1, 2, 3)))
        mask_0, mask_1 = env._decision_masks(compute_danger_map(state))
        masks = [mask_0, mask_1]
        done = False
        while not done and len(corpus) < minimum + 50 and env.env.state.tick <= 3360:
            snapshot = env.env.state.clone()
            for pid in (0, 1):
                if snapshot.players[pid].alive and not env._doomed[pid]:
                    corpus.append((snapshot, pid, masks[pid]))
            acts = []
            for pid in (0, 1):
                move = int(rng.choice(np.flatnonzero(masks[pid]["move_mask"])))
                bomb = int(masks[pid]["bomb_mask"][1] and rng.random() < 0.15)
                acts.append((move, bomb))
            _, _, term, trunc, _, masks[0], _, masks[1] = env.step(acts[0], acts[1])
            done = term or trunc
    return corpus


def test_filter_never_keeps_fatal_action_under_fill() -> None:
    """Contract: over at least 500 decision states between ticks 2380 and 3360 (bricks, a speed-and-kick player,
    partial shields), every action the filter keeps is survived according to the engine rollout of the death
    audit (``lookahead.inert_opponent_survives``): zero kept fatal actions. The corpus is not trivial: at least
    20 of the actions the unfiltered masks allow are fatal because of the fill (they are survived on the same
    state with sudden death switched off)."""
    from bomberman_rl.rl.lookahead import inert_opponent_survives

    corpus = _fill_corpus(500)
    assert len(corpus) >= 500
    assert any(s.players[0].can_kick and s.players[0].speed >= 3.5 for s, _, _ in corpus)
    filt = SafetyActionFilter()
    leaks: list[tuple[int, int, int, bool]] = []
    fill_fatal = 0
    for state, pid, masks in corpus:
        assert 2380 <= state.tick <= 3360
        base = filt.get_action_mask(state, pid, ego_perspective=True)
        without_fill = state.clone()
        without_fill.sudden_death_start = None
        actions = [(m, flip_action_to_world((m, 0), pid)[0], False, bool(base["move_mask"][m]), bool(masks["move_mask"][m]))
                   for m in range(5)]
        actions.append((0, int(MoveAction.NOOP), True, bool(base["bomb_mask"][1]), bool(masks["bomb_mask"][1])))
        for ego_move, world_move, place, base_legal, kept in actions:
            survives = inert_opponent_survives(state, pid, world_move, place, K)
            if base_legal and not survives and inert_opponent_survives(without_fill, pid, world_move, place, K):
                fill_fatal += 1
            if kept and not survives:
                leaks.append((state.tick, pid, ego_move, place))
    assert fill_fatal >= 20, fill_fatal
    assert leaks == [], leaks[:10]


def test_filter_never_keeps_fatal_action_through_expiring_flames() -> None:
    """Contract: on _fill_corpus states plus injected expiring-flame configurations (own bomb timer 44-59 on seat
    tile, adjacent empty tile with flame timer 1-7, half sudden death on and half off), every non-doomed kept
    action is survived according to inert_opponent_survives (zero leaks)."""
    from bomberman_rl.rl.lookahead import inert_opponent_survives

    base_corpus = _fill_corpus(1000)
    assert len(base_corpus) >= 500
    rng = np.random.default_rng(1605)
    filt = SafetyActionFilter()
    leaks: list[tuple[int, int, int, bool, int]] = []
    checked_injected = 0

    def check_state(st: GameState, pid: int, f_timer: int) -> bool:
        danger = compute_danger_map(st)
        base = filt.get_action_mask(st, pid, ego_perspective=True, danger_map=danger)
        masks, _, doomed = prune_committed_fatal_actions(st, pid, base, danger, K, ego_perspective=True)
        if doomed:
            return False
        actions = [
            (m, flip_action_to_world((m, 0), pid)[0], False, bool(masks["move_mask"][m]))
            for m in range(5)
        ]
        actions.append((0, int(MoveAction.NOOP), True, bool(masks["bomb_mask"][1])))
        for ego_move, world_move, place, kept in actions:
            if kept and not inert_opponent_survives(st, pid, world_move, place, K):
                leaks.append((st.tick, pid, ego_move, place, f_timer))
        return True

    for state, pid, _ in base_corpus:
        check_state(state, pid, 0)

    # Injected configurations: own bomb (timer 44-59) on seat tile + adjacent empty tile with flame timer 1-7
    case_idx = 0
    for state, pid, _ in base_corpus:
        for _ in range(3):
            st = state.clone()
            st.bombs = []
            st.flame_timer[:, :] = 0
            st.flame_owner_mask[:, :] = 0
            p = st.players[pid]
            pr, pc = p.tile
            if not (0 <= pr < GRID_SIZE and 0 <= pc < GRID_SIZE):
                continue
            adj = [
                (pr + dr, pc + dc, dr, dc)
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                if 0 <= pr + dr < GRID_SIZE
                and 0 <= pc + dc < GRID_SIZE
                and st.grid[pr + dr, pc + dc] == TileType.EMPTY
            ]
            if not adj:
                continue
            # Prefer an adjacent tile with fewest exits so dead-end corridors are well represented
            def exit_count(rc: tuple[int, int, int, int]) -> int:
                r, c, _, _ = rc
                return sum(
                    1 for ddr, ddc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                    if 0 <= r + ddr < GRID_SIZE and 0 <= c + ddc < GRID_SIZE and st.grid[r + ddr, c + ddc] == TileType.EMPTY
                )
            adj.sort(key=exit_count)
            nr, nc, dr, dc = adj[0] if rng.random() < 0.7 else adj[int(rng.integers(0, len(adj)))]
            # Position player within tile (sometimes near the edge facing the flame, as in §1.3)
            if dr != 0:
                p.r = pr + (0.15 if dr < 0 else 0.85) if rng.random() < 0.5 else pr + 0.5
                p.c = pc + 0.5
            else:
                p.r = pr + 0.5
                p.c = pc + (0.15 if dc < 0 else 0.85) if rng.random() < 0.5 else pc + 0.5
            st.bombs.append(
                BombState(
                    id=st.next_bomb_id,
                    owner_id=pid,
                    r=pr + 0.5,
                    c=pc + 0.5,
                    timer=int(rng.integers(44, 60)),
                    blast_radius=p.blast_radius,
                    overlapping_players={pid},
                )
            )
            st.next_bomb_id += 1
            f_timer = int(rng.integers(1, 8))
            st.flame_timer[nr, nc] = f_timer
            st.flame_owner_mask[nr, nc] = 1 << pid
            if case_idx % 2 == 1:
                st.sudden_death_start = None
            case_idx += 1
            if check_state(st, pid, f_timer):
                checked_injected += 1

    assert leaks == [], f"leaks={len(leaks)} checked_injected={checked_injected} sample={leaks[:10]}"
    assert checked_injected >= 400, checked_injected


# ---------------------------------------------------------------------------
# Death attribution and the audit
# ---------------------------------------------------------------------------

def _match_env(state: GameState, **kw):
    env = _RealMatchEnv(seed=0, opponent_mix=(1.0, 0.0, 0.0), **kw)
    env.reset(seed=0)
    env.env.state = state
    env.reward_tracker.reset(state)
    return env


def test_fill_death_carries_no_flame_credit() -> None:
    """Contract: a shielded player standing in a lingering opponent flame that dies to the fill is attributed to
    neither a kill nor a suicide; it is flagged as a fill death and the terminal reward is a plain loss."""
    state = _sd_state(2399)
    _place(state, 0, (0, 0))
    state.players[0].shield_timer = 100
    state.flame_timer[0, 0] = 5
    state.flame_owner_mask[0, 0] = 2
    env = _match_env(state, decision_interval=1)
    *_, info, _, _, _ = env.step((0, 0), (0, 0))
    stats = info["match_stats"]
    assert stats.winner == 1 and stats.p0_died and not stats.p1_died
    assert not stats.p0_killed_by_opponent and not stats.p0_suicide
    assert stats.p0_fill_death and not stats.p1_fill_death
    assert not stats.timeout
    assert info["step_rewards_p0"]["loss"] == -1.0 and info["step_rewards_p1"]["win"] == 1.0


def test_audit_flags_idling_into_the_fill_as_unforced() -> None:
    """Contract: a player that holds still on a tile until it fills, with a free neighbour tile to step onto, died
    of an unforced decision."""
    state = _sd_state(2380)
    _place(state, 0, (0, 0))
    env = _match_env(state, audit_deaths=True)
    done = False
    info: dict = {}
    while not done:
        *_, info, _, _, _ = env.step((0, 0), (0, 0))
        done = info["match_stats"] is not None
    stats = info["match_stats"]
    assert stats.p0_died and stats.p0_fill_death and stats.p0_unforced_death
    assert not stats.p1_died


# ---------------------------------------------------------------------------
# 12-13. Metrics and plumbing
# ---------------------------------------------------------------------------

def test_evaluation_reports_fill_keys() -> None:
    """Contract: fill_death_rate counts matches in which any player died to the fill, p0_win_by_fill the matches
    P0 won because P1 died to the fill, p0_loss_by_fill the matches P0 lost by dying to the fill; all 0.0 for no
    matches. Hand count over 6 matches: 4, 2 and 1 of 6."""
    from bomberman_rl.training.evaluation import evaluate_policy
    from bomberman_rl.training.network import ActorCriticNetwork

    matches = [
        MatchStats(winner=0, p1_died=True, p1_fill_death=True),
        MatchStats(winner=0, p1_died=True, p1_fill_death=True),
        MatchStats(winner=1, p0_died=True, p0_fill_death=True),
        MatchStats(winner=0, p1_died=True, p1_killed_by_opponent=True),
        MatchStats(winner=None, draw=True, p0_died=True, p1_died=True, p0_fill_death=True, p1_fill_death=True),
        MatchStats(winner=None, draw=True, timeout=True),
    ]
    diagnostics = BehaviorDiagnostics()
    for m in matches:
        diagnostics.record_match(m)
    metrics = diagnostics.compute_metrics(0)
    assert metrics["fill_death_rate"] == pytest.approx(4 / 6)
    assert metrics["p0_win_by_fill"] == pytest.approx(2 / 6)
    assert metrics["p0_loss_by_fill"] == pytest.approx(1 / 6)
    empty = BehaviorDiagnostics().compute_metrics(0)
    assert (empty["fill_death_rate"], empty["p0_win_by_fill"], empty["p0_loss_by_fill"]) == (0.0, 0.0, 0.0)

    torch.manual_seed(0)
    results = evaluate_policy(ActorCriticNetwork(), "self", num_matches=2, seed=7, sudden_death_start=1)
    assert results["timeout_rate"] == 0.0
    assert results["mean_ticks"] <= 1 + 30 * 32
    for key in ("fill_death_rate", "p0_win_by_fill", "p0_loss_by_fill"):
        assert 0.0 <= results[key] <= 1.0


def _spy_env_class(monkeypatch, *modules):
    """Patch ``BombermanMatchEnv`` in ``modules`` with a subclass that records every instance it builds."""
    recorded: list[_RealMatchEnv] = []

    class Spy(_RealMatchEnv):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            recorded.append(self)

    for module in modules:
        monkeypatch.setattr(module, "BombermanMatchEnv", Spy)
    return recorded


def test_cli_sudden_death_flag(tmp_path, monkeypatch) -> None:
    """Contract: train.py and evaluate.py take --sudden-death-start with default 2400 and -1 meaning off (None in
    the environment); the value reaches every vectorised environment, the showcase match and the evaluation
    matches, and every auto-reset game."""
    import evaluate
    import train
    from bomberman_rl.training import evaluation, ppo_trainer, vec_env
    from bomberman_rl.training.network import ActorCriticNetwork
    from bomberman_rl.training.vec_env import AsyncVectorEnv

    monkeypatch.setattr(sys, "argv", ["train.py"])
    assert train.parse_args().sudden_death_start == 2400
    assert evaluate.parse_args([]).sudden_death_start == 2400

    ckpt = tmp_path / "policy.pt"
    torch.save(ActorCriticNetwork().state_dict(), ckpt)
    for flag, expected in ((None, 2400), ("-1", None), ("777", 777)):
        recorded = _spy_env_class(monkeypatch, evaluation)
        argv = ["--checkpoint", str(ckpt), "--opponent", "self", "--matches", "2", "--max-ticks", "16"]
        argv += [] if flag is None else ["--sudden-death-start", flag]
        assert evaluate.main(argv) == 0
        assert len(recorded) == 2
        assert [e.env.state.sudden_death_start for e in recorded] == [expected] * 2

    for flag, expected in ((None, 2400), ("-1", None), ("777", 777)):
        envs = _spy_env_class(monkeypatch, vec_env, ppo_trainer)
        argv = [
            "train.py", "--total-generations", "1", "--num-envs", "2", "--rollout-steps", "4", "--sync",
            "--device", "cpu", "--num-epochs", "1", "--minibatch-size", "8",
            "--checkpoint-dir", str(tmp_path / f"ckpt_{flag}"), "--replays-dir", str(tmp_path / f"rep_{flag}"),
        ]
        argv += [] if flag is None else ["--sudden-death-start", flag]
        monkeypatch.setattr(sys, "argv", argv)
        assert train.main() == 0
        assert len(envs) == 3, "two vectorised environments and one showcase match"
        assert [e.env.state.sudden_death_start for e in envs] == [expected] * 3

    env = _RealMatchEnv(seed=0, opponent_mix=(1.0, 0.0, 0.0), sudden_death_start=2)
    env.reset(seed=0)
    assert env.env.state.sudden_death_start == 2
    *_, info, _, _, _ = env.step((0, 0), (0, 0))
    assert info["match_stats"] is not None and info["match_stats"].p0_fill_death and info["match_stats"].p1_fill_death
    assert env.env.state.tick == 0 and env.env.state.sudden_death_start == 2

    async_env = AsyncVectorEnv(num_envs=2, seed=0, opponent_mix=(1.0, 0.0, 0.0), sudden_death_start=2)
    try:
        async_env.reset()
        _, _, terminated, _, infos, _, _, _ = async_env.step(np.zeros((2, 2), dtype=int), np.zeros((2, 2), dtype=int))
        assert terminated.tolist() == [True, True]
        assert all(i["match_stats"].p0_fill_death for i in infos)
    finally:
        async_env.close()
