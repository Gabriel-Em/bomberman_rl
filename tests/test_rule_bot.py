"""Tests for RuleBot and MaskedRandomBot."""

from __future__ import annotations

import numpy as np
import pytest

from bomberman_rl.engine.config import (
    FILL_TICK_OFFSET,
    GRID_SIZE,
    BombAction,
    MoveAction,
    PowerUpType,
    TileType,
)
from bomberman_rl.engine.state import BombState, GameState, PlayerState
from bomberman_rl.rl.action_filter import SafetyActionFilter, prune_committed_fatal_actions
from bomberman_rl.rl.observation import compute_danger_map
from bomberman_rl.rl.rule_bot import MaskedRandomBot, RuleBot
from bomberman_rl.training.vec_env import BombermanMatchEnv


def _empty_board(seed: int = 0, sudden_death_start: int | None = None) -> GameState:
    """Create a 9x9 board with standard pillars and no bricks."""
    state = GameState.create_initial(seed=seed, sudden_death_start=sudden_death_start)
    state.grid[state.grid == TileType.BRICK] = TileType.EMPTY
    state.powerups.fill(int(PowerUpType.NONE))
    state.bombs.clear()
    return state


def _set_player(state: GameState, seat: int, tile: tuple[int, int]) -> None:
    state.players[seat].r = tile[0] + 0.5
    state.players[seat].c = tile[1] + 0.5


def _masks_for(state: GameState, seat: int, k: int = 8) -> dict[str, np.ndarray]:
    af = SafetyActionFilter(enabled=True, escape_guidance_prob=0.0)
    danger = compute_danger_map(state)
    base = af.get_action_mask(state, seat, ego_perspective=True, danger_map=danger)
    pruned, _, _ = prune_committed_fatal_actions(state, seat, base, danger, k, ego_perspective=True)
    return pruned


def _rotate_state_180_swap_seats(state: GameState) -> GameState:
    """Return a copy of ``state`` rotated 180 degrees with player 0 and player 1 swapped."""
    rot = state.clone()
    rot.grid = state.grid[::-1, ::-1].copy()
    rot.powerups = state.powerups[::-1, ::-1].copy()
    rot.flame_timer = state.flame_timer[::-1, ::-1].copy()

    # Swap bits 0 and 1 in flame_owner_mask
    fom = state.flame_owner_mask[::-1, ::-1]
    rot.flame_owner_mask = (((fom & 1) << 1) | ((fom & 2) >> 1)).astype(state.flame_owner_mask.dtype)

    new_players: list[PlayerState] = []
    for new_id, old_p in enumerate((state.players[1], state.players[0])):
        p = PlayerState(
            id=new_id,
            r=GRID_SIZE - old_p.r,
            c=GRID_SIZE - old_p.c,
            alive=old_p.alive,
            max_bombs=old_p.max_bombs,
            blast_radius=old_p.blast_radius,
            speed=old_p.speed,
            can_kick=old_p.can_kick,
            bomb_pass=old_p.bomb_pass,
            shield_timer=old_p.shield_timer,
            eliminated_by=old_p.eliminated_by,
            elimination_mask=((old_p.elimination_mask & 1) << 1) | ((old_p.elimination_mask & 2) >> 1),
        )
        new_players.append(p)
    rot.players = new_players

    new_bombs: list[BombState] = []
    for b in state.bombs:
        new_bombs.append(
            BombState(
                id=b.id,
                owner_id=1 - b.owner_id,
                r=GRID_SIZE - b.r,
                c=GRID_SIZE - b.c,
                timer=b.timer,
                blast_radius=b.blast_radius,
                velocity_r=-b.velocity_r,
                velocity_c=-b.velocity_c,
                overlapping_players={1 - pid for pid in b.overlapping_players},
            )
        )
    rot.bombs = new_bombs
    return rot


def test_bots_never_violate_action_masks_across_random_states() -> None:
    """RuleBot and MaskedRandomBot always return ego actions allowed by move_mask and bomb_mask."""
    rng_env = np.random.default_rng(12345)
    rule_bot = RuleBot(rng=np.random.default_rng(1))
    rand_bot = MaskedRandomBot(place_prob=0.25, rng=np.random.default_rng(2))

    checked = 0
    for seed in range(12):
        env = BombermanMatchEnv(seed=seed, opponent_mix=(1.0, 0.0, 0.0), sudden_death_start=200)
        _, m0, _, m1, _ = env.reset(seed=seed)
        for _ in range(30):
            state = env.env.state
            for seat, mask in ((0, m0), (1, m1)):
                for bot in (rule_bot, rand_bot):
                    mv, bm = bot.act(state, seat, mask)
                    assert 0 <= mv < 5
                    assert 0 <= bm < 2
                    assert bool(mask["move_mask"][mv]), f"Illegal move {mv} for mask {mask['move_mask']}"
                    assert bool(mask["bomb_mask"][bm]), f"Illegal bomb {bm} for mask {mask['bomb_mask']}"
                    if bm == int(BombAction.PLACE_BOMB):
                        assert mv == int(MoveAction.NOOP)
                    checked += 1

            # Step with random legal actions to reach diverse mid-game states (bombs, flames, items, SD)
            a0 = rand_bot.act(state, 0, m0, rng=rng_env)
            a1 = rand_bot.act(state, 1, m1, rng=rng_env)
            _, _, term, trunc, _, m0, _, m1 = env.step(a0, a1)
            if term or trunc:
                break

    assert checked >= 500


def test_bots_respect_restrictive_synthetic_masks() -> None:
    """Even when NOOP or PLACE_BOMB is masked out, bots only return legal actions."""
    state = _empty_board(seed=0)
    _set_player(state, 0, (0, 0))
    _set_player(state, 1, (8, 8))
    rule_bot = RuleBot()
    rand_bot = MaskedRandomBot(place_prob=1.0)

    # Only RIGHT allowed, bomb allowed in bomb_mask but NOOP is forbidden -> cannot place bomb!
    mask_no_noop = {
        "move_mask": np.array([False, False, False, False, True], dtype=bool),
        "bomb_mask": np.array([True, True], dtype=bool),
    }
    for bot in (rule_bot, rand_bot):
        mv, bm = bot.act(state, 0, mask_no_noop, rng=np.random.default_rng(7))
        assert (mv, bm) == (int(MoveAction.RIGHT), int(BombAction.NOOP))

    # Only UP allowed and bomb forbidden
    mask_only_up = {
        "move_mask": np.array([False, True, False, False, False], dtype=bool),
        "bomb_mask": np.array([True, False], dtype=bool),
    }
    for bot in (rule_bot, rand_bot):
        mv, bm = bot.act(state, 1, mask_only_up, rng=np.random.default_rng(7))
        assert (mv, bm) == (int(MoveAction.UP), int(BombAction.NOOP))


def test_seat_symmetry_under_180_rotation() -> None:
    """Rotating the state 180 degrees and swapping seats yields the exact same ego action."""
    scenarios: list[GameState] = []

    # 1. Item two tiles away (unique shortest path)
    s1 = _empty_board(seed=1)
    _set_player(s1, 0, (0, 0))
    _set_player(s1, 1, (8, 8))
    s1.powerups[0, 2] = PowerUpType.BLAST_UP
    scenarios.append(s1)

    # 2. Escape own bomb with one exit
    s2 = _empty_board(seed=2)
    _set_player(s2, 0, (0, 0))
    _set_player(s2, 1, (8, 8))
    s2.bombs.append(BombState(id=1, owner_id=0, r=0.5, c=1.5, timer=40, blast_radius=1))
    scenarios.append(s2)

    # 3. Kill opportunity (corner trap)
    s3 = _empty_board(seed=3)
    s3.grid[1, 0] = TileType.BRICK
    _set_player(s3, 0, (0, 1))
    _set_player(s3, 1, (0, 0))
    scenarios.append(s3)

    # 4. Late game sudden death movement toward center
    s4 = _empty_board(seed=4, sudden_death_start=2400)
    s4.tick = 2250
    _set_player(s4, 0, (0, 0))
    _set_player(s4, 1, (8, 8))
    scenarios.append(s4)

    # 5. Brick approach on a random initial board
    s5 = GameState.create_initial(seed=42)
    scenarios.append(s5)

    bot = RuleBot()
    rand_bot = MaskedRandomBot(place_prob=0.15)
    for state in scenarios:
        rot = _rotate_state_180_swap_seats(state)
        m0 = _masks_for(state, 0)
        m1_rot = _masks_for(rot, 1)
        np.testing.assert_array_equal(m0["move_mask"], m1_rot["move_mask"])
        np.testing.assert_array_equal(m0["bomb_mask"], m1_rot["bomb_mask"])

        a0 = bot.act(state, 0, m0, rng=np.random.default_rng(99))
        a1 = bot.act(rot, 1, m1_rot, rng=np.random.default_rng(99))
        assert a0 == a1

        r0 = rand_bot.act(state, 0, m0, rng=np.random.default_rng(99))
        r1 = rand_bot.act(rot, 1, m1_rot, rng=np.random.default_rng(99))
        assert r0 == r1


def test_hand_built_item_two_tiles_away() -> None:
    """Bot moves toward a good item two tiles away along a free path."""
    state = _empty_board(seed=0)
    _set_player(state, 0, (0, 0))
    _set_player(state, 1, (8, 8))
    state.powerups[0, 2] = PowerUpType.BOMB_UP

    bot = RuleBot()
    m0 = _masks_for(state, 0)
    assert bot.act(state, 0, m0, rng=np.random.default_rng(0)) == (int(MoveAction.RIGHT), int(BombAction.NOOP))

    # Mirrored for seat 1: item at (8, 6), two tiles world-left = ego-RIGHT
    state2 = _empty_board(seed=0)
    _set_player(state2, 0, (0, 0))
    _set_player(state2, 1, (8, 8))
    state2.powerups[8, 6] = PowerUpType.BLAST_UP
    m1 = _masks_for(state2, 1)
    assert bot.act(state2, 1, m1, rng=np.random.default_rng(0)) == (int(MoveAction.RIGHT), int(BombAction.NOOP))


def test_hand_built_avoids_blast_down_and_bomb_down_on_shortest_path() -> None:
    """Bot never steps onto BLAST_DOWN or BOMB_DOWN on purpose, taking a detour instead."""
    bot = RuleBot()

    for debuff in (PowerUpType.BLAST_DOWN, PowerUpType.BOMB_DOWN):
        # Detour exists: direct path (0,0)->(0,1)->(0,2) has debuff at (0,1);
        # detour via (1,0)->(2,0)->(2,1)->(2,2)->(1,2)->(0,2) has length 6 <= 8.
        state = _empty_board(seed=0)
        _set_player(state, 0, (0, 0))
        _set_player(state, 1, (8, 8))
        state.powerups[0, 1] = debuff
        state.powerups[0, 2] = PowerUpType.BLAST_UP
        m0 = _masks_for(state, 0)
        mv, bm = bot.act(state, 0, m0, rng=np.random.default_rng(0))
        assert (mv, bm) == (int(MoveAction.DOWN), int(BombAction.NOOP))

        # No detour: debuff at (0, 1) and (1, 0) blocks all paths out of (0, 0)
        blocked = _empty_board(seed=0)
        _set_player(blocked, 0, (0, 0))
        _set_player(blocked, 1, (8, 8))
        blocked.powerups[0, 1] = debuff
        blocked.powerups[1, 0] = debuff
        blocked.powerups[0, 2] = PowerUpType.BLAST_UP
        m0_b = _masks_for(blocked, 0)
        mv_b, bm_b = bot.act(blocked, 0, m0_b, rng=np.random.default_rng(0))
        assert mv_b != int(MoveAction.RIGHT)
        assert mv_b != int(MoveAction.DOWN)
        assert (mv_b, bm_b) == (int(MoveAction.NOOP), int(BombAction.NOOP))


def test_hand_built_own_bomb_with_one_exit() -> None:
    """Own bomb next to the bot with only one safe exit makes the bot take that exit."""
    state = _empty_board(seed=0)
    _set_player(state, 0, (0, 0))
    _set_player(state, 1, (8, 8))
    # Bomb at (0, 1) threatens (0, 0); (0, 1) is blocked by bomb; (1, 0) is the sole safe exit
    state.bombs.append(BombState(id=1, owner_id=0, r=0.5, c=1.5, timer=40, blast_radius=1))

    bot = RuleBot()
    m0 = _masks_for(state, 0)
    assert bot.act(state, 0, m0, rng=np.random.default_rng(0)) == (int(MoveAction.DOWN), int(BombAction.NOOP))


def test_hand_built_opponent_in_dead_end_placement_dooms() -> None:
    """When placing a bomb dooms the opponent in a dead end, the bot places immediately."""
    state = _empty_board(seed=0)
    state.grid[1, 0] = TileType.BRICK
    _set_player(state, 0, (0, 1))
    _set_player(state, 1, (0, 0))

    bot = RuleBot()
    m0 = _masks_for(state, 0)
    assert bot.act(state, 0, m0, rng=np.random.default_rng(0)) == (int(MoveAction.NOOP), int(BombAction.PLACE_BOMB))


def test_hand_built_late_game_moves_to_last_filled_tile() -> None:
    """In the last 200 ticks before sudden death, bot heads to the reachable tile filled last."""
    state = _empty_board(seed=0, sudden_death_start=2400)
    state.tick = 2250
    _set_player(state, 0, (0, 0))
    _set_player(state, 1, (8, 8))

    bot = RuleBot()
    m0 = _masks_for(state, 0)
    mv, bm = bot.act(state, 0, m0, rng=np.random.default_rng(0))
    assert bm == int(BombAction.NOOP)
    # Center (4, 4) is filled last; from (0, 0) both RIGHT and DOWN reduce distance to (4, 4)
    assert FILL_TICK_OFFSET[4, 4] > FILL_TICK_OFFSET[0, 0]
    assert mv in (int(MoveAction.RIGHT), int(MoveAction.DOWN))


def test_rule_bot_computes_danger_map_once_per_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """RuleBot computes danger at most once for the current state and passes it on to placement_dooms."""
    from bomberman_rl.rl import rule_bot as rb_mod
    from bomberman_rl.rl import threats as th_mod

    state = _empty_board(seed=0)
    _set_player(state, 0, (0, 0))
    _set_player(state, 1, (0, 2))  # within blast_radius + 3 so placement_dooms inspects danger
    m0 = _masks_for(state, 0)

    calls_on_orig = 0
    real_compute = compute_danger_map

    def counting_compute(st: GameState, out: np.ndarray | None = None) -> np.ndarray:
        nonlocal calls_on_orig
        if st is state:
            calls_on_orig += 1
        return real_compute(st, out=out)

    monkeypatch.setattr(rb_mod, "compute_danger_map", counting_compute)
    monkeypatch.setattr(th_mod, "compute_danger_map", counting_compute)

    bot = RuleBot()
    bot.act(state, 0, m0, rng=np.random.default_rng(0))
    assert calls_on_orig == 1

    # When danger is supplied by the caller, compute_danger_map is not called on state at all
    precomputed = real_compute(state)
    calls_on_orig = 0
    bot.act(state, 0, m0, rng=np.random.default_rng(0), danger=precomputed)
    assert calls_on_orig == 0
