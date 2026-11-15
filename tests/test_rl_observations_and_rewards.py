"""Comprehensive test suite for RL observations, PBRS rewards, and safety action filter."""

import functools
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from bomberman_rl.engine.config import (
    GRID_SIZE,
    MAX_TICKS,
    BOMB_TIMER,
    TileType,
    MoveAction,
    BombAction,
    PowerUpType,
    NUM_BRICK_WALLS,
)
from bomberman_rl.engine.state import GameState, PlayerState, BombState
from bomberman_rl.engine.physics import BombermanPhysics
from bomberman_rl.rl.observation import (
    SPATIAL_CHANNELS,
    SCALAR_DIM,
    CH_EMPTY,
    CH_BRICK,
    CH_BOMB,
    CH_SELF,
    CH_OPP,
    CH_REACH,
    CH_OWN_BOMB,
    CH_POWERUP_BASE,
    WORLD_CHANNELS,
    ObservationBuilder,
    compute_danger_map,
    compute_reachable_safe_tiles,
    flip_action_to_world,
    flip_action_to_ego,
)
from bomberman_rl.rl.rewards import (
    RewardTracker,
    compute_pbrs_potential,
    BRICK_REWARD,
    TERMINAL_WIN,
    TERMINAL_DRAW,
    DEFAULT_GAMMA,
)
from bomberman_rl.rl.action_filter import SafetyActionFilter, is_bomb_placement_safe


def create_clean_game_state() -> GameState:
    """Create a minimalist clean game state for deterministic testing."""
    grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int8)
    for r in range(1, GRID_SIZE, 2):
        for c in range(1, GRID_SIZE, 2):
            grid[r, c] = TileType.PILLAR

    powerups = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int8)
    powerup_spawn_tick = np.full((GRID_SIZE, GRID_SIZE), -1, dtype=np.int32)
    flame_timer = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int16)
    flame_owner_mask = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int8)

    players = [
        PlayerState(id=0, r=0.5, c=0.5),
        PlayerState(id=1, r=8.5, c=8.5),
    ]

    return GameState(
        grid=grid,
        powerups=powerups,
        powerup_spawn_tick=powerup_spawn_tick,
        flame_timer=flame_timer,
        flame_owner_mask=flame_owner_mask,
        players=players,
        bombs=[],
        tick=0,
        next_bomb_id=0,
        rng=np.random.default_rng(42),
    )


# ==============================================================================
# Mandatory Verification 1: 180-Degree Perspective Symmetry
# ==============================================================================


def test_action_flipping_symmetry() -> None:
    """Verify that action flipping maps UP <-> DOWN and LEFT <-> RIGHT while keeping NOOP and PLACE_BOMB invariant."""
    # Player 0: identity
    for m in MoveAction:
        for b in BombAction:
            act = (int(m), int(b))
            assert flip_action_to_world(act, player_id=0) == act
            assert flip_action_to_ego(act, player_id=0) == act

    # Player 1: directional inversion
    p1_cases = [
        ((MoveAction.NOOP, BombAction.NOOP), (MoveAction.NOOP, BombAction.NOOP)),
        ((MoveAction.NOOP, BombAction.PLACE_BOMB), (MoveAction.NOOP, BombAction.PLACE_BOMB)),
        ((MoveAction.UP, BombAction.NOOP), (MoveAction.DOWN, BombAction.NOOP)),
        ((MoveAction.DOWN, BombAction.PLACE_BOMB), (MoveAction.UP, BombAction.PLACE_BOMB)),
        ((MoveAction.LEFT, BombAction.NOOP), (MoveAction.RIGHT, BombAction.NOOP)),
        ((MoveAction.RIGHT, BombAction.PLACE_BOMB), (MoveAction.LEFT, BombAction.PLACE_BOMB)),
    ]

    for ego_act, expected_world in p1_cases:
        world = flip_action_to_world((int(ego_act[0]), int(ego_act[1])), player_id=1)
        assert world == (int(expected_world[0]), int(expected_world[1]))
        # Self-inverting reflection
        ego_back = flip_action_to_ego(world, player_id=1)
        assert ego_back == (int(ego_act[0]), int(ego_act[1]))


def test_180_degree_perspective_symmetry() -> None:
    """Set up a symmetric board state and verify P0 and P1 observation tensors are bit-for-bit identical."""
    state = create_clean_game_state()

    # Add symmetric bricks
    state.grid[2, 3] = TileType.BRICK
    state.grid[6, 5] = TileType.BRICK  # (8-2, 8-3)

    state.grid[3, 4] = TileType.BRICK
    state.grid[5, 4] = TileType.BRICK  # (8-3, 8-4)

    # Add symmetric power-ups
    state.powerups[0, 2] = PowerUpType.BLAST_UP
    state.powerups[8, 6] = PowerUpType.BLAST_UP  # (8-0, 8-2)

    state.powerups[2, 0] = PowerUpType.KICK
    state.powerups[6, 8] = PowerUpType.KICK  # (8-2, 8-0)

    # Add symmetric flames
    state.flame_timer[0, 4] = 6
    state.flame_timer[8, 4] = 6

    # Add symmetric bombs with velocities
    # Bomb 0: near P0, moving DOWN (velocity_r = +0.25)
    state.bombs.append(
        BombState(
            id=0,
            owner_id=0,
            r=1.5,
            c=2.5,
            timer=40,
            blast_radius=2,
            velocity_r=0.25,
            velocity_c=0.0,
        )
    )
    # Bomb 1: symmetric near P1, moving UP in world space (velocity_r = -0.25)
    # (8 - 1, 8 - 2) = (7, 6) -> center (7.5, 6.5)
    state.bombs.append(
        BombState(
            id=1,
            owner_id=1,
            r=7.5,
            c=6.5,
            timer=40,
            blast_radius=2,
            velocity_r=-0.25,
            velocity_c=0.0,
        )
    )

    # Match player stats symmetrically
    state.players[0].max_bombs = 3
    state.players[1].max_bombs = 3
    state.players[0].blast_radius = 2
    state.players[1].blast_radius = 2
    state.players[0].can_kick = True
    state.players[1].can_kick = True

    obs_builder = ObservationBuilder()
    obs_p0, obs_p1 = obs_builder.build_both(state)

    spatial_p0 = obs_p0["spatial"]
    spatial_p1 = obs_p1["spatial"]

    # Verify spatial tensor shape
    assert spatial_p0.shape == (SPATIAL_CHANNELS, GRID_SIZE, GRID_SIZE)
    assert spatial_p1.shape == (SPATIAL_CHANNELS, GRID_SIZE, GRID_SIZE)

    # Channel-by-channel comparison for exact symmetry
    for ch in range(SPATIAL_CHANNELS):
        diff = np.abs(spatial_p0[ch] - spatial_p1[ch])
        max_diff = np.max(diff)
        assert max_diff < 1e-6, f"Asymmetry detected in Channel {ch}! Max diff: {max_diff}\nCh P0:\n{spatial_p0[ch]}\nCh P1:\n{spatial_p1[ch]}"

    # Verify scalars are also identical
    scalars_p0 = obs_p0["scalars"]
    scalars_p1 = obs_p1["scalars"]
    np.testing.assert_allclose(scalars_p0, scalars_p1, atol=1e-6)


# ==============================================================================
# Mandatory Verification 2: Chain-Reaction Danger Forecast (Ch 8)
# ==============================================================================


def test_chain_reaction_danger_forecast() -> None:
    """Place Bomb A (timer=10, radius=3) at (2,2) and Bomb B (timer=55, radius=2) at (2,4).

    Verify Ch 8 at (2,6) (reachable only by Bomb B) reflects countdown of 10 ticks (1.0 - 10/60).
    """
    state = create_clean_game_state()

    # Place Bomb A: (2, 2), timer=10, radius=3
    state.bombs.append(
        BombState(
            id=0,
            owner_id=0,
            r=2.5,
            c=2.5,
            timer=10,
            blast_radius=3,
        )
    )

    # Place Bomb B: (2, 4), timer=55, radius=2
    # Distance between (2,2) and (2,4) is 2 <= radius 3 of Bomb A -> triggered!
    state.bombs.append(
        BombState(
            id=1,
            owner_id=1,
            r=2.5,
            c=4.5,
            timer=55,
            blast_radius=2,
        )
    )

    danger_map = compute_danger_map(state)

    # Expected imminent danger from 10 ticks: 1.0 - (10.0 / 60.0) = 50.0 / 60.0
    expected_danger = 1.0 - (10.0 / float(BOMB_TIMER))
    wrong_danger = 1.0 - (55.0 / float(BOMB_TIMER))

    actual_danger_2_6 = danger_map[2, 6]

    # Tile (2, 6) is distance 4 from Bomb A (out of reach) but distance 2 from Bomb B
    assert np.isclose(actual_danger_2_6, expected_danger, atol=1e-5), (
        f"Tile (2, 6) danger forecast failure: expected imminent {expected_danger} (10 ticks), "
        f"got {actual_danger_2_6} (timer was {wrong_danger} for 55 ticks)"
    )

    # Tile (2, 7) is beyond Bomb B's radius 2 -> should be 0.0 (safe)
    assert danger_map[2, 7] == 0.0

    # Bomb A center tile (2, 2)
    assert np.isclose(danger_map[2, 2], expected_danger, atol=1e-5)
    # Bomb B center tile (2, 4)
    assert np.isclose(danger_map[2, 4], expected_danger, atol=1e-5)


def test_chain_reaction_blocked_by_pillar() -> None:
    """Verify that interior unbreakable pillars stop raycasts from chain-triggering bombs."""
    state = create_clean_game_state()
    # Pillar at (1, 1)
    # Bomb A at (1, 0), timer=10, radius=3
    state.bombs.append(BombState(id=0, owner_id=0, r=1.5, c=0.5, timer=10, blast_radius=3))
    # Bomb B at (1, 2), timer=50, radius=2
    state.bombs.append(BombState(id=1, owner_id=1, r=1.5, c=2.5, timer=50, blast_radius=2))

    danger = compute_danger_map(state)
    # The pillar at (1, 1) blocks Bomb A from reaching Bomb B!
    # So Bomb B detonates at 50, not 10.
    expected_b_danger = 1.0 - (50.0 / float(BOMB_TIMER))
    assert np.isclose(danger[1, 2], expected_b_danger, atol=1e-5)


# ==============================================================================
# Mandatory Verification 3: Zero-Sum Loop Immunity (PBRS Test)
# ==============================================================================



def test_zero_sum_loop_immunity_pbrs() -> None:
    """Force a player to pick up BLAST_UP then BLAST_DOWN 10 times in a row.

    Hand-solved for gamma=0.997, Phi(blast+1) = 0.03: each pickup pays gamma*0.03 = 0.02991 and
    each drop pays -0.03, so the undiscounted cycle sum is -0.00009 while the gamma-discounted
    sum, sum_t gamma^t F_t = gamma^T Phi_T - Phi_0 = 0, vanishes exactly.
    """
    g = 0.997
    state_prev = create_clean_game_state()
    tracker = RewardTracker(gamma=g)
    tracker.reset(state_prev)

    shaping: list[float] = []

    for cycle in range(10):
        # 1. Pick up BLAST_UP
        state_after_up = state_prev.clone()
        state_after_up.players[0].blast_radius += 1
        rewards, telemetry = tracker.step(
            state_prev,
            actions=[(0, 0), (0, 0)],
            state_after=state_after_up,
            terminated=False,
            truncated=False,
        )
        assert telemetry["player_0"]["pbrs_stats"] == pytest.approx(0.02991, abs=1e-12)
        shaping.append(telemetry["player_0"]["pbrs_stats"])
        state_prev = state_after_up

        # 2. Pick up BLAST_DOWN
        state_after_down = state_prev.clone()
        state_after_down.players[0].blast_radius -= 1
        rewards, telemetry = tracker.step(
            state_prev,
            actions=[(0, 0), (0, 0)],
            state_after=state_after_down,
            terminated=False,
            truncated=False,
        )
        assert telemetry["player_0"]["pbrs_stats"] == pytest.approx(-0.03, abs=1e-12)
        shaping.append(telemetry["player_0"]["pbrs_stats"])
        state_prev = state_after_down

    assert sum(shaping) == pytest.approx(-0.0009, abs=1e-12)
    discounted = sum(f * g ** t for t, f in enumerate(shaping))
    assert discounted == pytest.approx(0.0, abs=1e-12), (
        f"Discounted PBRS loop immunity violated! Cumulative reward after 10 loops: {discounted}"
    )



def test_pbrs_all_stat_upgrades() -> None:
    """Verify potential values and gamma-discounted step shaping for all buff types."""
    p = PlayerState(id=0, r=0.5, c=0.5)
    # Initial base stats
    assert compute_pbrs_potential(p) == 0.0

    # Max bombs + 1 -> +0.03
    p.max_bombs = 2
    assert np.isclose(compute_pbrs_potential(p), 0.03, atol=1e-6)

    # Speed + 0.5 (one speed up) -> +0.04
    p.speed = 3.0
    assert np.isclose(compute_pbrs_potential(p), 0.03 + 0.04, atol=1e-6)

    # Kick -> +0.06
    p.can_kick = True
    assert np.isclose(compute_pbrs_potential(p), 0.03 + 0.04 + 0.06, atol=1e-6)

    # Pass -> +0.06
    p.bomb_pass = True
    assert np.isclose(compute_pbrs_potential(p), 0.03 + 0.04 + 0.06 + 0.06, atol=1e-6)

    # Shield active -> +0.05
    p.shield_timer = 50
    assert np.isclose(compute_pbrs_potential(p), 0.03 + 0.04 + 0.06 + 0.06 + 0.05, atol=1e-6)

    # Shield expires -> reverts 0.05
    p.shield_timer = 0
    assert np.isclose(compute_pbrs_potential(p), 0.03 + 0.04 + 0.06 + 0.06, atol=1e-6)

    # Step shaping F = gamma * Phi(s') - Phi(s) over the same upgrade chain (gamma=0.99), with the
    # terminal transition zeroing Phi. Hand-solved potentials: 0, 0.03, 0.07, 0.13, 0.19, 0.24.
    g = 0.99
    potentials = [0.0, 0.03, 0.07, 0.13, 0.19, 0.24]
    state = create_clean_game_state()
    tracker = RewardTracker(gamma=g)
    tracker.reset(state)
    upgrades = [
        lambda pl: setattr(pl, "max_bombs", 2),
        lambda pl: setattr(pl, "speed", 3.0),
        lambda pl: setattr(pl, "can_kick", True),
        lambda pl: setattr(pl, "bomb_pass", True),
        lambda pl: setattr(pl, "shield_timer", 50),
    ]
    shaping = []
    for apply_upgrade in upgrades:
        after = state.clone()
        apply_upgrade(after.players[0])
        _, tel = tracker.step(state, [(0, 0), (0, 0)], after, False, False)
        shaping.append(tel["player_0"]["pbrs_stats"])
        state = after
    expected = [g * potentials[i + 1] - potentials[i] for i in range(5)]
    assert shaping == pytest.approx(expected, abs=1e-12)

    # Terminal transition with the stats intact: Phi(s') = 0, so F = -Phi(s) = -0.24 and
    # sum_t gamma^t F_t = gamma^T * 0 - Phi_0 = 0.
    ended = state.clone()
    ended.players[1].alive = False
    _, tel = tracker.step(state, [(0, 0), (0, 0)], ended, True, False)
    shaping.append(tel["player_0"]["pbrs_stats"])
    assert shaping[-1] == pytest.approx(-0.24, abs=1e-12)
    assert sum(f * g ** t for t, f in enumerate(shaping)) == pytest.approx(0.0, abs=1e-12)


# ==============================================================================
# Additional Comprehensive Tests: Rewards, Telemetry, and Curriculum
# ==============================================================================


def test_brick_destruction_reward_and_attribution() -> None:
    """Verify that brick destruction rewards +0.02 and attributes correctly by bomb owner."""
    state_before = create_clean_game_state()
    state_before.grid[1, 2] = TileType.BRICK
    state_before.grid[3, 4] = TileType.BRICK

    state_after = state_before.clone()
    state_after.grid[1, 2] = TileType.EMPTY
    state_after.grid[3, 4] = TileType.EMPTY

    # P0 bomb destroyed (1, 2)
    state_after.flame_owner_mask[1, 2] = 1 << 0
    # P1 bomb destroyed (3, 4)
    state_after.flame_owner_mask[3, 4] = 1 << 1

    tracker = RewardTracker()
    tracker.reset(state_before)

    rewards, telemetry = tracker.step(
        state_before,
        actions=[(0, 0), (0, 0)],
        state_after=state_after,
        terminated=False,
        truncated=False,
    )

    assert np.isclose(telemetry["player_0"]["brick_destruction"], BRICK_REWARD, atol=1e-5)
    assert np.isclose(telemetry["player_1"]["brick_destruction"], BRICK_REWARD, atol=1e-5)



def test_terminal_win_loss_draw_are_zero_sum() -> None:
    """Verify terminal rewards: Win (+1.0) / Loss (-1.0) independent of whose flame killed, Draw (0.0)."""
    state_before = create_clean_game_state()

    # 1. Player 0 wins, Player 1 killed by P0 bomb
    state_win = state_before.clone()
    state_win.players[1].alive = False
    p1_tile = state_win.players[1].tile
    state_win.flame_owner_mask[p1_tile[0], p1_tile[1]] = 1 << 0  # Killed by P0

    tracker = RewardTracker()
    tracker.reset(state_before)
    _, tel = tracker.step(state_before, [(0, 0), (0, 0)], state_win, terminated=True, truncated=False)

    assert tel["player_0"]["win"] == TERMINAL_WIN
    assert tel["player_1"]["loss"] == -1.0

    # 2. Player 0 commits suicide with own bomb: full loss for P0, full win for P1
    state_suicide = state_before.clone()
    state_suicide.players[0].alive = False
    p0_tile = state_suicide.players[0].tile
    state_suicide.flame_owner_mask[p0_tile[0], p0_tile[1]] = 1 << 0  # Killed by self

    tracker_suicide = RewardTracker()
    tracker_suicide.reset(state_before)
    rews, tel_suicide = tracker_suicide.step(state_before, [(0, 0), (0, 0)], state_suicide, terminated=True, truncated=False)

    assert tel_suicide["player_0"]["loss"] == -1.0
    assert tel_suicide["player_1"]["win"] == 1.0
    assert rews["player_0"] + rews["player_1"] == 0.0

    # 3. Mutual death -> Draw (0.0)
    state_draw = state_before.clone()
    state_draw.players[0].alive = False
    state_draw.players[1].alive = False

    tracker_draw = RewardTracker()
    tracker_draw.reset(state_before)
    _, tel_draw = tracker_draw.step(state_before, [(0, 0), (0, 0)], state_draw, terminated=True, truncated=False)

    assert tel_draw["player_0"]["draw"] == TERMINAL_DRAW
    assert tel_draw["player_1"]["draw"] == TERMINAL_DRAW
    assert tel_draw["player_0"]["total"] == 0.0
    assert tel_draw["player_1"]["total"] == 0.0


# ==============================================================================
# Additional Tests: Safety Action Filter
# ==============================================================================


def test_safety_action_filter_lethal_flame() -> None:
    """Verify that action filter masks stepping directly into lethal active flame."""
    state = create_clean_game_state()
    # Place flame at (1, 0) and player at the tile boundary so 1 tick DOWN enters (1, 0)
    state.flame_timer[1, 0] = 5
    state.players[0].r = 0.95
    state.players[0].c = 0.5

    saf = SafetyActionFilter(enabled=True)
    masks = saf.get_action_mask(state, player_id=0, ego_perspective=False)

    # Moving DOWN moves towards row 1 -> overlaps active flame at (1, 0)
    assert masks["move_mask"][int(MoveAction.DOWN)] == False
    # Moving RIGHT or NOOP is safe
    assert masks["move_mask"][int(MoveAction.RIGHT)] == True
    assert masks["move_mask"][int(MoveAction.NOOP)] == True

    # Action filtering replaces suicide DOWN with safe alternative
    safe_act = saf.filter_action(state, player_id=0, action=(int(MoveAction.DOWN), int(BombAction.NOOP)))
    assert safe_act[0] != MoveAction.DOWN

    # If shielded, all moves are permitted
    state.players[0].shield_timer = 20
    masks_shielded = saf.get_action_mask(state, player_id=0)
    assert np.all(masks_shielded["move_mask"])


# ==============================================================================
# Additional Tests: Flood-Fill Reachability and Observation Pre-allocation
# ==============================================================================


def test_compute_reachable_safe_tiles_with_bomb_block() -> None:
    """Verify BFS flood-fill reaches empty tiles but stops at bombs unless player has bomb_pass."""
    state = create_clean_game_state()
    # Put bomb at (0, 1)
    state.bombs.append(BombState(id=0, owner_id=0, r=0.5, c=1.5, timer=50))

    bfs_no_pass = compute_reachable_safe_tiles(state, state.players[0])
    # Starting tile (0, 0) is reachable (value 1.0)
    assert bfs_no_pass[0, 0] == 1.0
    # Tile (0, 1) has bomb -> blocked
    assert bfs_no_pass[0, 1] == 0.0

    # With bomb pass
    state.players[0].bomb_pass = True
    bfs_with_pass = compute_reachable_safe_tiles(state, state.players[0])
    # Tile (0, 1) is now reachable: dist=1 -> 1.0 - 1/8 = 7/8 = 0.875
    assert np.isclose(bfs_with_pass[0, 1], 0.875)


def test_observation_builder_preallocation_and_dimensions() -> None:
    """Verify ObservationBuilder has a single fixed layout (23x9x9 spatial, 19 scalars), that copy=False
    returns its preallocated buffers across calls, and that copy=True returns independent arrays."""
    builder = ObservationBuilder()
    state = create_clean_game_state()

    obs = builder.build(state, player_id=0, copy=False)
    again = builder.build(state, player_id=0, copy=False)

    assert obs["spatial"].shape == (23, 9, 9)
    assert obs["scalars"].shape == (19,)
    assert np.shares_memory(obs["spatial"], again["spatial"])
    assert np.shares_memory(obs["scalars"], again["scalars"])

    owned = builder.build(state, player_id=0, copy=True)
    assert not np.shares_memory(owned["spatial"], obs["spatial"])
    assert not np.shares_memory(owned["scalars"], obs["scalars"])

    # Verify normalization bounds
    assert np.all(obs["spatial"] >= -1.0)
    assert np.all(obs["spatial"] <= 1.0)
    assert np.all(obs["scalars"] >= -1.0)
    assert np.all(obs["scalars"] <= 1.0)


# ==============================================================================
# Additional Deep Verification & Edge Case Tests
# ==============================================================================


def test_multi_hop_chain_reaction_forecast() -> None:
    """Verify 4-hop chain reaction propagates earliest detonation time across the entire chain."""
    state = create_clean_game_state()
    # Row 2 is empty of pillars: place 4 bombs in a line
    # B1 at (2, 0), timer=5, radius=2
    # B2 at (2, 2), timer=30, radius=2
    # B3 at (2, 4), timer=45, radius=2
    # B4 at (2, 6), timer=60, radius=2
    state.bombs.append(BombState(id=1, owner_id=0, r=2.5, c=0.5, timer=5, blast_radius=2))
    state.bombs.append(BombState(id=2, owner_id=0, r=2.5, c=2.5, timer=30, blast_radius=2))
    state.bombs.append(BombState(id=3, owner_id=1, r=2.5, c=4.5, timer=45, blast_radius=2))
    state.bombs.append(BombState(id=4, owner_id=1, r=2.5, c=6.5, timer=60, blast_radius=2))

    danger = compute_danger_map(state)
    expected_danger = 1.0 - (5.0 / float(BOMB_TIMER))

    # All bombs and reachable tile (2, 8) must reflect countdown of 5 ticks
    assert np.isclose(danger[2, 0], expected_danger, atol=1e-5)
    assert np.isclose(danger[2, 2], expected_danger, atol=1e-5)
    assert np.isclose(danger[2, 4], expected_danger, atol=1e-5)
    assert np.isclose(danger[2, 6], expected_danger, atol=1e-5)
    assert np.isclose(danger[2, 8], expected_danger, atol=1e-5)


def test_chain_reaction_blocked_by_brick_no_early_penetration() -> None:
    """Verify a brick wall blocks a blast ray from penetrating and chain-triggering a bomb behind it."""
    state = create_clean_game_state()
    # Bomb A at (2, 0), timer=10, radius=5
    state.bombs.append(BombState(id=0, owner_id=0, r=2.5, c=0.5, timer=10, blast_radius=5))
    # Brick at (2, 1)
    state.grid[2, 1] = TileType.BRICK
    # Bomb B at (2, 2), timer=50, radius=2
    state.bombs.append(BombState(id=1, owner_id=1, r=2.5, c=2.5, timer=50, blast_radius=2))

    danger = compute_danger_map(state)

    # Brick at (2, 1) is in blast of Bomb A -> danger = 1.0 - 10/60
    assert np.isclose(danger[2, 1], 1.0 - 10.0 / float(BOMB_TIMER), atol=1e-5)
    # Bomb B at (2, 2) is blocked by the brick -> detonates at timer 50, NOT 10!
    expected_b = 1.0 - 50.0 / float(BOMB_TIMER)
    assert np.isclose(danger[2, 2], expected_b, atol=1e-5)



def test_shield_pbrs_zero_sum_cycle() -> None:
    """Verify shield pickup, active ticks, and expiration have a gamma-discounted PBRS sum of exactly 0.0.

    Hand-solved for gamma=0.997, Phi(shield) = 0.05: pickup = 0.04985, each active tick = -0.00015,
    expiry = -0.05.
    """
    g = 0.997
    state_prev = create_clean_game_state()
    tracker = RewardTracker(gamma=g)
    tracker.reset(state_prev)

    shaping: list[float] = []

    # 1. Acquire shield
    state_shield = state_prev.clone()
    state_shield.players[0].shield_timer = 100
    _, tel = tracker.step(state_prev, [(0, 0), (0, 0)], state_shield, False, False)
    shaping.append(tel["player_0"]["pbrs_stats"])
    assert tel["player_0"]["pbrs_stats"] == pytest.approx(0.04985, abs=1e-12)

    # 2. 5 steps of shield countdown while active (timer > 0)
    curr_state = state_shield
    for t in [80, 60, 40, 20, 1]:
        next_state = curr_state.clone()
        next_state.players[0].shield_timer = t
        _, tel = tracker.step(curr_state, [(0, 0), (0, 0)], next_state, False, False)
        shaping.append(tel["player_0"]["pbrs_stats"])
        assert tel["player_0"]["pbrs_stats"] == pytest.approx(-0.00015, abs=1e-12)
        curr_state = next_state

    # 3. Shield expires (timer = 0)
    expired_state = curr_state.clone()
    expired_state.players[0].shield_timer = 0
    _, tel = tracker.step(curr_state, [(0, 0), (0, 0)], expired_state, False, False)
    shaping.append(tel["player_0"]["pbrs_stats"])
    assert tel["player_0"]["pbrs_stats"] == pytest.approx(-0.05, abs=1e-12)

    # Gamma-discounted cumulative shaping must be exactly 0.0
    assert sum(f * g ** t for t, f in enumerate(shaping)) == pytest.approx(0.0, abs=1e-12)


def test_action_filter_all_directions_blocked_safe_fallback() -> None:
    """If all 4 directions have active flames, NOOP is preserved to prevent an empty mask crash."""
    state = create_clean_game_state()
    # Surround (0, 0)
    state.flame_timer[0, 1] = 5  # RIGHT
    state.flame_timer[1, 0] = 5  # DOWN

    saf = SafetyActionFilter(enabled=True)
    masks = saf.get_action_mask(state, player_id=0, ego_perspective=False)

    # At least NOOP must be True
    assert masks["move_mask"][int(MoveAction.NOOP)] == True


def test_action_filter_p1_ego_perspective() -> None:
    """Verify action filter correctly inverts directional masks for Player 1 ego perspective."""
    state = create_clean_game_state()
    # Player 1 at boundary of (7, 8) where 1 tick UP enters active flame at (7, 8)
    state.players[1].r = 8.05
    state.players[1].c = 8.5
    state.flame_timer[7, 8] = 5

    saf = SafetyActionFilter(enabled=True)
    ego_masks = saf.get_action_mask(state, player_id=1, ego_perspective=True)
    world_masks = saf.get_action_mask(state, player_id=1, ego_perspective=False)

    # In world coordinates, moving UP is dangerous
    assert world_masks["move_mask"][int(MoveAction.UP)] == False
    # In P1 ego coordinates, world UP corresponds to ego DOWN!
    assert ego_masks["move_mask"][int(MoveAction.DOWN)] == False


def test_observation_builder_state_update_in_place() -> None:
    """Verify successive calls to ObservationBuilder overwrite buffers accurately without stale data."""
    builder = ObservationBuilder()
    state1 = create_clean_game_state()
    state1.grid[2, 2] = TileType.BRICK

    obs1 = builder.build(state1, player_id=0, copy=True)
    assert obs1["spatial"][CH_BRICK, 2, 2] == 1.0  # Brick wall

    state2 = create_clean_game_state()
    state2.grid[2, 2] = TileType.EMPTY

    obs2 = builder.build(state2, player_id=0, copy=True)
    assert obs2["spatial"][CH_BRICK, 2, 2] == 0.0
    assert obs2["spatial"][CH_EMPTY, 2, 2] == 1.0  # Empty


# ==============================================================================
# In-Depth Verification: Edge Cases, Continuous Symmetry, and Robustness
# ==============================================================================


def test_perspective_symmetry_integer_and_continuous_coordinates() -> None:
    """Verify bit-for-bit symmetry when players move to integer coordinates (e.g. tick 4 of standard move)."""
    state = create_clean_game_state()
    # P0 at (1.0, 0.5) - exactly on row integer boundary
    state.players[0].r = 1.0
    state.players[0].c = 0.5
    # P1 at exact symmetric continuous position (8.0, 8.5)
    state.players[1].r = 8.0
    state.players[1].c = 8.5

    # Symmetric power-up pair and symmetric owned-bomb pair exercise the one-hot and own-bomb channels
    state.powerups[0, 2] = PowerUpType.SHIELD
    state.powerups[8, 6] = PowerUpType.SHIELD
    state.bombs.append(BombState(id=0, owner_id=0, r=2.25, c=3.75, timer=33, blast_radius=1))
    state.bombs.append(BombState(id=1, owner_id=1, r=9.0 - 2.25, c=9.0 - 3.75, timer=33, blast_radius=1))

    builder = ObservationBuilder()
    obs0, obs1 = builder.build_both(state)
    assert obs0["spatial"][CH_OWN_BOMB].sum() == 1.0 and obs1["spatial"][CH_OWN_BOMB].sum() == 1.0

    for ch in range(SPATIAL_CHANNELS):
        np.testing.assert_allclose(
            obs0["spatial"][ch],
            obs1["spatial"][ch],
            atol=1e-6,
            err_msg=f"Symmetry broken in spatial channel {ch} at integer coords!",
        )
    np.testing.assert_allclose(obs0["scalars"], obs1["scalars"], atol=1e-6)

    # Test arbitrary floating continuous coordinates
    state.players[0].r = 2.375
    state.players[0].c = 3.625
    state.players[1].r = 9.0 - 2.375
    state.players[1].c = 9.0 - 3.625
    obs0_f, obs1_f = builder.build_both(state)
    np.testing.assert_allclose(obs0_f["spatial"], obs1_f["spatial"], atol=1e-6)
    np.testing.assert_allclose(obs0_f["scalars"], obs1_f["scalars"], atol=1e-6)


def test_danger_map_overlapping_center_tile_bomb_trigger() -> None:
    """Verify that a bomb overlapping another bomb's center tile is triggered immediately in the same wave."""
    state = create_clean_game_state()
    # Bomb A at (2, 2), timer=10, radius=1
    state.bombs.append(BombState(id=0, owner_id=0, r=2.5, c=2.5, timer=10, blast_radius=1))
    # Bomb B overlapping tile (2, 2) at (2.4, 2.4), timer=50, radius=3
    state.bombs.append(BombState(id=1, owner_id=1, r=2.4, c=2.4, timer=50, blast_radius=3))

    danger = compute_danger_map(state)
    expected_danger = 1.0 - (10.0 / float(BOMB_TIMER))

    # Tile (2, 5) is within Bomb B's radius 3, but outside Bomb A's radius 1.
    # Because Bomb B was triggered by Bomb A on the center tile, (2, 5) must show 10-tick countdown!
    assert np.isclose(danger[2, 5], expected_danger, atol=1e-5)


def test_danger_map_same_wave_brick_ray_blocking() -> None:
    """Verify that a brick wall hit during an explosion wave stops all rays detonating on that exact same wave."""
    state = create_clean_game_state()
    # Bomb A at (2, 0), timer=10, radius=3 -> hits brick at (2, 1)
    state.bombs.append(BombState(id=0, owner_id=0, r=2.5, c=0.5, timer=10, blast_radius=3))
    # Brick at (2, 1)
    state.grid[2, 1] = TileType.BRICK
    # Bomb B at (2, 2), timer=10, radius=2 -> shoots rays on same tick 10
    state.bombs.append(BombState(id=1, owner_id=1, r=2.5, c=2.5, timer=10, blast_radius=2))
    # Bomb C at (2, 0), timer=50, radius=1 (behind the brick from Bomb B's perspective)

    danger = compute_danger_map(state)
    expected_10 = 1.0 - (10.0 / float(BOMB_TIMER))
    assert np.isclose(danger[2, 1], expected_10, atol=1e-5)



def test_dying_player_flame_extinction_is_full_loss() -> None:
    """Verify that a player dying on the last tick of their own flame (flame_timer == 1) takes the full -1.0 loss."""
    from bomberman_rl.engine.physics import BombermanPhysics
    state = create_clean_game_state()
    # Flame at (0, 0) with timer = 1 owned by Player 0
    state.flame_timer[0, 0] = 1
    state.flame_owner_mask[0, 0] = 1 << 0

    state_before = state.clone()
    # Advance physics: player dies, flame timer drops to 0 and clears flame_owner_mask
    BombermanPhysics.update_flames_and_damage(state)
    state_after = state

    assert state_after.players[0].alive == False
    assert state_after.flame_timer[0, 0] == 0
    assert state_after.flame_owner_mask[0, 0] == 0

    tracker = RewardTracker()
    tracker.reset(state_before)
    _, telemetry = tracker.step(state_before, [(0, 0), (0, 0)], state_after, terminated=True, truncated=False)

    # Self-kill is a full loss for the dead player and a full win for the survivor.
    assert telemetry["player_0"]["loss"] == -1.0
    assert telemetry["player_1"]["win"] == 1.0



def test_pbrs_potential_is_zeroed_on_terminal_transition() -> None:
    """Verify that the terminal transition zeroes Phi(s'), so a dying player holding stats receives F = -Phi(s).

    Hand-solved: blast 4 -> 0.09, bombs 3 -> 0.06, speed 3.5 (two increments) -> 0.08, kick -> 0.06,
    so Phi(s) = 0.29 and the dying player's step shaping is -0.29 on top of the -1.0 loss.
    """
    state_before = create_clean_game_state()
    # Player 0 has collected upgrades
    state_before.players[0].blast_radius = 4
    state_before.players[0].max_bombs = 3
    state_before.players[0].speed = 3.5
    state_before.players[0].can_kick = True

    initial_phi = compute_pbrs_potential(state_before.players[0])
    assert initial_phi == pytest.approx(0.29, abs=1e-12)

    tracker = RewardTracker(gamma=0.997)
    tracker.reset(state_before)

    # Player 0 dies from opponent's flame
    state_after = state_before.clone()
    state_after.players[0].alive = False
    state_after.flame_owner_mask[0, 0] = 1 << 1

    rews, telemetry = tracker.step(state_before, [(0, 0), (0, 0)], state_after, terminated=True, truncated=False)

    assert telemetry["player_0"]["pbrs_stats"] == pytest.approx(-0.29, abs=1e-12)
    assert telemetry["player_0"]["loss"] == -1.0
    assert rews["player_0"] == pytest.approx(-1.29, abs=1e-12)
    # The survivor holds default stats, so its shaping and total are exactly the win payoff.
    assert telemetry["player_1"]["pbrs_stats"] == 0.0
    assert rews["player_1"] == 1.0


def test_safety_action_filter_allows_escape_from_flame() -> None:
    """Verify that when standing on an active flame, moves that step onto safe tiles are permitted."""
    state = create_clean_game_state()
    state.flame_timer[0, 0] = 5
    state.players[0].r = 0.95
    state.players[0].c = 0.5

    saf = SafetyActionFilter(enabled=True)
    mask = saf.get_action_mask(state, player_id=0, ego_perspective=False)

    # Moving DOWN moves center to 1.075 (tile 1, 0, which is safe) -> allowed!
    assert mask["move_mask"][int(MoveAction.DOWN)] == True
    # NOOP stays on burning tile (0, 0) -> masked!
    assert mask["move_mask"][int(MoveAction.NOOP)] == False


def test_safety_action_filter_masks_boundary_entering_flame_timer_1() -> None:
    """Verify moving onto a tile with flame_timer = 1 on this tick is masked as lethal suicide."""
    state = create_clean_game_state()
    state.players[0].r = 0.95
    state.players[0].c = 0.5
    # Flame on adjacent tile (1, 0) with timer = 1
    state.flame_timer[1, 0] = 1

    saf = SafetyActionFilter(enabled=True)
    mask = saf.get_action_mask(state, player_id=0, ego_perspective=False)

    # Moving DOWN lands on (1, 0) where flame is active during damage resolution -> lethal!
    assert mask["move_mask"][int(MoveAction.DOWN)] == False


def test_safety_action_filter_single_int_action() -> None:
    """Verify single integer action compatibility of filter_action."""
    state = create_clean_game_state()
    state.flame_timer[1, 0] = 5
    state.players[0].r = 0.95
    state.players[0].c = 0.5

    # Single integer action filtering
    saf = SafetyActionFilter(enabled=True)
    filtered = saf.filter_action(state, player_id=0, action=int(MoveAction.DOWN), ego_perspective=False)
    assert isinstance(filtered, tuple)
    assert len(filtered) == 2



def test_opponent_suicide_pays_survivor_full_win() -> None:
    """Verify the survivor of an opponent self-kill receives +1.0 and the opponent -1.0 (zero-sum)."""
    state_before = create_clean_game_state()
    tracker = RewardTracker()
    tracker.reset(state_before)

    # Player 1 places bomb at (8, 7) and blows itself up; Player 0 stays at (0.5, 0.5)
    state_dead = state_before.clone()
    state_dead.players[1].alive = False
    p1_tile = state_dead.players[1].tile
    # Fatal flame owned exclusively by Player 1 (suicide)
    state_dead.flame_owner_mask[p1_tile[0], p1_tile[1]] = 1 << 1

    rews, tel = tracker.step(state_before, [(MoveAction.NOOP, BombAction.NOOP), (MoveAction.NOOP, BombAction.NOOP)], state_dead, terminated=True, truncated=False)

    assert tel["player_0"]["win"] == 1.0
    assert tel["player_1"]["loss"] == -1.0
    assert rews["player_0"] + rews["player_1"] == 0.0

    # If Player 0's own bomb killed Player 1, the payoff is identical.
    state_true_kill = state_before.clone()
    state_true_kill.players[1].alive = False
    state_true_kill.flame_owner_mask[p1_tile[0], p1_tile[1]] = 1 << 0  # Killed by P0
    tracker.reset(state_before)
    _, tel_kill = tracker.step(state_before, [(MoveAction.NOOP, BombAction.NOOP), (MoveAction.NOOP, BombAction.NOOP)], state_true_kill, terminated=True, truncated=False)
    assert tel_kill["player_0"]["win"] == 1.0
    assert tel_kill["player_1"]["loss"] == -1.0


def test_threat_escape_action_mask() -> None:
    """Verify threat escape action masking:
    With bomb at (1, 0), Player 0 at (1.5, 0.5), and escape_guidance_prob = 1.0,
    get_action_mask sets move_mask[NOOP] = False, move_mask[DOWN] = False,
    and keeps move_mask[UP] = True (toward waypoint (0, 0)).
    """
    state = GameState.create_initial(seed=42)
    state.bombs = [BombState(id=0, owner_id=0, r=1.5, c=0.5, timer=50, blast_radius=2, overlapping_players={0})]
    state.players[0].r = 1.5
    state.players[0].c = 0.5

    saf = SafetyActionFilter(enabled=True, escape_guidance_prob=1.0, rng=np.random.default_rng(0))
    masks = saf.get_action_mask(state, player_id=0)
    move_mask = masks["move_mask"]

    assert bool(move_mask[MoveAction.NOOP]) is False, f"Expected NOOP to be False, got {move_mask[MoveAction.NOOP]}"
    assert bool(move_mask[MoveAction.DOWN]) is False, f"Expected DOWN to be False, got {move_mask[MoveAction.DOWN]}"
    assert bool(move_mask[MoveAction.UP]) is True, f"Expected UP to be True, got {move_mask[MoveAction.UP]}"


def test_action_filter_no_state_mutation_on_kickable_bomb() -> None:
    """SafetyActionFilter.get_action_mask must be side-effect free and never mutate bomb velocities."""
    state = GameState.create_initial(seed=42)
    state.grid[2, 0] = TileType.EMPTY
    state.players[0].can_kick = True
    state.players[0].r = 1.6
    state.players[0].c = 0.5
    b = BombState(id=0, owner_id=1, r=2.5, c=0.5, timer=50, blast_radius=2)
    state.bombs = [b]

    saf = SafetyActionFilter(enabled=True, escape_guidance_prob=1.0, rng=np.random.default_rng(0))
    _ = saf.get_action_mask(state, player_id=0)

    assert b.velocity_r == 0.0, f"Expected b.velocity_r == 0.0, got {b.velocity_r}"
    assert b.velocity_c == 0.0, f"Expected b.velocity_c == 0.0, got {b.velocity_c}"


def _pillars_only_state(seed: int = 0) -> GameState:
    """Standard map with every brick removed; default player stats; no bombs or power-ups."""
    state = GameState.create_initial(seed=seed)
    state.grid[state.grid == TileType.BRICK] = TileType.EMPTY
    return state


def test_no_reward_without_progress_on_brickless_map() -> None:
    """Property: with no bricks, no power-ups and no terminal event, every reward is exactly 0.
    Fails on legacy code via visitation/frontier/danger/calm/thrash terms."""
    rng = np.random.default_rng(1234)
    for episode in range(20):
        state = _pillars_only_state(seed=episode)
        tracker = RewardTracker(gamma=DEFAULT_GAMMA)
        tracker.reset(state)
        for t in range(400):
            actions = [(int(rng.integers(5)), int(rng.random() < 0.1)) for _ in range(2)]
            before = state.clone()
            BombermanPhysics.step(state, actions)
            terminated = not (state.players[0].alive and state.players[1].alive)
            rewards, telemetry = tracker.step(before, actions, state, terminated, False)
            if terminated:
                break
            assert rewards == {"player_0": 0.0, "player_1": 0.0}, (episode, t, telemetry)


def test_bomb_cycle_with_flame_blocked_escape_yields_zero_reward() -> None:
    """Regression for the danger-PBRS pump observed in gen 384-430 replays: place a bomb at (2,0)
    while lingering flames block (0,0)-(0,2), wait, escape upward, let the bomb resolve.
    Nothing is destroyed or collected, so the cumulative reward must be exactly 0 (legacy: > 0)."""
    state = _pillars_only_state()
    state.players[0].r, state.players[0].c = 2.5, 0.5
    for r, c in ((0, 0), (0, 1), (0, 2)):
        state.flame_timer[r, c] = 9
        state.flame_owner_mask[r, c] = 0b01
    tracker = RewardTracker(gamma=DEFAULT_GAMMA)
    tracker.reset(state)
    script = [(MoveAction.NOOP, BombAction.PLACE_BOMB)] + [(MoveAction.NOOP, BombAction.NOOP)] * 8 \
        + [(MoveAction.UP, BombAction.NOOP)] * 16 + [(MoveAction.NOOP, BombAction.NOOP)] * 60
    total = 0.0
    for act in script:
        before = state.clone()
        BombermanPhysics.step(state, [act, (0, 0)])
        assert state.players[0].alive
        rewards, _ = tracker.step(before, [act, (0, 0)], state, False, False)
        total += rewards["player_0"]
    assert state.bombs == []
    assert total == 0.0


@pytest.mark.parametrize("owner_bits", [0b01, 0b10, 0b11, 0b00])
def test_terminal_reward_is_zero_sum_and_attribution_free(owner_bits: int) -> None:
    state = _pillars_only_state()
    tracker = RewardTracker(gamma=DEFAULT_GAMMA)
    tracker.reset(state)
    after = state.clone()
    after.players[1].alive = False
    after.flame_timer[8, 8] = 5
    after.flame_owner_mask[8, 8] = owner_bits
    rewards, tel = tracker.step(state, [(0, 0), (0, 0)], after, True, False)
    assert (tel["player_0"]["win"], tel["player_1"]["loss"]) == (1.0, -1.0)
    assert rewards["player_0"] + rewards["player_1"] == 0.0


@pytest.mark.parametrize("both_dead, truncated", [(True, False), (False, True)])
def test_double_ko_and_time_limit_are_zero_reward_draws(both_dead: bool, truncated: bool) -> None:
    state = _pillars_only_state()
    tracker = RewardTracker(gamma=DEFAULT_GAMMA)
    tracker.reset(state)
    after = state.clone()
    if both_dead:
        after.players[0].alive = after.players[1].alive = False
    rewards, _ = tracker.step(state, [(0, 0), (0, 0)], after, both_dead, truncated)
    assert rewards == {"player_0": 0.0, "player_1": 0.0}


def test_stat_pbrs_telescopes_to_zero_with_terminal_potential_zeroed() -> None:
    """Hand-solved for gamma=0.997, BLAST_UP picked at t=0, terminal at t=3:
    F = [0.997*0.03, (0.997-1)*0.03, (0.997-1)*0.03, -0.03]; sum_t gamma^t F_t = 0."""
    g = 0.997
    s0 = _pillars_only_state()
    tracker = RewardTracker(gamma=g)
    tracker.reset(s0)
    s1 = s0.clone(); s1.players[0].blast_radius = 2
    s2 = s1.clone()
    s3 = s2.clone()
    s4 = s3.clone(); s4.players[1].alive = False
    F = []
    for before, after, term in ((s0, s1, False), (s1, s2, False), (s2, s3, False), (s3, s4, True)):
        _, tel = tracker.step(before, [(0, 0), (0, 0)], after, term, False)
        F.append(tel["player_0"]["pbrs_stats"])
    assert F == pytest.approx([0.02991, -0.00009, -0.00009, -0.03], abs=1e-12)
    assert sum(f * g ** t for t, f in enumerate(F)) == pytest.approx(0.0, abs=1e-12)


def test_debuff_pickup_is_negative_shaping() -> None:
    """(guard)"""
    s0 = _pillars_only_state()
    s0.players[0].blast_radius = 2
    tracker = RewardTracker(gamma=0.997)
    tracker.reset(s0)
    s1 = s0.clone(); s1.players[0].blast_radius = 1
    _, tel = tracker.step(s0, [(0, 0), (0, 0)], s1, False, False)
    assert tel["player_0"]["pbrs_stats"] == pytest.approx(-0.03, abs=1e-12)


def test_brick_reward_counts_owner_bits_and_ignores_unowned() -> None:
    """(guard)"""
    s0 = _pillars_only_state()
    for r, c in ((0, 2), (2, 0), (4, 4)):
        s0.grid[r, c] = TileType.BRICK
    tracker = RewardTracker(gamma=DEFAULT_GAMMA)
    tracker.reset(s0)
    s1 = s0.clone()
    for r, c in ((0, 2), (2, 0), (4, 4)):
        s1.grid[r, c] = TileType.EMPTY
    s1.flame_owner_mask[0, 2], s1.flame_owner_mask[2, 0], s1.flame_owner_mask[4, 4] = 0b01, 0b11, 0b00
    _, tel = tracker.step(s0, [(0, 0), (0, 0)], s1, False, False)
    assert tel["player_0"]["brick_destruction"] == pytest.approx(2 * BRICK_REWARD)
    assert tel["player_1"]["brick_destruction"] == pytest.approx(1 * BRICK_REWARD)


def test_brick_subsidy_budget_is_below_terminal_win() -> None:
    assert NUM_BRICK_WALLS * BRICK_REWARD < TERMINAL_WIN


@pytest.mark.parametrize("bad_gamma", [0.0, -0.5, 1.5, float("nan"), float("inf")])
def test_reward_tracker_rejects_invalid_gamma(bad_gamma: float) -> None:
    with pytest.raises(ValueError):
        RewardTracker(gamma=bad_gamma)


# ------------------------------------------------------------------------------------------------
# Stat-gain reward mode
# ------------------------------------------------------------------------------------------------

_GAIN_TEST_WEIGHTS = {
    "GAIN_WEIGHT_KICK": 0.10,
    "GAIN_WEIGHT_BLAST": 0.05,
    "GAIN_WEIGHT_BOMBS": 0.04,
    "GAIN_WEIGHT_SPEED": 0.03,
    "GAIN_WEIGHT_PASS": 0.02,
}


@pytest.fixture
def gain_weights(monkeypatch: pytest.MonkeyPatch) -> dict[str, float]:
    """Hand-chosen gain weights (sum 0.24) so expected literals do not depend on the shipped values."""
    from bomberman_rl.rl import rewards

    for name, value in _GAIN_TEST_WEIGHTS.items():
        monkeypatch.setattr(rewards, name, value)
    return dict(_GAIN_TEST_WEIGHTS)


def _load_fixture_module(name: str):
    spec = importlib.util.spec_from_file_location(name, FIXTURE_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _gain_step(tracker: RewardTracker, before: GameState, after: GameState, done: bool = False):
    return tracker.step(before, [(0, 0), (0, 0)], after, done, False)


def test_stat_gain_literals(gain_weights: dict[str, float]) -> None:
    """Contract: gain mode pays Phi_g(s') - Phi_g(s) per transition, where Phi_g counts only the first step of
    each stat (blast, bombs, speed) plus kick and pass; shield is excluded; no discount, no terminal zeroing."""
    tracker = RewardTracker(gamma=0.5, stat_reward="gain")  # gamma must not influence the gain
    base = _pillars_only_state()

    def pay(mutate, start: GameState) -> tuple[float, GameState]:
        tracker.reset(start)
        after = start.clone()
        mutate(after.players[0])
        _, tel = _gain_step(tracker, start, after)
        assert tel["player_0"]["pbrs_stats"] == 0.0
        assert tel["player_1"]["stat_gain"] == 0.0
        assert tel["player_0"]["total"] == tel["player_0"]["stat_gain"]
        return tel["player_0"]["stat_gain"], after

    # No change pays exactly 0
    paid, s = pay(lambda p: None, base)
    assert paid == 0.0
    # kick, pass
    paid, s_kick = pay(lambda p: setattr(p, "can_kick", True), s)
    assert paid == pytest.approx(0.10, abs=1e-12)
    paid, s_pass = pay(lambda p: setattr(p, "bomb_pass", True), s_kick)
    assert paid == pytest.approx(0.02, abs=1e-12)
    # Blast 1 -> 2 pays w_blast, 2 -> 3 pays 0, 3 -> 2 pays 0, 2 -> 1 pays -w_blast
    paid, s_b2 = pay(lambda p: setattr(p, "blast_radius", 2), s_pass)
    assert paid == pytest.approx(0.05, abs=1e-12)
    paid, s_b3 = pay(lambda p: setattr(p, "blast_radius", 3), s_b2)
    assert paid == 0.0
    paid, s_b2b = pay(lambda p: setattr(p, "blast_radius", 2), s_b3)
    assert paid == 0.0
    paid, s_b1 = pay(lambda p: setattr(p, "blast_radius", 1), s_b2b)
    assert paid == pytest.approx(-0.05, abs=1e-12)
    # MAX_BLAST from radius 1 pays w_blast once, not 7 times
    paid, s_max = pay(lambda p: BombermanPhysics.apply_powerup(p, PowerUpType.MAX_BLAST), s_b1)
    assert s_max.players[0].blast_radius == 8
    assert paid == pytest.approx(0.05, abs=1e-12)
    # BLAST_DOWN at radius 1 pays 0
    paid, _ = pay(lambda p: BombermanPhysics.apply_powerup(p, PowerUpType.BLAST_DOWN), s_b1)
    assert paid == 0.0
    # Bombs 1 -> 2 pays w_bomb, 2 -> 3 pays 0, BOMB_DOWN at 1 pays 0
    paid, s_m2 = pay(lambda p: setattr(p, "max_bombs", 2), s_b1)
    assert paid == pytest.approx(0.04, abs=1e-12)
    paid, _ = pay(lambda p: setattr(p, "max_bombs", 3), s_m2)
    assert paid == 0.0
    paid, _ = pay(lambda p: BombermanPhysics.apply_powerup(p, PowerUpType.BOMB_DOWN), s_b1)
    assert paid == 0.0
    # Speed 2.5 -> 3.0 pays w_speed, 3.0 -> 3.5 pays 0
    paid, s_v3 = pay(lambda p: setattr(p, "speed", 3.0), s_b1)
    assert paid == pytest.approx(0.03, abs=1e-12)
    paid, _ = pay(lambda p: setattr(p, "speed", 3.5), s_v3)
    assert paid == 0.0
    # Shield pays 0 (and so does its expiry)
    paid, s_sh = pay(lambda p: setattr(p, "shield_timer", 100), s_b1)
    assert paid == 0.0
    paid, _ = pay(lambda p: setattr(p, "shield_timer", 0), s_sh)
    assert paid == 0.0


def test_stat_gain_is_not_zeroed_at_terminal(gain_weights: dict[str, float]) -> None:
    """Contract: the terminal transition pays Phi_g(s') - Phi_g(s) like any other; a death with unchanged
    stats pays 0 stat_gain (not -Phi_g), and a pickup on the terminal tick is still paid."""
    start = _pillars_only_state()
    start.players[0].can_kick = True
    start.players[0].blast_radius = 3  # Phi_g = 0.10 + 0.05 = 0.15
    tracker = RewardTracker(stat_reward="gain")
    tracker.reset(start)

    dead = start.clone()
    dead.players[0].alive = False
    rewards, tel = _gain_step(tracker, start, dead, done=True)
    assert tel["player_0"]["stat_gain"] == 0.0
    assert tel["player_0"]["loss"] == -1.0
    assert rewards["player_0"] == -1.0
    assert tel["player_1"]["win"] == 1.0
    assert rewards["player_1"] == 1.0

    # Pickup on the terminal tick: kick for player 1 while player 0 dies
    tracker.reset(start)
    dead_and_pickup = dead.clone()
    dead_and_pickup.players[1].bomb_pass = True
    rewards, tel = _gain_step(tracker, start, dead_and_pickup, done=True)
    assert tel["player_1"]["stat_gain"] == pytest.approx(0.02, abs=1e-12)
    assert rewards["player_1"] == pytest.approx(1.0 + 0.02, abs=1e-12)

    # The same death in pbrs mode zeroes the potential: -Phi
    tracker_pbrs = RewardTracker(stat_reward="pbrs")
    tracker_pbrs.reset(start)
    _, tel_pbrs = _gain_step(tracker_pbrs, start, dead, done=True)
    assert tel_pbrs["player_0"]["pbrs_stats"] == pytest.approx(-(0.06 + 0.06), abs=1e-12)
    assert tel_pbrs["player_0"]["stat_gain"] == 0.0


def test_stat_gain_seeds_from_initial_state(gain_weights: dict[str, float]) -> None:
    """Contract: reset(initial_state) seeds the previous gain potential, so a first transition without a stat
    change pays 0 even when the initial stats are upgraded."""
    start = _pillars_only_state()
    start.players[0].can_kick = True
    start.players[1].blast_radius = 4
    tracker = RewardTracker(stat_reward="gain")
    tracker.reset(start)
    _, tel = _gain_step(tracker, start, start.clone())
    assert tel["player_0"]["stat_gain"] == 0.0
    assert tel["player_1"]["stat_gain"] == 0.0
    # Unseeded reset starts from 0 potential
    tracker.reset()
    _, tel = _gain_step(tracker, start, start.clone())
    assert tel["player_0"]["stat_gain"] == pytest.approx(0.10, abs=1e-12)
    assert tel["player_1"]["stat_gain"] == pytest.approx(0.05, abs=1e-12)


def test_stat_gain_sums_to_capped_potential_difference(gain_weights: dict[str, float]) -> None:
    """Property: over a seeded 3 000-tick match with power-ups re-seeded every 40 ticks and each seat holding a random move for 12 ticks at a time, the per-seat sum of
    stat_gain equals Phi_g(final stats) - Phi_g(initial stats) (hand-evaluated here) and stays within +-sum(w)."""
    from bomberman_rl.engine.env import BombermanEnv

    env = BombermanEnv(seed=3, max_ticks=3000)
    state = env.state
    tracker = RewardTracker(stat_reward="gain")
    tracker.reset(state)
    cycle = (
        PowerUpType.BLAST_UP, PowerUpType.BLAST_DOWN, PowerUpType.KICK, PowerUpType.SPEED_UP,
        PowerUpType.BOMB_UP, PowerUpType.BOMB_DOWN, PowerUpType.BOMB_PASS, PowerUpType.SHIELD,
        PowerUpType.MAX_BLAST,
    )
    empty_tiles = [
        (r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE)
        if state.grid[r, c] == TileType.EMPTY and (r, c) not in ((0, 0), (8, 8))
    ]
    rng = np.random.RandomState(5)
    sums = np.zeros(2)
    seen_positive = [False, False]
    seen_negative = [False, False]
    ticks = 0
    for ticks in range(1, 3001):
        if (ticks - 1) % 40 == 0:
            for i, (r, c) in enumerate(empty_tiles):
                env.state.powerups[r, c] = cycle[(i + ticks // 40) % len(cycle)]
        if (ticks - 1) % 12 == 0:
            moves = [int(rng.randint(0, 5)) for _ in range(2)]
        actions = [(moves[0], 0), (moves[1], 0)]
        before = env.state.clone()
        _, _, terminated, truncated, _ = env.step(actions)
        _, tel = tracker.step(before, actions, env.state, terminated, truncated)
        for pid in (0, 1):
            g = tel[f"player_{pid}"]["stat_gain"]
            sums[pid] += g
            seen_positive[pid] |= g > 0.0
            seen_negative[pid] |= g < 0.0
        if terminated or truncated:
            break
    assert ticks == 3000
    assert all(seen_positive) and all(seen_negative)

    w = gain_weights
    for pid in (0, 1):
        p = env.state.players[pid]
        phi = (
            w["GAIN_WEIGHT_BLAST"] * (1 if p.blast_radius >= 2 else 0)
            + w["GAIN_WEIGHT_BOMBS"] * (1 if p.max_bombs >= 2 else 0)
            + w["GAIN_WEIGHT_SPEED"] * (1 if p.speed >= 3.0 else 0)
            + w["GAIN_WEIGHT_KICK"] * (1 if p.can_kick else 0)
            + w["GAIN_WEIGHT_PASS"] * (1 if p.bomb_pass else 0)
        )
        assert sums[pid] == pytest.approx(phi, abs=1e-12)
        assert -0.24 <= sums[pid] <= 0.24


def test_gain_mode_has_no_pbrs_and_vice_versa(gain_weights: dict[str, float]) -> None:
    """Contract: pbrs_stats is 0 on every tick in gain mode, and stat_gain is 0 on every tick in pbrs mode."""
    steps = (
        lambda p: setattr(p, "blast_radius", 2),
        lambda p: setattr(p, "can_kick", True),
        lambda p: setattr(p, "blast_radius", 1),
        lambda p: setattr(p, "speed", 3.0),
        lambda p: setattr(p, "shield_timer", 50),
        lambda p: None,
    )
    for mode in ("gain", "pbrs"):
        tracker = RewardTracker(stat_reward=mode)
        state = _pillars_only_state()
        tracker.reset(state)
        nonzero = 0
        for mutate in steps:
            after = state.clone()
            mutate(after.players[0])
            _, tel = _gain_step(tracker, state, after)
            for pid in (0, 1):
                other = tel[f"player_{pid}"]["pbrs_stats" if mode == "gain" else "stat_gain"]
                assert other == 0.0
            nonzero += int(tel["player_0"]["stat_gain" if mode == "gain" else "pbrs_stats"] != 0.0)
            state = after
        assert nonzero >= 4


def test_stat_reward_mode_validation_and_component_layout() -> None:
    """Contract: modes are 'pbrs' (default) and 'gain'; anything else raises. stat_gain is a reward component that
    precedes the trailing 'total'."""
    from bomberman_rl.rl.rewards import REWARD_COMPONENTS, PlayerRewardLog

    assert RewardTracker().stat_reward == "pbrs"
    assert RewardTracker(stat_reward="gain").stat_reward == "gain"
    for bad in ("", "PBRS", "both", None, 1):
        with pytest.raises(ValueError):
            RewardTracker(stat_reward=bad)  # type: ignore[arg-type]
    assert REWARD_COMPONENTS == (
        "win", "loss", "draw", "brick_destruction", "pbrs_stats", "stat_gain", "total",
    )
    log = PlayerRewardLog(win=1.0, stat_gain=0.25, total=1.25)
    assert log.as_dict()["stat_gain"] == 0.25


def test_pbrs_mode_bit_identical() -> None:
    """Contract: the default mode and stat_reward='pbrs' reproduce the per-tick rewards recorded before the gain
    mode existed, exactly, for a seeded 200-tick match with every tile carrying a power-up."""
    import json

    generator = _load_fixture_module("generate_reward_pbrs_golden")
    golden = json.loads((FIXTURE_DIR / "reward_pbrs_head.json").read_text())
    assert golden["ticks"] == 200
    for kwargs in ({}, {"stat_reward": "pbrs"}):
        fresh = generator.run_reference_match(**kwargs)
        assert fresh["ticks"] == golden["ticks"]
        assert fresh["rows"] == golden["rows"]


def test_gain_weights_bounded() -> None:
    """Contract: gain weights are non-negative, sum to at most 0.5, take the approved values, and there is no
    shield weight; the import-time validation rejects a violating set."""
    from bomberman_rl.rl import rewards

    names = ("GAIN_WEIGHT_BLAST", "GAIN_WEIGHT_BOMBS", "GAIN_WEIGHT_SPEED", "GAIN_WEIGHT_KICK", "GAIN_WEIGHT_PASS")
    values = {n: getattr(rewards, n) for n in names}
    assert all(v >= 0.0 for v in values.values())
    assert sum(values.values()) <= 0.5
    assert values == {
        "GAIN_WEIGHT_BLAST": 0.05, "GAIN_WEIGHT_BOMBS": 0.0, "GAIN_WEIGHT_SPEED": 0.0,
        "GAIN_WEIGHT_KICK": 0.12, "GAIN_WEIGHT_PASS": 0.10,
    }
    assert not hasattr(rewards, "GAIN_WEIGHT_SHIELD")

    # The module validates its own constants at import
    source = Path(rewards.__file__).read_text()
    over_budget = source.replace("GAIN_WEIGHT_KICK: float = 0.12", "GAIN_WEIGHT_KICK: float = 0.60")
    assert over_budget != source
    with pytest.raises(ValueError):
        exec(compile(over_budget, rewards.__file__, "exec"), {"__name__": "rewards_over_budget"})

    rewards.validate_gain_weights(0.5, 0.0, 0.0, 0.0, 0.0)  # boundary: sum == 0.5 is allowed
    rewards.validate_gain_weights(0.0, 0.0, 0.0, 0.0, 0.0)
    for bad in (
        (0.2, 0.1, 0.1, 0.1, 0.0101),  # sum 0.5101
        (0.5, 0.0, 0.0, 0.1, 0.0),
        (-0.01, 0.0, 0.0, 0.1, 0.0),
        (float("nan"), 0.0, 0.0, 0.0, 0.0),
        (float("inf"), 0.0, 0.0, 0.0, 0.0),
    ):
        with pytest.raises(ValueError):
            rewards.validate_gain_weights(*bad)


FIXTURE_DIR = Path(__file__).parent / "fixtures"
GOLDEN = FIXTURE_DIR / "hot_path_golden.npz"


def _load_golden_generator():
    spec = importlib.util.spec_from_file_location(
        "generate_hot_path_golden", FIXTURE_DIR / "generate_hot_path_golden.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_hot_path_matches_golden_master() -> None:
    """Replays the fixture generator's seeded trajectory and requires bit-exact equality of
    masks, placement safety and danger maps with the stored fixture. The observation arrays use a
    different layout than the stored fixture and are compared channel by channel in
    ``test_layout_v2_preserves_unchanged_channels_against_golden``."""
    golden = np.load(GOLDEN)
    fresh = _load_golden_generator().record_trajectory()
    assert set(fresh) == set(golden.files)
    for name in sorted(set(golden.files) - {"spatial", "scalars"}):
        assert fresh[name].shape == golden[name].shape, name
        np.testing.assert_array_equal(fresh[name], golden[name], err_msg=name)


def test_danger_is_positive_on_every_blast_tile_even_at_full_fuse() -> None:
    s = _pillars_only_state()
    s.bombs.append(BombState(id=0, owner_id=0, r=4.5, c=4.5, timer=60, blast_radius=1))
    dm = compute_danger_map(s)
    for r, c in ((4, 4), (3, 4), (5, 4), (4, 3), (4, 5)):
        assert dm[r, c] > 0.0
    assert dm[0, 0] == 0.0


def test_precomputed_danger_map_gives_identical_masks() -> None:
    rng = np.random.default_rng(5)
    for seed in range(200):
        s = GameState.create_initial(seed=seed)
        for k in range(int(rng.integers(0, 4))):
            r, c = int(rng.integers(0, 5)) * 2, int(rng.integers(0, 5)) * 2
            if s.grid[r, c] == TileType.EMPTY:
                s.bombs.append(BombState(id=k, owner_id=k % 2, r=r + 0.5, c=c + 0.5,
                                         timer=int(rng.integers(1, 60)), blast_radius=int(rng.integers(1, 4))))
        for pid in (0, 1):
            a = SafetyActionFilter(escape_guidance_prob=1.0, rng=np.random.default_rng(seed)).get_action_mask(s, pid)
            b = SafetyActionFilter(escape_guidance_prob=1.0, rng=np.random.default_rng(seed)).get_action_mask(
                s, pid, danger_map=compute_danger_map(s))
            assert np.array_equal(a["move_mask"], b["move_mask"]) and np.array_equal(a["bomb_mask"], b["bomb_mask"])


def test_precomputed_danger_map_gives_identical_observations() -> None:
    """build_both given the state's own danger map returns exactly the tensors it computes itself."""
    rng = np.random.default_rng(11)
    for seed in range(100):
        s = GameState.create_initial(seed=seed)
        for k in range(int(rng.integers(0, 4))):
            r, c = int(rng.integers(0, 5)) * 2, int(rng.integers(0, 5)) * 2
            if s.grid[r, c] == TileType.EMPTY:
                s.bombs.append(BombState(id=k, owner_id=k % 2, r=r + 0.5, c=c + 0.5,
                                         timer=int(rng.integers(1, 60)), blast_radius=int(rng.integers(1, 4))))
        own = ObservationBuilder().build_both(s)
        given = ObservationBuilder().build_both(s, danger_map=compute_danger_map(s))
        for a, b in zip(own, given):
            assert np.array_equal(a["spatial"], b["spatial"]) and np.array_equal(a["scalars"], b["scalars"])


def test_entering_a_blast_lane_from_a_safe_tile_is_allowed_under_guidance() -> None:
    """Player at (2.5, 0.9) on safe tile (2,0); bomb at (2,2) r=1 with 50 ticks covers (2,1).
    One RIGHT step crosses into (2,1). Legacy guidance masks it; the simplified filter must allow it."""
    s = _pillars_only_state()
    s.players[0].r, s.players[0].c = 2.5, 0.9
    s.bombs.append(BombState(id=0, owner_id=1, r=2.5, c=2.5, timer=50, blast_radius=1))
    mask = SafetyActionFilter(escape_guidance_prob=1.0, rng=np.random.default_rng(0)).get_action_mask(s, 0)
    assert mask["move_mask"][MoveAction.RIGHT]


def test_spawn_corner_self_trap_and_safe_alternative() -> None:
    """(guard) Bricks at (0,2),(2,0): a bomb at (0,0) is a self-trap (masked); a bomb at (0,1) can be
    escaped via (0,0)->(1,0) (allowed). Hand-solved."""
    s = _pillars_only_state()
    s.grid[0, 2] = s.grid[2, 0] = TileType.BRICK
    assert not is_bomb_placement_safe(s, 0)
    s.players[0].c = 1.5
    assert is_bomb_placement_safe(s, 0)


def test_placement_is_unsafe_when_the_only_escape_route_is_burning() -> None:
    """(guard) Brick at (0,2); a bomb at (0,1) blasts (0,0),(0,1) and the brick. The exit is (0,0)->(1,0),
    outside the blast. With a flame on (1,0) the walk (0,0)->(1,0)->(2,0) is impassable and
    (0,0) is inside the blast, so no safe tile is reachable. Hand-solved."""
    s = _pillars_only_state()
    s.grid[0, 2] = TileType.BRICK
    s.players[0].c = 1.5
    assert is_bomb_placement_safe(s, 0)
    s.flame_timer[1, 0] = 5
    assert not is_bomb_placement_safe(s, 0)


def test_placement_is_unsafe_when_adjacent_bombs_seal_the_exits_unless_bomb_pass() -> None:
    """(guard) Brickless map, P0 at (0,0) with radius 1. Opponent bombs on (0,1) and (1,0) block both
    exits; without bomb_pass no tile outside the blast is reachable. With bomb_pass the walk
    (0,0)->(0,1)->(0,2)->(0,3) ends on (0,3), outside every blast. Hand-solved."""
    s = _pillars_only_state()
    s.bombs.append(BombState(id=0, owner_id=1, r=0.5, c=1.5, timer=50, blast_radius=1))
    s.bombs.append(BombState(id=1, owner_id=1, r=1.5, c=0.5, timer=50, blast_radius=1))
    assert not is_bomb_placement_safe(s, 0)
    s.players[0].bomb_pass = True
    assert is_bomb_placement_safe(s, 0)


def test_player_one_reachability_channel_routes_around_a_blocking_bomb() -> None:
    """(guard) P1 at world (8,8) sees itself at ego (0,0). A bomb on world (8,7) is ego (0,1) and blocks
    that tile; the route to ego (0,2) is (1,0),(2,0),(2,1),(2,2),(1,2),(0,2) = 6 steps. Hand-solved."""
    s = _pillars_only_state()
    s.bombs.append(BombState(id=0, owner_id=0, r=8.5, c=7.5, timer=50, blast_radius=1))
    reach = ObservationBuilder().build_both(s)[1]["spatial"][CH_REACH]
    assert reach[0, 0] == pytest.approx(1.0)
    assert reach[1, 0] == pytest.approx(1.0 - 1.0 / 8.0)
    assert reach[0, 1] == 0.0
    assert reach[0, 2] == pytest.approx(1.0 - 6.0 / 8.0)


EXPECTED_POWERUP_CHANNEL = {   # hard-coded oracle, independent of the implementation formula
    PowerUpType.BLAST_UP: 10, PowerUpType.BOMB_UP: 11, PowerUpType.SPEED_UP: 12,
    PowerUpType.BLAST_DOWN: 13, PowerUpType.BOMB_DOWN: 14, PowerUpType.KICK: 15,
    PowerUpType.BOMB_PASS: 16, PowerUpType.SHIELD: 17, PowerUpType.MAX_BLAST: 18,
}


def test_observation_shapes() -> None:
    o0, o1 = ObservationBuilder().build_both(_pillars_only_state())
    assert SPATIAL_CHANNELS == 23 and SCALAR_DIM == 19
    assert o0["spatial"].shape == o1["spatial"].shape == (23, 9, 9)
    assert o0["scalars"].shape == o1["scalars"].shape == (19,)


def test_channel_constants_match_layout() -> None:
    """The named channel indices are the documented layout: world channels 0..18, then self, opponent,
    reachability and own-bomb."""
    assert (CH_EMPTY, CH_BOMB, CH_POWERUP_BASE) == (0, 3, 10)
    assert (CH_SELF, CH_OPP, CH_REACH, CH_OWN_BOMB) == (19, 20, 21, 22)
    assert WORLD_CHANNELS == 19


@pytest.mark.parametrize("ptype, channel", list(EXPECTED_POWERUP_CHANNEL.items()))
def test_powerups_are_one_hot_non_negative(ptype: PowerUpType, channel: int) -> None:
    s = _pillars_only_state()
    s.powerups[0, 2] = ptype
    o0, o1 = ObservationBuilder().build_both(s)
    block0 = o0["spatial"][10:19]
    assert block0.min() == 0.0 and block0.sum() == 1.0
    assert o0["spatial"][channel, 0, 2] == 1.0
    assert o1["spatial"][channel, 8, 6] == 1.0        # (0,2) rotated 180 degrees


def test_own_bomb_channel_and_opponent_active_bombs_scalar() -> None:
    s = _pillars_only_state()
    s.bombs.append(BombState(id=0, owner_id=1, r=2.5, c=0.5, timer=40, blast_radius=1))
    o0, o1 = ObservationBuilder().build_both(s)
    assert o0["spatial"][CH_OWN_BOMB].sum() == 0.0
    assert o1["spatial"][CH_OWN_BOMB][6, 8] == 1.0
    assert o0["spatial"][CH_BOMB][2, 0] == 1.0 and o1["spatial"][CH_BOMB][6, 8] == 1.0
    assert o0["scalars"][11] == 1.0     # opponent has 1 of 1 bombs active
    assert o1["scalars"][4] == 1.0      # self (P1) has 1 of 1 bombs active


def test_layout_v2_preserves_unchanged_channels_against_golden() -> None:
    """(guard) Channels 0-9 equal golden channels 0-9; CH_SELF/CH_OPP/CH_REACH equal golden 15/16/17.
    Scalars 0-10 equal golden 0-10 and scalars 12-18 equal golden 11-17 (the golden layout lacks the
    opponent-active-bombs scalar at index 11)."""
    golden = np.load(GOLDEN)
    assert golden["spatial"].shape[2] == 18 and golden["scalars"].shape[2] == 18   # stored fixture is the old layout
    fresh = _load_golden_generator().record_trajectory()
    g_sp, f_sp = golden["spatial"], fresh["spatial"]
    np.testing.assert_array_equal(f_sp[:, :, 0:10], g_sp[:, :, 0:10], err_msg="channels 0-9")
    np.testing.assert_array_equal(f_sp[:, :, CH_SELF], g_sp[:, :, 15], err_msg="self")
    np.testing.assert_array_equal(f_sp[:, :, CH_OPP], g_sp[:, :, 16], err_msg="opponent")
    np.testing.assert_array_equal(f_sp[:, :, CH_REACH], g_sp[:, :, 17], err_msg="reachability")
    g_sc, f_sc = golden["scalars"], fresh["scalars"]
    np.testing.assert_array_equal(f_sc[:, :, 0:11], g_sc[:, :, 0:11], err_msg="scalars 0-10")
    np.testing.assert_array_equal(f_sc[:, :, 12:19], g_sc[:, :, 11:18], err_msg="scalars 12-18")


# ==============================================================================
# Commitment-safe pruning: timing primitives and fatal-action pruning
# (pillars-only map, k = 8, base speed 2.5 = 8 ticks per tile; move order [NOOP, UP, DOWN, LEFT, RIGHT])
# ==============================================================================

K_TICKS = 8


def _bomb(state: GameState, owner: int, tile: tuple[int, int], timer: int, radius: int = 1) -> None:
    state.bombs.append(BombState(
        id=state.next_bomb_id, owner_id=owner, r=tile[0] + 0.5, c=tile[1] + 0.5, timer=timer, blast_radius=radius))
    state.next_bomb_id += 1


def _place(state: GameState, pid: int, tile: tuple[int, int]) -> None:
    state.players[pid].r, state.players[pid].c = tile[0] + 0.5, tile[1] + 0.5


def _base_and_pruned(state: GameState, pid: int):
    """Existing masks, plus the pruned masks, flags and the danger map used."""
    from bomberman_rl.rl.action_filter import prune_committed_fatal_actions
    danger = compute_danger_map(state)
    base = SafetyActionFilter().get_action_mask(state, pid, ego_perspective=True, danger_map=danger)
    pruned_masks, pruned, doomed = prune_committed_fatal_actions(state, pid, base, danger, K_TICKS)
    return base, pruned_masks, pruned, doomed


def _blocked_pocket_state(timer: int) -> GameState:
    """Opponent bomb (2,4) r=4 burns row 2 and column 4; bricks seal the (2,0)-(2,1) pocket; (2,3) is a pocket."""
    s = _pillars_only_state()
    for t in ((1, 0), (3, 0), (3, 2)):
        s.grid[t] = TileType.BRICK
    _bomb(s, 1, (2, 4), timer, radius=4)
    _place(s, 0, (2, 2))
    return s


def _engine_first_burn_ticks(state: GameState, steps: int = 80) -> np.ndarray:
    """Step the engine with every player on NOOP; tick count at which each tile first burns (-1 = never)."""
    s = state.clone()
    first = np.full((GRID_SIZE, GRID_SIZE), -1, dtype=np.int64)
    for n in range(1, steps + 1):
        BombermanPhysics.step(s, [(0, 0), (0, 0)])
        first[(s.flame_timer > 0) & (first < 0)] = n
    return first


@pytest.mark.parametrize("timer", [1, 2, 10, 59])
def test_explosion_tick_matches_engine(timer: int) -> None:
    """Contract: explosion_ticks_from_danger gives, per tile, the engine's tick count at which it first burns."""
    from bomberman_rl.rl.action_filter import explosion_ticks_from_danger
    s = _pillars_only_state()
    _bomb(s, 0, (4, 4), timer)
    ticks = explosion_ticks_from_danger(compute_danger_map(s))
    engine = _engine_first_burn_ticks(s)
    for tile in ((4, 4), (3, 4), (5, 4), (4, 3), (4, 5)):
        assert engine[tile] == timer and ticks[tile] == timer
    burns = engine >= 0
    np.testing.assert_array_equal(ticks[burns], engine[burns])
    assert (ticks[~burns] > 1000).all()


def test_explosion_tick_follows_chains_and_burning_tiles() -> None:
    """Contract: a chained bomb's tiles take the triggering bomb's tick; tiles already burning are 0."""
    from bomberman_rl.rl.action_filter import explosion_ticks_from_danger
    s = _pillars_only_state()
    _bomb(s, 0, (4, 4), 10)
    _bomb(s, 1, (4, 5), 50, radius=2)             # inside A's arm: detonates with A
    ticks = explosion_ticks_from_danger(compute_danger_map(s))
    engine = _engine_first_burn_ticks(s)
    for tile in ((4, 7), (4, 6), (4, 5), (4, 3)):
        assert engine[tile] == 10 and ticks[tile] == 10
    burns = engine >= 0
    np.testing.assert_array_equal(ticks[burns], engine[burns])
    for _ in range(10):
        BombermanPhysics.step(s, [(0, 0), (0, 0)])
    assert (s.flame_timer > 0).any()
    after = explosion_ticks_from_danger(compute_danger_map(s))
    assert (after[s.flame_timer > 0] == 0).all()


def test_reentry_into_an_arriving_blast_is_pruned() -> None:
    """Contract: a move whose k ticks end inside a blast arriving during the decision is removed; the same
    move is kept when the blast is far enough away."""
    for timer, expected_left, expected_pruned in ((6, 0, True), (40, 1, False)):
        s = _pillars_only_state()
        _bomb(s, 1, (0, 0), timer)
        _place(s, 0, (0, 2))
        base, masks, pruned, doomed = _base_and_pruned(s, 0)
        assert base["move_mask"].tolist() == [1, 0, 1, 1, 1]
        assert masks["move_mask"].tolist() == [1, 0, 1, expected_left, 1]
        assert pruned is expected_pruned and doomed is False


def test_dawdling_on_a_blast_tile_is_pruned() -> None:
    """Contract: holding a blast tile whose exit takes longer than the fuse allows is removed (only RIGHT survives)."""
    for timer, expected in ((10, [0, 0, 0, 0, 1]), (40, [1, 0, 0, 0, 1])):
        s = _pillars_only_state()
        _bomb(s, 0, (0, 0), timer)
        _place(s, 0, (0, 1))
        base, masks, pruned, doomed = _base_and_pruned(s, 0)
        assert base["move_mask"].tolist() == [1, 0, 0, 0, 1]
        assert masks["move_mask"].tolist() == expected
        assert doomed is False


def test_dead_end_branch_is_pruned() -> None:
    """Contract: a move that ends where no timed escape exists (a pocket) is removed, even if it is not yet lethal."""
    for timer, expected in ((16, [1, 1, 0, 0, 0]), (40, [1, 1, 0, 1, 1])):
        base, masks, pruned, doomed = _base_and_pruned(_blocked_pocket_state(timer), 0)
        assert base["move_mask"].tolist() == [1, 1, 0, 1, 1]
        assert masks["move_mask"].tolist() == expected
        assert doomed is False


def test_placing_inside_a_pending_blast_is_pruned() -> None:
    """Contract: PLACE is removed when the hypothetical bomb, with the hold, leaves no timed escape; the existing
    placement check accepts that same placement."""
    for timer, expected in ((10, [1, 0]), (40, [1, 1])):
        s = _pillars_only_state()
        _bomb(s, 1, (0, 0), timer)                # P1's bomb: P0's bomb slot is free
        _place(s, 0, (0, 1))
        base, masks, _, _ = _base_and_pruned(s, 0)
        assert base["bomb_mask"].tolist() == [1, 1]
        if timer == 10:
            assert is_bomb_placement_safe(s, 0) is True
        assert masks["bomb_mask"].tolist() == expected


def test_doomed_decision_leaves_the_masks_unchanged() -> None:
    """Contract: when every legal action is fatal, the masks are returned unchanged and doomed (not pruned) is flagged."""
    base, masks, pruned, doomed = _base_and_pruned(_blocked_pocket_state(2), 0)
    assert doomed is True and pruned is False
    assert masks["move_mask"].tolist() == base["move_mask"].tolist()
    assert masks["bomb_mask"].tolist() == base["bomb_mask"].tolist()


def test_pruning_never_mutates_its_input_masks() -> None:
    """Contract: the masks passed in are not modified."""
    s = _blocked_pocket_state(16)
    from bomberman_rl.rl.action_filter import prune_committed_fatal_actions
    danger = compute_danger_map(s)
    base = SafetyActionFilter().get_action_mask(s, 0, ego_perspective=True, danger_map=danger)
    snapshot = {k: v.copy() for k, v in base.items()}
    out, pruned, _ = prune_committed_fatal_actions(s, 0, base, danger, K_TICKS)
    assert pruned is True and out["move_mask"].tolist() != base["move_mask"].tolist()
    for k, v in snapshot.items():
        np.testing.assert_array_equal(base[k], v)


def test_pruning_respects_the_player_one_ego_frame() -> None:
    """Contract: for player 1 the masks are in the ego frame: world RIGHT is pruned, which is ego LEFT."""
    s = _pillars_only_state()
    _bomb(s, 0, (8, 8), 6)
    _place(s, 1, (8, 6))
    base, masks, pruned, _ = _base_and_pruned(s, 1)
    assert base["move_mask"].tolist() == [1, 0, 1, 1, 1]
    assert masks["move_mask"].tolist() == [1, 0, 1, 0, 1]
    assert pruned is True


def test_no_danger_in_reach_is_identity() -> None:
    """Property: bombs farther than the decision's reach plus their radius from both players change nothing."""
    from bomberman_rl.rl.action_filter import prune_committed_fatal_actions
    rng = np.random.default_rng(0)
    reach = int(np.ceil(K_TICKS * 2.5 * 0.05)) + 1
    checked_bombs = 0
    for seed in range(200):
        s = GameState.create_initial(seed=seed)
        for _ in range(int(rng.integers(0, 4))):
            radius = int(rng.integers(1, 3))
            empties = [(r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE)
                       if s.grid[r, c] == TileType.EMPTY and not any(b.tile == (r, c) for b in s.bombs)
                       and all(abs(r - p.tile[0]) + abs(c - p.tile[1]) > reach + radius for p in s.players)]
            if empties:
                _bomb(s, int(rng.integers(0, 2)), empties[int(rng.integers(0, len(empties)))],
                      int(rng.integers(1, 61)), radius)
                checked_bombs += 1
        danger = compute_danger_map(s)
        for pid in (0, 1):
            base = SafetyActionFilter().get_action_mask(s, pid, ego_perspective=True, danger_map=danger)
            out, pruned, doomed = prune_committed_fatal_actions(s, pid, base, danger, K_TICKS)
            assert pruned is False and doomed is False
            np.testing.assert_array_equal(out["move_mask"], base["move_mask"])
            np.testing.assert_array_equal(out["bomb_mask"], base["bomb_mask"])
    assert checked_bombs > 100


def test_shielded_player_is_not_pruned() -> None:
    """Contract: a player whose shield covers the whole decision keeps every action the existing masks allow."""
    s = _pillars_only_state()
    _bomb(s, 1, (0, 0), 6)
    _place(s, 0, (0, 2))
    s.players[0].shield_timer = 100
    base, masks, pruned, doomed = _base_and_pruned(s, 0)
    assert pruned is False and doomed is False
    assert masks["move_mask"].tolist() == base["move_mask"].tolist() == [1, 1, 1, 1, 1]


# ---- engine oracle -----------------------------------------------------------------------------

def _oracle_tick(state: GameState, pid: int, move: int, bomb: int) -> None:
    from bomberman_rl.rl.action_filter import move_enters_flame
    if move != int(MoveAction.NOOP) and move_enters_flame(state, pid, move):
        move = int(MoveAction.NOOP)
    acts = [(0, 0), (0, 0)]
    acts[pid] = (move, bomb)
    BombermanPhysics.step(state, acts)


def _oracle_survives(state: GameState, pid: int, memo: dict, follow: int = K_TICKS) -> bool:
    """True if, from this decision boundary, some sequence of world-frame moves, each held for ``follow`` ticks,
    ends with the player alive on a blast-free tile (no pending blast, no flame). The opponent never acts; the
    player never places."""
    p = state.players[pid]
    if not p.alive:
        return False
    r, c = p.tile
    if compute_danger_map(state)[r, c] == 0.0:
        return True
    key = (round(p.r, 3), round(p.c, 3), state.tick)
    if key in memo:
        return memo[key]
    result = False
    for move in range(5):
        nxt = state.clone()
        for _ in range(follow):
            _oracle_tick(nxt, pid, move, 0)
        if _oracle_survives(nxt, pid, memo, follow):
            result = True
            break
    memo[key] = result
    return result


def _oracle_action_survives(state: GameState, pid: int, world_move: int, place: bool, follow: int = K_TICKS) -> bool:
    nxt = state.clone()
    for j in range(K_TICKS):
        _oracle_tick(nxt, pid, int(MoveAction.NOOP) if place else world_move, int(place and j == 0))
    return _oracle_survives(nxt, pid, {}, follow)


_POWERED_SPEEDS = (2.5, 3.0, 3.5, 4.0, 4.5)


def _randomise_player_stats(state: GameState, rng: np.random.Generator) -> None:
    """Draw every player's stats: speed, bomb capacity, blast radius, kick, bomb-pass and a partial shield."""
    for p in state.players:
        p.speed = float(rng.choice(_POWERED_SPEEDS))
        p.max_bombs = int(rng.choice((1, 2, 3)))
        p.blast_radius = int(rng.choice((1, 2, 3, 4, 8)))
        p.can_kick = bool(rng.random() < 0.3)
        p.bomb_pass = bool(rng.random() < 0.3)
        p.shield_timer = 0 if rng.random() < 0.8 else int(rng.integers(1, 41))


def _has_moving_bomb(state: GameState) -> bool:
    return any(b.velocity_r != 0.0 or b.velocity_c != 0.0 for b in state.bombs)


def _decision_corpus(minimum: int, powered_up: bool = False, ready=None) -> list[tuple[GameState, int]]:
    """Decision states from seeded uniform-random play under the existing masks only, both seats, in which a tile
    within reach of the seat has danger > 0. With ``powered_up`` every player's stats are drawn at reset
    (``_randomise_player_stats``) and the corpus keeps growing until ``ready(corpus)`` holds."""
    from bomberman_rl.training.vec_env import BombermanMatchEnv
    rng = np.random.default_rng(1)
    stat_rng = np.random.default_rng(2)
    corpus: list[tuple[GameState, int]] = []
    seed = 0
    while len(corpus) < minimum or (ready is not None and not ready(corpus)):
        env = BombermanMatchEnv(seed=seed, opponent_mix=(1.0, 0.0, 0.0), max_episode_ticks=1600)
        env.reset(seed=seed)
        if powered_up:
            _randomise_player_stats(env.env.state, stat_rng)
        seed += 1
        done = False
        while not done and (len(corpus) < minimum + 100 or ready is not None):
            st = env.env.state
            danger = compute_danger_map(st)
            acts = []
            for pid in (0, 1):
                p = st.players[pid]
                reach = int(np.ceil(K_TICKS * p.speed * 0.05)) + 1
                base = env.action_filter.get_action_mask(st, pid, ego_perspective=True, danger_map=danger)
                if p.alive and rng.random() < 0.5:
                    pr, pc = p.tile
                    r0, r1, c0, c1 = max(0, pr - reach), pr + reach + 1, max(0, pc - reach), pc + reach + 1
                    window = danger[r0:r1, c0:c1] > 0
                    rr, cc = np.nonzero(window)
                    if np.any(np.abs(rr + r0 - pr) + np.abs(cc + c0 - pc) <= reach):
                        corpus.append((st.clone(), pid))
                bm = base["bomb_mask"].copy(); bm[1] &= base["move_mask"][0]
                bomb = int(rng.random() < 0.5 and bm[1])
                mm = np.array([True, False, False, False, False]) if bomb else base["move_mask"]
                acts.append((int(rng.choice(np.flatnonzero(mm))), bomb))
            _, _, term, trunc, _, _, _, _ = env.step(acts[0], acts[1])
            done = term or trunc
    return corpus


def test_pruning_agrees_with_the_engine_oracle() -> None:
    """Contract: against a deepcopy engine rollout with an inert opponent, the pruning removes at most 1% of the
    legal actions that the oracle survives (over-prune) and keeps at most 1% that the oracle dies from (leak).
    In a doomed decision every legal action counts as removed by the model."""
    corpus = _decision_corpus(300)
    assert len(corpus) >= 300
    legal_total = over_prune = leak = oracle_fatal = 0
    for state, pid in corpus:
        base, masks, pruned, doomed = _base_and_pruned(state, pid)
        world_of_ego = [flip_action_to_world((m, 0), pid)[0] for m in range(5)]
        actions = [(m, False) for m in range(5) if base["move_mask"][m]]
        if base["bomb_mask"][1] and base["move_mask"][0]:
            actions.append((0, True))
        for ego_move, place in actions:
            model_fatal = doomed or not (masks["bomb_mask"][1] if place else masks["move_mask"][ego_move])
            survives = _oracle_action_survives(state, pid, world_of_ego[ego_move], place)
            legal_total += 1
            oracle_fatal += int(not survives)
            over_prune += int(model_fatal and survives)
            leak += int((not model_fatal) and (not survives))
    print(f"oracle corpus: {len(corpus)} states, {legal_total} legal actions, "
          f"oracle-fatal={oracle_fatal}, over-prune={over_prune}, leak={leak}")
    assert oracle_fatal >= 30
    assert over_prune <= 0.01 * legal_total, (over_prune, legal_total)
    assert leak <= 0.01 * legal_total, (leak, legal_total)


# ==============================================================================
# Filter fidelity under commitment: decision-consistent escapes, rolling bombs, kicks and shields
# (move order [NOOP, UP, DOWN, LEFT, RIGHT]; the oracle verdicts below are frozen literals checked against it)
# ==============================================================================

def _ego_masks(state: GameState, pid: int = 0):
    base, masks, pruned, doomed = _base_and_pruned(state, pid)
    return base["move_mask"].tolist(), masks["move_mask"].tolist(), masks["bomb_mask"].tolist(), pruned, doomed


def test_follow_up_decisions_are_whole_commitments() -> None:
    """Contract: every follow-up decision of an escape is itself a whole k-tick commitment. P0 moves 0.2 tiles per
    tick (speed 4.0), so a decision covers 1.6 tiles and it can overshoot the single column (0,2) that leads out of
    the row blast. LEFT and RIGHT are survivable only with 1-tick follow-ups: they must be pruned."""
    s = _pillars_only_state()
    s.grid[0, 4] = TileType.BRICK              # ends the row blast at column 4
    _bomb(s, 0, (0, 0), 24, radius=8)           # blast: row 0 columns 0-4 and column 0
    _place(s, 0, (0, 2))
    s.players[0].speed = 4.0
    s.players[0].blast_radius = 8
    legal = [0, 2, 3, 4]
    verdict_k = {m: _oracle_action_survives(s, 0, m, False) for m in legal}
    verdict_1 = {m: _oracle_action_survives(s, 0, m, False, 1) for m in legal}
    assert verdict_k == {0: True, 2: True, 3: False, 4: False}
    assert verdict_1 == {0: True, 2: True, 3: True, 4: True}
    base, pruned_masks, _, pruned, doomed = _ego_masks(s)
    assert base == [1, 0, 1, 1, 1]
    assert pruned_masks == [1, 0, 1, 0, 0] and pruned is True and doomed is False


def test_shared_memo_matches_independent_search() -> None:
    """Contract: sharing one escape memo across the actions of a decision changes no mask: the pruning with a shared
    memo equals the pruning with a fresh memo per action, on powered-up decision states."""
    from bomberman_rl.rl.action_filter import prune_committed_fatal_actions
    corpus = _powered_up_corpus()[:100]
    pruned_states = 0
    for state, pid in corpus:
        danger = compute_danger_map(state)
        base = SafetyActionFilter().get_action_mask(state, pid, ego_perspective=True, danger_map=danger)
        shared = prune_committed_fatal_actions(state, pid, base, danger, K_TICKS, share_memo=True)
        fresh = prune_committed_fatal_actions(state, pid, base, danger, K_TICKS, share_memo=False)
        assert shared[1:] == fresh[1:]
        np.testing.assert_array_equal(shared[0]["move_mask"], fresh[0]["move_mask"])
        np.testing.assert_array_equal(shared[0]["bomb_mask"], fresh[0]["bomb_mask"])
        pruned_states += int(shared[1])
    assert pruned_states >= 10


def _rolling_bomb_state() -> GameState:
    """Opponent bomb at (4,1) rolling right, timer 6, r=2. In 6 ticks it travels 1.5 tiles and explodes on tile 3,
    so row 4 burns from column 1 to column 5 (and (4,0)), while P0 at (4,4) stands outside the static blast."""
    s = _pillars_only_state()
    s.bombs.append(BombState(id=0, owner_id=1, r=4.5, c=1.5, timer=6, blast_radius=2, velocity_c=0.25))
    s.next_bomb_id = 1
    _place(s, 0, (4, 4))
    return s


def test_rolling_bomb_blast_is_modelled() -> None:
    """Contract: a rolling bomb explodes at an unknown tile of its path, and every tile of that path is treated as a
    possible centre. The static model keeps NOOP and RIGHT at (4,4) although the bomb detonates on (4,3)."""
    s = _rolling_bomb_state()
    assert [_oracle_action_survives(s, 0, m, False) for m in range(5)] == [False, True, True, False, False]
    base, pruned_masks, _, pruned, doomed = _ego_masks(s)
    assert base == [1, 1, 1, 1, 1]
    assert pruned_masks == [0, 1, 1, 0, 0] and pruned is True and doomed is False


def test_first_decision_kick_is_modelled() -> None:
    """Contract: a kick-capable player that walks into a stationary bomb sets it rolling. P0 sits on its own bomb at
    (0,0) with a second own bomb at (1,0); DOWN kicks that bomb down column 0, which seals the column behind it.
    The bomb is a wall in the static model, which keeps DOWN."""
    s = _pillars_only_state()
    s.grid[5, 0] = TileType.BRICK
    s.bombs.append(BombState(id=2, owner_id=0, r=1.5, c=0.5, timer=36, blast_radius=4))
    s.bombs.append(BombState(id=3, owner_id=0, r=0.5, c=0.5, timer=52, blast_radius=4, overlapping_players={0}))
    s.next_bomb_id = 4
    p = s.players[0]
    p.speed, p.max_bombs, p.blast_radius, p.can_kick = 4.0, 3, 4, True
    _place(s, 0, (0, 0))
    assert [_oracle_action_survives(s, 0, m, False) for m in range(5)] == [True, True, False, True, True]
    base, pruned_masks, _, pruned, doomed = _ego_masks(s)
    assert base == [1, 0, 1, 0, 1]
    assert pruned_masks == [1, 0, 0, 0, 1] and pruned is True and doomed is False


def _shield_state(shield: int) -> GameState:
    """P0 at (0,1) beside an opponent bomb at (0,0): r=1, timer 4. The flame burns (0,1) from tick 4 to tick 13."""
    s = _pillars_only_state()
    _bomb(s, 1, (0, 0), 4, radius=1)
    _place(s, 0, (0, 1))
    s.players[0].shield_timer = shield
    return s


def test_shield_decrement_convention_matches_engine() -> None:
    """Engine fact the shield model relies on: a shield of S ticks protects the player on steps 1..S, so a player
    standing in a flame is alive after S steps and dead after S + 1 (the flame burns from step 4 to step 13)."""
    for shield in (5, 8, 10):
        s = _shield_state(shield)
        for step in range(1, shield + 2):
            BombermanPhysics.step(s, [(0, 0), (0, 0)])
            assert s.players[0].alive == (step <= shield), (shield, step)


def test_shield_expiry_is_modelled() -> None:
    """Contract: a shielded player is pruned like any other player and the death rule is suppressed only for the
    shield's ticks. Shield 10 ends while (0,1) still burns, so only RIGHT survives. A shield that outlasts every
    known threat (here 30 >= 4 + 10) exempts the player."""
    s = _shield_state(10)
    assert [_oracle_action_survives(s, 0, m, False) for m in range(5)] == [False, False, False, False, True]
    assert _oracle_action_survives(s, 0, 0, True) is False
    base, pruned_masks, pruned_bomb, pruned, doomed = _ego_masks(s)
    assert base == [1, 1, 1, 1, 1]
    assert pruned_masks == [0, 0, 0, 0, 1] and pruned_bomb == [1, 0] and pruned is True and doomed is False

    s = _shield_state(30)
    base, kept, kept_bomb, pruned, doomed = _ego_masks(s)
    assert kept == base == [1, 1, 1, 1, 1] and pruned is False and doomed is False


def test_commitment_rows_without_motion_is_identity() -> None:
    """Property: with no moving bomb, commitment_rows equals the decoded danger map exactly (200 seeded states with
    random bombs and flames)."""
    from bomberman_rl.rl.action_filter import commitment_rows, explosion_ticks_from_danger
    rng = np.random.default_rng(0)
    with_bombs = 0
    for seed in range(200):
        s = GameState.create_initial(seed=seed)
        for _ in range(int(rng.integers(0, 5))):
            empties = [(r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE)
                       if s.grid[r, c] == TileType.EMPTY and not any(b.tile == (r, c) for b in s.bombs)]
            _bomb(s, int(rng.integers(0, 2)), empties[int(rng.integers(0, len(empties)))],
                  int(rng.integers(1, 61)), int(rng.integers(1, 9)))
        if rng.random() < 0.3:
            s.flame_timer[int(rng.integers(0, GRID_SIZE)), int(rng.integers(0, GRID_SIZE))] = int(rng.integers(1, 11))
        with_bombs += int(bool(s.bombs))
        danger = compute_danger_map(s)
        assert commitment_rows(s, danger) == explosion_ticks_from_danger(danger).tolist()
    assert with_bombs > 150


def test_commitment_rows_rolling_bomb_is_the_union_of_its_path() -> None:
    """Contract: a rolling bomb is modelled as detonating on every tile it can reach before its fuse ends, each tile
    taking the earliest tick. Hand-solved for the bomb at (4,1), v = +0.25 tiles/tick, timer 6, r = 2: it travels
    1.5 tiles, so its path is tiles 1, 2 and 3 of row 4, and every blast tile burns at tick 6."""
    from bomberman_rl.rl.action_filter import NO_EXPLOSION_TICK, commitment_rows, explosion_ticks_from_danger
    s = _rolling_bomb_state()
    rows = commitment_rows(s, compute_danger_map(s))
    burning = {(4, 0), (4, 1), (4, 2), (4, 3), (4, 4), (4, 5), (3, 2), (2, 2), (5, 2), (6, 2)}
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            assert rows[r][c] == (6 if (r, c) in burning else NO_EXPLOSION_TICK), (r, c)
    # A bomb blocked on its first step (pushed into the border) has a one-tile path: the rows are the static ones.
    s.bombs[0].r, s.bombs[0].c = 8.5, 8.5
    danger = compute_danger_map(s)
    assert commitment_rows(s, danger) == explosion_ticks_from_danger(danger).tolist()


@functools.lru_cache(maxsize=1)
def _powered_up_corpus_cached() -> tuple[tuple[GameState, int], ...]:
    def ready(corpus) -> bool:
        per_speed = {sp: 0 for sp in _POWERED_SPEEDS}
        for st, pid in corpus:
            per_speed[st.players[pid].speed] += 1
        return min(per_speed.values()) >= 100 and sum(_has_moving_bomb(st) for st, _ in corpus) >= 50
    return tuple(_decision_corpus(1000, powered_up=True, ready=ready))


def _powered_up_corpus() -> list[tuple[GameState, int]]:
    return list(_powered_up_corpus_cached())


def _legal_actions(base: dict) -> list[tuple[int, bool]]:
    actions = [(m, False) for m in range(5) if base["move_mask"][m]]
    if base["bomb_mask"][1] and base["move_mask"][0]:
        actions.append((0, True))
    return actions


@functools.lru_cache(maxsize=1)
def _powered_up_verdicts() -> tuple[tuple[int, int, bool, bool, bool], ...]:
    """(corpus index, ego move, place, model_fatal, oracle_survives) for every legal action of the powered-up corpus."""
    out = []
    for i, (state, pid) in enumerate(_powered_up_corpus()):
        base, masks, pruned, doomed = _base_and_pruned(state, pid)
        for ego_move, place in _legal_actions(base):
            model_fatal = doomed or not (masks["bomb_mask"][1] if place else masks["move_mask"][ego_move])
            world_move = flip_action_to_world((ego_move, 0), pid)[0]
            out.append((i, ego_move, place, bool(model_fatal), _oracle_action_survives(state, pid, world_move, place)))
    return tuple(out)


def test_pruning_agrees_with_the_engine_oracle_powered_up() -> None:
    """Contract: on decision states of players with random speed, bomb capacity, blast radius, kick, bomb-pass and a
    partial shield, against a deepcopy engine rollout with an inert opponent, the pruning keeps at most 0.1% of the
    legal actions that the oracle dies from (leak) and removes at most 1% of those the oracle survives
    (over-prune). In a doomed decision every legal action counts as removed. The corpus holds at least 1000 states,
    100 per speed value and 50 with a moving bomb."""
    corpus = _powered_up_corpus()
    verdicts = _powered_up_verdicts()
    per_speed = {sp: 0 for sp in _POWERED_SPEEDS}
    for state, pid in corpus:
        per_speed[state.players[pid].speed] += 1
    assert len(corpus) >= 1000 and min(per_speed.values()) >= 100
    assert sum(_has_moving_bomb(state) for state, _ in corpus) >= 50

    strata: dict[str, list[int]] = {}

    def tally(label: str, leak: int, over: int) -> None:
        row = strata.setdefault(label, [0, 0, 0])
        row[0] += 1
        row[1] += leak
        row[2] += over

    legal_total = leak_total = over_total = oracle_fatal = 0
    for i, ego_move, place, model_fatal, survives in verdicts:
        state, pid = corpus[i]
        p = state.players[pid]
        leak, over = int((not model_fatal) and (not survives)), int(model_fatal and survives)
        legal_total += 1
        leak_total += leak
        over_total += over
        oracle_fatal += int(not survives)
        tally("all", leak, over)
        tally(f"speed {p.speed}", leak, over)
        if p.can_kick:
            tally("kick", leak, over)
        if _has_moving_bomb(state):
            tally("rolling", leak, over)
        if p.shield_timer > 0:
            tally("shield", leak, over)
    print(f"powered-up oracle corpus: {len(corpus)} states")
    for label in sorted(strata):
        n, leak, over = strata[label]
        print(f"  {label:<12} actions={n:5d} leak={leak:3d} ({100.0 * leak / n:5.2f}%) over-prune={over:3d} ({100.0 * over / n:5.2f}%)")
    assert oracle_fatal >= 200
    assert leak_total <= 0.001 * legal_total, (leak_total, legal_total)
    assert over_total <= 0.01 * legal_total, (over_total, legal_total)


def test_inert_opponent_lookahead_matches_test_oracle() -> None:
    """Contract: lookahead.inert_opponent_survives (the evaluation-time audit oracle) returns the verdict of the test
    oracle for every legal action of 200 powered-up decision states."""
    from bomberman_rl.rl.lookahead import inert_opponent_survives
    corpus = _powered_up_corpus()
    checked = disagreements = fatal = 0
    for i, ego_move, place, _, survives in _powered_up_verdicts():
        if i >= 200:
            break
        state, pid = corpus[i]
        world_move = int(MoveAction.NOOP) if place else flip_action_to_world((ego_move, 0), pid)[0]
        got = inert_opponent_survives(state, pid, world_move, place, K_TICKS)
        checked += 1
        fatal += int(not survives)
        disagreements += int(got != survives)
    assert checked > 400 and fatal >= 20
    assert disagreements == 0


def test_seat_doomed_and_kill_op_on_hand_built_states() -> None:
    """Contract: seat_doomed identifies fatal trapped states and placement_dooms identifies whether
    placing a bomb dooms the opponent on hand-built states.
    (a) Corner trap: P1 at (0,0), brick at (1,0), P0 at (0,1). P0 placement_dooms is True (k=8 and k=1).
        P1 is not doomed before placement.
    (b) Open board: P1 at (4,4), P0 at (4,3): False.
    (c) Doomed: P0 at (0,0), brick at (1,0), P1 bomb at (0,1) with r=1 and timer 4, P1 at (8,8).
        seat_doomed is True for P0 and False for P1. placement_dooms is False for both."""
    from bomberman_rl.rl.threats import seat_doomed, placement_dooms
    action_filter = SafetyActionFilter()

    # (a) Corner trap
    s_a = _pillars_only_state()
    s_a.grid[1, 0] = TileType.BRICK
    s_a.players[0].r, s_a.players[0].c = 0.5, 1.5
    s_a.players[1].r, s_a.players[1].c = 0.5, 0.5
    danger_a = compute_danger_map(s_a)
    m0_a = action_filter.get_action_mask(s_a, 0, ego_perspective=True, danger_map=danger_a)
    m1_a = action_filter.get_action_mask(s_a, 1, ego_perspective=True, danger_map=danger_a)

    assert not seat_doomed(s_a, 1, action_filter, danger_a, k=8)
    assert not seat_doomed(s_a, 1, action_filter, danger_a, k=1)
    assert placement_dooms(s_a, 0, action_filter, 8, m0_a) is True
    assert placement_dooms(s_a, 0, action_filter, 1, m0_a) is True
    assert placement_dooms(s_a, 1, action_filter, 8, m1_a) is False

    # (b) Open board
    s_b = _pillars_only_state()
    s_b.players[0].r, s_b.players[0].c = 4.5, 3.5
    s_b.players[1].r, s_b.players[1].c = 4.5, 4.5
    danger_b = compute_danger_map(s_b)
    m0_b = action_filter.get_action_mask(s_b, 0, ego_perspective=True, danger_map=danger_b)
    assert placement_dooms(s_b, 0, action_filter, 8, m0_b) is False

    # (c) Doomed
    s_c = _pillars_only_state()
    s_c.grid[1, 0] = TileType.BRICK
    s_c.players[0].r, s_c.players[0].c = 0.5, 0.5
    s_c.players[1].r, s_c.players[1].c = 8.5, 8.5
    s_c.bombs.append(BombState(id=0, owner_id=1, r=0.5, c=1.5, timer=4, blast_radius=1))
    s_c.next_bomb_id = 1
    danger_c = compute_danger_map(s_c)
    m0_c = action_filter.get_action_mask(s_c, 0, ego_perspective=True, danger_map=danger_c)
    m1_c = action_filter.get_action_mask(s_c, 1, ego_perspective=True, danger_map=danger_c)

    assert seat_doomed(s_c, 0, action_filter, danger_c, k=8) is True
    assert seat_doomed(s_c, 1, action_filter, danger_c, k=8) is False
    assert placement_dooms(s_c, 0, action_filter, 8, m0_c) is False
    assert placement_dooms(s_c, 1, action_filter, 8, m1_c) is False


def test_critic_bits_are_ego_and_per_seat() -> None:
    """Contract: env._decision_masks populates env._critic_bits in ego order per seat, identical in
    heuristic mode without incrementing heuristic doomed decisions."""
    from bomberman_rl.training.vec_env import BombermanMatchEnv

    # State (a): corner trap
    s_a = _pillars_only_state()
    s_a.grid[1, 0] = TileType.BRICK
    s_a.players[0].r, s_a.players[0].c = 0.5, 1.5
    s_a.players[1].r, s_a.players[1].c = 0.5, 0.5

    env_sp = BombermanMatchEnv(seed=0, opponent_mix=(1.0, 0.0, 0.0))
    env_sp.reset(seed=0)
    env_sp.env.state = s_a.clone()
    env_sp.reward_tracker.reset(env_sp.env.state)
    danger_a = compute_danger_map(env_sp.env.state)
    env_sp._decision_masks(danger_a)

    np.testing.assert_array_equal(env_sp._critic_bits[0], np.array([0, 0, 1, 0], dtype=np.float32))
    np.testing.assert_array_equal(env_sp._critic_bits[1], np.array([0, 0, 0, 1], dtype=np.float32))

    # State (c): P0 doomed
    s_c = _pillars_only_state()
    s_c.grid[1, 0] = TileType.BRICK
    s_c.players[0].r, s_c.players[0].c = 0.5, 0.5
    s_c.players[1].r, s_c.players[1].c = 8.5, 8.5
    s_c.bombs.append(BombState(id=0, owner_id=1, r=0.5, c=1.5, timer=4, blast_radius=1))
    s_c.next_bomb_id = 1

    env_sp.env.state = s_c.clone()
    env_sp.reward_tracker.reset(env_sp.env.state)
    danger_c = compute_danger_map(env_sp.env.state)
    env_sp._decision_masks(danger_c)

    np.testing.assert_array_equal(env_sp._critic_bits[0], np.array([1, 0, 0, 0], dtype=np.float32))
    np.testing.assert_array_equal(env_sp._critic_bits[1], np.array([0, 1, 0, 0], dtype=np.float32))

    # Repeat in heuristic mode
    env_heur = BombermanMatchEnv(seed=0, opponent_mix=(0.0, 0.0, 1.0))
    env_heur.reset(seed=0)
    env_heur.env.state = s_a.clone()
    env_heur.reward_tracker.reset(env_heur.env.state)
    danger_h = compute_danger_map(env_heur.env.state)
    m0, m1 = env_heur._decision_masks(danger_h)

    np.testing.assert_array_equal(env_heur._critic_bits[0], np.array([0, 0, 1, 0], dtype=np.float32))
    np.testing.assert_array_equal(env_heur._critic_bits[1], np.array([0, 0, 0, 1], dtype=np.float32))
    base_1 = env_heur.action_filter.get_action_mask(env_heur.env.state, 1, ego_perspective=True, danger_map=danger_h)
    np.testing.assert_array_equal(m1["move_mask"], base_1["move_mask"])
    np.testing.assert_array_equal(m1["bomb_mask"], base_1["bomb_mask"])
    assert env_heur._match_stats.p1_doomed_decisions == 0


def test_kill_op_distance_filter_is_exact() -> None:
    """Contract: on 2 000 seeded corpus states, filtered and unfiltered placement_dooms agree for both seats."""
    from bomberman_rl.rl.threats import placement_dooms
    action_filter = SafetyActionFilter()
    corpus = _powered_up_corpus()
    assert len(corpus) >= 1000

    count = 0
    disagreements = 0
    for state, _ in corpus:
        for placer in (0, 1):
            mask = action_filter.get_action_mask(state, placer, ego_perspective=True)
            res_opt = placement_dooms(state, placer, action_filter, 8, mask)
            res_raw = placement_dooms(state, placer, action_filter, 8, mask, skip_distance_filter=True)
            if res_opt != res_raw:
                disagreements += 1
            count += 1
            if count >= 2000:
                break
        if count >= 2000:
            break
    assert count >= 2000
    assert disagreements == 0


def test_critic_bits_reach_vector_env_observations() -> None:
    """Contract: SyncVectorEnv reset and step return obs with key 'critic' of shape (N, 4) with
    values in {0, 1} matching each env's _critic_bits."""
    from bomberman_rl.training.vec_env import SyncVectorEnv

    s_env = SyncVectorEnv(num_envs=2, seed=42)
    obs_0, mask_0, obs_1, mask_1, _ = s_env.reset(seed=42)
    assert "critic" in obs_0 and "critic" in obs_1
    assert obs_0["critic"].shape == (2, 4)
    assert obs_1["critic"].shape == (2, 4)
    assert set(np.unique(obs_0["critic"])).issubset({0.0, 1.0})
    assert set(np.unique(obs_1["critic"])).issubset({0.0, 1.0})

    for i in range(2):
        np.testing.assert_array_equal(obs_0["critic"][i], s_env.envs[i]._critic_bits[0])
        np.testing.assert_array_equal(obs_1["critic"][i], s_env.envs[i]._critic_bits[1])

    actions_p0 = [(0, 0), (0, 0)]
    actions_p1 = [(0, 0), (0, 0)]
    obs_0, r, term, trunc, info, mask_0, obs_1, mask_1 = s_env.step(actions_p0, actions_p1)
    assert "critic" in obs_0 and "critic" in obs_1
    assert obs_0["critic"].shape == (2, 4)
    assert obs_1["critic"].shape == (2, 4)
    for i in range(2):
        np.testing.assert_array_equal(obs_0["critic"][i], s_env.envs[i]._critic_bits[0])
        np.testing.assert_array_equal(obs_1["critic"][i], s_env.envs[i]._critic_bits[1])
    s_env.close()


def _expiring_flame_corridor_state(flame_timer: int) -> GameState:
    """Pillars-only corridor with P0 at (2.9, 8.5) speed 3.5, own bomb at (2,8) timer 52, flame at (1,8)."""
    s = _pillars_only_state()
    s.grid[:, :] = TileType.PILLAR
    for tile in ((1, 8), (2, 8), (2, 7), (2, 6), (2, 5), (2, 4), (2, 3), (8, 0)):
        s.grid[tile] = TileType.EMPTY
    s.players[0].r, s.players[0].c = 2.9, 8.5
    s.players[0].speed = 3.5
    s.players[1].r, s.players[1].c = 8.5, 0.5
    s.bombs.append(
        BombState(
            id=0,
            owner_id=0,
            r=2.5,
            c=8.5,
            timer=52,
            blast_radius=1,
            overlapping_players={0},
        )
    )
    s.next_bomb_id = 1
    if flame_timer > 0:
        s.flame_timer[1, 8] = flame_timer
        s.flame_owner_mask[1, 8] = 1
    s.sudden_death_start = None
    return s


def test_flame_lifetime_engine_semantics() -> None:
    """Contract: a tile with flame_timer = f kills a player centred on it on tick 1, and move_enters_flame
    holds a player moving onto it on ticks 1..f then allows entry on tick f + 1 with the player alive."""
    from bomberman_rl.rl.action_filter import move_enters_flame

    for f in (1, 5, 10):
        # Centred on burning tile: dies on step ending at tick 1
        s_dead = _pillars_only_state()
        _place(s_dead, 0, (2, 2))
        s_dead.flame_timer[2, 2] = f
        s_dead.flame_owner_mask[2, 2] = 2
        BombermanPhysics.step(s_dead, [(0, 0), (0, 0)])
        assert s_dead.tick == 1
        assert s_dead.players[0].alive is False

        # One tile away at edge of (2,2), moving UP into (2,2)
        s_walk = _pillars_only_state()
        s_walk.players[0].r, s_walk.players[0].c = 3.05, 2.5
        s_walk.flame_timer[2, 2] = f
        s_walk.flame_owner_mask[2, 2] = 2
        held_ticks = []
        entered_tick = None
        for step_tick in range(1, f + 3):
            if move_enters_flame(s_walk, 0, int(MoveAction.UP)):
                held_ticks.append(step_tick)
                BombermanPhysics.step(s_walk, [(int(MoveAction.NOOP), 0), (0, 0)])
            else:
                if entered_tick is None:
                    entered_tick = step_tick
                BombermanPhysics.step(s_walk, [(int(MoveAction.UP), 0), (0, 0)])
        assert held_ticks == list(range(1, f + 1))
        assert entered_tick == f + 1
        assert s_walk.players[0].alive is True
        assert s_walk.players[0].tile == (2, 2)
        if f == 1:
            assert held_ticks == [1]
            assert entered_tick == 2


def test_expiring_flame_dead_end_is_pruned() -> None:
    """Contract: in the expiring-flame dead-end state with f in {0, 1, 5}, UP is pruned and LEFT is kept."""
    for f in (0, 1, 5):
        s = _expiring_flame_corridor_state(f)
        assert _oracle_action_survives(s, 0, int(MoveAction.UP), False) is False
        assert _oracle_action_survives(s, 0, int(MoveAction.LEFT), False) is True
        _, masks, pruned, doomed = _base_and_pruned(s, 0)
        assert not bool(masks["move_mask"][int(MoveAction.UP)]), f"f={f} leaked UP"
        assert bool(masks["move_mask"][int(MoveAction.LEFT)])
        assert pruned is True and doomed is False


def test_long_flame_hold_is_kept() -> None:
    """Contract: in the long-flame dead-end state with f in {9, 10}, UP is kept and inert_opponent_survives agrees."""
    from bomberman_rl.rl.lookahead import inert_opponent_survives

    for f in (9, 10):
        s = _expiring_flame_corridor_state(f)
        assert inert_opponent_survives(s, 0, int(MoveAction.UP), False, K_TICKS) is True
        _, masks, _, doomed = _base_and_pruned(s, 0)
        assert bool(masks["move_mask"][int(MoveAction.UP)]), f"f={f} over-pruned UP"
        assert bool(masks["move_mask"][int(MoveAction.LEFT)])
        assert doomed is False


def test_flame_refuge_requires_expired_flame() -> None:
    """Contract: a burning tile with no pending bomb/fill is a refuge at boundary t only once t >= flame_end."""
    from bomberman_rl.rl.action_filter import prune_committed_fatal_actions

    # 1. Shield covers ticks 1..8; flame_timer=10 still burns on tick 9, so NOOP is fatal while RIGHT escapes.
    s = _pillars_only_state()
    s.grid[:, :] = TileType.PILLAR
    for tile in ((2, 2), (2, 3), (8, 0)):
        s.grid[tile] = TileType.EMPTY
    _place(s, 0, (2, 2))
    _place(s, 1, (8, 0))
    s.players[0].shield_timer = 8
    s.flame_timer[2, 2] = 10
    s.flame_owner_mask[2, 2] = 2
    _, masks, pruned, doomed = _base_and_pruned(s, 0)
    assert not bool(masks["move_mask"][int(MoveAction.NOOP)])
    assert bool(masks["move_mask"][int(MoveAction.RIGHT)])
    assert pruned is True and doomed is False

    # Boundary f=8: flame expires on tick 8 (the last shielded tick), so NOOP survives.
    s_ok = s.clone()
    s_ok.flame_timer[2, 2] = 8
    _, masks_ok, pruned_ok, doomed_ok = _base_and_pruned(s_ok, 0)
    assert bool(masks_ok["move_mask"][int(MoveAction.NOOP)])
    assert pruned_ok is False and doomed_ok is False

    # 2. Arrival at burning dead-end (2,2) at t=4 (k=4, shield=8) must not treat (2,2) as a refuge in _decision_escape.
    s_esc = _pillars_only_state()
    s_esc.grid[:, :] = TileType.PILLAR
    for tile in ((1, 1), (2, 0), (2, 1), (2, 2), (8, 0)):
        s_esc.grid[tile] = TileType.EMPTY
    _place(s_esc, 0, (2, 1))
    _place(s_esc, 1, (8, 0))
    s_esc.players[0].speed = 5.0
    s_esc.players[0].shield_timer = 8
    s_esc.flame_timer[2, 2] = 10
    s_esc.flame_owner_mask[2, 2] = 2
    _bomb(s_esc, 1, (2, 0), timer=10, radius=1)
    danger = compute_danger_map(s_esc)
    base = SafetyActionFilter().get_action_mask(s_esc, 0, ego_perspective=True, danger_map=danger)
    masks_esc, pruned_esc, doomed_esc = prune_committed_fatal_actions(s_esc, 0, base, danger, 4)
    assert not bool(masks_esc["move_mask"][int(MoveAction.RIGHT)])
    assert bool(masks_esc["move_mask"][int(MoveAction.UP)])
    assert pruned_esc is True and doomed_esc is False


def test_movement_model_matches_engine_through_flames() -> None:
    """Property: over >= 1000 seeded states with a player next to an active flame (timer 1..10), random bombs,
    and sudden death on in half, every non-kicking move's filter end-of-decision (alive, r, c) matches the
    engine rollout with the environment's flame guard to 1e-9."""
    import inspect
    import bomberman_rl.rl.action_filter as af

    rng = np.random.default_rng(1604)
    has_flame_tables = "flame_end" in inspect.signature(af._move_engine).parameters
    disagreements = 0
    entered_after_out = 0
    checked_moves = 0
    cases = 0
    seed = 0
    dirs = ((-1, 0, int(MoveAction.UP)), (1, 0, int(MoveAction.DOWN)), (0, -1, int(MoveAction.LEFT)), (0, 1, int(MoveAction.RIGHT)))

    while cases < 1100:
        s = _pillars_only_state(seed=seed)
        seed += 1
        # Sprinkle random bricks away from the centre test pair if needed
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                if s.grid[r, c] == TileType.EMPTY and rng.random() < 0.15:
                    s.grid[r, c] = TileType.BRICK
        empties = [
            (r, c)
            for r in range(GRID_SIZE)
            for c in range(GRID_SIZE)
            if s.grid[r, c] == TileType.EMPTY
        ]
        # Pick a tile with at least one empty cardinal neighbour
        rng.shuffle(empties)
        pair = None
        for pr, pc in empties:
            nbrs = [(pr + dr, pc + dc, mv) for dr, dc, mv in dirs if 0 <= pr + dr < GRID_SIZE and 0 <= pc + dc < GRID_SIZE and s.grid[pr + dr, pc + dc] == TileType.EMPTY]
            if nbrs:
                nr, nc, flame_mv = nbrs[int(rng.integers(0, len(nbrs)))]
                pair = (pr, pc, nr, nc, flame_mv)
                break
        if pair is None:
            continue
        pr, pc, nr, nc, flame_mv = pair
        cases += 1

        p = s.players[0]
        p.speed = float(rng.choice(_POWERED_SPEEDS))
        p.can_kick = bool(rng.random() < 0.25)
        p.bomb_pass = bool(rng.random() < 0.2)
        if rng.random() < 0.5:
            p.r, p.c = pr + 0.5, pc + 0.5
        else:
            p.r = pr + float(rng.uniform(0.35, 0.65))
            p.c = pc + float(rng.uniform(0.35, 0.65))

        f_timer = int(rng.integers(1, 11))
        s.flame_timer[nr, nc] = f_timer
        s.flame_owner_mask[nr, nc] = 2

        # Place opponent safely away
        opp_cands = [(r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE) if s.grid[r, c] == TileType.EMPTY and (r, c) not in ((pr, pc), (nr, nc))]
        if opp_cands:
            orow, ocol = opp_cands[int(rng.integers(0, len(opp_cands)))]
            s.players[1].r, s.players[1].c = orow + 0.5, ocol + 0.5

        # Random stationary bombs (timers chosen outside immediate fill ambiguities)
        n_bombs = int(rng.integers(0, 4))
        for _ in range(n_bombs):
            bcands = [(r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE) if s.grid[r, c] == TileType.EMPTY and not any(b.tile == (r, c) for b in s.bombs)]
            if not bcands:
                break
            br, bc = bcands[int(rng.integers(0, len(bcands)))]
            bt = int(rng.integers(9, 60)) if rng.random() < 0.7 else int(rng.integers(1, 9))
            overlapping = {0} if (br, bc) == (pr, pc) and BombermanPhysics.player_overlaps_tile(p, br, bc) else set()
            s.bombs.append(BombState(id=s.next_bomb_id, owner_id=int(rng.integers(0, 2)), r=br + 0.5, c=bc + 0.5, timer=bt, blast_radius=int(rng.integers(1, 4)), overlapping_players=overlapping))
            s.next_bomb_id += 1

        if cases % 2 == 0:
            s.sudden_death_start = 2400
            # Keep fills after the 8-tick window so sudden-death fills populate next_threat without pillar corner-sliding
            s.tick = int(rng.integers(2300, 2391))

        danger = compute_danger_map(s)
        rows = af.commitment_rows(s, danger)
        walkable = (s.grid == TileType.EMPTY).tolist()
        search_state = af._relocate_rolling_bombs(s)
        bomb_tiles = {b.tile for b in search_state.bombs}
        shield_until = af._search_shield(s, p)
        pickups = af._movement_pickups(s)
        extra = {}
        if has_flame_tables:
            flame_end, next_threat = af._flame_lifetime_tables(s)
            extra = {"flame_end": flame_end, "next_threat": next_threat}

        for world_move in range(5):
            # Engine rollout with environment guard and inert opponent
            sim = s.clone()
            sim_kicked = False
            for _ in range(K_TICKS):
                mv = int(MoveAction.NOOP) if (world_move != 0 and af.move_enters_flame(sim, 0, world_move)) else world_move
                before_vels = [(b.velocity_r, b.velocity_c) for b in sim.bombs]
                BombermanPhysics.step(sim, [(mv, 0), (0, 0)])
                if [(b.velocity_r, b.velocity_c) for b in sim.bombs] != before_vels:
                    sim_kicked = True
            if sim_kicked:
                continue

            if world_move == 0:
                if has_flame_tables and flame_end is not None and flame_end[pr][pc] > 0:
                    f_val, nt_val = flame_end[pr][pc], next_threat[pr][pc]
                    f_alive = not (K_TICKS > shield_until and (nt_val <= K_TICKS or f_val > shield_until))
                else:
                    f_alive = not (rows[pr][pc] <= K_TICKS and K_TICKS > shield_until)
                f_r, f_c = p.r, p.c
            else:
                moved = af._move_aligned(p, world_move, rows, walkable, bomb_tiles, K_TICKS, 0, shield_until, None, None, pickups, **extra)
                if moved is None:
                    f_alive, f_r, f_c, kicked, *_ = af._move_engine(search_state, p, world_move, rows, K_TICKS, 0, shield_until, None, None, pickups, frozenset(), **extra)
                    if kicked:
                        continue
                else:
                    f_alive, f_r, f_c = moved

            checked_moves += 1
            ep = sim.players[0]
            if world_move == flame_mv and f_timer < K_TICKS and ep.alive and ep.tile == (nr, nc):
                entered_after_out += 1
            if f_alive != ep.alive or (f_alive and (abs(f_r - ep.r) > 1e-9 or abs(f_c - ep.c) > 1e-9)):
                disagreements += 1

    assert cases >= 1000
    assert entered_after_out >= 200, entered_after_out
    assert checked_moves >= 3000, checked_moves
    assert disagreements == 0, f"disagreements={disagreements} / {checked_moves}"


def test_no_flame_masks_unchanged() -> None:
    """Contract: on >= 500 seeded decision states with no burning tile, pruned masks, pruned and doomed
    equal HEAD's recorded golden values bit-for-bit."""
    from tests.fixtures.generate_no_flame_golden import FIXTURE_PATH, build_no_flame_corpus, evaluate_corpus

    expected = np.load(FIXTURE_PATH)
    corpus = build_no_flame_corpus(900)
    assert len(corpus) >= 500
    assert not any((s.flame_timer > 0).any() for s, _ in corpus)
    assert int(expected["pruned"].sum()) >= 50
    assert int(expected["doomed"].sum()) >= 1

    got = evaluate_corpus(corpus)
    np.testing.assert_array_equal(got["move_masks"], expected["move_masks"])
    np.testing.assert_array_equal(got["bomb_masks"], expected["bomb_masks"])
    np.testing.assert_array_equal(got["pruned"], expected["pruned"])
    np.testing.assert_array_equal(got["doomed"], expected["doomed"])

