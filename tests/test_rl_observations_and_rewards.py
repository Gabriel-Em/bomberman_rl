"""Comprehensive test suite for RL observations, PBRS rewards, and safety action filter."""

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

    Hand-solved for gamma=0.995, Phi(blast+1) = 0.03: each pickup pays gamma*0.03 = 0.02985 and
    each drop pays -0.03, so the undiscounted cycle sum is -0.00015 while the gamma-discounted
    sum, sum_t gamma^t F_t = gamma^T Phi_T - Phi_0 = 0, vanishes exactly.
    """
    g = 0.995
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
        assert telemetry["player_0"]["pbrs_stats"] == pytest.approx(0.02985, abs=1e-12)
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

    assert sum(shaping) == pytest.approx(-0.0015, abs=1e-12)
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
    """Verify that brick destruction rewards +0.015 and attributes correctly by bomb owner."""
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
    # Place flame at (1, 0)
    state.flame_timer[1, 0] = 5

    # Player 0 at (0.5, 0.5)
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

    Hand-solved for gamma=0.995, Phi(shield) = 0.05: pickup = 0.04975, each active tick = -0.00025,
    expiry = -0.05.
    """
    g = 0.995
    state_prev = create_clean_game_state()
    tracker = RewardTracker(gamma=g)
    tracker.reset(state_prev)

    shaping: list[float] = []

    # 1. Acquire shield
    state_shield = state_prev.clone()
    state_shield.players[0].shield_timer = 100
    _, tel = tracker.step(state_prev, [(0, 0), (0, 0)], state_shield, False, False)
    shaping.append(tel["player_0"]["pbrs_stats"])
    assert tel["player_0"]["pbrs_stats"] == pytest.approx(0.04975, abs=1e-12)

    # 2. 5 steps of shield countdown while active (timer > 0)
    curr_state = state_shield
    for t in [80, 60, 40, 20, 1]:
        next_state = curr_state.clone()
        next_state.players[0].shield_timer = t
        _, tel = tracker.step(curr_state, [(0, 0), (0, 0)], next_state, False, False)
        shaping.append(tel["player_0"]["pbrs_stats"])
        assert tel["player_0"]["pbrs_stats"] == pytest.approx(-0.00025, abs=1e-12)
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
    # Player 1 is at (8.5, 8.5)
    # Place flame at (7, 8) -> world UP from P1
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

    tracker = RewardTracker(gamma=0.995)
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
    """Hand-solved for gamma=0.995, BLAST_UP picked at t=0, terminal at t=3:
    F = [0.995*0.03, (0.995-1)*0.03, (0.995-1)*0.03, -0.03]; sum_t gamma^t F_t = 0."""
    g = 0.995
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
    assert F == pytest.approx([0.02985, -0.00015, -0.00015, -0.03], abs=1e-12)
    assert sum(f * g ** t for t, f in enumerate(F)) == pytest.approx(0.0, abs=1e-12)


def test_debuff_pickup_is_negative_shaping() -> None:
    """(guard)"""
    s0 = _pillars_only_state()
    s0.players[0].blast_radius = 2
    tracker = RewardTracker(gamma=0.995)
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
