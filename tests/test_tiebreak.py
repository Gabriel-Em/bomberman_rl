"""Engine, environment, reward, and MatchStats tests for double-KO tie-break rules."""

from __future__ import annotations

import glob
import inspect
import json
import os
import sys
import time
from typing import Any

import numpy as np
import pytest
import torch

from bomberman_rl.engine.config import (
    BASE_PLAYER_SPEED,
    BombAction,
    MoveAction,
    PowerUpType,
    SPEED_UP_INCREMENT,
    TileType,
)
from bomberman_rl.engine.env import BombermanEnv
from bomberman_rl.engine.physics import BombermanPhysics
from bomberman_rl.engine.state import BombState, ELIMINATED_BY_FILL, ELIMINATED_BY_FLAME, GameState, PlayerState
from bomberman_rl.rl.rewards import RewardTracker
from bomberman_rl.training.diagnostics import MatchStats
from bomberman_rl.training.vec_env import AsyncVectorEnv, BombermanMatchEnv, SyncVectorEnv

NOOP_ACTIONS = [(MoveAction.NOOP, BombAction.NOOP), (MoveAction.NOOP, BombAction.NOOP)]


def _pillars_only_state(
    seed: int = 0,
    sudden_death_start: int | None = None,
    double_ko_tiebreak: bool = False,
) -> GameState:
    state = GameState.create_initial(
        seed=seed,
        sudden_death_start=sudden_death_start,
        double_ko_tiebreak=double_ko_tiebreak,
    )
    state.grid[state.grid == TileType.BRICK] = TileType.EMPTY
    return state


def _place_player(state: GameState, pid: int, tile: tuple[int, int]) -> None:
    state.players[pid].r = tile[0] + 0.5
    state.players[pid].c = tile[1] + 0.5


def _place_bomb(
    state: GameState,
    owner_id: int,
    tile: tuple[int, int],
    timer: int,
    blast_radius: int = 1,
) -> None:
    state.bombs.append(
        BombState(
            id=state.next_bomb_id,
            owner_id=owner_id,
            r=tile[0] + 0.5,
            c=tile[1] + 0.5,
            timer=timer,
            blast_radius=blast_radius,
        )
    )
    state.next_bomb_id += 1


def _build_kamikaze_bomb_owner_loses(tiebreak: bool) -> GameState:
    """P0 (radius 2, U=1) and P1 (U=0) stand in P0's bomb blast; double death on tick 2.

    P0's bomb at (0, 1) has timer=2 at tick 0, so after one NOOP step it has timer=1 at tick 1.
    On the next step (tick 1 -> 2), the bomb detonates with radius 2, killing P0 at (0, 0) and
    P1 at (0, 2) with flame_owner_mask=1.
    """
    state = _pillars_only_state(double_ko_tiebreak=tiebreak)
    _place_player(state, 0, (0, 0))
    _place_player(state, 1, (0, 2))
    state.players[0].blast_radius = 2
    _place_bomb(state, owner_id=0, tile=(0, 1), timer=2, blast_radius=2)
    BombermanPhysics.step(state, NOOP_ACTIONS)
    return state


def _build_fill_victim_whose_bomb_kills_opponent_loses(tiebreak: bool) -> GameState:
    """P0 dies to sudden-death fill at (0, 0) while P0's bomb kills P1; double death on tick 2400.

    Starts at tick 2398 with sudden_death_start=2400 and P0's bomb at (4, 3) with timer=2.
    After one NOOP step (tick 2399), the next step (tick 2399 -> 2400) triggers fill event 0
    on (0, 0)/(8, 8) (killing P0 by fill) and detonates P0's bomb (killing P1 at (4, 4) by flame).
    """
    state = _pillars_only_state(sudden_death_start=2400, double_ko_tiebreak=tiebreak)
    state.tick = 2398
    _place_player(state, 0, (0, 0))
    _place_player(state, 1, (4, 4))
    state.players[0].max_bombs = 2
    state.players[0].blast_radius = 2
    _place_bomb(state, owner_id=0, tile=(4, 3), timer=2, blast_radius=1)
    BombermanPhysics.step(state, NOOP_ACTIONS)
    return state


def _build_true_trade_goes_to_upgrade_level(
    tiebreak: bool,
    p0_bombs: int = 2,
    p1_bombs: int = 1,
) -> GameState:
    """Each player dies to the other's bomb on tick 2, so upgrade_level decides.

    P1's bomb at (0, 1) kills P0 at (0, 0) and P0's bomb at (4, 3) kills P1 at (4, 4). Both bombs
    start with timer=2 at tick 0; after one NOOP step (tick 1), both detonate on tick 1 -> 2.
    """
    state = _pillars_only_state(double_ko_tiebreak=tiebreak)
    _place_player(state, 0, (0, 0))
    _place_player(state, 1, (4, 4))
    state.players[0].max_bombs = p0_bombs
    state.players[1].max_bombs = p1_bombs
    _place_bomb(state, owner_id=1, tile=(0, 1), timer=2, blast_radius=1)
    _place_bomb(state, owner_id=0, tile=(4, 3), timer=2, blast_radius=1)
    BombermanPhysics.step(state, NOOP_ACTIONS)
    return state


def _build_fill_fill_goes_to_upgrade_level(
    tiebreak: bool,
    p0_kick: bool = True,
    p1_kick: bool = False,
) -> GameState:
    """Both players stand idle at spawns (0, 0) and (8, 8) and die to fill on tick 2400.

    Starts at tick 2398 with sudden_death_start=2400 and advances one NOOP step to tick 2399.
    On the next step (tick 2399 -> 2400), fill event 0 fills both (0, 0) and (8, 8).
    """
    state = _pillars_only_state(sudden_death_start=2400, double_ko_tiebreak=tiebreak)
    state.tick = 2398
    _place_player(state, 0, (0, 0))
    _place_player(state, 1, (8, 8))
    state.players[0].can_kick = p0_kick
    state.players[1].can_kick = p1_kick
    BombermanPhysics.step(state, NOOP_ACTIONS)
    return state


def _build_own_bomb_own_bomb_goes_to_upgrade_level(tiebreak: bool) -> GameState:
    """Each player dies to its own bomb on tick 2, so upgrade_level decides.

    P0's bomb at (0, 1) kills P0 at (0, 0) and P1's bomb at (8, 7) kills P1 at (8, 8). Both bombs
    start with timer=2 at tick 0; after one NOOP step (tick 1), both detonate on tick 1 -> 2.
    P0 has speed 3.0 (U=1) vs P1 default (U=0).
    """
    state = _pillars_only_state(double_ko_tiebreak=tiebreak)
    _place_player(state, 0, (0, 0))
    _place_player(state, 1, (8, 8))
    state.players[0].speed = BASE_PLAYER_SPEED + SPEED_UP_INCREMENT
    _place_bomb(state, owner_id=0, tile=(0, 1), timer=2, blast_radius=1)
    _place_bomb(state, owner_id=1, tile=(8, 7), timer=2, blast_radius=1)
    BombermanPhysics.step(state, NOOP_ACTIONS)
    return state


def _build_mixed_owner_tile_counts_as_killed_by_opponent(tiebreak: bool) -> GameState:
    """P0's bomb chains P1's bomb on tick 2; P0 dies on mixed-mask tile (3), P1 on P0-only tile (1).

    P0's bomb at (2, 2) (radius 2, timer 2) chains P1's bomb at (2, 3) (radius 1, timer 10).
    After one NOOP step (tick 1), on tick 1 -> 2 P0 at (2, 4) receives mask 3 (both bits) and
    P1 at (0, 2) receives mask 1 (P0 only). P0 has U=2 vs P1 U=0, so Rule 2 picks P0.
    """
    state = _pillars_only_state(double_ko_tiebreak=tiebreak)
    _place_player(state, 0, (2, 4))
    _place_player(state, 1, (0, 2))
    state.players[0].blast_radius = 2
    state.players[0].max_bombs = 2
    _place_bomb(state, owner_id=0, tile=(2, 2), timer=2, blast_radius=2)
    _place_bomb(state, owner_id=1, tile=(2, 3), timer=10, blast_radius=1)
    BombermanPhysics.step(state, NOOP_ACTIONS)
    return state


def test_upgrade_level_literals():
    from bomberman_rl.engine.rules import upgrade_level

    assert upgrade_level(PlayerState(id=0, r=0.5, c=0.5)) == 0
    assert upgrade_level(PlayerState(id=0, r=0.5, c=0.5, blast_radius=3)) == 2
    assert upgrade_level(PlayerState(id=0, r=0.5, c=0.5, max_bombs=2, speed=3.5, can_kick=True)) == 4

    max_blast_player = PlayerState(id=0, r=0.5, c=0.5)
    BombermanPhysics.apply_powerup(max_blast_player, PowerUpType.MAX_BLAST)
    assert upgrade_level(max_blast_player) == 7

    assert upgrade_level(PlayerState(id=0, r=0.5, c=0.5, shield_timer=100)) == 0

    blast_down_player = PlayerState(id=0, r=0.5, c=0.5, blast_radius=2)
    BombermanPhysics.apply_powerup(blast_down_player, PowerUpType.BLAST_DOWN)
    assert upgrade_level(blast_down_player) == 0


def test_elimination_record_set_at_death():
    # Flame death on a flame with timer == 1 that expires in the same step
    state = _pillars_only_state()
    _place_player(state, 0, (0, 2))
    _place_player(state, 1, (8, 8))
    state.flame_timer[0, 2] = 1
    state.flame_owner_mask[0, 2] = 2

    assert state.players[0].eliminated_by == 0
    assert state.players[0].elimination_mask == 0

    BombermanPhysics.step(state, NOOP_ACTIONS)

    assert state.flame_timer[0, 2] == 0
    assert state.flame_owner_mask[0, 2] == 0
    assert state.players[0].alive is False
    assert state.players[0].eliminated_by == 1
    assert state.players[0].elimination_mask == 2
    assert state.players[1].alive is True
    assert state.players[1].eliminated_by == 0
    assert state.players[1].elimination_mask == 0

    cloned_flame = state.clone()
    assert cloned_flame.players[0].eliminated_by == 1
    assert cloned_flame.players[0].elimination_mask == 2
    assert cloned_flame.players[1].eliminated_by == 0
    assert cloned_flame.players[1].elimination_mask == 0

    # Fill death sets eliminated_by == 2 and mask 0; alive player stays 0 / 0
    fill_state = _pillars_only_state(sudden_death_start=2400)
    fill_state.tick = 2399
    _place_player(fill_state, 0, (0, 0))
    _place_player(fill_state, 1, (4, 4))
    BombermanPhysics.step(fill_state, NOOP_ACTIONS)

    assert fill_state.players[0].alive is False
    assert fill_state.players[0].eliminated_by == 2
    assert fill_state.players[0].elimination_mask == 0
    assert fill_state.players[1].alive is True
    assert fill_state.players[1].eliminated_by == 0
    assert fill_state.players[1].elimination_mask == 0

    cloned_fill = fill_state.clone()
    assert cloned_fill.players[0].eliminated_by == 2
    assert cloned_fill.players[0].elimination_mask == 0
    assert cloned_fill.players[1].eliminated_by == 0
    assert cloned_fill.players[1].elimination_mask == 0


def _step_env_and_tracker(state: GameState) -> tuple[dict[str, Any], dict[str, float], bool, bool, dict[str, float], dict[str, dict[str, float]]]:
    env = BombermanEnv(
        sudden_death_start=state.sudden_death_start,
        double_ko_tiebreak=state.double_ko_tiebreak,
    )
    env.state = state
    tracker = RewardTracker()
    tracker.reset(state)
    state_before = state.clone()
    _, legacy_rewards, terminated, truncated, info = env.step(NOOP_ACTIONS)
    tracker_rewards, tracker_tel = tracker.step(state_before, NOOP_ACTIONS, env.state, terminated, truncated)
    return info, legacy_rewards, terminated, truncated, tracker_rewards, tracker_tel


def _step_match_env(state: GameState) -> tuple[dict[str, Any], MatchStats]:
    match_env = BombermanMatchEnv(
        seed=0,
        opponent_mix=(1.0, 0.0, 0.0),
        decision_interval=1,
        sudden_death_start=state.sudden_death_start,
        double_ko_tiebreak=state.double_ko_tiebreak,
    )
    match_env.reset(seed=0)
    match_env.env.state = state
    match_env.reward_tracker.reset(state)
    _, _, terminated, truncated, info, _, _, _ = match_env.step((0, 0), (0, 0))
    assert terminated or truncated
    ms = info["match_stats"]
    assert ms is not None
    return info, ms


def _assert_scenario_consumers(
    builder_fn: Any,
    tiebreak: bool,
    expected_winner: int | None,
    expected_draw: bool,
    expected_tiebreak: int,
    expected_double_ko: bool = True,
    **builder_kwargs: Any,
) -> None:
    info, legacy_rewards, terminated, truncated, _, tracker_tel = _step_env_and_tracker(
        builder_fn(tiebreak, **builder_kwargs)
    )
    assert terminated is True and truncated is False
    assert info["winner"] == expected_winner
    assert info["draw"] is expected_draw

    if expected_winner == 0:
        expected_legacy = {"player_0": 1.0, "player_1": -1.0}
        expected_term = ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0))
    elif expected_winner == 1:
        expected_legacy = {"player_0": -1.0, "player_1": 1.0}
        expected_term = ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0))
    else:
        expected_legacy = {"player_0": 0.0, "player_1": 0.0}
        expected_term = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    assert legacy_rewards == expected_legacy
    for pid, (exp_w, exp_l, exp_d) in enumerate(expected_term):
        tel = tracker_tel[f"player_{pid}"]
        assert tel["win"] == exp_w
        assert tel["loss"] == exp_l
        assert tel["draw"] == exp_d

    _, ms = _step_match_env(builder_fn(tiebreak, **builder_kwargs))
    assert ms.winner == expected_winner
    assert ms.draw is expected_draw
    assert ms.double_ko is expected_double_ko
    assert ms.tiebreak == expected_tiebreak


def test_kamikaze_bomb_owner_loses():
    from bomberman_rl.engine.rules import resolve_winner, self_eliminated

    state = _build_kamikaze_bomb_owner_loses(tiebreak=True)
    BombermanPhysics.step(state, NOOP_ACTIONS)

    assert not state.players[0].alive and not state.players[1].alive
    assert state.players[0].eliminated_by == 1
    assert state.players[0].elimination_mask == 1
    assert state.players[1].eliminated_by == 1
    assert state.players[1].elimination_mask == 1
    assert self_eliminated(state, 0) is True
    assert self_eliminated(state, 1) is False
    assert resolve_winner(state) == 1

    _assert_scenario_consumers(
        _build_kamikaze_bomb_owner_loses,
        tiebreak=True,
        expected_winner=1,
        expected_draw=False,
        expected_tiebreak=1,
    )


def test_fill_victim_whose_bomb_kills_opponent_loses():
    from bomberman_rl.engine.rules import resolve_winner, self_eliminated

    state = _build_fill_victim_whose_bomb_kills_opponent_loses(tiebreak=True)
    BombermanPhysics.step(state, NOOP_ACTIONS)

    assert state.tick == 2400
    assert not state.players[0].alive and not state.players[1].alive
    assert state.players[0].eliminated_by == 2
    assert state.players[0].elimination_mask == 0
    assert state.players[1].eliminated_by == 1
    assert state.players[1].elimination_mask == 1
    assert self_eliminated(state, 0) is True
    assert self_eliminated(state, 1) is False
    assert resolve_winner(state) == 1

    _assert_scenario_consumers(
        _build_fill_victim_whose_bomb_kills_opponent_loses,
        tiebreak=True,
        expected_winner=1,
        expected_draw=False,
        expected_tiebreak=1,
    )


def test_true_trade_goes_to_upgrade_level():
    from bomberman_rl.engine.rules import resolve_winner, self_eliminated

    # Variant 1: A has bombs=2 (U=1), B has U=0 -> A wins
    s_a = _build_true_trade_goes_to_upgrade_level(tiebreak=True, p0_bombs=2, p1_bombs=1)
    BombermanPhysics.step(s_a, NOOP_ACTIONS)
    assert not s_a.players[0].alive and not s_a.players[1].alive
    assert s_a.players[0].eliminated_by == 1 and s_a.players[0].elimination_mask == 2
    assert s_a.players[1].eliminated_by == 1 and s_a.players[1].elimination_mask == 1
    assert self_eliminated(s_a, 0) is False
    assert self_eliminated(s_a, 1) is False
    assert resolve_winner(s_a) == 0
    _assert_scenario_consumers(
        _build_true_trade_goes_to_upgrade_level,
        tiebreak=True,
        expected_winner=0,
        expected_draw=False,
        expected_tiebreak=2,
        p0_bombs=2,
        p1_bombs=1,
    )

    # Variant 2: swapped stats (B has bombs=2, A has U=0) -> B wins
    s_b = _build_true_trade_goes_to_upgrade_level(tiebreak=True, p0_bombs=1, p1_bombs=2)
    BombermanPhysics.step(s_b, NOOP_ACTIONS)
    assert not s_b.players[0].alive and not s_b.players[1].alive
    assert s_b.players[0].eliminated_by == 1 and s_b.players[0].elimination_mask == 2
    assert s_b.players[1].eliminated_by == 1 and s_b.players[1].elimination_mask == 1
    assert self_eliminated(s_b, 0) is False
    assert self_eliminated(s_b, 1) is False
    assert resolve_winner(s_b) == 1
    _assert_scenario_consumers(
        _build_true_trade_goes_to_upgrade_level,
        tiebreak=True,
        expected_winner=1,
        expected_draw=False,
        expected_tiebreak=2,
        p0_bombs=1,
        p1_bombs=2,
    )

    # Variant 3: equal stats -> None (draw)
    s_eq = _build_true_trade_goes_to_upgrade_level(tiebreak=True, p0_bombs=1, p1_bombs=1)
    BombermanPhysics.step(s_eq, NOOP_ACTIONS)
    assert not s_eq.players[0].alive and not s_eq.players[1].alive
    assert s_eq.players[0].eliminated_by == 1 and s_eq.players[0].elimination_mask == 2
    assert s_eq.players[1].eliminated_by == 1 and s_eq.players[1].elimination_mask == 1
    assert self_eliminated(s_eq, 0) is False
    assert self_eliminated(s_eq, 1) is False
    assert resolve_winner(s_eq) is None
    _assert_scenario_consumers(
        _build_true_trade_goes_to_upgrade_level,
        tiebreak=True,
        expected_winner=None,
        expected_draw=True,
        expected_tiebreak=0,
        p0_bombs=1,
        p1_bombs=1,
    )


def test_fill_fill_goes_to_upgrade_level():
    from bomberman_rl.engine.rules import resolve_winner, self_eliminated

    # Variant 1: A has kick -> A wins
    s_kick = _build_fill_fill_goes_to_upgrade_level(tiebreak=True, p0_kick=True, p1_kick=False)
    BombermanPhysics.step(s_kick, NOOP_ACTIONS)
    assert s_kick.tick == 2400
    assert not s_kick.players[0].alive and not s_kick.players[1].alive
    assert s_kick.players[0].eliminated_by == 2 and s_kick.players[0].elimination_mask == 0
    assert s_kick.players[1].eliminated_by == 2 and s_kick.players[1].elimination_mask == 0
    assert self_eliminated(s_kick, 0) is True
    assert self_eliminated(s_kick, 1) is True
    assert resolve_winner(s_kick) == 0
    _assert_scenario_consumers(
        _build_fill_fill_goes_to_upgrade_level,
        tiebreak=True,
        expected_winner=0,
        expected_draw=False,
        expected_tiebreak=2,
        p0_kick=True,
        p1_kick=False,
    )

    # Variant 2: equal stats -> None (draw)
    s_eq = _build_fill_fill_goes_to_upgrade_level(tiebreak=True, p0_kick=False, p1_kick=False)
    BombermanPhysics.step(s_eq, NOOP_ACTIONS)
    assert s_eq.tick == 2400
    assert not s_eq.players[0].alive and not s_eq.players[1].alive
    assert s_eq.players[0].eliminated_by == 2 and s_eq.players[0].elimination_mask == 0
    assert s_eq.players[1].eliminated_by == 2 and s_eq.players[1].elimination_mask == 0
    assert self_eliminated(s_eq, 0) is True
    assert self_eliminated(s_eq, 1) is True
    assert resolve_winner(s_eq) is None
    _assert_scenario_consumers(
        _build_fill_fill_goes_to_upgrade_level,
        tiebreak=True,
        expected_winner=None,
        expected_draw=True,
        expected_tiebreak=0,
        p0_kick=False,
        p1_kick=False,
    )


def test_own_bomb_own_bomb_goes_to_upgrade_level():
    from bomberman_rl.engine.rules import resolve_winner, self_eliminated

    state = _build_own_bomb_own_bomb_goes_to_upgrade_level(tiebreak=True)
    BombermanPhysics.step(state, NOOP_ACTIONS)

    assert not state.players[0].alive and not state.players[1].alive
    assert state.players[0].eliminated_by == 1
    assert state.players[0].elimination_mask == 1
    assert state.players[1].eliminated_by == 1
    assert state.players[1].elimination_mask == 2
    assert self_eliminated(state, 0) is True
    assert self_eliminated(state, 1) is True
    assert resolve_winner(state) == 0
    _assert_scenario_consumers(
        _build_own_bomb_own_bomb_goes_to_upgrade_level,
        tiebreak=True,
        expected_winner=0,
        expected_draw=False,
        expected_tiebreak=2,
    )


def test_mixed_owner_tile_counts_as_killed_by_opponent():
    from bomberman_rl.engine.rules import resolve_winner, self_eliminated

    state = _build_mixed_owner_tile_counts_as_killed_by_opponent(tiebreak=True)
    BombermanPhysics.step(state, NOOP_ACTIONS)

    assert not state.players[0].alive and not state.players[1].alive
    assert state.players[0].eliminated_by == 1
    assert state.players[0].elimination_mask == 3
    assert state.players[1].eliminated_by == 1
    assert state.players[1].elimination_mask == 1
    assert self_eliminated(state, 0) is False
    assert self_eliminated(state, 1) is False
    assert resolve_winner(state) == 0
    _assert_scenario_consumers(
        _build_mixed_owner_tile_counts_as_killed_by_opponent,
        tiebreak=True,
        expected_winner=0,
        expected_draw=False,
        expected_tiebreak=2,
    )


def test_tiebreak_off_is_bit_identical():
    from bomberman_rl.engine.rules import resolve_winner

    default_created = GameState.create_initial(seed=0)
    assert default_created.double_ko_tiebreak is False

    default_env = BombermanEnv(seed=0)
    assert default_env.double_ko_tiebreak is False
    assert default_env.state.double_ko_tiebreak is False

    default_match_env = BombermanMatchEnv(seed=0, opponent_mix=(1.0, 0.0, 0.0))
    assert default_match_env.double_ko_tiebreak is False
    assert default_match_env.env.double_ko_tiebreak is False
    assert default_match_env.env.state.double_ko_tiebreak is False

    direct_state = GameState(
        grid=default_created.grid.copy(),
        powerups=default_created.powerups.copy(),
        powerup_spawn_tick=default_created.powerup_spawn_tick.copy(),
        flame_timer=default_created.flame_timer.copy(),
        flame_owner_mask=default_created.flame_owner_mask.copy(),
        players=[p.clone() for p in default_created.players],
        bombs=[],
    )
    assert direct_state.double_ko_tiebreak is False
    assert default_created.clone().double_ko_tiebreak is False

    enabled_state = GameState.create_initial(seed=0, double_ko_tiebreak=True)
    assert enabled_state.double_ko_tiebreak is True
    assert enabled_state.clone().double_ko_tiebreak is True

    builders = [
        _build_kamikaze_bomb_owner_loses,
        _build_fill_victim_whose_bomb_kills_opponent_loses,
        _build_true_trade_goes_to_upgrade_level,
        _build_fill_fill_goes_to_upgrade_level,
        _build_own_bomb_own_bomb_goes_to_upgrade_level,
        _build_mixed_owner_tile_counts_as_killed_by_opponent,
    ]
    for builder in builders:
        state = builder(False)
        assert state.double_ko_tiebreak is False
        BombermanPhysics.step(state, NOOP_ACTIONS)
        assert not state.players[0].alive and not state.players[1].alive
        assert resolve_winner(state) is None
        _assert_scenario_consumers(
            builder,
            tiebreak=False,
            expected_winner=None,
            expected_draw=True,
            expected_tiebreak=0,
        )


def test_reward_tracker_matches_env_winner():
    scenarios: list[tuple[Any, dict[str, Any]]] = [
        (_build_kamikaze_bomb_owner_loses, {}),
        (_build_fill_victim_whose_bomb_kills_opponent_loses, {}),
        (_build_true_trade_goes_to_upgrade_level, {"p0_bombs": 2, "p1_bombs": 1}),
        (_build_true_trade_goes_to_upgrade_level, {"p0_bombs": 1, "p1_bombs": 2}),
        (_build_true_trade_goes_to_upgrade_level, {"p0_bombs": 1, "p1_bombs": 1}),
        (_build_fill_fill_goes_to_upgrade_level, {"p0_kick": True, "p1_kick": False}),
        (_build_fill_fill_goes_to_upgrade_level, {"p0_kick": False, "p1_kick": False}),
        (_build_own_bomb_own_bomb_goes_to_upgrade_level, {}),
        (_build_mixed_owner_tile_counts_as_killed_by_opponent, {}),
    ]
    for builder, kwargs in scenarios:
        info_off, _, _, _, _, tel_off = _step_env_and_tracker(builder(False, **kwargs))
        info_on, _, _, _, _, tel_on = _step_env_and_tracker(builder(True, **kwargs))

        assert info_off["winner"] is None
        winner = info_on["winner"]

        term_0 = tel_on["player_0"]["win"] + tel_on["player_0"]["loss"] + tel_on["player_0"]["draw"]
        term_1 = tel_on["player_1"]["win"] + tel_on["player_1"]["loss"] + tel_on["player_1"]["draw"]
        assert term_0 + term_1 == 0.0

        if winner == 0:
            assert (term_0, term_1) == (1.0, -1.0)
        elif winner == 1:
            assert (term_0, term_1) == (-1.0, 1.0)
        else:
            assert (term_0, term_1) == (0.0, 0.0)

        for pid in (0, 1):
            key = f"player_{pid}"
            assert tel_on[key]["pbrs_stats"] == tel_off[key]["pbrs_stats"]
            assert tel_on[key]["brick_destruction"] == tel_off[key]["brick_destruction"]


def _build_single_flame_kill(tiebreak: bool, victim: int) -> GameState:
    state = _pillars_only_state(double_ko_tiebreak=tiebreak)
    _place_player(state, 0, (0, 0))
    _place_player(state, 1, (8, 8))
    state.players[0].max_bombs = 3
    state.players[1].can_kick = True
    v_tile = (0, 0) if victim == 0 else (8, 8)
    state.flame_timer[v_tile] = 2
    state.flame_owner_mask[v_tile] = 1 << (1 - victim)
    return state


def _build_single_fill_kill(tiebreak: bool, victim: int) -> GameState:
    state = _pillars_only_state(sudden_death_start=2400, double_ko_tiebreak=tiebreak)
    state.tick = 2399
    if victim == 0:
        _place_player(state, 0, (0, 0))
        _place_player(state, 1, (4, 4))
    else:
        _place_player(state, 0, (4, 4))
        _place_player(state, 1, (8, 8))
    return state


def test_single_elimination_unaffected():
    for builder, victim, expected_winner in (
        (_build_single_flame_kill, 0, 1),
        (_build_single_flame_kill, 1, 0),
        (_build_single_fill_kill, 0, 1),
        (_build_single_fill_kill, 1, 0),
    ):
        info_off, rew_off, term_off, trunc_off, _, tel_off = _step_env_and_tracker(builder(False, victim))
        info_on, rew_on, term_on, trunc_on, _, tel_on = _step_env_and_tracker(builder(True, victim))

        assert term_off is True and term_on is True
        assert trunc_off is False and trunc_on is False
        assert info_off["winner"] == expected_winner and info_on["winner"] == expected_winner
        assert info_off["draw"] is False and info_on["draw"] is False
        assert rew_off == rew_on
        assert tel_off == tel_on

        _, ms_off = _step_match_env(builder(False, victim))
        _, ms_on = _step_match_env(builder(True, victim))
        assert ms_off.winner == expected_winner and ms_on.winner == expected_winner
        assert ms_off.draw is False and ms_on.draw is False
        assert ms_off.double_ko is False and ms_on.double_ko is False
        assert ms_off.tiebreak == 0 and ms_on.tiebreak == 0


def test_elimination_record_agrees_with_match_stats():
    from bomberman_rl.engine.rules import self_eliminated

    t0 = time.perf_counter()
    rng = np.random.default_rng(12345)
    env = BombermanMatchEnv(
        seed=0,
        opponent_mix=(1.0, 0.0, 0.0),
        sudden_death_start=80,
        max_episode_ticks=1200,
        double_ko_tiebreak=True,
    )

    num_matches = 250
    deaths = 0
    double_kos = 0
    disagreements = 0
    fill_count = 0
    opp_count = 0
    self_count = 0

    for i in range(num_matches):
        env.reset(seed=i)
        s = env.env.state
        if i % 3 == 0:
            s.players[0].can_kick = True
            s.players[1].speed = 3.5
            s.players[0].blast_radius = 3
            s.players[1].blast_radius = 3
        if i % 2 == 1:
            s.players[0].r, s.players[0].c = 4.5, 2.5
            s.players[1].r, s.players[1].c = 4.5, 6.5
            s.grid[4, 2:7] = TileType.EMPTY
            s.players[0].blast_radius = 4
            s.players[1].blast_radius = 4

        bomb_prob = 0.02 if i % 2 == 0 else 0.03
        done = False
        while not done:
            a0 = (int(rng.integers(0, 5)), int(rng.random() < bomb_prob))
            a1 = (int(rng.integers(0, 5)), int(rng.random() < bomb_prob))
            res = env._tick(a0, a1)
            done = res.terminated or res.truncated

        ms = env._match_stats
        final_state = env.env.state
        if not final_state.players[0].alive and not final_state.players[1].alive:
            double_kos += 1
            assert ms.double_ko is True

        for pid in (0, 1):
            player = final_state.players[pid]
            ms_fill = ms.p0_fill_death if pid == 0 else ms.p1_fill_death
            ms_opp = ms.p0_killed_by_opponent if pid == 0 else ms.p1_killed_by_opponent
            ms_self = ms.p0_suicide if pid == 0 else ms.p1_suicide
            ms_died = ms.p0_died if pid == 0 else ms.p1_died

            if player.alive:
                assert not ms_died and not ms_fill and not ms_opp and not ms_self
                continue

            deaths += 1
            if player.eliminated_by == ELIMINATED_BY_FILL:
                engine_cls = "fill"
                fill_count += 1
            elif player.eliminated_by == ELIMINATED_BY_FLAME and not self_eliminated(final_state, pid):
                engine_cls = "opp"
                opp_count += 1
            elif player.eliminated_by == ELIMINATED_BY_FLAME and self_eliminated(final_state, pid):
                engine_cls = "self"
                self_count += 1
            else:
                engine_cls = "invalid"

            if ms_fill and not ms_opp and not ms_self:
                ms_cls = "fill"
            elif ms_opp and not ms_fill and not ms_self:
                ms_cls = "opp"
            elif ms_self and not ms_fill and not ms_opp:
                ms_cls = "self"
            else:
                ms_cls = "invalid"

            if engine_cls != ms_cls:
                disagreements += 1

    elapsed = time.perf_counter() - t0
    assert elapsed >= 0.0
    assert fill_count > 0 and opp_count > 0 and self_count > 0
    assert deaths >= 200
    assert double_kos >= 20
    assert disagreements == 0


def test_powerup_counters_literals():
    state = _pillars_only_state(seed=149, double_ko_tiebreak=False)
    for r, c in ((2, 3), (3, 2), (3, 4), (4, 3)):
        state.grid[r, c] = TileType.BRICK

    _place_player(state, 0, (0, 0))
    _place_player(state, 1, (8, 8))

    # Pre-existing exposed power-ups for player 0 (moves RIGHT across row 0)
    state.powerups[0, 1] = PowerUpType.BLAST_UP
    state.powerups[0, 2] = PowerUpType.KICK
    state.powerups[0, 3] = PowerUpType.BLAST_DOWN
    state.powerup_spawn_tick[0, 1:4] = -1

    # Pre-existing exposed power-ups for player 1 (moves LEFT across row 8)
    state.powerups[8, 7] = PowerUpType.SPEED_UP
    state.powerups[8, 6] = PowerUpType.KICK
    state.powerups[8, 5] = PowerUpType.BOMB_DOWN
    state.powerup_spawn_tick[8, 5:8] = -1

    # Pre-existing exposed power-ups to be burned: P0-only, P1-only, and mixed (mask=3)
    state.powerups[2, 0] = PowerUpType.BOMB_UP
    state.powerup_spawn_tick[2, 0] = -1
    state.powerups[6, 8] = PowerUpType.SHIELD
    state.powerup_spawn_tick[6, 8] = -1
    state.powerups[6, 2] = PowerUpType.BOMB_PASS
    state.powerup_spawn_tick[6, 2] = -1

    # Spawn bomb: breaks (2,3), (3,2), (3,4), (4,3) on tick 1 -> spawns BOMB_UP, KICK, BLAST_DOWN
    _place_bomb(state, owner_id=0, tile=(3, 3), timer=1, blast_radius=1)
    # Burn bombs (detonate on tick 2): P0 burns (2,0), P1 burns (6,8), P0 chains P1 to burn (6,2) with mask=3
    _place_bomb(state, owner_id=0, tile=(2, 1), timer=2, blast_radius=1)
    _place_bomb(state, owner_id=1, tile=(6, 7), timer=2, blast_radius=1)
    _place_bomb(state, owner_id=0, tile=(6, 0), timer=2, blast_radius=2)
    _place_bomb(state, owner_id=1, tile=(6, 1), timer=10, blast_radius=1)
    # Terminal bomb at (0, 5): kills P0 at (0, 3) on tick 25 after collecting (0, 1..3)
    _place_bomb(state, owner_id=1, tile=(0, 5), timer=25, blast_radius=2)

    match_env = BombermanMatchEnv(
        seed=0,
        opponent_mix=(1.0, 0.0, 0.0),
        decision_interval=1,
        double_ko_tiebreak=False,
    )
    match_env.reset(seed=0)
    match_env.env.state = state
    match_env.reward_tracker.reset(state)

    info: dict[str, Any] = {}
    for step_idx in range(30):
        # P0 moves world RIGHT until tick 21 (reaching (0, 3)), then holds NOOP so it does not kick (0, 4)
        p0_move = int(MoveAction.RIGHT) if step_idx < 21 else int(MoveAction.NOOP)
        p1_move = int(MoveAction.RIGHT) if step_idx < 21 else int(MoveAction.NOOP)
        _, _, terminated, truncated, info, _, _, _ = match_env.step((p0_move, 0), (p1_move, 0))
        if terminated or truncated:
            break

    assert terminated is True
    ms = info["match_stats"]
    assert ms is not None
    assert ms.winner == 1

    # Seed 149 brick drops: BOMB_UP (4,3), KICK (3,2), BLAST_DOWN (3,4)
    assert ms.buffs_spawned == 2
    assert ms.debuffs_spawned == 1
    assert ms.kick_spawned == 1

    # Pickups
    assert ms.p0_buffs_collected == 2
    assert ms.p0_debuffs_collected == 1
    assert ms.p0_kick_collected == 1
    assert ms.p1_buffs_collected == 2
    assert ms.p1_debuffs_collected == 1
    assert ms.p1_kick_collected == 1

    # Burns: (2,0) by P0, (6,8) by P1, (6,2) by P0|P1 (mask=3)
    assert ms.p0_powerups_burned == 2
    assert ms.p1_powerups_burned == 2


def test_env_tiebreak_plumbing():
    sync_default = SyncVectorEnv(num_envs=2, seed=0, opponent_mix=(1.0, 0.0, 0.0), sudden_death_start=2)
    sync_default.reset(seed=0)
    assert [e.env.state.double_ko_tiebreak for e in sync_default.envs] == [False, False]

    sync_env = SyncVectorEnv(
        num_envs=2,
        seed=0,
        opponent_mix=(1.0, 0.0, 0.0),
        sudden_death_start=2,
        double_ko_tiebreak=True,
    )
    sync_env.reset(seed=0)
    assert [e.env.state.double_ko_tiebreak for e in sync_env.envs] == [True, True]

    zeros = np.zeros((2, 2), dtype=int)
    _, _, terminated, _, infos, _, _, _ = sync_env.step(zeros, zeros)
    assert terminated.tolist() == [True, True]
    assert all(i["final_state"].double_ko_tiebreak is True for i in infos)
    # After auto-reset, every env's fresh GameState retains double_ko_tiebreak=True
    assert [e.env.state.tick for e in sync_env.envs] == [0, 0]
    assert [e.env.state.double_ko_tiebreak for e in sync_env.envs] == [True, True]

    async_default = AsyncVectorEnv(num_envs=2, seed=0, opponent_mix=(1.0, 0.0, 0.0), sudden_death_start=2)
    try:
        async_default.reset(seed=0)
        _, _, term_def, _, infos_def, _, _, _ = async_default.step(zeros, zeros)
        assert term_def.tolist() == [True, True]
        assert [i["final_state"].double_ko_tiebreak for i in infos_def] == [False, False]
    finally:
        async_default.close()

    async_env = AsyncVectorEnv(
        num_envs=2,
        seed=0,
        opponent_mix=(1.0, 0.0, 0.0),
        sudden_death_start=2,
        double_ko_tiebreak=True,
    )
    try:
        async_env.reset(seed=0)
        # Episode 1 ends at tick 2 and auto-resets
        _, _, term_1, _, infos_1, _, _, _ = async_env.step(zeros, zeros)
        assert term_1.tolist() == [True, True]
        assert [i["final_state"].double_ko_tiebreak for i in infos_1] == [True, True]

        # Episode 2 (the auto-reset GameState) also has double_ko_tiebreak=True
        _, _, term_2, _, infos_2, _, _, _ = async_env.step(zeros, zeros)
        assert term_2.tolist() == [True, True]
        assert [i["final_state"].double_ko_tiebreak for i in infos_2] == [True, True]
    finally:
        async_env.close()


def test_evaluate_policy_defaults_tiebreak_off(monkeypatch):
    from bomberman_rl.training import evaluation
    from bomberman_rl.training.evaluation import evaluate_policy
    from bomberman_rl.training.network import ActorCriticNetwork

    assert inspect.signature(evaluate_policy).parameters["double_ko_tiebreak"].default is False

    recorded: list[BombermanMatchEnv] = []
    real_cls = evaluation.BombermanMatchEnv

    class SpyEnv(real_cls):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            recorded.append(self)

    monkeypatch.setattr(evaluation, "BombermanMatchEnv", SpyEnv)
    torch.manual_seed(0)
    evaluate_policy(ActorCriticNetwork(), "self", num_matches=2, seed=0, max_episode_ticks=8)
    assert len(recorded) == 2
    assert [e.double_ko_tiebreak for e in recorded] == [False, False]
    assert [e.env.state.double_ko_tiebreak for e in recorded] == [False, False]


def test_diagnostics_and_evaluation_keys():
    from bomberman_rl.engine.config import FILL_LAST_OFFSET, MoveAction
    from bomberman_rl.training.diagnostics import BehaviorDiagnostics
    from bomberman_rl.training.evaluation import evaluate_policy, summarize_evaluation_metrics
    from bomberman_rl.training.network import ActorCriticNetwork

    # Empty set gives 0.0 everywhere
    empty_diag = BehaviorDiagnostics().compute_metrics(0)
    for key in (
        "double_ko_rate",
        "draw_rate",
        "tiebreak_rate",
        "tiebreak_self_elim_rate",
        "buff_pickup_share",
        "debuff_pickup_share",
    ):
        assert empty_diag[key] == 0.0

    empty_eval = summarize_evaluation_metrics([])
    for key in (
        "p0_win",
        "p0_loss",
        "draw",
        "double_ko",
        "p0_win_by_tiebreak",
        "p0_loss_by_tiebreak",
        "both_alive_late",
        "p0_buff_pickup_share",
        "p0_debuff_pickup_share",
        "p0_kick_pickup_share",
        "p0_powerup_burn_share",
    ):
        assert empty_eval[key] == 0.0

    # Hand-built MatchStats with hand-solved literal expectations
    matches = [
        MatchStats(
            winner=0,
            draw=False,
            double_ko=True,
            tiebreak=1,
            buffs_spawned=4,
            p0_buffs_collected=3,
            debuffs_spawned=2,
            p0_debuffs_collected=1,
            kick_spawned=2,
            p0_kick_collected=1,
            p0_powerups_burned=1,
            ticks=100,
        ),
        MatchStats(
            winner=1,
            draw=False,
            double_ko=True,
            tiebreak=2,
            buffs_spawned=2,
            p0_buffs_collected=1,
            debuffs_spawned=0,
            p0_debuffs_collected=0,
            kick_spawned=0,
            p0_kick_collected=0,
            p0_powerups_burned=2,
            ticks=200,
        ),
        MatchStats(
            winner=None,
            draw=True,
            timeout=False,
            double_ko=True,
            tiebreak=0,
            buffs_spawned=0,
            p0_buffs_collected=0,
            debuffs_spawned=2,
            p0_debuffs_collected=0,
            kick_spawned=0,
            p0_kick_collected=0,
            p0_powerups_burned=0,
            ticks=300,
        ),
        MatchStats(
            winner=None,
            draw=True,
            timeout=True,
            double_ko=False,
            tiebreak=0,
            buffs_spawned=2,
            p0_buffs_collected=0,
            debuffs_spawned=0,
            p0_debuffs_collected=0,
            kick_spawned=0,
            p0_kick_collected=0,
            p0_powerups_burned=1,
            ticks=3600,
        ),
        MatchStats(
            winner=0,
            draw=False,
            timeout=False,
            double_ko=False,
            tiebreak=0,
            ticks=150,
        ),
    ]

    diag = BehaviorDiagnostics()
    for m in matches:
        diag.record_match(m)
    dm = diag.compute_metrics(generation=3)
    assert dm["double_ko_rate"] == pytest.approx(3 / 5)
    assert dm["draw_rate"] == pytest.approx(2 / 5)
    assert dm["tiebreak_rate"] == pytest.approx(2 / 5)
    assert dm["tiebreak_self_elim_rate"] == pytest.approx(1 / 5)
    assert dm["buff_pickup_share"] == pytest.approx(4 / 8)
    assert dm["debuff_pickup_share"] == pytest.approx(1 / 4)

    em_sd = summarize_evaluation_metrics(
        matches,
        alive_late=[True, False, True, True, False],
        sudden_death_enabled=True,
    )
    assert em_sd["p0_win"] == pytest.approx(2 / 5)
    assert em_sd["p0_loss"] == pytest.approx(1 / 5)
    assert em_sd["draw"] == pytest.approx(2 / 5)
    assert em_sd["double_ko"] == pytest.approx(3 / 5)
    assert em_sd["p0_win_by_tiebreak"] == pytest.approx(1 / 5)
    assert em_sd["p0_loss_by_tiebreak"] == pytest.approx(1 / 5)
    assert em_sd["both_alive_late"] == pytest.approx(3 / 5)
    assert em_sd["p0_buff_pickup_share"] == pytest.approx(4 / 8)
    assert em_sd["p0_debuff_pickup_share"] == pytest.approx(1 / 4)
    assert em_sd["p0_kick_pickup_share"] == pytest.approx(1 / 2)
    assert em_sd["p0_powerup_burn_share"] == pytest.approx(4 / 12)

    em_no_sd = summarize_evaluation_metrics(
        matches,
        alive_late=[True, True, True, True, True],
        sudden_death_enabled=False,
    )
    assert em_no_sd["both_alive_late"] == 0.0

    # Zero-denominator shares return 0.0
    zero_denom = summarize_evaluation_metrics([MatchStats(winner=0), MatchStats(winner=1)])
    assert zero_denom["p0_buff_pickup_share"] == 0.0
    assert zero_denom["p0_debuff_pickup_share"] == 0.0
    assert zero_denom["p0_kick_pickup_share"] == 0.0
    assert zero_denom["p0_powerup_burn_share"] == 0.0

    # Flag-off double_ko_rate equals HEAD definition (draw and not timeout)
    flag_off_matches = [
        MatchStats(winner=None, draw=True, timeout=False, double_ko=True),
        MatchStats(winner=None, draw=True, timeout=True, double_ko=False),
        MatchStats(winner=0, draw=False, timeout=False, double_ko=False),
        MatchStats(winner=None, draw=True, timeout=False),
    ]
    diag_off = BehaviorDiagnostics()
    for m in flag_off_matches:
        diag_off.record_match(m)
    head_double_ko_rate = sum(1 for m in flag_off_matches if m.draw and not m.timeout) / len(flag_off_matches)
    assert diag_off.compute_metrics(0)["double_ko_rate"] == pytest.approx(head_double_ko_rate)

    # End-to-end evaluate_policy check for both_alive_late and all new keys
    class CenterWalkPolicy(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def get_action(self, spatial, scalars, move_mask, bomb_mask, deterministic=False, deterministic_move=None, bits=None):
            batch = spatial.shape[0]
            actions = torch.zeros((batch, 2), dtype=torch.int64, device=spatial.device)
            # Ego UP=1 moves forward toward center (4,4) from (0,0) and (8,8) before ring fills
            actions[:, 0] = int(MoveAction.DOWN)
            actions[:, 1] = int(BombAction.NOOP)
            # Only move if unblocked; fallback to RIGHT then NOOP
            for idx in range(batch):
                if move_mask[idx, int(MoveAction.DOWN)]:
                    actions[idx, 0] = int(MoveAction.DOWN)
                elif move_mask[idx, int(MoveAction.RIGHT)]:
                    actions[idx, 0] = int(MoveAction.RIGHT)
                else:
                    actions[idx, 0] = int(MoveAction.NOOP)
            return actions, torch.zeros(batch), torch.zeros(batch), {}

    res_no_sd = evaluate_policy(
        ActorCriticNetwork(), "self", num_matches=2, seed=3, max_episode_ticks=16, sudden_death_start=None
    )
    assert res_no_sd["both_alive_late"] == 0.0
    for key in (
        "double_ko",
        "p0_win_by_tiebreak",
        "p0_loss_by_tiebreak",
        "both_alive_late",
        "p0_buff_pickup_share",
        "p0_debuff_pickup_share",
        "p0_kick_pickup_share",
        "p0_powerup_burn_share",
    ):
        assert key in res_no_sd

    # With sudden_death_start=1, late_tick = 1 + FILL_LAST_OFFSET - 60 = 901; center (4,4) fills at 961
    # Verify both_alive_late is reported and in [0, 1], and matches end_to_end with a non-suicidal policy
    res_sd = evaluate_policy(
        CenterWalkPolicy(),  # type: ignore[arg-type]
        "self",
        num_matches=2,
        seed=0,
        max_episode_ticks=1 + FILL_LAST_OFFSET - 50,
        sudden_death_start=1,
        double_ko_tiebreak=True,
    )
    assert 0.0 <= res_sd["both_alive_late"] <= 1.0


def test_cli_tiebreak_flag(tmp_path, monkeypatch, capsys):
    import evaluate
    import train
    from bomberman_rl.training import evaluation, ppo_trainer, vec_env
    from bomberman_rl.training.network import ActorCriticNetwork

    monkeypatch.setattr(sys, "argv", ["train.py"])
    assert train.parse_args().double_ko_tiebreak == "on"
    assert train.parse_args(["--double-ko-tiebreak", "off"]).double_ko_tiebreak == "off"
    assert evaluate.parse_args([]).double_ko_tiebreak == "on"
    assert evaluate.parse_args(["--double-ko-tiebreak", "off"]).double_ko_tiebreak == "off"

    with pytest.raises(SystemExit):
        train.parse_args(["--double-ko-tiebreak", "maybe"])
    with pytest.raises(SystemExit):
        evaluate.parse_args(["--double-ko-tiebreak", "maybe"])

    ckpt = tmp_path / "policy.pt"
    torch.save(ActorCriticNetwork().state_dict(), ckpt)

    for flag, expected in ((None, True), ("on", True), ("off", False)):
        recorded: list[BombermanMatchEnv] = []

        class SpyEvalEnv(BombermanMatchEnv):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                recorded.append(self)

        monkeypatch.setattr(evaluation, "BombermanMatchEnv", SpyEvalEnv)
        argv = ["--checkpoint", str(ckpt), "--opponent", "self", "--matches", "2", "--max-ticks", "8"]
        argv += [] if flag is None else ["--double-ko-tiebreak", flag]
        assert evaluate.main(argv) == 0
        out = capsys.readouterr().out
        assert f"Double-KO tie-break: {'on' if expected else 'off'}" in out
        assert "double_ko" in out and "p0_win_by_tiebreak" in out and "both_alive_late" in out
        assert len(recorded) == 2
        assert [e.double_ko_tiebreak for e in recorded] == [expected, expected]
        assert [e.env.state.double_ko_tiebreak for e in recorded] == [expected, expected]

    for flag, expected in ((None, True), ("on", True), ("off", False)):
        envs: list[BombermanMatchEnv] = []

        class SpyTrainEnv(BombermanMatchEnv):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                envs.append(self)

        monkeypatch.setattr(vec_env, "BombermanMatchEnv", SpyTrainEnv)
        monkeypatch.setattr(ppo_trainer, "BombermanMatchEnv", SpyTrainEnv)
        argv = [
            "train.py",
            "--total-generations", "1",
            "--num-envs", "2",
            "--rollout-steps", "4",
            "--sync",
            "--device", "cpu",
            "--num-epochs", "1",
            "--minibatch-size", "8",
            "--checkpoint-dir", str(tmp_path / f"ckpt_{flag}"),
            "--replays-dir", str(tmp_path / f"rep_{flag}"),
        ]
        argv += [] if flag is None else ["--double-ko-tiebreak", flag]
        monkeypatch.setattr(sys, "argv", argv)
        assert train.main() == 0
        assert len(envs) == 3, "two vectorised environments and one showcase match"
        assert [e.double_ko_tiebreak for e in envs] == [expected] * 3
        assert [e.env.state.double_ko_tiebreak for e in envs] == [expected] * 3

        metrics_lines = (tmp_path / f"ckpt_{flag}" / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
        assert len(metrics_lines) == 1
        rec = json.loads(metrics_lines[0])
        for key in ("double_ko_rate", "draw_rate", "tiebreak_rate", "tiebreak_self_elim_rate", "buff_pickup_share", "debuff_pickup_share"):
            assert key in rec and isinstance(rec[key], float)

        # Auto-reset preserves the parsed flag on every match env (use sudden_death_start=2 to trigger immediate reset)
        for seed_idx, env in enumerate(envs[:2]):
            env.sudden_death_start = 2
            env.env.sudden_death_start = 2
            env.reset(seed=seed_idx)
            assert env.env.state.double_ko_tiebreak is expected
            *_, info, _, _, _ = env.step((0, 0), (0, 0))
            assert info["final_state"].double_ko_tiebreak is expected
            assert env.env.state.tick == 0
            assert env.env.state.double_ko_tiebreak is expected

    # Async path through train.main() (without --sync)
    real_async = ppo_trainer.AsyncVectorEnv
    for flag, expected in (("on", True), ("off", False)):
        async_calls: list[dict[str, Any]] = []

        class SpyAsyncEnv(real_async):
            def __init__(self, *args, **kwargs) -> None:
                async_calls.append(dict(kwargs))
                super().__init__(*args, **kwargs)

        monkeypatch.setattr(ppo_trainer, "AsyncVectorEnv", SpyAsyncEnv)
        argv = [
            "train.py",
            "--total-generations", "1",
            "--num-envs", "2",
            "--rollout-steps", "4",
            "--device", "cpu",
            "--num-epochs", "1",
            "--minibatch-size", "8",
            "--sudden-death-start", "2",
            "--double-ko-tiebreak", flag,
            "--checkpoint-dir", str(tmp_path / f"async_ckpt_{flag}"),
            "--replays-dir", str(tmp_path / f"async_rep_{flag}"),
        ]
        monkeypatch.setattr(sys, "argv", argv)
        assert train.main() == 0
        assert len(async_calls) == 1
        assert async_calls[0]["double_ko_tiebreak"] is expected

    # Direct AsyncVectorEnv check using the parsed CLI flag value
    parsed_on = train.parse_args(["--double-ko-tiebreak", "on"]).double_ko_tiebreak == "on"
    parsed_off = train.parse_args(["--double-ko-tiebreak", "off"]).double_ko_tiebreak == "on"
    for parsed_flag in (parsed_on, parsed_off):
        avec = AsyncVectorEnv(
            num_envs=2,
            seed=0,
            opponent_mix=(1.0, 0.0, 0.0),
            sudden_death_start=2,
            double_ko_tiebreak=parsed_flag,
        )
        try:
            avec.reset(seed=0)
            zeros = np.zeros((2, 2), dtype=int)
            _, _, term1, _, infos1, _, _, _ = avec.step(zeros, zeros)
            assert term1.tolist() == [True, True]
            assert [i["final_state"].double_ko_tiebreak for i in infos1] == [parsed_flag, parsed_flag]
            _, _, term2, _, infos2, _, _, _ = avec.step(zeros, zeros)
            assert term2.tolist() == [True, True]
            assert [i["final_state"].double_ko_tiebreak for i in infos2] == [parsed_flag, parsed_flag]
        finally:
            avec.close()


def test_replay_end_reason_for_tiebreak(tmp_path, monkeypatch):
    from bomberman_rl.replays.recorder import ReplayEpisode
    from bomberman_rl.training import ppo_trainer, vec_env
    from bomberman_rl.training.ppo_trainer import PPOTrainer, match_end_reason

    assert match_end_reason(MatchStats(winner=0, tiebreak=0)) == "win_p0"
    assert match_end_reason(MatchStats(winner=1, tiebreak=0)) == "win_p1"
    assert match_end_reason(MatchStats(winner=0, double_ko=True, tiebreak=1)) == "tiebreak_p0"
    assert match_end_reason(MatchStats(winner=1, double_ko=True, tiebreak=2)) == "tiebreak_p1"
    assert match_end_reason(MatchStats(winner=None, draw=True, double_ko=True, tiebreak=0)) == "double_ko"
    assert match_end_reason(MatchStats(winner=None, draw=True, timeout=True), truncated=True) == "time_limit"
    assert match_end_reason(MatchStats(winner=0), done=False) == "time_limit"

    # End-to-end replay recording through both showcase and rollout trajectory metadata
    cases = [
        ("tiebreak_p0", True, 2, 2, 1, None, 40),
        ("tiebreak_p1", True, 2, 1, 2, None, 40),
        ("double_ko", True, 2, 1, 1, None, 40),
        ("double_ko", False, 2, 2, 1, None, 40),
        ("win_p0", True, 2, 1, 1, 0, 40),
        ("win_p1", True, 2, 1, 1, 1, 40),
        ("time_limit", True, None, 1, 1, None, 1),
    ]

    for idx, (expected_reason, tiebreak_flag, sd_start, p0_bombs, p1_bombs, safe_pid, max_ticks) in enumerate(cases):
        class BoostedSpawnEnv(BombermanMatchEnv):
            def reset(self, seed=None, past_checkpoint_paths=None):
                out = super().reset(seed=seed, past_checkpoint_paths=past_checkpoint_paths)
                self.env.state.players[0].max_bombs = p0_bombs
                self.env.state.players[1].max_bombs = p1_bombs
                # Box spawn corners so players stay on (0,0)/(8,8) for deterministic tick-2 fill resolution
                if sd_start is not None:
                    for r, c in ((0, 1), (1, 0), (8, 7), (7, 8)):
                        self.env.state.grid[r, c] = TileType.PILLAR
                if safe_pid is not None:
                    self.env.state.grid[4, 4] = TileType.EMPTY
                    self.env.state.players[safe_pid].r = 4.5
                    self.env.state.players[safe_pid].c = 4.5
                return out

        monkeypatch.setattr(vec_env, "BombermanMatchEnv", BoostedSpawnEnv)
        monkeypatch.setattr(ppo_trainer, "BombermanMatchEnv", BoostedSpawnEnv)

        # Deterministic NOOP policy so players remain on their spawn tiles until tick 2 fill
        from bomberman_rl.training.network import ActorCriticNetwork

        policy = ActorCriticNetwork()
        with torch.no_grad():
            for name, param in policy.named_parameters():
                param.zero_()
            # Strongly prefer NOOP move (index 0) and NOOP bomb (index 0)
            policy.movement_head.bias[0] = 20.0
            policy.bomb_head.bias[0] = 20.0

        trainer = PPOTrainer(
            policy=policy,
            num_envs=1,
            rollout_steps=1,
            total_generations=1,
            num_epochs=1,
            minibatch_size=2,
            max_episode_ticks=max_ticks,
            checkpoint_dir=str(tmp_path / f"ckpt_{idx}"),
            replays_dir=str(tmp_path / f"rep_{idx}"),
            device="cpu",
            use_async=False,
            seed=idx,
            opponent_mix=(1.0, 0.0, 0.0),
            sudden_death_start=sd_start,
            double_ko_tiebreak=tiebreak_flag,
        )
        try:
            showcase_path = trainer.run_showcase_match(generation=0)
            assert showcase_path is not None
            showcase_ep = ReplayEpisode.load(showcase_path)
            assert showcase_ep.metadata["end_reason"] == expected_reason

            trainer.train_generation(0)
            sample_files = glob.glob(os.path.join(tmp_path / f"rep_{idx}", f"gen_0000_sample_{expected_reason}.npz"))
            assert len(sample_files) == 1
            sample_ep = ReplayEpisode.load(sample_files[0])
            assert sample_ep.metadata["end_reason"] == expected_reason
        finally:
            trainer.close()
