"""Threat analysis and kill-opportunity predicates for Bomberman 1v1."""

from __future__ import annotations

import copy
from typing import Any
import numpy as np

from bomberman_rl.engine.config import (
    BOMB_TIMER,
    GRID_SIZE,
    BombAction,
)
from bomberman_rl.engine.state import GameState, BombState
from bomberman_rl.engine.physics import BombermanPhysics
from bomberman_rl.rl.observation import compute_danger_map
from bomberman_rl.rl.action_filter import (
    SafetyActionFilter,
    commitment_rows,
    has_pending_threat,
    prune_committed_fatal_actions,
)

DEFAULT_K: int = 8


def seat_doomed(
    state: GameState,
    seat: int,
    action_filter: SafetyActionFilter,
    danger: np.ndarray | None = None,
    k: int = DEFAULT_K,
    rows: list[list[int]] | None = None,
    base_masks: dict[str, np.ndarray] | None = None,
) -> bool:
    """Return whether seat is doomed (every legal action fatal under inert-opponent model)."""
    player = state.players[seat]
    if not player.alive:
        return False
    if danger is None:
        danger = compute_danger_map(state)
    if base_masks is None:
        base_masks = action_filter.get_action_mask(state, seat, ego_perspective=True, danger_map=danger)
    if rows is None and has_pending_threat(state):
        rows = commitment_rows(state, danger)
    _, _, doomed = prune_committed_fatal_actions(
        state, seat, base_masks, danger, k, ego_perspective=True, rows=rows
    )
    return bool(doomed)


def placement_dooms(
    state: GameState,
    placer: int,
    action_filter: SafetyActionFilter,
    k: int,
    placer_mask: dict[str, np.ndarray],
    skip_distance_filter: bool = False,
    danger: np.ndarray | None = None,
    opp_is_doomed: bool | None = None,
    hyp_state: GameState | None = None,
    hyp_danger: np.ndarray | None = None,
    hyp_rows: list[list[int]] | None = None,
) -> bool:
    """Return whether placer placing a bomb right now causes opponent to become doomed.

    Returns False when:
    - the placer's mask forbids PLACE
    - the tile already holds a bomb
    - either player is dead
    - the opponent is already doomed
    """
    opp = 1 - placer
    p_placer = state.players[placer]
    p_opp = state.players[opp]

    if not p_placer.alive or not p_opp.alive:
        return False
    if not bool(placer_mask["bomb_mask"][int(BombAction.PLACE_BOMB)]):
        return False

    pr, pc = p_placer.tile
    opr, opc = p_opp.tile
    tile_dist = abs(pr - opr) + abs(pc - opc)
    if not skip_distance_filter and tile_dist > p_placer.blast_radius + 3:
        return False

    if not (0 <= pr < GRID_SIZE and 0 <= pc < GRID_SIZE):
        return False

    if any(b.tile == (pr, pc) for b in state.bombs):
        return False

    if opp_is_doomed is None:
        if danger is None:
            danger = compute_danger_map(state)
        if seat_doomed(state, opp, action_filter, danger, k):
            return False
    elif opp_is_doomed:
        return False

    if hyp_state is not None and hyp_danger is not None:
        return seat_doomed(hyp_state, opp, action_filter, hyp_danger, k, rows=hyp_rows)

    overlapping = {
        p.id for p in state.players if p.alive and BombermanPhysics.player_overlaps_tile(p, pr, pc)
    }
    placed = BombState(
        id=state.next_bomb_id,
        owner_id=p_placer.id,
        r=pr + 0.5,
        c=pc + 0.5,
        timer=BOMB_TIMER,
        blast_radius=p_placer.blast_radius,
        overlapping_players=overlapping,
    )
    hypothetical = copy.copy(state)
    hypothetical.bombs = state.bombs + [placed]
    hyp_danger = compute_danger_map(hypothetical)
    return seat_doomed(hypothetical, opp, action_filter, hyp_danger, k)
