"""Match outcome and double-KO tie-break rules."""

from __future__ import annotations

from bomberman_rl.engine.config import BASE_PLAYER_SPEED, SPEED_UP_INCREMENT
from bomberman_rl.engine.state import (
    ELIMINATED_BY_FILL,
    ELIMINATED_BY_FLAME,
    GameState,
    PlayerState,
)


def upgrade_level(player: PlayerState) -> int:
    """Compute a player's permanent upgrade count, excluding shield."""
    return (
        (player.max_bombs - 1)
        + (player.blast_radius - 1)
        + round((player.speed - BASE_PLAYER_SPEED) / SPEED_UP_INCREMENT)
        + int(player.can_kick)
        + int(player.bomb_pass)
    )


def self_eliminated(state: GameState, pid: int) -> bool:
    """Return True if player ``pid`` died to fill or without an opponent flame bit."""
    player = state.players[pid]
    if player.alive:
        return False
    if player.eliminated_by == ELIMINATED_BY_FILL:
        return True
    if player.eliminated_by == ELIMINATED_BY_FLAME:
        opponent_bit = 1 << (1 - pid)
        return (player.elimination_mask & opponent_bit) == 0
    return False


def resolve_tiebreak(state: GameState) -> tuple[int | None, int]:
    """Return ``(winner, tiebreak_rule)`` where ``tiebreak_rule`` is 0 (none/draw), 1 (self-elim), or 2 (upgrade)."""
    p0, p1 = state.players[0], state.players[1]
    if p0.alive and not p1.alive:
        return (0, 0)
    if p1.alive and not p0.alive:
        return (1, 0)
    if p0.alive and p1.alive:
        return (None, 0)
    if not state.double_ko_tiebreak:
        return (None, 0)
    s0 = self_eliminated(state, 0)
    s1 = self_eliminated(state, 1)
    if s0 != s1:
        return (1 if s0 else 0, 1)
    u0 = upgrade_level(p0)
    u1 = upgrade_level(p1)
    if u0 > u1:
        return (0, 2)
    if u1 > u0:
        return (1, 2)
    return (None, 0)


def resolve_winner(state: GameState) -> int | None:
    """Return the winning player id (0 or 1), or ``None`` for in-play / draw."""
    return resolve_tiebreak(state)[0]
