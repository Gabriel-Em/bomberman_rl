"""Engine rollouts that answer, for one decision, whether the player could have survived it.

Evaluation-time code: the death audit calls it once per policy-seat death, never in training. It plays
the real physics (``BombermanPhysics.step`` on state clones), so it carries none of the approximations of
the action filter's escape model.
"""

from __future__ import annotations

from bomberman_rl.engine.config import GRID_SIZE, PLAYER_HALF_SIZE, BombAction, MoveAction
from bomberman_rl.engine.physics import BombermanPhysics
from bomberman_rl.engine.state import GameState
from bomberman_rl.rl.observation import compute_danger_map

# World-frame tile delta of one tick of each move action, indexed by MoveAction.
_MOVE_SIGNS: tuple[tuple[int, int], ...] = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))


def _enters_flame(state: GameState, player_id: int, move: int) -> bool:
    """True if one tick of ``move`` puts the player's centre on a burning tile it is not already on.

    False when the player is shielded or its current tile is already burning.
    """
    player = state.players[player_id]
    if not player.alive or player.shield_timer > 0:
        return False
    flame = state.flame_timer
    tr, tc = player.tile
    if 0 <= tr < GRID_SIZE and 0 <= tc < GRID_SIZE and flame[tr, tc] > 0:
        return False
    step = player.speed * 0.05
    sign_r, sign_c = _MOVE_SIGNS[move]
    lo, hi = PLAYER_HALF_SIZE, GRID_SIZE - PLAYER_HALF_SIZE
    r = min(max(player.r + sign_r * step, lo), hi)
    c = min(max(player.c + sign_c * step, lo), hi)
    return bool(flame[int(r), int(c)] > 0)


def _tick(state: GameState, player_id: int, move: int, bomb: int) -> None:
    """One physics tick: ``player_id`` plays ``(move, bomb)`` (a move onto a burning tile is held), the opponent stands still."""
    if move != int(MoveAction.NOOP) and _enters_flame(state, player_id, move):
        move = int(MoveAction.NOOP)
    actions = [(0, 0), (0, 0)]
    actions[player_id] = (move, bomb)
    BombermanPhysics.step(state, actions)


def _survives(state: GameState, player_id: int, k: int, memo: dict[tuple[float, float, int], bool]) -> bool:
    """True if, from this decision boundary, some sequence of moves (each held for ``k`` ticks, never placing)
    ends with the player alive on a tile with no pending blast and no flame."""
    player = state.players[player_id]
    if not player.alive:
        return False
    tr, tc = player.tile
    if compute_danger_map(state)[tr, tc] == 0.0:
        return True
    key = (round(player.r, 3), round(player.c, 3), state.tick)
    cached = memo.get(key)
    if cached is not None:
        return cached
    result = False
    for move in range(5):
        rolled = state.clone()
        for _ in range(k):
            _tick(rolled, player_id, move, int(BombAction.NOOP))
        if _survives(rolled, player_id, k, memo):
            result = True
            break
    memo[key] = result
    return result


def inert_opponent_survives(state: GameState, player_id: int, world_move: int, place: bool, k: int) -> bool:
    """True if the player survives the decision ``(world_move, place)`` against an opponent that never acts.

    The decision is held for ``k`` ticks (a placement happens on the first tick and the placer stands still);
    the player then needs a sequence of whole ``k``-tick moves that ends alive on a blast-free tile. Rollouts
    are engine simulations on clones of ``state``, memoised on the player's position and the tick.
    """
    rolled = state.clone()
    move = int(MoveAction.NOOP) if place else int(world_move)
    for j in range(k):
        _tick(rolled, player_id, move, int(place and j == 0))
    return _survives(rolled, player_id, k, {})
