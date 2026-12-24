"""Decision-interval scripted bots for 1v1 Bomberman: RuleBot and MaskedRandomBot.

Both bots operate in the acting seat's ego frame, decide once per decision interval,
and obey the exact same pruned action masks as a neural policy seat.
"""

from __future__ import annotations

from collections import deque
import numpy as np

from bomberman_rl.engine.config import (
    BOMB_TIMER,
    FILL_TICK_OFFSET,
    GRID_SIZE,
    BombAction,
    MoveAction,
    PowerUpType,
    TileType,
)
from bomberman_rl.engine.state import GameState
from bomberman_rl.rl.action_filter import SafetyActionFilter
from bomberman_rl.rl.observation import compute_danger_map
from bomberman_rl.rl.threats import DEFAULT_K, placement_dooms


GOOD_POWERUPS: frozenset[int] = frozenset(
    {
        int(PowerUpType.BLAST_UP),
        int(PowerUpType.BOMB_UP),
        int(PowerUpType.SPEED_UP),
        int(PowerUpType.KICK),
        int(PowerUpType.BOMB_PASS),
        int(PowerUpType.SHIELD),
        int(PowerUpType.MAX_BLAST),
    }
)

DEBUFF_POWERUPS: frozenset[int] = frozenset(
    {
        int(PowerUpType.BLAST_DOWN),
        int(PowerUpType.BOMB_DOWN),
    }
)

# (ego_move, world_dr, world_dc) indexed by seat (0 or 1).
# Seat 1's ego frame is rotated 180 degrees relative to world coordinates.
_EGO_DIRS: tuple[tuple[tuple[int, int, int], ...], tuple[tuple[int, int, int], ...]] = (
    (
        (int(MoveAction.UP), -1, 0),
        (int(MoveAction.DOWN), 1, 0),
        (int(MoveAction.LEFT), 0, -1),
        (int(MoveAction.RIGHT), 0, 1),
    ),
    (
        (int(MoveAction.UP), 1, 0),
        (int(MoveAction.DOWN), -1, 0),
        (int(MoveAction.LEFT), 0, 1),
        (int(MoveAction.RIGHT), 0, -1),
    ),
)

_EGO_MOVE_DELTA: tuple[dict[int, tuple[int, int]], dict[int, tuple[int, int]]] = (
    {mv: (dr, dc) for mv, dr, dc in _EGO_DIRS[0]},
    {mv: (dr, dc) for mv, dr, dc in _EGO_DIRS[1]},
)


def _ego_tile(tile: tuple[int, int], seat: int) -> tuple[int, int]:
    if seat == 0:
        return tile
    last = GRID_SIZE - 1
    return (last - tile[0], last - tile[1])


class MaskedRandomBot:
    """Uniform random legal-move player that places a bomb with probability ``place_prob`` when legal."""

    def __init__(
        self,
        place_prob: float = 0.15,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        if not (0.0 <= place_prob <= 1.0):
            raise ValueError(f"place_prob must be in [0, 1], got {place_prob!r}")
        self.place_prob = float(place_prob)
        self.rng = rng if rng is not None else np.random.default_rng(seed)

    def act(
        self,
        state: GameState,
        seat: int,
        masks: dict[str, np.ndarray],
        rng: np.random.Generator | None = None,
    ) -> tuple[int, int]:
        gen = self.rng if rng is None else rng
        move_mask = masks["move_mask"]
        bomb_mask = masks["bomb_mask"]
        noop = int(MoveAction.NOOP)
        place = int(BombAction.PLACE_BOMB)
        no_bomb = int(BombAction.NOOP)

        can_place = bool(bomb_mask[place] and move_mask[noop])
        if can_place and (not bool(bomb_mask[no_bomb]) or gen.random() < self.place_prob):
            return (noop, place)

        legal = np.flatnonzero(move_mask)
        if len(legal) > 0:
            return (int(gen.choice(legal)), no_bomb)
        return (noop, no_bomb)


class RuleBot:
    """Rule-based decision-interval bot using only public game state and the seat's action masks.

    Priority order:
    1. Place a bomb if ``placement_dooms`` holds for the opponent.
    2. Escape danger by the shortest path whose tiles are not burning on arrival.
    3. Fetch good items within 8 steps without stepping on ``BLAST_DOWN`` or ``BOMB_DOWN``.
    4. Place a bomb when adjacent to a brick or within ``blast_radius + 1`` Manhattan distance of the opponent.
    5. Within 200 ticks of sudden death (and during it), move to the reachable tile filled last.
    6. Move toward the nearest brick-adjacent tile (or the opponent when reachable and no bricks remain).
    """

    def __init__(
        self,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
        action_filter: SafetyActionFilter | None = None,
        decision_interval: int = DEFAULT_K,
    ) -> None:
        self.rng = rng if rng is not None else np.random.default_rng(seed)
        self.action_filter = (
            action_filter
            if action_filter is not None
            else SafetyActionFilter(enabled=True, escape_guidance_prob=0.0)
        )
        self.decision_interval = int(decision_interval)

    @staticmethod
    def _bfs(
        state: GameState,
        seat: int,
        danger: np.ndarray,
        rng: np.random.Generator,
        *,
        avoid_debuffs: bool = True,
    ) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], int]]:
        player = state.players[seat]
        grid = state.grid
        flame = state.flame_timer
        powerups = state.powerups
        bomb_tiles = {b.tile for b in state.bombs}
        start = player.tile
        dist: dict[tuple[int, int], int] = {start: 0}
        first: dict[tuple[int, int], int] = {start: int(MoveAction.NOOP)}
        q: deque[tuple[int, int]] = deque([start])

        per_tile_ticks = 1.0 / (player.speed * 0.05)
        time_to_impact = np.where(danger > 0.0, (1.0 - danger) * float(BOMB_TIMER), 1e9)
        can_walk_bombs = bool(player.bomb_pass and not player.can_kick)

        # Shuffle in ego directions so seat 0 and seat 1 break ties identically under 180-degree symmetry.
        order = list(_EGO_DIRS[seat])
        rng.shuffle(order)

        while q:
            u = q.popleft()
            ur, uc = u
            du = dist[u]
            d = du + 1
            for ego_mv, dr, dc in order:
                vr = ur + dr
                vc = uc + dc
                if not (0 <= vr < GRID_SIZE and 0 <= vc < GRID_SIZE):
                    continue
                v = (vr, vc)
                if v in dist:
                    continue
                if grid[vr, vc] != TileType.EMPTY or flame[vr, vc] > 0:
                    continue
                if v in bomb_tiles and not can_walk_bombs:
                    continue
                if avoid_debuffs and int(powerups[vr, vc]) in DEBUFF_POWERUPS:
                    continue
                tv = float(time_to_impact[vr, vc])
                if tv < 1e8 and (d - 1) * per_tile_ticks <= tv + 12.0 and (d + 1) * per_tile_ticks >= tv - 2.0:
                    continue
                dist[v] = d
                first[v] = ego_mv if u == start else first[u]
                q.append(v)

        return dist, first

    def act(
        self,
        state: GameState,
        seat: int,
        masks: dict[str, np.ndarray],
        rng: np.random.Generator | None = None,
        *,
        danger: np.ndarray | None = None,
        action_filter: SafetyActionFilter | None = None,
        decision_interval: int | None = None,
        opp_is_doomed: bool | None = None,
    ) -> tuple[int, int]:
        gen = self.rng if rng is None else rng
        af = self.action_filter if action_filter is None else action_filter
        k = self.decision_interval if decision_interval is None else decision_interval

        move_mask = masks["move_mask"]
        bomb_mask = masks["bomb_mask"]
        noop = int(MoveAction.NOOP)
        place = int(BombAction.PLACE_BOMB)
        no_bomb = int(BombAction.NOOP)

        can_place = bool(bomb_mask[place] and move_mask[noop])
        if not bool(bomb_mask[no_bomb]) and can_place:
            return (noop, place)

        def is_legal(ego_mv: int) -> bool:
            return bool(move_mask[ego_mv])

        player = state.players[seat]
        opp = state.players[1 - seat]
        me = player.tile

        def steps_onto_debuff(ego_mv: int) -> bool:
            if ego_mv == noop:
                return False
            dr, dc = _EGO_MOVE_DELTA[seat][ego_mv]
            nr, nc = me[0] + dr, me[1] + dc
            return (
                0 <= nr < GRID_SIZE
                and 0 <= nc < GRID_SIZE
                and int(state.powerups[nr, nc]) in DEBUFF_POWERUPS
            )

        def fallback_stay_or_legal() -> tuple[int, int]:
            if is_legal(noop):
                return (noop, no_bomb)
            legal_moves = [mv for mv in range(5) if is_legal(mv)]
            clean = [mv for mv in legal_moves if not steps_onto_debuff(mv)]
            if clean:
                return (clean[0], no_bomb)
            if legal_moves:
                return (legal_moves[0], no_bomb)
            return (noop, no_bomb)

        if not player.alive or not (0 <= me[0] < GRID_SIZE and 0 <= me[1] < GRID_SIZE):
            return fallback_stay_or_legal()

        # Compute danger map once per state and pass it to placement_dooms and BFS.
        if danger is None:
            danger = compute_danger_map(state)

        # 1. Kill opportunity: place immediately if placing dooms the opponent.
        if can_place and placement_dooms(
            state,
            seat,
            af,
            k,
            masks,
            danger=danger,
            opp_is_doomed=opp_is_doomed,
        ):
            return (noop, place)

        dist, first = self._bfs(state, seat, danger, gen, avoid_debuffs=True)
        safe = [t for t in dist if danger[t] == 0.0]

        def go(tile: tuple[int, int], first_map: dict[tuple[int, int], int] = first) -> tuple[int, int] | None:
            mv = first_map[tile]
            return (mv, no_bomb) if is_legal(mv) else None

        # 2. Escape danger by shortest non-burning path.
        if danger[me] > 0.0:
            for t in sorted(safe, key=lambda t: (dist[t], _ego_tile(t, seat))):
                a = go(t)
                if a is not None:
                    return a
            # Only allow crossing a debuff tile if no debuff-free escape exists.
            dist_any, first_any = self._bfs(state, seat, danger, gen, avoid_debuffs=False)
            safe_any = [t for t in dist_any if danger[t] == 0.0]
            for t in sorted(safe_any, key=lambda t: (dist_any[t], _ego_tile(t, seat))):
                a = go(t, first_any)
                if a is not None:
                    return a
            legal_moves = [mv for mv in range(5) if is_legal(mv)]
            clean = [mv for mv in legal_moves if not steps_onto_debuff(mv)]
            choices = clean if clean else legal_moves
            return (int(gen.choice(choices)), no_bomb) if choices else (noop, no_bomb)

        # 3. Fetch good items within 8 steps (debuffs already excluded by BFS).
        cands = [
            (dist[t], _ego_tile(t, seat), t)
            for t in safe
            if dist[t] <= 8 and int(state.powerups[t]) in GOOD_POWERUPS
        ]
        for _, _, t in sorted(cands):
            if t != me:
                a = go(t)
                if a is not None:
                    return a

        # 4. Place bomb next to bricks or within blast reach of opponent.
        opp_dist = abs(me[0] - opp.tile[0]) + abs(me[1] - opp.tile[1])
        adj_bricks = sum(
            1
            for _, dr, dc in _EGO_DIRS[seat]
            if 0 <= me[0] + dr < GRID_SIZE
            and 0 <= me[1] + dc < GRID_SIZE
            and state.grid[me[0] + dr, me[1] + dc] == TileType.BRICK
        )
        if can_place and (adj_bricks >= 1 or (opp.alive and opp_dist <= player.blast_radius + 1)):
            return (noop, place)

        # 5. Late game (last 200 ticks before sudden death and during it): go to tile filled last.
        late = state.sudden_death_start is not None and state.tick >= state.sudden_death_start - 200
        if late and safe:
            target = max(safe, key=lambda t: (int(FILL_TICK_OFFSET[t]), -dist[t], _ego_tile(t, seat)))
            if target == me:
                return fallback_stay_or_legal()
            a = go(target)
            if a is not None:
                return a

        # 6. Approach bricks or opponent.
        reach_opp = opp.alive and (opp.tile in dist)
        brick_tiles = [
            t
            for t in safe
            if t != me
            and any(
                0 <= t[0] + dr < GRID_SIZE
                and 0 <= t[1] + dc < GRID_SIZE
                and state.grid[t[0] + dr, t[1] + dc] == TileType.BRICK
                for _, dr, dc in _EGO_DIRS[seat]
            )
        ]
        targets: list[tuple[int, int]] = []
        if reach_opp and not brick_tiles:
            targets.append(opp.tile)
        targets.extend(sorted(brick_tiles, key=lambda t: (dist[t], _ego_tile(t, seat))))
        for t in targets:
            if t == me:
                continue
            a = go(t)
            if a is not None:
                return a

        return fallback_stay_or_legal()
