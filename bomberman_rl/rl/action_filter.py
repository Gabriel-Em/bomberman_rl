"""Safety Action Filter for trivial 1-tick suicides during early curriculum exploration.

Prevents agents from mindlessly walking into active lethal flames or committing
immediate suicide, avoiding the Pommerman cowardice trap without enforcing rigid
scripted paths or overengineered positional heuristics.
"""

from __future__ import annotations
import copy
import heapq
import math
from collections import deque
from typing import Any
import numpy as np

from bomberman_rl.engine.config import (
    BOMB_TIMER,
    DT,
    FLAME_DURATION,
    GRID_SIZE,
    PLAYER_HALF_SIZE,
    SHIELD_DURATION,
    MoveAction,
    BombAction,
    PowerUpType,
    TileType,
)
from bomberman_rl.engine.state import GameState, PlayerState, BombState
from bomberman_rl.engine.physics import BombermanPhysics
from bomberman_rl.rl.observation import flip_action_to_world, flip_action_to_ego, compute_danger_map


def find_escape_waypoint(
    state: GameState,
    player: PlayerState,
    danger_map: np.ndarray | None = None,
    max_steps: int = 6,
) -> tuple[tuple[int, int], float, int] | None:
    """Find the immediate next waypoint tile along shortest BFS escape path to nearest safe tile.

    Returns:
        tuple of (immediate_next_tile, d_path, rem_steps) if a safe tile is reachable within max_steps,
        else None.
    """
    if danger_map is None:
        danger_map = compute_danger_map(state)

    pr, pc = int(np.floor(player.r)), int(np.floor(player.c))
    if not (0 <= pr < GRID_SIZE and 0 <= pc < GRID_SIZE):
        return None

    bomb_tiles = {b.tile for b in state.bombs}

    def is_safe_tile(r: int, c: int) -> bool:
        if danger_map[r, c] > 0.0:
            return False
        if state.flame_timer[r, c] > 0:
            return False
        if (r, c) in bomb_tiles:
            return False
        return True

    if is_safe_tile(pr, pc):
        return None

    queue: deque[tuple[int, int, int, tuple[int, int] | None]] = deque([(pr, pc, 0, None)])
    visited: set[tuple[int, int]] = {(pr, pc)}
    candidates: list[tuple[int, tuple[int, int], tuple[int, int]]] = []
    min_safe_dist: int | None = None

    while queue:
        r, c, dist, first_step = queue.popleft()

        if min_safe_dist is not None and dist > min_safe_dist:
            break

        if dist > 0 and is_safe_tile(r, c):
            candidates.append((dist, first_step, (r, c)))  # type: ignore
            min_safe_dist = dist
            continue

        if dist >= max_steps:
            continue

        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE and (nr, nc) not in visited:
                if state.grid[nr, nc] != TileType.EMPTY:
                    continue
                if state.flame_timer[nr, nc] > 0:
                    continue
                if (nr, nc) in bomb_tiles and not player.bomb_pass:
                    continue

                visited.add((nr, nc))
                f_step = (nr, nc) if first_step is None else first_step
                queue.append((nr, nc, dist + 1, f_step))

    if not candidates:
        return None

    min_d_path = float("inf")
    best_rem_steps = 0
    best_next_tile: tuple[int, int] | None = None

    for dist, f_step, (sr, sc) in candidates:
        rem_steps = dist - 1
        fnr, fnc = f_step
        d_cand = float(rem_steps + abs(player.r - (fnr + 0.5)) + abs(player.c - (fnc + 0.5)))
        if d_cand < min_d_path:
            min_d_path = d_cand
            best_rem_steps = rem_steps
            best_next_tile = f_step

    if best_next_tile is None:
        return None

    return best_next_tile, min_d_path, best_rem_steps


_CARDINAL_DIRS: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))


def is_bomb_placement_safe(
    state: GameState,
    player_id: int,
) -> bool:
    """Check if placing a bomb at player's current tile permits reaching at least one safe tile outside the blast cross.

    1. Simulates placing a bomb at the player's current tile (r_b, c_b) with player.blast_radius.
    2. Computes the union of all blast tiles resulting from existing bombs + this hypothetical new bomb
       (using raycast logic identical to observation.py, stopped by pillars and breakable brick walls)
       together with every tile that is currently burning.
    3. Runs an exact BFS starting from (r_b, c_b) up to max_tile_steps = int(player.speed * 2.5).
    4. Safe condition: Returns True ONLY IF the BFS reaches at least ONE passable tile strictly
       outside the hypothetical blast zone (danger == 0 and not on an active flame).
    """
    player = state.players[player_id]
    if not player.alive:
        return False

    pr, pc = player.tile
    if not (0 <= pr < GRID_SIZE and 0 <= pc < GRID_SIZE):
        return False

    # Hard syntax checks: cannot place if at max bombs or bomb already on tile
    bomb_tiles = {b.tile for b in state.bombs}
    active_bombs = sum(1 for b in state.bombs if b.owner_id == player.id)
    if active_bombs >= player.max_bombs:
        return False
    if (pr, pc) in bomb_tiles:
        return False
    if state.flame_timer[pr, pc] > 0:
        return False

    # Blast tiles: burning tiles plus the rays of every existing bomb and the hypothetical new one
    grid = state.grid
    blast = state.flame_timer > 0
    sources = [(b.tile[0], b.tile[1], b.blast_radius) for b in state.bombs]
    sources.append((pr, pc, player.blast_radius))
    for br, bc, rad in sources:
        if 0 <= br < GRID_SIZE and 0 <= bc < GRID_SIZE:
            blast[br, bc] = True
        for dr, dc in _CARDINAL_DIRS:
            for step in range(1, rad + 1):
                rr = br + dr * step
                cc = bc + dc * step
                if not (0 <= rr < GRID_SIZE and 0 <= cc < GRID_SIZE):
                    break
                tile = grid[rr, cc]
                if tile == TileType.PILLAR:
                    break
                blast[rr, cc] = True
                if tile == TileType.BRICK:
                    break

    # Walkable tiles (empty and not burning); the player's own tile blocks like a bomb once left
    walkable = ((grid == TileType.EMPTY) & (state.flame_timer == 0)).tolist()
    blast_rows = blast.tolist()
    blocking_bomb_tiles = bomb_tiles | {(pr, pc)}
    bomb_pass = player.bomb_pass

    # Max step distance in BFS (conservative 2.5s of travel: int(player.speed * 2.5))
    max_tile_steps = max(1, int(player.speed * 2.5))

    queue: deque[tuple[int, int, int]] = deque([(pr, pc, 0)])
    visited = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
    visited[pr, pc] = True

    while queue:
        r, c, dist = queue.popleft()

        # A visited tile strictly outside the blast zone is a safe escape
        if not blast_rows[r][c]:
            return True

        if dist >= max_tile_steps:
            continue

        for dr, dc in _CARDINAL_DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE and not visited[nr, nc]:
                if walkable[nr][nc] and (bomb_pass or (nr, nc) not in blocking_bomb_tiles):
                    visited[nr, nc] = True
                    queue.append((nr, nc, dist + 1))

    return False


# World-frame tile delta of one tick of each move action, as (dr, dc) signs indexed by MoveAction.
_MOVE_SIGNS: tuple[tuple[int, int], ...] = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))


def move_enters_flame(state: GameState, player_id: int, world_move: int) -> bool:
    """True if one tick of world_move puts the player's centre on a burning tile it is not already on.

    False for NOOP, for a dead player, for a shielded player, and when the player's current tile is
    already burning. Constant time: a single array lookup, no simulation.
    """
    move = int(world_move)
    if move == MoveAction.NOOP:
        return False
    player = state.players[player_id]
    if not player.alive or player.shield_timer > 0:
        return False
    flame = state.flame_timer
    cur_tr, cur_tc = player.tile
    if 0 <= cur_tr < GRID_SIZE and 0 <= cur_tc < GRID_SIZE and flame[cur_tr, cur_tc] > 0:
        return False

    step_dist = player.speed * 0.05
    sign_r, sign_c = _MOVE_SIGNS[move]
    min_bound = PLAYER_HALF_SIZE
    max_bound = GRID_SIZE - PLAYER_HALF_SIZE
    raw_r = player.r + sign_r * step_dist
    raw_c = player.c + sign_c * step_dist
    target_r = min_bound if raw_r < min_bound else (max_bound if raw_r > max_bound else raw_r)
    target_c = min_bound if raw_c < min_bound else (max_bound if raw_c > max_bound else raw_c)
    return bool(flame[int(target_r), int(target_c)] > 0)


# Tick sentinel for tiles that no blast reaches.
NO_EXPLOSION_TICK: int = 1_000_000

# Ticks ahead within which scheduled fills enter the explosion rows. A tile is a refuge at a decision boundary
# ``t`` when it is left alone for more than BOMB_TIMER ticks after ``t``, so the rows reach BOMB_TIMER ticks past
# the escapes the searches follow. While a fill is pending, a tile filled later than that counts as filled at
# FILL_HORIZON + 1 (a lower bound): it is a refuge only at the boundaries where that bound still leaves BOMB_TIMER
# ticks, and no tile with a tick above FILL_HORIZON counts as a threat.
FILL_HORIZON: int = 2 * BOMB_TIMER


def has_pending_threat(state: GameState) -> bool:
    """True if a bomb, a flame or a scheduled fill (within ``FILL_HORIZON`` ticks) can threaten a player."""
    return bool(state.bombs) or bool((state.flame_timer > 0).any()) or state.fill_pending(FILL_HORIZON)


# World move index of each ego move index (and back): the 180-degree flip of player one's frame.
_FLIP_MOVE: tuple[int, ...] = (0, 2, 1, 4, 3)

_TIE_EPS = 1e-6


def explosion_ticks_from_danger(danger_map: np.ndarray) -> np.ndarray:
    """Ticks from now until each tile starts burning, decoded from a ``compute_danger_map`` result.

    Returns an int32 array: ``0`` for tiles that are burning, the engine tick count at which the tile
    first burns for tiles in a pending blast, and ``NO_EXPLOSION_TICK`` for tiles with danger 0. The
    danger map saturates at ``1 / BOMB_TIMER``, so a fuse of ``BOMB_TIMER`` ticks decodes as
    ``BOMB_TIMER - 1``.
    """
    ticks = np.rint((1.0 - danger_map) * BOMB_TIMER).astype(np.int32)
    ticks[danger_map <= 0.0] = NO_EXPLOSION_TICK
    return ticks


# Tiles per tick of a rolling bomb (KICK_SPEED * DT).
_ROLL_STEP: float = 0.25


def _roll_path(state: GameState, bomb: BombState) -> list[tuple[int, int]]:
    """Tiles a rolling bomb can occupy before its fuse ends, from its current tile onwards.

    The bomb advances ``_ROLL_STEP`` per tick along its direction of motion (the engine's priority:
    right, left, down, up) for at most ``timer`` ticks and stops before the first tile that blocks a rolling
    bomb (border, wall, brick, other bomb or a player standing there, both players inert).
    """
    if bomb.velocity_c != 0.0:
        dr, dc = 0, 1 if bomb.velocity_c > 0 else -1
        x0 = bomb.c
    else:
        dr, dc = (1 if bomb.velocity_r > 0 else -1), 0
        x0 = bomb.r
    sign = dr + dc
    tr, tc = bomb.tile
    start = tc if dc else tr
    end = int(math.floor(x0 + sign * _ROLL_STEP * max(bomb.timer, 0)))
    steps = (end - start) * sign
    path = [(tr, tc)]
    for i in range(1, steps + 1):
        r, c = tr + dr * i, tc + dc * i
        if BombermanPhysics.is_tile_blocked_for_bomb(r, c, bomb.id, state):
            break
        path.append((r, c))
    return path


def commitment_rows(state: GameState, danger_map: np.ndarray) -> list[list[int]]:
    """Per-tile explosion ticks for the commitment model, as rows of Python ints.

    Without a moving bomb this is ``explosion_ticks_from_danger(danger_map).tolist()``. A rolling bomb
    explodes at an unknown tile of its path, so its blast is the union of the blasts it would have from
    every tile of the path (see ``_roll_path``, other moving bombs left where they are), and each tile
    takes the earliest tick of the union. While a fill is pending, a tile takes the tick of its fill when
    that is earlier (``FILL_HORIZON + 1`` when the fill is further away): a filled tile is lethal from then
    on, like a burnt one.
    """
    ticks = explosion_ticks_from_danger(danger_map)
    moving = [b for b in state.bombs if b.velocity_r != 0.0 or b.velocity_c != 0.0]
    for bomb in moving:
        for tr, tc in _roll_path(state, bomb)[1:]:
            relocated = BombState(
                id=bomb.id, owner_id=bomb.owner_id, r=tr + 0.5, c=tc + 0.5, timer=bomb.timer, blast_radius=bomb.blast_radius
            )
            shadow = copy.copy(state)
            shadow.bombs = [relocated if b is bomb else b for b in state.bombs]
            np.minimum(ticks, explosion_ticks_from_danger(compute_danger_map(shadow)), out=ticks)
    fill = state.fill_countdown(FILL_HORIZON)
    if fill is not None:
        np.minimum(ticks, np.where(fill > 0, fill, FILL_HORIZON + 1), out=ticks)
    return ticks.tolist()


# Read-only zero flame grid used when computing post-flame explosion ticks.
_ZERO_FLAMES: np.ndarray = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int32)
_ZERO_FLAMES.flags.writeable = False


def _flame_lifetime_tables(
    state: GameState,
) -> tuple[list[list[int]] | None, list[list[int]] | None]:
    """Return ``(flame_end, next_threat)`` per-tile tick tables, or ``(None, None)`` when no tile burns."""
    if not (state.flame_timer > 0).any():
        return None, None
    no_flame = copy.copy(state)
    no_flame.flame_timer = _ZERO_FLAMES
    return state.flame_timer.tolist(), commitment_rows(no_flame, compute_danger_map(no_flame))


def _latest_tick(
    rows: list[list[int]],
    flame_end: list[list[int]] | None = None,
    next_threat: list[list[int]] | None = None,
) -> int:
    """Largest explosion tick within ``FILL_HORIZON`` in ``rows`` (``-1`` when no tile is threatened).

    For tiles currently burning (``flame_end[r][c] > 0``), accounts for the active flame persisting
    through ``flame_end[r][c]`` as well as the next threat tick in ``next_threat[r][c]``.
    """
    latest = -1
    any_threat = False
    for r, row in enumerate(rows):
        fe_row = flame_end[r] if flame_end is not None else None
        nt_row = next_threat[r] if next_threat is not None else None
        for c, t in enumerate(row):
            if fe_row is not None and fe_row[c] > 0:
                end_tick = fe_row[c] - FLAME_DURATION
                if end_tick <= FILL_HORIZON and (not any_threat or end_tick > latest):
                    latest = end_tick
                    any_threat = True
                t = nt_row[c]  # type: ignore[index]
            if t <= FILL_HORIZON and (not any_threat or t > latest):
                latest = t
                any_threat = True
    return latest if any_threat else -1


def _leave_tick(ticks_of_travel: float, negative: bool) -> int:
    """First tick at which a centre that has travelled ``ticks_of_travel`` ticks of distance has left its tile.

    A tile is ``floor`` of the centre coordinate, so a centre moving towards smaller coordinates leaves
    only once it is strictly past the tile boundary, one tick later than when it only reaches it.
    """
    if negative:
        return math.floor(ticks_of_travel + _TIE_EPS) + 1
    return math.ceil(ticks_of_travel - _TIE_EPS)


def _timed_escape(
    rows: list[list[int]],
    walkable: list[list[bool]],
    bomb_tiles: set[tuple[int, int]],
    pos_r: float,
    pos_c: float,
    speed: float,
    bomb_pass: bool,
    t0: int,
    flame_end: list[list[int]] | None = None,
    next_threat: list[list[int]] | None = None,
) -> bool:
    """Timed-escape search over tile rows (see ``has_timed_escape``)."""
    pr, pc = int(math.floor(pos_r)), int(math.floor(pos_c))
    if not (0 <= pr < GRID_SIZE and 0 <= pc < GRID_SIZE):
        return False
    if flame_end is not None and flame_end[pr][pc] > 0:
        nt = next_threat[pr][pc]  # type: ignore[index]
        start_tick = nt if t0 >= flame_end[pr][pc] else (nt if nt <= t0 else t0 + 1)
    else:
        start_tick = rows[pr][pc]
    if start_tick - t0 > BOMB_TIMER:
        return True
    if start_tick <= t0:
        return False

    step = speed * DT
    if step <= 0.0:
        return False
    per_tile = 1.0 / step

    # Leaving the start tile takes the exact distance to the boundary of the first step.
    heap: list[tuple[float, int, int]] = []
    best: dict[tuple[int, int], float] = {(pr, pc): 0.0}
    for dr, dc, dist in (
        (-1, 0, pos_r - pr),
        (1, 0, pr + 1 - pos_r),
        (0, -1, pos_c - pc),
        (0, 1, pc + 1 - pos_c),
    ):
        travel = dist / step
        nr, nc = pr + dr, pc + dc
        if not (0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE and walkable[nr][nc] and (bomb_pass or (nr, nc) not in bomb_tiles)):
            continue
        exit_tick = t0 + _leave_tick(travel, dr + dc < 0)
        if flame_end is not None and flame_end[nr][nc] > 0 and exit_tick <= flame_end[nr][nc]:
            f_n = flame_end[nr][nc]
            if f_n + 1 > start_tick:
                continue
            travel = float(f_n - t0)
        elif exit_tick > start_tick:
            continue
        if travel < best.get((nr, nc), float("inf")):
            best[(nr, nc)] = travel
            heapq.heappush(heap, (travel, nr, nc))

    while heap:
        travel, r, c = heapq.heappop(heap)
        if travel > best[(r, c)]:
            continue
        tick = next_threat[r][c] if (flame_end is not None and flame_end[r][c] > 0) else rows[r][c]  # type: ignore[index]
        if tick - (t0 + int(travel) + 1) > BOMB_TIMER:
            return True
        leave_travel = travel + per_tile
        for dr, dc in _CARDINAL_DIRS:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE and walkable[nr][nc] and (bomb_pass or (nr, nc) not in bomb_tiles)):
                continue
            exit_tick = t0 + _leave_tick(leave_travel, dr + dc < 0)
            if flame_end is not None and flame_end[nr][nc] > 0 and exit_tick <= flame_end[nr][nc]:
                f_n = flame_end[nr][nc]
                if f_n + 1 > tick:
                    continue
                next_travel = float(f_n - t0)
            else:
                if exit_tick > tick:
                    continue
                next_travel = leave_travel
            if next_travel < best.get((nr, nc), float("inf")):
                best[(nr, nc)] = next_travel
                heapq.heappush(heap, (next_travel, nr, nc))
    return False


def has_timed_escape(
    state: GameState,
    player: PlayerState,
    explosion_ticks: np.ndarray,
    t0: int,
) -> bool:
    """True if ``player`` can reach a blast-free tile before the tiles on the way burn.

    ``explosion_ticks`` is the result of ``explosion_ticks_from_danger`` (ticks from the start of the
    decision) or ``commitment_rows`` and ``t0`` is the tick at which the player stands at its current
    position. A blast-free tile has no pending blast, no flame, no bomb and no fill within ``BOMB_TIMER``
    ticks of the tick the player gets there. The path is 4-connected over empty tiles, through
    bomb tiles only with bomb-pass, and each tile on it, the start tile included, must be left no later
    than the tick it starts burning (a tie counts as left in time). A tile takes
    ``1 / (speed * DT)`` ticks to cross; leaving the start tile takes the exact distance from the
    player's position to the tile boundary along the first step. A tile counts as left once the centre
    is past its boundary, which for a step towards smaller coordinates is one tick after reaching it.
    """
    rows = explosion_ticks.tolist() if isinstance(explosion_ticks, np.ndarray) else explosion_ticks
    walkable = (state.grid == TileType.EMPTY).tolist()
    return _timed_escape(
        rows, walkable, {b.tile for b in state.bombs}, player.r, player.c, player.speed, player.bomb_pass, int(t0)
    )


def _scope_has_danger(rows: list[list[int]], pr: int, pc: int, reach: int) -> bool:
    """True if any tile within ``reach`` rows and columns of ``(pr, pc)`` has danger > 0 (a tick within ``FILL_HORIZON``)."""
    r0 = 0 if pr - reach < 0 else pr - reach
    r1 = 8 if pr + reach > 8 else pr + reach
    c0 = 0 if pc - reach < 0 else pc - reach
    c1 = 8 if pc + reach > 8 else pc + reach
    for r in range(r0, r1 + 1):
        row = rows[r]
        for c in range(c0, c1 + 1):
            if row[c] <= FILL_HORIZON:
                return True
    return False


def _path_has_danger(rows: list[list[int]], pr: int, pc: int, world_move: int, reach: int) -> bool:
    """True if any tile a move can touch within ``reach`` tiles has danger > 0.

    The tiles are the ones ahead along the move (the start tile included) and one tile to either side,
    which corner sliding can reach. A move with no danger there ends on a blast-free tile without
    ever standing on a blast tile.
    """
    sign_r, sign_c = _MOVE_SIGNS[world_move]
    if sign_r:
        r0, r1 = (pr - reach, pr) if sign_r < 0 else (pr, pr + reach)
        c0, c1 = pc - 1, pc + 1
    else:
        r0, r1 = pr - 1, pr + 1
        c0, c1 = (pc - reach, pc) if sign_c < 0 else (pc, pc + reach)
    r0 = 0 if r0 < 0 else r0
    r1 = 8 if r1 > 8 else r1
    c0 = 0 if c0 < 0 else c0
    c1 = 8 if c1 > 8 else c1
    for r in range(r0, r1 + 1):
        row = rows[r]
        for c in range(c0, c1 + 1):
            if row[c] <= FILL_HORIZON:
                return True
    return False


# Power-ups that change how a player moves or survives: speed, kick, bomb-pass and shield.
_MOVEMENT_POWERUPS: np.ndarray = np.zeros(len(PowerUpType), dtype=bool)
_MOVEMENT_POWERUPS[[PowerUpType.SPEED_UP, PowerUpType.KICK, PowerUpType.BOMB_PASS, PowerUpType.SHIELD]] = True


_FILL_MOVEMENT_POWERUPS: np.ndarray = _MOVEMENT_POWERUPS.copy()
_FILL_MOVEMENT_POWERUPS[PowerUpType.SHIELD] = False


def _search_shield(state: GameState, player: PlayerState) -> int:
    """Ticks of shield the escape searches may rely on: none while a fill is pending (a shield does not protect
    against it), the player's own shield otherwise."""
    return 0 if state.fill_pending(FILL_HORIZON) else player.shield_timer


def _shield_and_fill_rows(
    state: GameState,
    player: PlayerState,
    flame_end: list[list[int]] | None,
) -> tuple[int, list[list[int]] | None]:
    """Return ``(shield_until, fill_rows)`` separating fill lethality from flame shield protection.

    When burning tiles, a pending fill, and an active shield coexist, the shield still protects against
    flames and bomb blasts while ``fill_rows`` enforces unconditional lethality on fill ticks.
    """
    if flame_end is not None and player.shield_timer > 0:
        fill = state.fill_countdown(FILL_HORIZON)
        if fill is not None:
            return player.shield_timer, np.where(fill > 0, fill, FILL_HORIZON + 1).tolist()
    return _search_shield(state, player), None


def _movement_pickups(state: GameState) -> dict[tuple[int, int], PowerUpType]:
    """Tile -> power-up for every exposed power-up that changes a player's movement or shield.

    While a fill is pending a shield power-up is left out: the searches do not count on shields then.
    """
    mask = (_FILL_MOVEMENT_POWERUPS if state.fill_pending(FILL_HORIZON) else _MOVEMENT_POWERUPS)[state.powerups]
    if not mask.any():
        return {}
    return {(int(r), int(c)): PowerUpType(int(state.powerups[r, c])) for r, c in zip(*np.nonzero(mask))}


def _move_engine(
    state: GameState,
    player: PlayerState,
    world_move: int,
    rows: list[list[int]],
    ticks: int,
    t0: int = 0,
    shield_until: int = 0,
    r: float | None = None,
    c: float | None = None,
    pickups: dict[tuple[int, int], PowerUpType] | None = None,
    consumed: frozenset[tuple[int, int]] = frozenset(),
    flame_end: list[list[int]] | None = None,
    next_threat: list[list[int]] | None = None,
    fill_rows: list[list[int]] | None = None,
) -> tuple[bool, float, float, bool, PlayerState, int, frozenset[tuple[int, int]]]:
    """Execute ``world_move`` for ``ticks`` ticks with the engine's movement on a player clone.

    The clone starts at ``(r, c)`` (default: the player's position) at absolute tick ``t0``. Applies the
    per-tick flame guard and the death rule against ``rows`` (or ``flame_end`` and ``next_threat`` for
    tiles burning at tick 0); both are suppressed on the ticks a shield covers (the shield protects the
    absolute ticks ``1..shield_until``). A bomb the player's box overlaps is passable until the box has
    left its tile. A power-up of ``pickups`` (not in ``consumed``) is collected when the player's tile holds
    it before its blast starts; it changes the clone's stats from then on. Returns
    ``(alive, r, c, kicked, player, shield_until, consumed)``: the position at the end (meaningful only
    when alive), whether the move pushed a bomb, the clone with its final stats, and the shield and
    collected power-ups after the move.
    """
    p = player.clone()
    if r is not None:
        p.r, p.c = r, c
    walk_state = state
    if state.bombs and any(p.id in b.overlapping_players for b in state.bombs):
        walk_state = copy.copy(state)
        walk_state.bombs = [b.clone() if p.id in b.overlapping_players else b for b in state.bombs]
        for b in walk_state.bombs:
            if p.id in b.overlapping_players and not BombermanPhysics.player_overlaps_tile(p, *b.tile):
                b.overlapping_players.discard(p.id)
    step_dist = p.speed * DT
    sign_r, sign_c = _MOVE_SIGNS[world_move]
    min_bound = PLAYER_HALF_SIZE
    max_bound = GRID_SIZE - PLAYER_HALF_SIZE
    move = MoveAction(world_move)
    kicks: list[Any] = []
    for n in range(1, ticks + 1):
        tick = t0 + n
        raw_r = p.r + sign_r * step_dist
        raw_c = p.c + sign_c * step_dist
        target_r = min_bound if raw_r < min_bound else (max_bound if raw_r > max_bound else raw_r)
        target_c = min_bound if raw_c < min_bound else (max_bound if raw_c > max_bound else raw_c)
        tgt_r, tgt_c = int(target_r), int(target_c)
        # The decision's per-tick flame guard: a move onto a tile already burning is held instead.
        if tick <= shield_until or (
            (tick > flame_end[tgt_r][tgt_c] and next_threat[tgt_r][tgt_c] > tick - 1)  # type: ignore[index]
            if (flame_end is not None and flame_end[tgt_r][tgt_c] > 0)
            else rows[tgt_r][tgt_c] > tick - 1
        ):
            BombermanPhysics.move_player(p, move, walk_state, kick_impulses=kicks)
            if walk_state is not state:
                for b in walk_state.bombs:
                    if p.id in b.overlapping_players and not BombermanPhysics.player_overlaps_tile(p, *b.tile):
                        b.overlapping_players.discard(p.id)
        tr, tc = p.tile
        burning = flame_end is not None and flame_end[tr][tc] > 0
        threat_t = next_threat[tr][tc] if burning else rows[tr][tc]  # type: ignore[index]
        if pickups and (tr, tc) in pickups and (tr, tc) not in consumed and tick <= threat_t:
            powerup = pickups[(tr, tc)]
            BombermanPhysics.apply_powerup(p, powerup)
            consumed = consumed | {(tr, tc)}
            step_dist = p.speed * DT
            if powerup == PowerUpType.SHIELD:
                shield_until = tick + SHIELD_DURATION - 1
        if (fill_rows is not None and fill_rows[tr][tc] <= tick) or (
            tick > shield_until
            and ((tick <= flame_end[tr][tc] or threat_t <= tick) if burning else threat_t <= tick)  # type: ignore[index]
        ):
            return False, p.r, p.c, bool(kicks), p, shield_until, consumed
    return True, p.r, p.c, bool(kicks), p, shield_until, consumed


def _move_aligned(
    player: PlayerState,
    world_move: int,
    rows: list[list[int]],
    walkable: list[list[bool]],
    bomb_tiles: set[tuple[int, int]],
    ticks: int,
    t0: int = 0,
    shield_until: int = 0,
    r0: float | None = None,
    c0: float | None = None,
    pickups: dict[tuple[int, int], PowerUpType] | None = None,
    flame_end: list[list[int]] | None = None,
    next_threat: list[list[int]] | None = None,
    fill_rows: list[list[int]] | None = None,
) -> tuple[bool, float, float] | None:
    """Closed-form equivalent of ``_move_engine`` for a player whose across-axis coordinate is a tile centre.

    The player advances ``speed * DT`` per tick along the move and stops on the centre of the last empty
    tile of its line (the engine halts such a player at the centre of a tile whose neighbour ahead is
    blocked, bombs included). Returns ``None`` when the player is off-centre across the move, can pass
    through bombs, can kick and has a bomb on its line, has a movement power-up on its line, or touches a
    bomb tile straight ahead, where only the engine's rules are exact.
    """
    if player.bomb_pass:
        return None
    if r0 is None:
        r0, c0 = player.r, player.c
    tr, tc = int(r0), int(c0)
    sign_r, sign_c = _MOVE_SIGNS[world_move]
    if sign_r:
        if abs(c0 - (tc + 0.5)) > 1e-9:
            return None
        x, tile = r0, tr
        sign = sign_r
    else:
        if abs(r0 - (tr + 0.5)) > 1e-9:
            return None
        x, tile = c0, tc
        sign = sign_c
    step_dist = player.speed * DT
    reach = int(math.ceil(ticks * step_dist)) + 1
    free = reach
    for i in range(1, reach + 1):
        r, c = tr + sign_r * i, tc + sign_c * i
        if not (0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE) or not walkable[r][c]:
            free = i - 1
            break
        if pickups and (r, c) in pickups:
            return None
        if (r, c) in bomb_tiles:
            if player.can_kick:
                return None
            # A bomb whose tile the player's box already overlaps is walkable in the engine.
            edge = tile + 1 if sign > 0 else tile
            if i == 1 and abs(x - edge) < PLAYER_HALF_SIZE + 1e-9:
                return None
            free = i - 1
            break
    limit = tile + sign * free + 0.5
    min_bound = PLAYER_HALF_SIZE
    max_bound = GRID_SIZE - PLAYER_HALF_SIZE
    for n in range(1, ticks + 1):
        tick = t0 + n
        raw = x + sign * step_dist
        target = min_bound if raw < min_bound else (max_bound if raw > max_bound else raw)
        tgt_r, tgt_c = (int(target), tc) if sign_r else (tr, int(target))
        if tick <= shield_until or (
            (tick > flame_end[tgt_r][tgt_c] and next_threat[tgt_r][tgt_c] > tick - 1)  # type: ignore[index]
            if (flame_end is not None and flame_end[tgt_r][tgt_c] > 0)
            else rows[tgt_r][tgt_c] > tick - 1
        ):
            if sign > 0:
                if x < limit:
                    x = min(raw, limit)
            elif x > limit:
                x = max(raw, limit)
        cur_r, cur_c = (int(x), tc) if sign_r else (tr, int(x))
        if fill_rows is not None and fill_rows[cur_r][cur_c] <= tick:
            return False, (x if sign_r else r0), (c0 if sign_r else x)
        if tick > shield_until:
            if flame_end is not None and flame_end[cur_r][cur_c] > 0:
                if tick <= flame_end[cur_r][cur_c] or next_threat[cur_r][cur_c] <= tick:  # type: ignore[index]
                    return False, (x if sign_r else r0), (c0 if sign_r else x)
            elif rows[cur_r][cur_c] <= tick:
                return False, (x if sign_r else r0), (c0 if sign_r else x)
    return True, (x if sign_r else r0), (c0 if sign_r else x)


# Order in which a decision-consistent escape tries the moves: the four directions, then standing still.
_ESCAPE_MOVE_ORDER: tuple[int, ...] = (1, 2, 3, 4, 0)


def _decision_escape(
    state: GameState,
    rows: list[list[int]],
    walkable: list[list[bool]],
    bomb_tiles: set[tuple[int, int]],
    player: PlayerState,
    r: float,
    c: float,
    t: int,
    k: int,
    memo: dict[tuple, bool],
    shield_until: int,
    pickups: dict[tuple[int, int], PowerUpType] | None = None,
    consumed: frozenset[tuple[int, int]] = frozenset(),
    flame_end: list[list[int]] | None = None,
    next_threat: list[list[int]] | None = None,
    fill_rows: list[list[int]] | None = None,
) -> bool:
    """True if a decision-consistent escape exists for ``player`` standing alive at ``(r, c)`` at tick ``t``.

    ``t`` is an absolute tick counted from the start of the decision whose ``rows`` are given, and a
    boundary of whole ``k``-tick commitments. An escape is a sequence of whole decisions, each one move
    (standing still included) held for ``k`` ticks under the per-tick flame guard, after which the
    player stands alive at a boundary on a tile with no pending blast. The player never places a bomb
    and never pushes one (a move that kicks is not available). The player dies on a tile that has
    started burning unless a shield covers the tick (``shield_until``). Power-ups of ``pickups`` that the
    player walks over change its stats (``consumed`` are the ones already collected). ``memo`` maps the
    node (position rounded to 3 decimals, ``t``, speed, kick, bomb-pass, ``shield_until``, ``consumed``)
    to the result and may be shared by every search over the same ``rows``, ``walkable``, ``bomb_tiles``
    and ``pickups``.
    """
    tr, tc = int(r), int(c)
    if flame_end is not None and flame_end[tr][tc] > 0:
        if t >= flame_end[tr][tc] and next_threat[tr][tc] - t > BOMB_TIMER:  # type: ignore[index]
            return True
    elif rows[tr][tc] - t > BOMB_TIMER:
        return True
    key = (round(r, 3), round(c, 3), t, player.speed, player.can_kick, player.bomb_pass, shield_until, consumed)
    cached = memo.get(key)
    if cached is not None:
        return cached
    result = False
    # The continuous-time search is a necessary condition once the shield has expired.
    if t < shield_until or _timed_escape(
        rows, walkable, bomb_tiles, r, c, player.speed, player.bomb_pass, t, flame_end, next_threat
    ):
        arrival = t + k
        for move in _ESCAPE_MOVE_ORDER:
            if move == int(MoveAction.NOOP):
                if (fill_rows is not None and fill_rows[tr][tc] <= arrival) or (
                    arrival > shield_until
                    and (
                        (next_threat[tr][tc] <= arrival or (flame_end[tr][tc] > t and flame_end[tr][tc] > shield_until))  # type: ignore[index]
                        if (flame_end is not None and flame_end[tr][tc] > 0)
                        else rows[tr][tc] <= arrival
                    )
                ):
                    continue
                nr, nc = r, c
                next_player, next_shield, next_consumed = player, shield_until, consumed
            else:
                moved = _move_aligned(
                    player, move, rows, walkable, bomb_tiles, k, t, shield_until, r, c, pickups,
                    flame_end, next_threat, fill_rows,
                )
                if moved is None:
                    alive, nr, nc, kicked, next_player, next_shield, next_consumed = _move_engine(
                        state, player, move, rows, k, t, shield_until, r, c, pickups, consumed,
                        flame_end, next_threat, fill_rows,
                    )
                    if kicked:
                        continue
                else:
                    alive, nr, nc = moved
                    next_player, next_shield, next_consumed = player, shield_until, consumed
                if not alive:
                    continue
            if _decision_escape(
                state, rows, walkable, bomb_tiles, next_player, nr, nc, arrival, k, memo, next_shield,
                pickups, next_consumed, flame_end, next_threat, fill_rows,
            ):
                result = True
                break
    memo[key] = result
    return result


def _relocate_rolling_bombs(state: GameState) -> GameState:
    """``state`` with every rolling bomb at rest on the last tile of its path (``_roll_path``).

    The escape search treats bombs as static obstacles. A rolling bomb outruns any player, so for
    the player's collisions it counts as already standing where it will stop; a bomb pushed against an
    obstacle (its velocity is zeroed by the engine before any player moves) stays on its own tile.
    Returns ``state`` itself when no bomb is moving, otherwise a shallow copy holding clones of the bombs
    that were moved.
    """
    moving = [b for b in state.bombs if b.velocity_r != 0.0 or b.velocity_c != 0.0]
    if not moving:
        return state
    resting: dict[int, BombState] = {}
    for bomb in moving:
        tr, tc = _roll_path(state, bomb)[-1]
        still = bomb.clone()
        still.r, still.c = tr + 0.5, tc + 0.5
        still.velocity_r = still.velocity_c = 0.0
        resting[bomb.id] = still
    shadow = copy.copy(state)
    shadow.bombs = [resting.get(b.id, b) for b in state.bombs]
    return shadow


def _kick_rollout_survives(state: GameState, player_id: int, world_move: int, k: int) -> bool:
    """Survival of ``world_move`` held for ``k`` ticks when it pushes a bomb: an engine rollout.

    The decision is played on a clone of ``state`` with the opponent standing still and the flame guard,
    then the blast model (``commitment_rows``) and the decision-consistent escape are applied to the
    resulting state.
    """
    rolled = state.clone()
    noop = int(MoveAction.NOOP)
    for _ in range(k):
        move = noop if (world_move != noop and move_enters_flame(rolled, player_id, world_move)) else world_move
        actions = [(noop, 0), (noop, 0)]
        actions[player_id] = (move, 0)
        BombermanPhysics.step(rolled, actions)
        if not rolled.players[player_id].alive:
            return False
    player = rolled.players[player_id]
    rows = commitment_rows(rolled, compute_danger_map(rolled))
    fe_rolled, nt_rolled = _flame_lifetime_tables(rolled)
    pr, pc = int(player.r), int(player.c)
    if fe_rolled is None or fe_rolled[pr][pc] == 0:
        if rows[pr][pc] > BOMB_TIMER:
            return True
    resting = _relocate_rolling_bombs(rolled)
    walkable = (resting.grid == TileType.EMPTY).tolist()
    bomb_tiles = {b.tile for b in resting.bombs}
    shield_rolled, fill_rolled = _shield_and_fill_rows(rolled, player, fe_rolled)
    return _decision_escape(
        resting, rows, walkable, bomb_tiles, player, player.r, player.c, 0, k, {}, shield_rolled,
        _movement_pickups(resting), frozenset(), fe_rolled, nt_rolled, fill_rolled,
    )


def _move_survives(
    state: GameState,
    player: PlayerState,
    world_move: int,
    rows: list[list[int]],
    walkable: list[list[bool]],
    bomb_tiles: set[tuple[int, int]],
    ticks: int,
    memo: dict[tuple, bool],
    shield_until: int,
    pickups: dict[tuple[int, int], PowerUpType] | None = None,
    flame_end: list[list[int]] | None = None,
    next_threat: list[list[int]] | None = None,
    fill_rows: list[list[int]] | None = None,
) -> bool:
    """Execute ``world_move`` for ``ticks`` ticks, then require a decision-consistent escape from where the player stands.

    A move that pushes a bomb is resolved by ``_kick_rollout_survives``.
    """
    consumed: frozenset[tuple[int, int]] = frozenset()
    if world_move == int(MoveAction.NOOP):
        tr, tc = player.tile
        if (fill_rows is not None and fill_rows[tr][tc] <= ticks) or (
            ticks > shield_until
            and (
                (next_threat[tr][tc] <= ticks or flame_end[tr][tc] > shield_until)  # type: ignore[index]
                if (flame_end is not None and flame_end[tr][tc] > 0)
                else rows[tr][tc] <= ticks
            )
        ):
            return False
        r, c = player.r, player.c
    else:
        moved = _move_aligned(
            player, world_move, rows, walkable, bomb_tiles, ticks, 0, shield_until, None, None, pickups,
            flame_end, next_threat, fill_rows,
        )
        if moved is None:
            alive, r, c, kicked, player, shield_until, consumed = _move_engine(
                state, player, world_move, rows, ticks, 0, shield_until, None, None, pickups,
                frozenset(), flame_end, next_threat, fill_rows,
            )
            if kicked:
                return _kick_rollout_survives(state, player.id, world_move, ticks)
        else:
            alive, r, c = moved
        if not alive:
            return False
    tr, tc = int(r), int(c)
    if flame_end is not None and flame_end[tr][tc] > 0:
        if ticks >= flame_end[tr][tc] and next_threat[tr][tc] - ticks > BOMB_TIMER:  # type: ignore[index]
            return True
    elif rows[tr][tc] - ticks > BOMB_TIMER:
        return True
    return _decision_escape(
        state, rows, walkable, bomb_tiles, player, r, c, ticks, ticks, memo, shield_until, pickups, consumed,
        flame_end, next_threat, fill_rows,
    )


def prune_committed_fatal_actions(
    state: GameState,
    player_id: int,
    masks: dict[str, np.ndarray],
    danger_map: np.ndarray,
    decision_interval: int,
    ego_perspective: bool = True,
    rows: list[list[int]] | None = None,
    share_memo: bool = True,
    flame_end: list[list[int]] | None = None,
    next_threat: list[list[int]] | None = None,
    place_cache: dict[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], bool, bool]:
    """Remove from ``masks`` every legal action that is fatal once committed for a whole decision.

    An action is fatal when, with bombs exploding and tiles being filled at the ticks of ``commitment_rows``
    (chain-aware, a rolling bomb detonating anywhere on its path) and active flames lasting through
    ``flame_end`` before consulting ``next_threat``, an inert opponent and the action held for
    ``decision_interval`` ticks, the player either dies during those ticks or is left with no
    decision-consistent escape (see ``_decision_escape``). A move that pushes a bomb is simulated with the
    engine. ``PLACE_BOMB`` adds the placer's new bomb with a full fuse and holds position. A shield
    protects the player only for its own ticks, and not at all while a fill is pending; a player whose shield
    outlasts every known threat (the latest explosion tick plus the flame duration), a dead player, and a
    decision with no danger within reach and no legal placement are returned unchanged.

    ``rows`` are the explosion ticks (``commitment_rows``), computed when ``None``; ``flame_end`` and
    ``next_threat`` are computed when ``None`` and burning tiles exist. With ``share_memo`` the escape
    searches of all moves of the decision share one memo.

    When every legal move is fatal the masks are returned unchanged (a doomed decision).

    Returns:
        ``(masks, pruned, doomed)``: the input ``masks`` object itself when nothing was removed,
        otherwise new arrays; ``pruned`` is True if at least one action was removed and ``doomed`` is
        True for a doomed decision. The input masks are never modified.
    """
    player = state.players[player_id]
    if not player.alive:
        return masks, False, False
    pr, pc = player.tile
    if not (0 <= pr < GRID_SIZE and 0 <= pc < GRID_SIZE):
        return masks, False, False

    move_mask = masks["move_mask"]
    bomb_mask = masks["bomb_mask"]
    place_legal = bool(bomb_mask[BombAction.PLACE_BOMB])
    has_threat = has_pending_threat(state)
    if not (has_threat or place_legal):
        return masks, False, False

    flip = ego_perspective and player_id == 1
    k = decision_interval
    reach = math.ceil(k * player.speed * DT) + 1

    if rows is None:
        rows = commitment_rows(state, danger_map)
    if flame_end is None:
        flame_end, next_threat = _flame_lifetime_tables(state)
    shield_until, fill_rows = _shield_and_fill_rows(state, player, flame_end)
    shield_covers_moves = (
        fill_rows is None and shield_until > 0 and shield_until >= _latest_tick(rows, flame_end, next_threat) + FLAME_DURATION
    )
    if shield_covers_moves and shield_until >= BOMB_TIMER + FLAME_DURATION:
        return masks, False, False

    check_moves = has_threat and not shield_covers_moves and _scope_has_danger(rows, pr, pc, reach)
    check_place = place_legal
    if not (check_moves or check_place):
        return masks, False, False

    walkable = (state.grid == TileType.EMPTY).tolist()
    search_state = _relocate_rolling_bombs(state)
    bomb_tiles = {b.tile for b in search_state.bombs}
    pickups = _movement_pickups(state)
    memo: dict[tuple, bool] = {}
    fatal_moves: list[int] = []
    noop_fatal = False
    n_legal = int(np.count_nonzero(move_mask))

    if check_moves:
        for ego_move in range(5):
            if not move_mask[ego_move]:
                continue
            world_move = _FLIP_MOVE[ego_move] if flip else ego_move
            if world_move != int(MoveAction.NOOP) and not _path_has_danger(rows, pr, pc, world_move, reach):
                continue
            if not share_memo:
                memo = {}
            if not _move_survives(
                search_state, player, world_move, rows, walkable, bomb_tiles, k, memo, shield_until, pickups,
                flame_end, next_threat, fill_rows,
            ):
                fatal_moves.append(ego_move)
                noop_fatal = noop_fatal or world_move == int(MoveAction.NOOP)
        if len(fatal_moves) == n_legal and n_legal > 0:
            return masks, False, True

    place_fatal = False
    if check_place:
        if noop_fatal:
            place_fatal = True
        else:
            overlapping = {
                p.id for p in state.players if p.alive and BombermanPhysics.player_overlaps_tile(p, pr, pc)
            }
            placed = BombState(
                id=state.next_bomb_id,
                owner_id=player.id,
                r=pr + 0.5,
                c=pc + 0.5,
                timer=BOMB_TIMER,
                blast_radius=player.blast_radius,
                overlapping_players=overlapping,
            )
            hypothetical = copy.copy(state)
            hypothetical.bombs = state.bombs + [placed]
            hyp_danger = compute_danger_map(hypothetical)
            rows_place = commitment_rows(hypothetical, hyp_danger)
            if place_cache is not None:
                place_cache["state"] = hypothetical
                place_cache["danger"] = hyp_danger
                place_cache["rows"] = rows_place
            next_threat_place: list[list[int]] | None = None
            if flame_end is not None:
                hyp_no_flame = copy.copy(hypothetical)
                hyp_no_flame.flame_timer = _ZERO_FLAMES
                next_threat_place = commitment_rows(hyp_no_flame, compute_danger_map(hyp_no_flame))
            if (
                fill_rows is None
                and shield_until > 0
                and shield_until >= _latest_tick(rows_place, flame_end, next_threat_place) + FLAME_DURATION
            ):
                place_fatal = False
            else:
                hypothetical = copy.copy(search_state)
                hypothetical.bombs = search_state.bombs + [placed]
                place_fatal = not _move_survives(
                    hypothetical, player, int(MoveAction.NOOP), rows_place, walkable,
                    bomb_tiles | {(pr, pc)}, k, {}, shield_until, pickups, flame_end, next_threat_place,
                    fill_rows,
                )

    if not fatal_moves and not place_fatal:
        return masks, False, False
    new_move = move_mask.copy()
    new_bomb = bomb_mask.copy()
    for ego_move in fatal_moves:
        new_move[ego_move] = False
    if place_fatal:
        new_bomb[BombAction.PLACE_BOMB] = False
    return {"move_mask": new_move, "bomb_mask": new_bomb}, True, False


def movement_model_diverges(
    state: GameState,
    player_id: int,
    world_move: int,
    place: bool,
    decision_interval: int,
) -> bool:
    """True if the filter's first-decision movement model disagrees with the guarded inert-opponent rollout.

    Compares ``(alive, r, c)`` predicted by the filter's movement model against the engine's first
    ``decision_interval`` ticks with the per-tick flame guard and an inert opponent.
    """
    noop = int(MoveAction.NOOP)
    move = noop if place else int(world_move)

    rolled = state.clone()
    for tick_idx in range(decision_interval):
        act = noop if (move != noop and move_enters_flame(rolled, player_id, move)) else move
        actions = [(noop, 0), (noop, 0)]
        actions[player_id] = (act, int(place and tick_idx == 0))
        BombermanPhysics.step(rolled, actions)
    ep = rolled.players[player_id]

    player = state.players[player_id]
    if not player.alive:
        return bool(ep.alive)

    k = decision_interval
    flame_end, next_threat = _flame_lifetime_tables(state)
    shield_until, fill_rows = _shield_and_fill_rows(state, player, flame_end)

    if place:
        pr, pc = player.tile
        overlapping = {
            p.id for p in state.players if p.alive and BombermanPhysics.player_overlaps_tile(p, pr, pc)
        }
        placed = BombState(
            id=state.next_bomb_id,
            owner_id=player.id,
            r=pr + 0.5,
            c=pc + 0.5,
            timer=BOMB_TIMER,
            blast_radius=player.blast_radius,
            overlapping_players=overlapping,
        )
        hypothetical = copy.copy(state)
        hypothetical.bombs = state.bombs + [placed]
        rows = commitment_rows(hypothetical, compute_danger_map(hypothetical))
        if flame_end is not None:
            hyp_no_flame = copy.copy(hypothetical)
            hyp_no_flame.flame_timer = _ZERO_FLAMES
            next_threat = commitment_rows(hyp_no_flame, compute_danger_map(hyp_no_flame))
    else:
        rows = commitment_rows(state, compute_danger_map(state))

    if move == noop:
        tr, tc = player.tile
        f_alive = not (
            (fill_rows is not None and fill_rows[tr][tc] <= k)
            or (
                k > shield_until
                and (
                    (next_threat[tr][tc] <= k or flame_end[tr][tc] > shield_until)  # type: ignore[index]
                    if (flame_end is not None and flame_end[tr][tc] > 0)
                    else rows[tr][tc] <= k
                )
            )
        )
        f_r, f_c = player.r, player.c
    else:
        walkable = (state.grid == TileType.EMPTY).tolist()
        search_state = _relocate_rolling_bombs(state)
        bomb_tiles = {b.tile for b in search_state.bombs}
        pickups = _movement_pickups(state)
        moved = _move_aligned(
            player, move, rows, walkable, bomb_tiles, k, 0, shield_until, None, None, pickups,
            flame_end, next_threat, fill_rows,
        )
        if moved is None:
            f_alive, f_r, f_c, kicked, *_ = _move_engine(
                search_state, player, move, rows, k, 0, shield_until, None, None, pickups,
                frozenset(), flame_end, next_threat, fill_rows,
            )
            if kicked:
                return False
        else:
            f_alive, f_r, f_c = moved

    if f_alive != ep.alive:
        return True
    return f_alive and (abs(f_r - ep.r) > 1e-9 or abs(f_c - ep.c) > 1e-9)


class SafetyActionFilter:
    """Computes valid action masks to eliminate trivial 1-tick suicide actions and syntax violations."""

    def __init__(
        self,
        enabled: bool = True,
        escape_guidance_prob: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.enabled = enabled
        self.escape_guidance_prob = float(np.clip(escape_guidance_prob, 0.0, 1.0))
        self.rng = rng if rng is not None else np.random.default_rng()

    def get_action_mask(
        self,
        state: GameState,
        player_id: int,
        ego_perspective: bool = True,
        danger_map: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Compute boolean action masks for move and bomb sub-actions.

        ``danger_map`` is the state's world-frame danger map (see ``compute_danger_map``); it is
        computed when ``None``.

        Returns:
            dict with 'move_mask' (5, bool) and 'bomb_mask' (2, bool).
            If ego_perspective is True, masks correspond to the player's ego view.
        """
        # All actions valid by default
        move_mask = np.ones(5, dtype=bool)
        bomb_mask = np.ones(2, dtype=bool)

        if not self.enabled:
            return {"move_mask": move_mask, "bomb_mask": bomb_mask}

        player = state.players[player_id]
        if not player.alive:
            return {"move_mask": move_mask, "bomb_mask": bomb_mask}

        # Hard syntax checks on bomb placement: always enforced when filter enabled
        cur_tr, cur_tc = player.tile
        active_bombs = sum(1 for b in state.bombs if b.owner_id == player.id)
        if active_bombs >= player.max_bombs:
            bomb_mask[BombAction.PLACE_BOMB] = False

        if any(b.tile == (cur_tr, cur_tc) for b in state.bombs):
            bomb_mask[BombAction.PLACE_BOMB] = False

        if 0 <= cur_tr < GRID_SIZE and 0 <= cur_tc < GRID_SIZE:
            if state.flame_timer[cur_tr, cur_tc] > 0:
                bomb_mask[BombAction.PLACE_BOMB] = False

        # Shielded players are immune to flames, so movement filtering is skipped
        skip_move_filter = player.shield_timer > 0

        if not skip_move_filter:
            # Check lethal flame risk for each move action
            step_dist = player.speed * 0.05
            pr, pc = player.r, player.c

            min_bound = PLAYER_HALF_SIZE
            max_bound = GRID_SIZE - PLAYER_HALF_SIZE

            move_deltas = (
                (MoveAction.NOOP, 0.0, 0.0),
                (MoveAction.UP, -step_dist, 0.0),
                (MoveAction.DOWN, step_dist, 0.0),
                (MoveAction.LEFT, 0.0, -step_dist),
                (MoveAction.RIGHT, 0.0, step_dist),
            )

            world_move_safe = {}
            for m_act, dr, dc in move_deltas:
                raw_r = pr + dr
                raw_c = pc + dc
                target_r = min_bound if raw_r < min_bound else (max_bound if raw_r > max_bound else raw_r)
                target_c = min_bound if raw_c < min_bound else (max_bound if raw_c > max_bound else raw_c)
                target_tr = int(target_r)
                target_tc = int(target_c)

                # 1. Direct lethal destination on this tick
                if state.flame_timer[target_tr, target_tc] > 0:
                    world_move_safe[m_act] = False
                    continue

                # 2. Wall/Obstacle Flush Bump Check
                if m_act != MoveAction.NOOP:
                    p_clone = player.clone()
                    kick_impulses: list[Any] = []
                    BombermanPhysics.move_player(p_clone, m_act, state, kick_impulses=kick_impulses)
                    disp = abs(p_clone.r - pr) + abs(p_clone.c - pc)
                    if disp < 1e-4 and not kick_impulses:
                        world_move_safe[m_act] = False
                        continue

                world_move_safe[m_act] = True

            # Threat Escape Action Masking
            # When the player stands on a tile with danger_map > 0.0
            # AND escape guidance triggers (escape_guidance_prob):
            if 0 <= cur_tr < GRID_SIZE and 0 <= cur_tc < GRID_SIZE and state.bombs:
                if danger_map is None:
                    danger_map = compute_danger_map(state)
                if danger_map[cur_tr, cur_tc] > 0.0:
                    trigger_curriculum = (
                        self.escape_guidance_prob >= 1.0
                        or (self.escape_guidance_prob > 0.0 and self.rng.random() < self.escape_guidance_prob)
                    )
                    if trigger_curriculum:
                        escape_res = find_escape_waypoint(state, player, danger_map)
                        if escape_res is not None:
                            (nr, nc), _, _ = escape_res
                            target_r = nr + 0.5
                            target_c = nc + 0.5
                            curr_dist = abs(pr - target_r) + abs(pc - target_c)

                            # 1. Mask out NOOP so agent cannot freeze in place
                            world_move_safe[MoveAction.NOOP] = False

                            # 2. Only keep cardinal movement actions that strictly reduce distance
                            for m_act in (MoveAction.UP, MoveAction.DOWN, MoveAction.LEFT, MoveAction.RIGHT):
                                if not world_move_safe.get(m_act, False):
                                    continue
                                p_clone = player.clone()
                                dummy_kicks: list[Any] = []
                                BombermanPhysics.move_player(p_clone, m_act, state, kick_impulses=dummy_kicks)
                                new_dist = abs(p_clone.r - target_r) + abs(p_clone.c - target_c)
                                if new_dist >= curr_dist - 1e-4:
                                    world_move_safe[m_act] = False

                            # 3. Fallback: if no action reduces distance, keep at least primary cardinal direction
                            if not any(world_move_safe.get(m, False) for m in (MoveAction.UP, MoveAction.DOWN, MoveAction.LEFT, MoveAction.RIGHT)):
                                if nr < cur_tr:
                                    prim = MoveAction.UP
                                elif nr > cur_tr:
                                    prim = MoveAction.DOWN
                                elif nc < cur_tc:
                                    prim = MoveAction.LEFT
                                elif nc > cur_tc:
                                    prim = MoveAction.RIGHT
                                else:
                                    prim = None

                                if prim is not None:
                                    world_move_safe[prim] = True
                                else:
                                    world_move_safe[MoveAction.NOOP] = True

            # Ensure at least one action remains unmasked (fallback to NOOP)
            if not any(world_move_safe.values()):
                world_move_safe[MoveAction.NOOP] = True

            # Apply to move_mask
            for m_act in MoveAction:
                is_safe = world_move_safe[m_act]
                if ego_perspective and player_id == 1:
                    # Map world action to ego action
                    ego_m, _ = flip_action_to_ego((int(m_act), 0), 1)
                    move_mask[ego_m] = is_safe
                else:
                    move_mask[int(m_act)] = is_safe

        # Self-trap filter: never place a bomb without a reachable escape tile
        if bomb_mask[BombAction.PLACE_BOMB] and not is_bomb_placement_safe(state, player_id):
            bomb_mask[BombAction.PLACE_BOMB] = False

        return {"move_mask": move_mask, "bomb_mask": bomb_mask}

    def filter_action(
        self,
        state: GameState,
        player_id: int,
        action: tuple[int, int] | list[int] | np.ndarray | int,
        ego_perspective: bool = True,
    ) -> tuple[int, int]:
        """Filter an action, replacing masked choices with safe alternatives."""
        if not self.enabled:
            if isinstance(action, (tuple, list, np.ndarray)):
                return (int(action[0]), int(action[1]) if len(action) > 1 else int(BombAction.NOOP))
            val = int(action)
            return (int(MoveAction.NOOP), int(BombAction.PLACE_BOMB)) if val == 5 else (val, int(BombAction.NOOP))

        if isinstance(action, (tuple, list, np.ndarray)):
            m_act = int(action[0])
            b_act = int(action[1]) if len(action) > 1 else int(BombAction.NOOP)
        else:
            val = int(action)
            if val == 5:
                m_act = int(MoveAction.NOOP)
                b_act = int(BombAction.PLACE_BOMB)
            else:
                m_act = val
                b_act = int(BombAction.NOOP)

        masks = self.get_action_mask(state, player_id, ego_perspective=ego_perspective)

        # Filter move action
        if not masks["move_mask"][m_act]:
            # Fallback to NOOP if safe, else first safe move
            if masks["move_mask"][int(MoveAction.NOOP)]:
                m_act = int(MoveAction.NOOP)
            else:
                safe_moves = np.where(masks["move_mask"])[0]
                m_act = int(safe_moves[0]) if len(safe_moves) > 0 else int(MoveAction.NOOP)

        # Filter bomb action
        if not masks["bomb_mask"][b_act]:
            b_act = int(BombAction.NOOP)

        return (m_act, b_act)
