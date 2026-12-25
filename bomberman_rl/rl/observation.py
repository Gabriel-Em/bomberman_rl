"""Vectorized ego-centric observation builder for 1v1 Bomberman.

Constructs 23x9x9 spatial feature tensors and 19-float normalized scalar vectors
with canonical 180-degree perspective invariance for self-play agents.
"""

from __future__ import annotations
import math
from collections import deque
from typing import Any
import numpy as np

from bomberman_rl.engine.config import (
    GRID_SIZE,
    MAX_TICKS,
    BOMB_TIMER,
    FLAME_DURATION,
    MAX_BLAST_RADIUS,
    MAX_BOMBS_LIMIT,
    MAX_PLAYER_SPEED,
    BASE_PLAYER_SPEED,
    SHIELD_DURATION,
    TileType,
    MoveAction,
    BombAction,
)
from bomberman_rl.engine.state import GameState, PlayerState, BombState
from bomberman_rl.engine.physics import BombermanPhysics

# Spatial channel layout (ego frame). Channels 0..WORLD_CHANNELS-1 are player-independent and computed
# once per tick; the remaining channels are filled per ego player.
CH_EMPTY = 0
CH_PILLAR = 1
CH_BRICK = 2
CH_BOMB = 3
CH_BOMB_TIMER = 4
CH_BOMB_RADIUS = 5
CH_BOMB_VEL_R = 6
CH_BOMB_VEL_C = 7
CH_DANGER = 8
CH_FLAME = 9
# One-hot power-up block: channel = CH_POWERUP_BASE + int(PowerUpType) - 1, values in {0.0, 1.0}.
CH_POWERUP_BASE = 10
CH_SELF = 19
CH_OPP = 20
CH_REACH = 21
CH_OWN_BOMB = 22
WORLD_CHANNELS = 19
SPATIAL_CHANNELS = 23
SCALAR_DIM = 19


def flip_action_to_world(
    action: tuple[int, int] | list[int] | np.ndarray | int,
    player_id: int,
) -> tuple[int, int]:
    """Convert an agent's ego-centric action to world-coordinate space.

    For Player 0 (Top-Left spawn): identity.
    For Player 1 (Bottom-Right spawn): rotates directional moves 180 degrees
    (UP <-> DOWN, LEFT <-> RIGHT), leaving NOOP and bomb placement invariant.
    """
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

    if player_id == 0:
        return (m_act, b_act)

    # Player 1 action flip
    if m_act == MoveAction.UP:
        flipped_m = int(MoveAction.DOWN)
    elif m_act == MoveAction.DOWN:
        flipped_m = int(MoveAction.UP)
    elif m_act == MoveAction.LEFT:
        flipped_m = int(MoveAction.RIGHT)
    elif m_act == MoveAction.RIGHT:
        flipped_m = int(MoveAction.LEFT)
    else:
        flipped_m = m_act

    return (flipped_m, b_act)


def flip_action_to_ego(
    action: tuple[int, int] | list[int] | np.ndarray | int,
    player_id: int,
) -> tuple[int, int]:
    """Convert a world-coordinate action to the agent's ego-centric space.

    Symmetric to flip_action_to_world since 180-degree reflection is self-inverting.
    """
    return flip_action_to_world(action, player_id)


def compute_danger_map(state: GameState, out: np.ndarray | None = None) -> np.ndarray:
    """Pre-compute the Chain-Aware Danger / Time-to-Impact Map in world coordinates.

    Accounts for immediate and recursive chain detonations across all active bombs.
    For every tile in a future blast path, stores
    max(1.0 - effective_ticks_to_explosion / BOMB_TIMER, 1.0 / BOMB_TIMER), so a tile is in a
    blast path if and only if its danger is strictly positive.
    If an active flame is already present on the tile, sets the value to 1.0.

    With sudden death on, a tile that is filled within BOMB_TIMER ticks has the same encoding for the ticks
    left before the fill, combined with the bomb danger by maximum, and a bomb standing on such a tile
    explodes when the tile is filled if that comes before its fuse ends. A filled tile is a pillar (danger 0).
    """
    if out is None:
        danger_map = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    else:
        danger_map = out
        danger_map.fill(0.0)

    # Active flame tiles are immediately lethal (0 ticks to impact)
    has_flames = bool(state.flame_timer.any())
    if has_flames:
        danger_map[state.flame_timer > 0] = 1.0

    fill = state.fill_countdown(BOMB_TIMER)
    if fill is not None:
        fill_danger = np.maximum(1.0 - fill * (1.0 / BOMB_TIMER), 1.0 / BOMB_TIMER).astype(np.float32)
        fill_danger[fill == 0] = 0.0
        np.maximum(danger_map, fill_danger, out=danger_map)

    if not state.bombs:
        return danger_map

    # Multi-wave chain-reaction event simulation
    # Track the earliest explosion tick each tile experiences
    curr_grid = state.grid.ravel().tolist()
    bombs = state.bombs
    bomb_timers = {b.id: int(b.timer) for b in bombs}
    if fill is not None:
        # A bomb on a tile that is filled before its fuse ends explodes at the fill
        for b in bombs:
            tr, tc = b.tile
            if 0 <= tr < GRID_SIZE and 0 <= tc < GRID_SIZE:
                left = int(fill[tr, tc])
                if 0 < left < bomb_timers[b.id]:
                    bomb_timers[b.id] = left
    detonated_ids: set[int] = set()
    tile_earliest_tick: dict[int, int] = {}
    n_bombs = len(bombs)
    pillar = int(TileType.PILLAR)
    brick = int(TileType.BRICK)
    empty = int(TileType.EMPTY)
    overlap_fn = BombermanPhysics.bomb_overlaps_tile

    while len(detonated_ids) < n_bombs:
        # Find undetonated bomb with minimum remaining timer
        min_timer = None
        for b in bombs:
            if b.id not in detonated_ids:
                t = bomb_timers[b.id]
                if min_timer is None or t < min_timer:
                    min_timer = t

        if min_timer is None:
            break

        event_tick = min_timer
        wave = [b for b in bombs if b.id not in detonated_ids and bomb_timers[b.id] <= event_tick]
        for b in wave:
            detonated_ids.add(b.id)

        destroyed_in_this_wave: set[int] = set()

        while wave:
            b = wave.pop(0)
            br = math.floor(b.r)
            bc = math.floor(b.c)

            # Bomb center tile is in blast path
            if 0 <= br < GRID_SIZE and 0 <= bc < GRID_SIZE:
                cidx = br * GRID_SIZE + bc
                prev = tile_earliest_tick.get(cidx, 9999)
                if event_tick < prev:
                    tile_earliest_tick[cidx] = event_tick

                # Center tile overlap: trigger any other undetonated bomb overlapping center tile
                if len(detonated_ids) < n_bombs:
                    for other_b in bombs:
                        if other_b.id not in detonated_ids and overlap_fn(other_b, br, bc):
                            detonated_ids.add(other_b.id)
                            bomb_timers[other_b.id] = event_tick
                            wave.append(other_b)

                # Raycast along 4 cardinal directions
                rad = b.blast_radius
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    rr = br
                    cc = bc
                    for _ in range(rad):
                        rr += dr
                        cc += dc

                        if rr < 0 or rr >= GRID_SIZE or cc < 0 or cc >= GRID_SIZE:
                            break

                        idx = rr * GRID_SIZE + cc
                        cell = curr_grid[idx]
                        if cell == pillar:
                            break

                        prev_t = tile_earliest_tick.get(idx, 9999)
                        if event_tick < prev_t:
                            tile_earliest_tick[idx] = event_tick

                        if idx in destroyed_in_this_wave:
                            break

                        if cell == brick:
                            destroyed_in_this_wave.add(idx)
                            break

                        if len(detonated_ids) < n_bombs:
                            for other_b in bombs:
                                if other_b.id not in detonated_ids and overlap_fn(other_b, rr, cc):
                                    detonated_ids.add(other_b.id)
                                    bomb_timers[other_b.id] = event_tick
                                    wave.append(other_b)

        # After the wave finishes, destroyed bricks become empty for future waves
        for idx in destroyed_in_this_wave:
            curr_grid[idx] = empty

    # Populate danger map from tile_earliest_tick
    inv_bt = 1.0 / float(BOMB_TIMER)
    flat_danger = danger_map.ravel()
    for idx, ticks in tile_earliest_tick.items():
        dval = 1.0 - float(ticks) * inv_bt
        if dval < inv_bt:
            dval = inv_bt
        if dval > flat_danger[idx]:
            flat_danger[idx] = dval

    # Preserve 1.0 for active flames
    if has_flames:
        danger_map[state.flame_timer > 0] = 1.0
    return danger_map


_NEIGHBORS_81: tuple[tuple[int, ...], ...] = tuple(
    tuple(
        nr * GRID_SIZE + nc
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
        for nr, nc in ((idx // GRID_SIZE + dr, idx % GRID_SIZE + dc),)
        if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE
    )
    for idx in range(GRID_SIZE * GRID_SIZE)
)
_REACH_VALUES: tuple[float, ...] = tuple(np.float32(1.0 - float(d) / 8.0) for d in range(9))


def compute_reachable_safe_tiles(
    state: GameState,
    player: PlayerState,
    out: np.ndarray | None = None,
    start_tile: tuple[int, int] | None = None,
    grid: np.ndarray | None = None,
    flame_timer: np.ndarray | None = None,
    bomb_tiles: set[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Flood-fill (BFS) from player tile up to depth 8 over passable tiles.

    Tile values are 1.0 - dist / 8.0.
    A tile is passable if:
    1. It is within the 9x9 grid.
    2. grid == TileType.EMPTY.
    3. flame_timer == 0 (not currently burning).
    4. Does not contain a bomb, unless the player has bomb_pass.
    """
    if out is None:
        flood_map = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    else:
        flood_map = out
        flood_map.fill(0.0)

    if not player.alive:
        return flood_map

    if start_tile is None:
        pr, pc = player.tile
    else:
        pr, pc = start_tile

    if not (0 <= pr < GRID_SIZE and 0 <= pc < GRID_SIZE):
        return flood_map

    eff_grid = state.grid if grid is None else grid
    eff_flames = state.flame_timer if flame_timer is None else flame_timer
    walkable = ((eff_grid == TileType.EMPTY) & (eff_flames == 0)).ravel().tolist()
    if not player.bomb_pass:
        if bomb_tiles is None:
            for b in state.bombs:
                br, bc = b.tile
                if 0 <= br < GRID_SIZE and 0 <= bc < GRID_SIZE:
                    walkable[br * GRID_SIZE + bc] = False
        else:
            for br, bc in bomb_tiles:
                if 0 <= br < GRID_SIZE and 0 <= bc < GRID_SIZE:
                    walkable[br * GRID_SIZE + bc] = False

    start_idx = pr * GRID_SIZE + pc
    visited = [False] * (GRID_SIZE * GRID_SIZE)
    visited[start_idx] = True
    flat_out = flood_map.ravel()
    flat_out[start_idx] = 1.0

    # BFS over flat 0..80 indices
    queue: deque[tuple[int, int]] = deque([(start_idx, 0)])
    neighbors = _NEIGHBORS_81
    reach_vals = _REACH_VALUES

    while queue:
        idx, dist = queue.popleft()
        next_dist = dist + 1
        val = reach_vals[next_dist]
        for nidx in neighbors[idx]:
            if not visited[nidx] and walkable[nidx]:
                visited[nidx] = True
                flat_out[nidx] = val
                if next_dist < 8:
                    queue.append((nidx, next_dist))

    return flood_map


class ObservationBuilder:
    """Vectorized ego-centric observation generator with pre-allocated buffers.

    Pre-computes world-space channels once per tick, then maps to the perspective
    of Player 0 or Player 1 via 180-degree tensor rotation and velocity inversion.
    """

    def __init__(self) -> None:
        # Pre-allocated world-space buffer for the player-independent channels
        self._world_spatial = np.zeros((WORLD_CHANNELS, GRID_SIZE, GRID_SIZE), dtype=np.float32)
        self._world_danger = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
        self._world_bfs_p0 = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
        self._world_bfs_p1 = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)

        # Pre-allocated player ego observation buffers
        self._spatial_p0 = np.zeros((SPATIAL_CHANNELS, GRID_SIZE, GRID_SIZE), dtype=np.float32)
        self._spatial_p1 = np.zeros((SPATIAL_CHANNELS, GRID_SIZE, GRID_SIZE), dtype=np.float32)
        self._scalars_p0 = np.zeros(SCALAR_DIM, dtype=np.float32)
        self._scalars_p1 = np.zeros(SCALAR_DIM, dtype=np.float32)

    def _compute_world_channels(self, state: GameState, danger_map: np.ndarray | None = None) -> None:
        """Compute the player-independent world-space channels once per tick.

        ``danger_map`` is the state's chain-aware danger map; it is computed when ``None``."""
        self._world_spatial.fill(0.0)

        world = self._world_spatial

        # Passable empty tile, interior unbreakable pillar, breakable brick wall
        world[CH_EMPTY] = state.grid == TileType.EMPTY
        world[CH_PILLAR] = state.grid == TileType.PILLAR
        world[CH_BRICK] = state.grid == TileType.BRICK

        # Active bombs: presence, fuse, blast radius and velocity
        for b in state.bombs:
            tr, tc = b.tile
            if 0 <= tr < GRID_SIZE and 0 <= tc < GRID_SIZE:
                world[CH_BOMB, tr, tc] = 1.0
                world[CH_BOMB_TIMER, tr, tc] = float(b.timer) / float(BOMB_TIMER)
                world[CH_BOMB_RADIUS, tr, tc] = float(b.blast_radius) / float(MAX_BLAST_RADIUS)
                # Bomb velocity: 0.25 tiles/tick = 5.0 tiles/sec -> normalized to [-1, 1]
                world[CH_BOMB_VEL_R, tr, tc] = min(max(b.velocity_r / 0.25, -1.0), 1.0)
                world[CH_BOMB_VEL_C, tr, tc] = min(max(b.velocity_c / 0.25, -1.0), 1.0)

        # Chain-aware danger map
        if danger_map is None:
            danger_map = compute_danger_map(state, out=self._world_danger)
        world[CH_DANGER] = danger_map

        # Active flame remaining duration
        world[CH_FLAME] = state.flame_timer.astype(np.float32) / float(FLAME_DURATION)

        # One-hot power-up channels: one channel per power-up type
        pu_r, pu_c = np.nonzero(state.powerups)
        if pu_r.size:
            world[CH_POWERUP_BASE + state.powerups[pu_r, pu_c].astype(np.intp) - 1, pu_r, pu_c] = 1.0

    def _build_scalars(
        self,
        state: GameState,
        player_id: int,
        out: np.ndarray,
    ) -> np.ndarray:
        """Construct the normalized scalar telemetry vector."""
        self_p = state.players[player_id]
        opp_p = state.players[1 - player_id]

        if player_id == 0:
            self_r, self_c = self_p.r, self_p.c
            opp_r, opp_c = opp_p.r, opp_p.c
        else:
            self_r, self_c = 9.0 - self_p.r, 9.0 - self_p.c
            opp_r, opp_c = 9.0 - opp_p.r, 9.0 - opp_p.c

        # Sub-tile offsets and relative displacement in ego frame
        self_off_r = self_r - np.floor(self_r) - 0.5
        self_off_c = self_c - np.floor(self_c) - 0.5
        rel_dy = (opp_r - self_r) / 9.0
        rel_dx = (opp_c - self_c) / 9.0

        # Self stats
        self_bombs = sum(1 for b in state.bombs if b.owner_id == self_p.id)
        self_active_bombs_ratio = float(self_bombs) / float(self_p.max_bombs)
        self_max_bombs_norm = float(self_p.max_bombs) / float(MAX_BOMBS_LIMIT)
        self_blast_radius_norm = float(self_p.blast_radius) / float(MAX_BLAST_RADIUS)
        self_speed_norm = (self_p.speed - BASE_PLAYER_SPEED) / (MAX_PLAYER_SPEED - BASE_PLAYER_SPEED)
        self_kick = 1.0 if self_p.can_kick else 0.0
        self_pass = 1.0 if self_p.bomb_pass else 0.0
        self_shield = float(self_p.shield_timer) / float(SHIELD_DURATION)

        # Opponent stats
        opp_bombs = sum(1 for b in state.bombs if b.owner_id == opp_p.id)
        opp_active_bombs_ratio = float(opp_bombs) / float(opp_p.max_bombs)
        opp_max_bombs_norm = float(opp_p.max_bombs) / float(MAX_BOMBS_LIMIT)
        opp_blast_radius_norm = float(opp_p.blast_radius) / float(MAX_BLAST_RADIUS)
        opp_speed_norm = (opp_p.speed - BASE_PLAYER_SPEED) / (MAX_PLAYER_SPEED - BASE_PLAYER_SPEED)
        opp_kick = 1.0 if opp_p.can_kick else 0.0
        opp_pass = 1.0 if opp_p.bomb_pass else 0.0
        opp_shield = float(opp_p.shield_timer) / float(SHIELD_DURATION)

        # Match time remaining
        match_time = float(max(0, MAX_TICKS - state.tick)) / float(MAX_TICKS)

        # self offset (2), opp rel (2), self stats (7), opp stats (7), match time (1)
        out[0] = self_off_r
        out[1] = self_off_c
        out[2] = rel_dy
        out[3] = rel_dx
        out[4] = self_active_bombs_ratio
        out[5] = self_max_bombs_norm
        out[6] = self_blast_radius_norm
        out[7] = self_speed_norm
        out[8] = self_kick
        out[9] = self_pass
        out[10] = self_shield
        out[11] = opp_active_bombs_ratio
        out[12] = opp_max_bombs_norm
        out[13] = opp_blast_radius_norm
        out[14] = opp_speed_norm
        out[15] = opp_kick
        out[16] = opp_pass
        out[17] = opp_shield
        out[18] = match_time

        return out

    def build_both(
        self,
        state: GameState,
        copy: bool = True,
        danger_map: np.ndarray | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Compute ego observations for both players in a single vectorized pass.

        ``danger_map`` is the state's world-frame danger map (see ``compute_danger_map``);
        it is computed when ``None``."""
        self._compute_world_channels(state, danger_map)

        p0 = state.players[0]
        p1 = state.players[1]

        last = GRID_SIZE - 1

        # Player 0 ego coordinates (identical to world)
        tr0 = min(max(math.floor(p0.r), 0), last)
        tc0 = min(max(math.floor(p0.c), 0), last)
        opp_tr0 = min(max(math.floor(p1.r), 0), last)
        opp_tc0 = min(max(math.floor(p1.c), 0), last)

        # Player 1 ego coordinates (180-degree reflection)
        tr1 = min(max(math.floor(9.0 - p1.r), 0), last)
        tc1 = min(max(math.floor(9.0 - p1.c), 0), last)
        opp_tr1 = min(max(math.floor(9.0 - p0.r), 0), last)
        opp_tc1 = min(max(math.floor(9.0 - p0.c), 0), last)

        # Reachable safe tiles flood-fill for both players, computed in world coordinates.
        compute_reachable_safe_tiles(
            state,
            p0,
            out=self._world_bfs_p0,
            start_tile=(tr0, tc0),
        )
        # Player 1's ego tile (r, c) is world tile (8 - r, 8 - c); its bomb tiles follow the same
        # reflected-and-clamped convention as the ego bomb channels.
        compute_reachable_safe_tiles(
            state,
            p1,
            out=self._world_bfs_p1,
            start_tile=(last - tr1, last - tc1),
            bomb_tiles={
                (
                    last - min(max(math.floor(9.0 - b.r), 0), last),
                    last - min(max(math.floor(9.0 - b.c), 0), last),
                )
                for b in state.bombs
            },
        )

        # Assemble Player 0 Spatial Tensor
        sp0 = self._spatial_p0
        sp0[:WORLD_CHANNELS] = self._world_spatial
        sp0[CH_SELF].fill(0.0)
        if p0.alive:
            sp0[CH_SELF, tr0, tc0] = 1.0

        sp0[CH_OPP].fill(0.0)
        if p1.alive:
            sp0[CH_OPP, opp_tr0, opp_tc0] = 1.0

        sp0[CH_REACH] = self._world_bfs_p0

        sp0[CH_OWN_BOMB].fill(0.0)
        for b in state.bombs:
            if b.owner_id == p0.id:
                b_tr, b_tc = b.tile
                if 0 <= b_tr < GRID_SIZE and 0 <= b_tc < GRID_SIZE:
                    sp0[CH_OWN_BOMB, b_tr, b_tc] = 1.0
        self._build_scalars(state, 0, self._scalars_p0)

        # Assemble Player 1 Spatial Tensor via 180-degree rotation of world channels
        sp1 = self._spatial_p1
        np.copyto(sp1[:WORLD_CHANNELS], self._world_spatial[:, ::-1, ::-1])

        # Bomb channels are populated directly in the ego frame (inverting directional velocities)
        # to ensure exact continuous symmetry
        sp1[CH_BOMB : CH_BOMB_VEL_C + 1].fill(0.0)
        sp1[CH_OWN_BOMB].fill(0.0)
        for b in state.bombs:
            b_ego_r = 9.0 - b.r
            b_ego_c = 9.0 - b.c
            b_tr = min(max(math.floor(b_ego_r), 0), last)
            b_tc = min(max(math.floor(b_ego_c), 0), last)
            sp1[CH_BOMB, b_tr, b_tc] = 1.0
            sp1[CH_BOMB_TIMER, b_tr, b_tc] = float(b.timer) / float(BOMB_TIMER)
            sp1[CH_BOMB_RADIUS, b_tr, b_tc] = float(b.blast_radius) / float(MAX_BLAST_RADIUS)
            sp1[CH_BOMB_VEL_R, b_tr, b_tc] = min(max(-b.velocity_r / 0.25, -1.0), 1.0)
            sp1[CH_BOMB_VEL_C, b_tr, b_tc] = min(max(-b.velocity_c / 0.25, -1.0), 1.0)
            if b.owner_id == p1.id:
                sp1[CH_OWN_BOMB, b_tr, b_tc] = 1.0

        # P1 Self and Opponent maps in ego perspective
        sp1[CH_SELF].fill(0.0)
        if p1.alive:
            sp1[CH_SELF, tr1, tc1] = 1.0

        sp1[CH_OPP].fill(0.0)
        if p0.alive:
            sp1[CH_OPP, opp_tr1, opp_tc1] = 1.0

        sp1[CH_REACH] = self._world_bfs_p1[::-1, ::-1]
        self._build_scalars(state, 1, self._scalars_p1)

        if copy:
            obs_0 = {
                "spatial": self._spatial_p0.copy(),
                "scalars": self._scalars_p0.copy(),
            }
            obs_1 = {
                "spatial": self._spatial_p1.copy(),
                "scalars": self._scalars_p1.copy(),
            }
        else:
            obs_0 = {
                "spatial": self._spatial_p0,
                "scalars": self._scalars_p0,
            }
            obs_1 = {
                "spatial": self._spatial_p1,
                "scalars": self._scalars_p1,
            }

        return obs_0, obs_1

    def build(
        self,
        state: GameState,
        player_id: int,
        copy: bool = True,
    ) -> dict[str, np.ndarray]:
        """Generate ego observation for a single player."""
        obs_0, obs_1 = self.build_both(state, copy=copy)
        return obs_0 if player_id == 0 else obs_1
