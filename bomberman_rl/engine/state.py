"""Deterministic game state container."""

from __future__ import annotations
from dataclasses import dataclass, field
import math
import numpy as np

from bomberman_rl.engine.config import (
    FILL_LAST_OFFSET,
    FILL_TICK_OFFSET,
    GRID_SIZE,
    SAFE_ZONE_P0,
    SAFE_ZONE_P1,
    SPAWN_POS_P0,
    SPAWN_POS_P1,
    NUM_BRICK_WALLS,
    BASE_PLAYER_SPEED,
    DEFAULT_MAX_BOMBS,
    DEFAULT_BLAST_RADIUS,
    TileType,
    PowerUpType,
)


ELIMINATED_NONE: int = 0
ELIMINATED_BY_FLAME: int = 1
ELIMINATED_BY_FILL: int = 2


@dataclass
class PlayerState:
    id: int
    r: float
    c: float
    speed: float = BASE_PLAYER_SPEED
    max_bombs: int = DEFAULT_MAX_BOMBS
    blast_radius: int = DEFAULT_BLAST_RADIUS
    can_kick: bool = False
    bomb_pass: bool = False
    shield_timer: int = 0
    alive: bool = True
    eliminated_by: int = ELIMINATED_NONE
    elimination_mask: int = 0

    @property
    def tile(self) -> tuple[int, int]:
        return math.floor(self.r), math.floor(self.c)

    def clone(self) -> PlayerState:
        return PlayerState(
            id=self.id,
            r=self.r,
            c=self.c,
            speed=self.speed,
            max_bombs=self.max_bombs,
            blast_radius=self.blast_radius,
            can_kick=self.can_kick,
            bomb_pass=self.bomb_pass,
            shield_timer=self.shield_timer,
            alive=self.alive,
            eliminated_by=self.eliminated_by,
            elimination_mask=self.elimination_mask,
        )


@dataclass
class BombState:
    id: int
    owner_id: int
    r: float
    c: float
    timer: int = 60
    blast_radius: int = 1
    velocity_r: float = 0.0  # in tiles/tick
    velocity_c: float = 0.0  # in tiles/tick
    overlapping_players: set[int] = field(default_factory=set)

    @property
    def tile(self) -> tuple[int, int]:
        return math.floor(self.r), math.floor(self.c)

    def clone(self) -> BombState:
        return BombState(
            id=self.id,
            owner_id=self.owner_id,
            r=self.r,
            c=self.c,
            timer=self.timer,
            blast_radius=self.blast_radius,
            velocity_r=self.velocity_r,
            velocity_c=self.velocity_c,
            overlapping_players=set(self.overlapping_players),
        )


@dataclass
class GameState:
    grid: np.ndarray  # (9, 9) int8: TileType (EMPTY, PILLAR, BRICK)
    powerups: np.ndarray  # (9, 9) int8: PowerUpType
    powerup_spawn_tick: np.ndarray  # (9, 9) int32: tick when powerup spawned
    flame_timer: np.ndarray  # (9, 9) int16: remaining flame duration in ticks
    flame_owner_mask: np.ndarray  # (9, 9) int8: bitmask (1 = P0, 2 = P1, 3 = Both)
    players: list[PlayerState]
    bombs: list[BombState]
    tick: int = 0
    next_bomb_id: int = 0
    rng: np.random.Generator = field(default_factory=np.random.default_rng)
    sudden_death_start: int | None = None  # tick of the first fill event; None = sudden death off
    double_ko_tiebreak: bool = False  # True = break simultaneous deaths by self-elim and upgrade level

    @classmethod
    def create_initial(
        cls,
        seed: int | None = None,
        sudden_death_start: int | None = None,
        double_ko_tiebreak: bool = False,
    ) -> GameState:
        rng = np.random.default_rng(seed)
        grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int8)

        # 1. Place 16 pillars at odd coordinates (r % 2 == 1 and c % 2 == 1)
        for r in range(1, GRID_SIZE, 2):
            for c in range(1, GRID_SIZE, 2):
                grid[r, c] = TileType.PILLAR

        # 2. Collect 59 valid empty tiles (excluding pillars and spawn safe zones)
        safe_set = set(SAFE_ZONE_P0).union(SAFE_ZONE_P1)
        valid_tiles: list[tuple[int, int]] = []
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                if grid[r, c] == TileType.EMPTY and (r, c) not in safe_set:
                    valid_tiles.append((r, c))

        # 3. Randomly place exactly 41 breakable brick walls (70% of 59)
        chosen_indices = rng.choice(len(valid_tiles), size=NUM_BRICK_WALLS, replace=False)
        for idx in chosen_indices:
            r, c = valid_tiles[idx]
            grid[r, c] = TileType.BRICK

        powerups = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int8)
        powerup_spawn_tick = np.full((GRID_SIZE, GRID_SIZE), -1, dtype=np.int32)
        flame_timer = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int16)
        flame_owner_mask = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int8)

        players = [
            PlayerState(id=0, r=SPAWN_POS_P0[0], c=SPAWN_POS_P0[1]),
            PlayerState(id=1, r=SPAWN_POS_P1[0], c=SPAWN_POS_P1[1]),
        ]

        return cls(
            grid=grid,
            powerups=powerups,
            powerup_spawn_tick=powerup_spawn_tick,
            flame_timer=flame_timer,
            flame_owner_mask=flame_owner_mask,
            players=players,
            bombs=[],
            tick=0,
            next_bomb_id=0,
            rng=rng,
            sudden_death_start=sudden_death_start,
            double_ko_tiebreak=double_ko_tiebreak,
        )

    def fill_pending(self, horizon: int) -> bool:
        """True if some tile is filled within the next ``horizon`` ticks (never True when sudden death is off)."""
        start = self.sudden_death_start
        return start is not None and start - horizon <= self.tick < start + FILL_LAST_OFFSET

    def fill_countdown(self, horizon: int) -> np.ndarray | None:
        """Ticks until each tile is filled, for the tiles filled within ``horizon`` ticks (0 elsewhere).

        A tile with count ``n`` is a pillar in the state ``n`` ticks later. Returns ``None`` when no fill is
        pending within ``horizon`` (sudden death off, not started yet, or finished).
        """
        if not self.fill_pending(horizon):
            return None
        remaining = FILL_TICK_OFFSET + np.int32(self.sudden_death_start - self.tick)
        return np.where((remaining > 0) & (remaining <= horizon), remaining, 0).astype(np.int32, copy=False)

    def clone(self, *, copy_rng: bool = True) -> GameState:
        if copy_rng:
            bg = type(self.rng.bit_generator)()
            bg.state = self.rng.bit_generator.state
            rng = np.random.Generator(bg)
        else:
            rng = self.rng
        return GameState(
            grid=self.grid.copy(),
            powerups=self.powerups.copy(),
            powerup_spawn_tick=self.powerup_spawn_tick.copy(),
            flame_timer=self.flame_timer.copy(),
            flame_owner_mask=self.flame_owner_mask.copy(),
            players=[p.clone() for p in self.players],
            bombs=[b.clone() for b in self.bombs],
            tick=self.tick,
            next_bomb_id=self.next_bomb_id,
            rng=rng,
            sudden_death_start=self.sudden_death_start,
            double_ko_tiebreak=self.double_ko_tiebreak,
        )
