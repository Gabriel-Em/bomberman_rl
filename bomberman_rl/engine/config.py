"""Configuration, constants, enums, speeds, ticks, and probabilities."""

from enum import IntEnum

import numpy as np

# Time & Tick Rate
TICK_RATE: int = 20
DT: float = 1.0 / TICK_RATE  # 0.05 seconds
MAX_TICKS: int = 3600  # 180 seconds / 3 minutes

# Grid & Map Generation
GRID_SIZE: int = 9  # 9x9 logical playable grid
SAFE_ZONE_P0: tuple[tuple[int, int], ...] = ((0, 0), (0, 1), (1, 0))
SAFE_ZONE_P1: tuple[tuple[int, int], ...] = ((8, 8), (8, 7), (7, 8))
SPAWN_POS_P0: tuple[float, float] = (0.5, 0.5)
SPAWN_POS_P1: tuple[float, float] = (8.5, 8.5)

# Total tiles: 81
# Pillars: 16 (where r % 2 == 1 and c % 2 == 1)
# Safe tiles: 6
# Remaining valid empty tiles: 59
# 70% of 59 = 41.3 -> 41 breakable brick walls
NUM_BRICK_WALLS: int = 41

# Player Physics & Capabilities
BASE_PLAYER_SPEED: float = 2.5  # tiles/second -> 0.125 tiles/tick
SPEED_UP_INCREMENT: float = 0.5  # tiles/second -> 0.025 tiles/tick
MAX_PLAYER_SPEED: float = 4.5  # tiles/second -> 0.225 tiles/tick
PLAYER_BBOX_SIZE: float = 0.70  # tile units
PLAYER_HALF_SIZE: float = PLAYER_BBOX_SIZE / 2.0  # 0.35 tile units
CORNER_SLIDE_THRESHOLD: float = 0.30  # tile units

# Bombs & Explosions
BOMB_TIMER: int = 60  # ticks (3.0 seconds)
FLAME_DURATION: int = 10  # ticks (0.5 seconds)
KICK_SPEED: float = 5.0  # tiles/second -> 0.25 tiles/tick
DEFAULT_MAX_BOMBS: int = 1
MAX_BOMBS_LIMIT: int = 6
MIN_BOMBS_LIMIT: int = 1
DEFAULT_BLAST_RADIUS: int = 1
MAX_BLAST_RADIUS: int = 8
MIN_BLAST_RADIUS: int = 1
SHIELD_DURATION: int = 100  # ticks (5.0 seconds)

# Power-Up Drops
POWERUP_DROP_PROB: float = 0.35

# Sudden death: from ``start`` on, one point-symmetric pair of free tiles per interval turns into pillars.
SUDDEN_DEATH_START_TICK: int = 2400
SUDDEN_DEATH_INTERVAL: int = 30


class TileType(IntEnum):
    EMPTY = 0
    PILLAR = 1  # Unbreakable wall
    BRICK = 2   # Breakable wall


class MoveAction(IntEnum):
    NOOP = 0
    UP = 1     # dr = -1
    DOWN = 2   # dr = +1
    LEFT = 3   # dc = -1
    RIGHT = 4  # dc = +1


class BombAction(IntEnum):
    NOOP = 0
    PLACE_BOMB = 1


class PowerUpType(IntEnum):
    NONE = 0
    BLAST_UP = 1
    BOMB_UP = 2
    SPEED_UP = 3
    BLAST_DOWN = 4
    BOMB_DOWN = 5
    KICK = 6
    BOMB_PASS = 7
    SHIELD = 8
    MAX_BLAST = 9


# Relative weights when a power-up drop occurs (sum to 1.0)
POWERUP_PROBABILITIES: dict[PowerUpType, float] = {
    PowerUpType.BLAST_UP: 0.24,
    PowerUpType.BOMB_UP: 0.24,
    PowerUpType.SPEED_UP: 0.16,
    PowerUpType.BLAST_DOWN: 0.08,
    PowerUpType.BOMB_DOWN: 0.08,
    PowerUpType.KICK: 0.09,
    PowerUpType.BOMB_PASS: 0.05,
    PowerUpType.SHIELD: 0.05,
    PowerUpType.MAX_BLAST: 0.01,
}

POWERUP_TYPES_LIST: list[PowerUpType] = list(POWERUP_PROBABILITIES.keys())
POWERUP_WEIGHTS_LIST: list[float] = [POWERUP_PROBABILITIES[p] for p in POWERUP_TYPES_LIST]


def _fill_first_tiles() -> list[tuple[int, int]]:
    """First tile of each fill event: the outer ring clockwise from the top-left corner, then each inner ring."""
    ring_0 = [(0, c) for c in range(GRID_SIZE)] + [(r, GRID_SIZE - 1) for r in range(1, GRID_SIZE - 1)]
    ring_1 = [(1, 2), (1, 4), (1, 6), (2, 7), (4, 7), (6, 7)]
    ring_2 = [(2, c) for c in range(2, 7)] + [(3, 6), (4, 6), (5, 6)]
    ring_3 = [(3, 4), (4, 5)]
    return ring_0 + ring_1 + ring_2 + ring_3


def _build_fill_events() -> tuple[tuple[tuple[int, int], ...], ...]:
    last = GRID_SIZE - 1
    events: list[tuple[tuple[int, int], ...]] = []
    for r, c in _fill_first_tiles():
        events.append(((r, c), (last - r, last - c)))
    events.append(((last // 2, last // 2),))
    return tuple(events)


# Tiles filled by each event: 32 mirror pairs, then the centre. Event ``i`` happens ``i * SUDDEN_DEATH_INTERVAL``
# ticks after the start.
FILL_EVENTS: tuple[tuple[tuple[int, int], ...], ...] = _build_fill_events()

# Offset of an unscheduled tile (a pillar), far beyond any tick.
FILL_NEVER_OFFSET: int = 1 << 30


def _build_fill_tick_offsets() -> np.ndarray:
    offsets = np.full((GRID_SIZE, GRID_SIZE), FILL_NEVER_OFFSET, dtype=np.int32)
    for index, event in enumerate(FILL_EVENTS):
        for r, c in event:
            offsets[r, c] = index * SUDDEN_DEATH_INTERVAL
    offsets.setflags(write=False)
    return offsets


# Ticks after the start at which each tile is filled (``FILL_NEVER_OFFSET`` for the pillars).
FILL_TICK_OFFSET: np.ndarray = _build_fill_tick_offsets()

# Offset of the last event.
FILL_LAST_OFFSET: int = (len(FILL_EVENTS) - 1) * SUDDEN_DEATH_INTERVAL
