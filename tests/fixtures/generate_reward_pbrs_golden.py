"""Golden-master generator for the per-tick rewards of a seeded 200-tick match in the default (PBRS) reward mode.

Seed 29 on a ``BombermanEnv`` whose empty non-spawn tiles each hold a power-up (types cycle through every
``PowerUpType`` buff and debuff), two timed bombs (one per owner) pre-placed in the middle of the board, and both seats walking with seeded random moves and never placing a bomb. For every tick the
fixture holds ``[total_p0, total_p1, pbrs_p0, pbrs_p1, brick_p0, brick_p1]`` as reported by ``RewardTracker``.

Usage: ``.venv/bin/python tests/fixtures/generate_reward_pbrs_golden.py``
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from bomberman_rl.engine.config import PowerUpType, TileType
from bomberman_rl.engine.env import BombermanEnv
from bomberman_rl.engine.state import BombState
from bomberman_rl.rl.rewards import RewardTracker

FIXTURE_PATH = Path(__file__).with_name("reward_pbrs_head.json")
SEED = 29
NUM_TICKS = 200
_POWERUP_CYCLE = (
    PowerUpType.BLAST_UP, PowerUpType.KICK, PowerUpType.BLAST_DOWN, PowerUpType.SPEED_UP,
    PowerUpType.BOMB_UP, PowerUpType.BOMB_PASS, PowerUpType.BOMB_DOWN, PowerUpType.SHIELD,
)


def run_reference_match(**tracker_kwargs: Any) -> dict[str, Any]:
    """Play the reference match and return the per-tick reward rows; ``tracker_kwargs`` go to ``RewardTracker``."""
    env = BombermanEnv(seed=SEED)
    state = env.state
    slot = 0
    for r in range(state.grid.shape[0]):
        for c in range(state.grid.shape[1]):
            if state.grid[r, c] == TileType.EMPTY and (r, c) not in ((0, 0), (8, 8)):
                state.powerups[r, c] = _POWERUP_CYCLE[slot % len(_POWERUP_CYCLE)]
                slot += 1
    state.bombs.append(BombState(id=0, owner_id=0, r=4.5, c=4.5, timer=30, blast_radius=3))
    state.bombs.append(BombState(id=1, owner_id=1, r=6.5, c=6.5, timer=45, blast_radius=3))
    state.next_bomb_id = 2
    tracker = RewardTracker(**tracker_kwargs)
    tracker.reset(env.state)
    rng = np.random.RandomState(SEED)
    rows: list[list[float]] = []
    for _ in range(NUM_TICKS):
        actions = [(int(rng.randint(0, 5)), 0) for _ in range(2)]
        before = env.state.clone()
        _, _, terminated, truncated, info = env.step(actions)
        genuine = bool(truncated and not info.get("truncated", False))
        rews, tel = tracker.step(before, actions, env.state, terminated, genuine)
        rows.append([
            rews["player_0"], rews["player_1"],
            tel["player_0"]["pbrs_stats"], tel["player_1"]["pbrs_stats"],
            tel["player_0"]["brick_destruction"], tel["player_1"]["brick_destruction"],
        ])
        if terminated or truncated:
            break
    return {"seed": SEED, "ticks": len(rows), "rows": rows}


def main() -> None:
    result = run_reference_match()
    nonzero_pbrs = sum(1 for row in result["rows"] if row[2] != 0.0 or row[3] != 0.0)
    assert nonzero_pbrs >= 5, "reference match must exercise stat shaping"
    FIXTURE_PATH.write_text(json.dumps(result, indent=1) + "\n")
    print(f"wrote {FIXTURE_PATH}: {result['ticks']} ticks, {nonzero_pbrs} ticks with stat shaping")


if __name__ == "__main__":
    main()
