"""Golden-master generator for the RL hot path (observations, masks, placement safety, danger maps).

Drives ``BombermanEnv(seed=7)`` for 1500 ticks with actions drawn from
``np.random.default_rng(7)`` (move uniform over 5 choices, bomb with probability 0.08, drawn in the
order p0-move, p0-bomb, p1-move, p1-bomb) and resets with seed ``7 + k`` when an episode ends.
Before every step it records, for the current state:

* ``ObservationBuilder().build_both(state)`` spatial and scalar tensors for both players,
* ``SafetyActionFilter(enabled=True, escape_guidance_prob=0.0, rng=np.random.default_rng(0))``
  move and bomb masks for both players,
* ``is_bomb_placement_safe(state, pid)`` for both players,
* ``compute_danger_map(state)``.

The stored fixture records observation layout v1 (18 spatial channels, 18 scalars); the current
layout is v2 (23 spatial channels, 19 scalars), so the observation tests map channels explicitly
instead of comparing it directly.

Regenerate only when the observation or mask contract is deliberately changed; never to make a
failing test pass.

Usage: ``python tests/fixtures/generate_hot_path_golden.py`` (from the repository root).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bomberman_rl.engine.env import BombermanEnv
from bomberman_rl.rl.action_filter import SafetyActionFilter, is_bomb_placement_safe
from bomberman_rl.rl.observation import ObservationBuilder, compute_danger_map

SEED = 7
NUM_TICKS = 1500
BOMB_PROBABILITY = 0.08
GOLDEN_PATH = Path(__file__).with_name("hot_path_golden.npz")


def record_trajectory(num_ticks: int = NUM_TICKS, seed: int = SEED) -> dict[str, np.ndarray]:
    """Run the seeded random-play driver and return every recorded array keyed by name."""
    env = BombermanEnv(seed=seed)
    env.reset(seed=seed)
    action_rng = np.random.default_rng(seed)
    builder = ObservationBuilder()
    action_filter = SafetyActionFilter(
        enabled=True, escape_guidance_prob=0.0, rng=np.random.default_rng(0)
    )

    spatial, scalars, move_masks, bomb_masks, placement_safe, danger = [], [], [], [], [], []
    episode = 0
    for _ in range(num_ticks):
        state = env.state
        obs_0, obs_1 = builder.build_both(state)
        spatial.append(np.stack([obs_0["spatial"], obs_1["spatial"]]))
        scalars.append(np.stack([obs_0["scalars"], obs_1["scalars"]]))
        masks = [action_filter.get_action_mask(state, pid) for pid in (0, 1)]
        move_masks.append(np.stack([m["move_mask"] for m in masks]))
        bomb_masks.append(np.stack([m["bomb_mask"] for m in masks]))
        placement_safe.append(np.array([is_bomb_placement_safe(state, pid) for pid in (0, 1)]))
        danger.append(compute_danger_map(state))

        actions = []
        for _pid in (0, 1):
            move = int(action_rng.integers(5))
            bomb = int(action_rng.random() < BOMB_PROBABILITY)
            actions.append((move, bomb))
        _, _, terminated, truncated, _ = env.step(actions)
        if terminated or truncated:
            episode += 1
            env.reset(seed=seed + episode)

    return {
        "spatial": np.stack(spatial),
        "scalars": np.stack(scalars),
        "move_masks": np.stack(move_masks),
        "bomb_masks": np.stack(bomb_masks),
        "placement_safe": np.stack(placement_safe),
        "danger": np.stack(danger),
    }


def main() -> None:
    arrays = record_trajectory()
    np.savez_compressed(GOLDEN_PATH, **arrays)
    for name, arr in arrays.items():
        print(f"{name}: shape={arr.shape} dtype={arr.dtype}")
    print(f"wrote {GOLDEN_PATH}")


if __name__ == "__main__":
    main()
