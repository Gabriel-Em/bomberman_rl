"""HEAD golden-master generator for decision states with no burning tile.

Collects at least 500 seeded decision states (600 states, spanning both seats, normal play and sudden-death
fill windows, powered-up players, moving bombs, shields, pruned and doomed decisions) with no active flame
anywhere on the board, and records ``move_mask``, ``bomb_mask``, ``pruned`` and ``doomed`` produced by
``prune_committed_fatal_actions``.

Usage: ``.venv/bin/python tests/fixtures/generate_no_flame_golden.py``
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bomberman_rl.engine.config import GRID_SIZE, MAX_TICKS, TileType
from bomberman_rl.engine.physics import BombermanPhysics
from bomberman_rl.engine.state import GameState
from bomberman_rl.rl.action_filter import SafetyActionFilter, prune_committed_fatal_actions
from bomberman_rl.rl.observation import compute_danger_map
from bomberman_rl.training.vec_env import DECISION_INTERVAL_TICKS, BombermanMatchEnv

FIXTURE_PATH = Path(__file__).with_name("no_flame_masks_head.npz")
_POWERED_SPEEDS = (2.5, 3.0, 3.5, 4.0, 4.5)


def _randomise_stats(state: GameState, rng: np.random.Generator) -> None:
    for p in state.players:
        p.speed = float(rng.choice(_POWERED_SPEEDS))
        p.max_bombs = int(rng.choice((1, 2, 3)))
        p.blast_radius = int(rng.choice((1, 2, 3, 4)))
        p.can_kick = bool(rng.random() < 0.35)
        p.bomb_pass = bool(rng.random() < 0.3)
        p.shield_timer = 0 if rng.random() < 0.8 else int(rng.integers(1, 35))


def build_no_flame_corpus(target: int = 900) -> list[tuple[GameState, int]]:
    """Deterministically generate ``target`` seeded decision states with ``flame_timer == 0`` everywhere."""
    rng = np.random.default_rng(20261114)
    stat_rng = np.random.default_rng(20261115)
    corpus: list[tuple[GameState, int]] = []
    seed = 0

    while len(corpus) < target:
        use_sd = (seed % 2) == 1
        env = BombermanMatchEnv(
            seed=seed,
            opponent_mix=(1.0, 0.0, 0.0),
            max_episode_ticks=MAX_TICKS,
            sudden_death_start=2400 if use_sd else None,
        )
        env.reset(seed=seed)
        state = env.env.state
        _randomise_stats(state, stat_rng)
        if use_sd:
            state.tick = 2380 + int(rng.integers(0, 600))
            free = [(r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE) if state.grid[r, c] == TileType.EMPTY]
            if len(free) >= 2:
                picks = rng.choice(len(free), size=2, replace=False)
                for pid, pick in enumerate(picks):
                    r, c = free[int(pick)]
                    state.players[pid].r, state.players[pid].c = r + 0.5, c + 0.5
        seed += 1

        steps = 0
        while env.env.state.players[0].alive and env.env.state.players[1].alive and len(corpus) < target and steps < 80:
            st = env.env.state
            if not (st.flame_timer > 0).any() and st.bombs:
                for pid in (0, 1):
                    if st.players[pid].alive and len(corpus) < target:
                        if st.players[pid].can_kick and any(b.timer <= DECISION_INTERVAL_TICKS for b in st.bombs):
                            continue
                        corpus.append((st.clone(), pid))
            acts = [
                (int(rng.integers(0, 5)), int(rng.random() < 0.12)),
                (int(rng.integers(0, 5)), int(rng.random() < 0.12)),
            ]
            for _ in range(DECISION_INTERVAL_TICKS):
                if not (st.players[0].alive and st.players[1].alive) or st.tick >= MAX_TICKS:
                    break
                BombermanPhysics.step(st, acts)
            steps += 1

    return corpus


def evaluate_corpus(corpus: list[tuple[GameState, int]]) -> dict[str, np.ndarray]:
    filt = SafetyActionFilter()
    move_masks = []
    bomb_masks = []
    pruned_arr = []
    doomed_arr = []
    for state, pid in corpus:
        danger = compute_danger_map(state)
        base = filt.get_action_mask(state, pid, ego_perspective=True, danger_map=danger)
        out, pruned, doomed = prune_committed_fatal_actions(
            state, pid, base, danger, DECISION_INTERVAL_TICKS, ego_perspective=True
        )
        move_masks.append(out["move_mask"].astype(bool))
        bomb_masks.append(out["bomb_mask"].astype(bool))
        pruned_arr.append(bool(pruned))
        doomed_arr.append(bool(doomed))
    return {
        "move_masks": np.stack(move_masks),
        "bomb_masks": np.stack(bomb_masks),
        "pruned": np.array(pruned_arr, dtype=bool),
        "doomed": np.array(doomed_arr, dtype=bool),
    }


def main() -> None:
    corpus = build_no_flame_corpus(900)
    arrays = evaluate_corpus(corpus)
    np.savez_compressed(FIXTURE_PATH, **arrays)
    print(
        f"wrote {FIXTURE_PATH}: n={len(corpus)} "
        f"pruned={int(arrays['pruned'].sum())} doomed={int(arrays['doomed'].sum())}"
    )


if __name__ == "__main__":
    main()
