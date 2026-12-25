"""Base-commit golden generator for fast-rollout bit-exact regression tests.

Records SHA-256 hashes of every observation, action mask, critic bit vector,
reward, done flag, and MatchStats across 48 complete matches (including sudden
death, kicks, and chain detonations), plus exact replay .npz hashes from a
deterministic PPOTrainer generation on the base commit.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

from bomberman_rl.rl.rule_bot import MaskedRandomBot
from bomberman_rl.training.diagnostics import MatchStats
from bomberman_rl.training.ppo_trainer import PPOTrainer
from bomberman_rl.training.vec_env import BombermanMatchEnv


GOLDEN_SEEDS: list[int] = list(range(1000, 1048))
SUDDEN_DEATH_START: int = 240
MAX_EPISODE_TICKS: int = 1200


def hash_step_record(
    obs_0: dict[str, np.ndarray],
    mask_0: dict[str, np.ndarray],
    obs_1: dict[str, np.ndarray],
    mask_1: dict[str, np.ndarray],
    reward_0: float,
    reward_1: float,
    terminated: bool,
    truncated: bool,
    match_stats: MatchStats | None,
) -> str:
    h = hashlib.sha256()
    for arr in (
        obs_0["spatial"],
        obs_0["scalars"],
        obs_0["critic"],
        obs_1["spatial"],
        obs_1["scalars"],
        obs_1["critic"],
        mask_0["move_mask"],
        mask_0["bomb_mask"],
        mask_1["move_mask"],
        mask_1["bomb_mask"],
    ):
        a = np.ascontiguousarray(arr)
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    h.update(np.float64(reward_0).tobytes())
    h.update(np.float64(reward_1).tobytes())
    h.update(b"1" if terminated else b"0")
    h.update(b"1" if truncated else b"0")
    if match_stats is not None:
        stats_json = json.dumps(match_stats.__dict__, sort_keys=True, default=float)
        h.update(stats_json.encode("utf-8"))
    return h.hexdigest()


def hash_replay_npz(path: str) -> dict[str, str]:
    """Hash every array and JSON payload stored inside a saved replay .npz file."""
    data = np.load(path, allow_pickle=False)
    out: dict[str, str] = {}
    for key in sorted(data.files):
        arr = data[key]
        h = hashlib.sha256()
        if arr.dtype.kind in ("U", "S"):
            h.update(str(arr).encode("utf-8"))
        else:
            c = np.ascontiguousarray(arr)
            h.update(str(c.dtype).encode())
            h.update(str(c.shape).encode())
            h.update(c.tobytes())
        out[key] = h.hexdigest()
    return out


def generate_trajectory_golden() -> dict[str, Any]:
    matches_out: dict[str, Any] = {}
    total_kicks = 0
    total_chains = 0
    total_sd_matches = 0
    total_fill_deaths = 0

    for seed in GOLDEN_SEEDS:
        env = BombermanMatchEnv(
            seed=seed,
            opponent_mix=(1.0, 0.0, 0.0, 0.0),
            sudden_death_start=SUDDEN_DEATH_START,
            max_episode_ticks=MAX_EPISODE_TICKS,
            double_ko_tiebreak=True,
            stat_reward="gain",
        )
        o0, m0, o1, m1, _ = env.reset(seed=seed)
        bot = MaskedRandomBot(place_prob=0.30, rng=np.random.default_rng(seed + 50000))

        # Hash reset state
        h_match = hashlib.sha256()
        h_match.update(
            hash_step_record(o0, m0, o1, m1, 0.0, 0.0, False, False, None).encode()
        )
        steps = 0
        final_stats: MatchStats | None = None
        while True:
            a0 = bot.act(env.env.state, 0, m0)
            a1 = bot.act(env.env.state, 1, m1)
            o0, r0, term, trunc, info, m0, o1, m1 = env.step(a0, a1)
            r1 = float(info["p1_reward"])
            ms = info["match_stats"]
            done = bool(term or trunc)
            if done:
                # On done, env auto-resets with OS entropy; hash terminal outputs + final_obs if present.
                h_done = hashlib.sha256()
                h_done.update(np.float64(r0).tobytes())
                h_done.update(np.float64(r1).tobytes())
                h_done.update(b"1" if term else b"0")
                h_done.update(b"1" if trunc else b"0")
                h_done.update(json.dumps(ms.__dict__, sort_keys=True, default=float).encode("utf-8"))
                for key in ("final_obs_0", "final_obs_1"):
                    fobs = info.get(key)
                    if fobs is not None:
                        for part in ("spatial", "scalars", "critic"):
                            a = np.ascontiguousarray(fobs[part])
                            h_done.update(a.tobytes())
                h_match.update(h_done.hexdigest().encode())
            else:
                h_match.update(
                    hash_step_record(o0, m0, o1, m1, float(r0), r1, bool(term), bool(trunc), ms).encode()
                )
            steps += 1
            if done:
                final_stats = ms
                break

        assert final_stats is not None
        total_kicks += int(final_stats.kicks_executed)
        total_chains += int(final_stats.chain_detonations)
        if final_stats.ticks >= SUDDEN_DEATH_START:
            total_sd_matches += 1
        if final_stats.p0_fill_death or final_stats.p1_fill_death:
            total_fill_deaths += 1

        matches_out[str(seed)] = {
            "steps": steps,
            "hash": h_match.hexdigest(),
            "ticks": int(final_stats.ticks),
            "kicks": int(final_stats.kicks_executed),
            "chains": int(final_stats.chain_detonations),
            "fill_death": bool(final_stats.p0_fill_death or final_stats.p1_fill_death),
        }

    return {
        "seeds": GOLDEN_SEEDS,
        "sudden_death_start": SUDDEN_DEATH_START,
        "max_episode_ticks": MAX_EPISODE_TICKS,
        "summary": {
            "num_matches": len(GOLDEN_SEEDS),
            "total_kicks": total_kicks,
            "total_chains": total_chains,
            "total_sd_matches": total_sd_matches,
            "total_fill_deaths": total_fill_deaths,
        },
        "matches": matches_out,
    }


def generate_replay_golden() -> dict[str, Any]:
    """Run one deterministic generation with PPOTrainer (use_async=True) on base commit and hash saved replays.

    Uses ``max_episode_ticks=80`` and ``rollout_steps=10`` so each env finishes exactly its seeded initial match
    (with bomb explosions, brick destructions, and replay events) and never completes a second OS-seeded match.
    """
    tmp = tempfile.mkdtemp(prefix="bomberman_replay_golden_")
    try:
        torch.manual_seed(123)
        np.random.seed(123)
        trainer = PPOTrainer(
            num_envs=2,
            rollout_steps=10,
            total_generations=1,
            num_epochs=1,
            minibatch_size=16,
            checkpoint_dir=os.path.join(tmp, "ck"),
            replays_dir=os.path.join(tmp, "rp"),
            device="cpu",
            use_async=True,
            seed=7,
            max_episode_ticks=80,
            opponent_mix=(1.0, 0.0, 0.0, 0.0),
            sudden_death_start=2400,
            double_ko_tiebreak=True,
            stat_reward="gain",
        )
        trainer._last_obs_0, trainer._last_mask_0, trainer._last_obs_1, trainer._last_mask_1, trainer._last_infos = (
            trainer.vec_env.reset(seed=7)
        )
        try:
            metrics = trainer.train_generation(0)
        finally:
            trainer.close()

        replays_dir = Path(tmp) / "rp"
        files = sorted(p.name for p in replays_dir.glob("*.npz"))
        hashes = {name: hash_replay_npz(str(replays_dir / name)) for name in files}
        return {
            "files": files,
            "hashes": hashes,
            "highest_interest_score": float(metrics["highest_interest_score"]),
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    out_path = Path(__file__).parent / "fast_rollout_golden.json"
    traj = generate_trajectory_golden()
    replay = generate_replay_golden()
    payload = {"trajectory": traj, "replay": replay}
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print("Trajectory summary:", traj["summary"])
    print("Replay files:", replay["files"])


if __name__ == "__main__":
    main()
