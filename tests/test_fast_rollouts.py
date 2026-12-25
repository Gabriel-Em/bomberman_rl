"""Bit-exact trajectory, replay, error-handling, and multi-env worker tests for fast rollouts."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from bomberman_rl.rl.rule_bot import MaskedRandomBot
from bomberman_rl.training.ppo_trainer import PPOTrainer
from bomberman_rl.training.vec_env import AsyncVectorEnv, SyncVectorEnv
from tests.fixtures.generate_fast_rollout_golden import hash_replay_npz, hash_step_record


GOLDEN_PATH = Path(__file__).parent / "fixtures" / "fast_rollout_golden.json"


def _load_golden() -> dict[str, Any]:
    return json.loads(GOLDEN_PATH.read_text())


def test_golden_fixture_covers_40_matches_sd_kicks_chains() -> None:
    """Golden fixture covers >= 40 matches with sudden death, kicks, and chain detonations."""
    summary = _load_golden()["trajectory"]["summary"]
    assert summary["num_matches"] >= 40
    assert summary["total_kicks"] > 0
    assert summary["total_chains"] > 0
    assert summary["total_sd_matches"] > 0
    assert summary["total_fill_deaths"] > 0


def _replay_golden_with_vec_env(
    vec_cls: type,
    num_envs: int,
    num_workers: int | None,
    record_replays: bool = True,
) -> dict[str, str]:
    golden = _load_golden()["trajectory"]
    seeds: list[int] = list(golden["seeds"])
    sd_start: int = int(golden["sudden_death_start"])
    max_ticks: int = int(golden["max_episode_ticks"])

    kwargs: dict[str, Any] = dict(
        num_envs=num_envs,
        seed=seeds[0],
        opponent_mix=(1.0, 0.0, 0.0, 0.0),
        sudden_death_start=sd_start,
        max_episode_ticks=max_ticks,
        double_ko_tiebreak=True,
        stat_reward="gain",
        record_replays=record_replays,
    )
    if num_workers is not None:
        kwargs["num_workers"] = num_workers

    out_hashes: dict[str, str] = {}
    venv = vec_cls(**kwargs)
    try:
        for batch_start in range(0, len(seeds), num_envs):
            batch_seeds = seeds[batch_start : batch_start + num_envs]
            n_real = len(batch_seeds)
            # Pad final partial batch with last seed so num_envs slots stay valid
            padded_seeds = batch_seeds + [batch_seeds[-1]] * (num_envs - n_real)

            obs_0, mask_0, obs_1, mask_1, _ = venv.reset(seeds=padded_seeds)
            bots = [
                MaskedRandomBot(place_prob=0.30, rng=np.random.default_rng(s + 50000))
                for s in padded_seeds
            ]
            hashers = [hashlib.sha256() for _ in range(n_real)]
            finished = [False] * n_real

            for i in range(n_real):
                o0_i = {k: obs_0[k][i] for k in obs_0}
                m0_i = {k: mask_0[k][i] for k in mask_0}
                o1_i = {k: obs_1[k][i] for k in obs_1}
                m1_i = {k: mask_1[k][i] for k in mask_1}
                hashers[i].update(
                    hash_step_record(o0_i, m0_i, o1_i, m1_i, 0.0, 0.0, False, False, None).encode()
                )

            while not all(finished):
                acts_0 = np.zeros((num_envs, 2), dtype=np.int64)
                acts_1 = np.zeros((num_envs, 2), dtype=np.int64)
                for i in range(num_envs):
                    m0_i = {"move_mask": mask_0["move_mask"][i], "bomb_mask": mask_0["bomb_mask"][i]}
                    m1_i = {"move_mask": mask_1["move_mask"][i], "bomb_mask": mask_1["bomb_mask"][i]}
                    acts_0[i] = bots[i].act(None, 0, m0_i)  # type: ignore[arg-type]
                    acts_1[i] = bots[i].act(None, 1, m1_i)  # type: ignore[arg-type]

                obs_0, rews_0, terms, truncs, infos, mask_0, obs_1, mask_1 = venv.step(acts_0, acts_1)

                if record_replays and vec_cls is AsyncVectorEnv:
                    for info in infos:
                        assert "frames" not in info
                        assert "state_before" not in info
                        assert "final_state" not in info

                for i in range(n_real):
                    if finished[i]:
                        continue
                    r0 = float(infos[i]["p0_reward"])
                    assert rews_0[i] == np.float32(r0)
                    r1 = float(infos[i]["p1_reward"])
                    term = bool(terms[i])
                    trunc = bool(truncs[i])
                    ms = infos[i]["match_stats"]
                    done = term or trunc
                    if done:
                        h_done = hashlib.sha256()
                        h_done.update(np.float64(r0).tobytes())
                        h_done.update(np.float64(r1).tobytes())
                        h_done.update(b"1" if term else b"0")
                        h_done.update(b"1" if trunc else b"0")
                        h_done.update(json.dumps(ms.__dict__, sort_keys=True, default=float).encode("utf-8"))
                        for key in ("final_obs_0", "final_obs_1"):
                            fobs = infos[i].get(key)
                            if fobs is not None:
                                for part in ("spatial", "scalars", "critic"):
                                    h_done.update(np.ascontiguousarray(fobs[part]).tobytes())
                        hashers[i].update(h_done.hexdigest().encode())
                        finished[i] = True
                        out_hashes[str(batch_seeds[i])] = hashers[i].hexdigest()
                    else:
                        o0_i = {k: obs_0[k][i] for k in obs_0}
                        m0_i = {k: mask_0[k][i] for k in mask_0}
                        o1_i = {k: obs_1[k][i] for k in obs_1}
                        m1_i = {k: mask_1[k][i] for k in mask_1}
                        hashers[i].update(
                            hash_step_record(o0_i, m0_i, o1_i, m1_i, r0, r1, term, trunc, ms).encode()
                        )
    finally:
        venv.close()

    return out_hashes


@pytest.mark.parametrize(
    ("num_envs", "num_workers"),
    [
        (2, 2),   # 1 env per worker
        (6, 2),   # 3 envs per worker
        (16, 2),  # 8 envs per worker
        (5, 2),   # uneven split: 3 + 2 envs per worker
    ],
)
def test_async_reproduces_golden_bit_for_bit(num_envs: int, num_workers: int) -> None:
    """AsyncVectorEnv reproduces every golden match bit for bit with 1, 3, 8, and uneven envs/worker."""
    golden_matches = _load_golden()["trajectory"]["matches"]
    actual = _replay_golden_with_vec_env(AsyncVectorEnv, num_envs=num_envs, num_workers=num_workers)
    assert set(actual.keys()) == set(golden_matches.keys())
    for seed_str, entry in golden_matches.items():
        assert actual[seed_str] == entry["hash"], f"Mismatch on seed {seed_str} ({num_envs} envs / {num_workers} workers)"


def test_sync_reproduces_golden_bit_for_bit() -> None:
    """SyncVectorEnv reproduces every golden match bit for bit."""
    golden_matches = _load_golden()["trajectory"]["matches"]
    actual = _replay_golden_with_vec_env(SyncVectorEnv, num_envs=6, num_workers=None)
    for seed_str, entry in golden_matches.items():
        assert actual[seed_str] == entry["hash"], f"Mismatch on seed {seed_str} in SyncVectorEnv"


@pytest.mark.parametrize("num_workers", [1, 2])
def test_replay_content_matches_base_commit(tmp_path: Path, num_workers: int) -> None:
    """Replays written to disk by PPOTrainer match the base commit bit for bit."""
    golden_replay = _load_golden()["replay"]
    torch.manual_seed(123)
    np.random.seed(123)
    trainer = PPOTrainer(
        num_envs=2,
        num_workers=num_workers,
        rollout_steps=10,
        total_generations=1,
        num_epochs=1,
        minibatch_size=16,
        checkpoint_dir=str(tmp_path / "ck"),
        replays_dir=str(tmp_path / "rp"),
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

    rp_dir = tmp_path / "rp"
    actual_files = sorted(p.name for p in rp_dir.glob("*.npz"))
    assert actual_files == golden_replay["files"]
    assert float(metrics["highest_interest_score"]) == pytest.approx(golden_replay["highest_interest_score"])
    for fname in actual_files:
        actual_hashes = hash_replay_npz(str(rp_dir / fname))
        assert actual_hashes == golden_replay["hashes"][fname], f"Replay diff in {fname}"


def test_worker_error_reaches_main_process_without_hanging() -> None:
    """An exception inside a worker propagates to the main process instead of hanging."""
    venv = AsyncVectorEnv(num_envs=4, num_workers=2, seed=0)
    try:
        venv.reset(seed=0)
        # Send an unknown/invalid command or invalid argument that raises inside the worker
        venv.pipes[0].send(("__trigger_bad_command__", None))
        with pytest.raises(RuntimeError, match="Unknown worker command|__trigger_bad_command__"):
            venv._recv_worker(0)
    finally:
        venv.close()

    # Also test error raised during normal API call (set_escape_guidance / step with bad action shape)
    venv2 = AsyncVectorEnv(num_envs=4, num_workers=2, seed=0)
    try:
        venv2.reset(seed=0)
        with pytest.raises(RuntimeError):
            venv2.step([("bad", "action")] * 4, None)
    finally:
        venv2.close()


def test_close_works_with_several_envs_per_worker() -> None:
    """AsyncVectorEnv cleanly terminates all workers and is idempotent on double close."""
    for num_envs, num_workers in ((6, 2), (7, 2), (1, 4)):
        venv = AsyncVectorEnv(num_envs=num_envs, num_workers=num_workers, seed=0)
        assert len(venv.workers) == min(num_envs, num_workers)
        venv.reset(seed=0)
        venv.step(np.zeros((num_envs, 2), dtype=np.int64), np.zeros((num_envs, 2), dtype=np.int64))
        venv.close()
        assert all(not w.is_alive() for w in venv.workers)
        venv.close()  # idempotent


def test_train_cli_num_workers_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """train.py --num-workers defaults to min(num_envs, 8) and plumbs to PPOTrainer."""
    import train

    assert train.parse_args(["--num-envs", "4"]).num_workers is None
    assert train.parse_args(["--num-envs", "16", "--num-workers", "2"]).num_workers == 2
    with pytest.raises(SystemExit):
        train.parse_args(["--num-workers", "0"])

    built: list[PPOTrainer] = []

    class Capturing(PPOTrainer):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            built.append(self)

    monkeypatch.setattr(train, "PPOTrainer", Capturing)
    for extra, expected_workers in (
        (["--num-envs", "4"], 4),
        (["--num-envs", "10"], 8),
        (["--num-envs", "10", "--num-workers", "2"], 2),
    ):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "train.py", "--sync", "--device", "cpu", "--rollout-steps", "2",
                "--total-generations", "0", "--checkpoint-dir", str(tmp_path / "c"),
                "--replays-dir", str(tmp_path / "r"), *extra,
            ],
        )
        assert train.main() == 0
        assert built[-1].num_workers == expected_workers
