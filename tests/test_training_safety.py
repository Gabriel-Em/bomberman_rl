"""Tests for safe training directory handling, SeedSequence reproducibility, and run settings JSON."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from bomberman_rl.training.ppo_trainer import PPOTrainer, seed_everything
from bomberman_rl.training.vec_env import AsyncVectorEnv, SyncVectorEnv
from tests.fixtures.generate_fast_rollout_golden import hash_replay_npz


def _assert_state_dicts_equal(d1: dict[str, Any], d2: dict[str, Any], prefix: str = "") -> None:
    assert set(d1.keys()) == set(d2.keys()), f"Key mismatch at {prefix}"
    for k in d1:
        v1, v2 = d1[k], d2[k]
        if isinstance(v1, torch.Tensor):
            assert torch.equal(v1, v2), f"Tensor mismatch at {prefix}.{k}"
        elif isinstance(v1, dict):
            _assert_state_dicts_equal(v1, v2, f"{prefix}.{k}")
        elif isinstance(v1, list):
            assert len(v1) == len(v2), f"List length mismatch at {prefix}.{k}"
            for idx, (a, b) in enumerate(zip(v1, v2)):
                if isinstance(a, dict):
                    _assert_state_dicts_equal(a, b, f"{prefix}.{k}[{idx}]")
                elif isinstance(a, torch.Tensor):
                    assert torch.equal(a, b), f"Tensor mismatch at {prefix}.{k}[{idx}]"
                else:
                    assert a == b, f"Value mismatch at {prefix}.{k}[{idx}]"
        else:
            assert v1 == v2, f"Value mismatch at {prefix}.{k}: {v1!r} != {v2!r}"


def test_fresh_start_in_non_empty_dirs_raises_and_preserves_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Starting without --resume in folders with checkpoints or replays raises and leaves every file intact."""
    import train

    # 1. Both folders populated -> raises, names both folders, counts, and both flags; zero bytes altered
    ckpt_dir = tmp_path / "ckpts"
    rep_dir = tmp_path / "replays"
    ckpt_dir.mkdir()
    rep_dir.mkdir()
    ckpt_bytes = b"\x00\x01checkpoint-payload-keep-me"
    rep_bytes = b"\x02\x03replay-payload-keep-me"
    f_ckpt1 = ckpt_dir / "checkpoint_gen_0000.pt"
    f_ckpt2 = ckpt_dir / "critic_latest.pt"
    f_rep = rep_dir / "gen_0000_score_12.0.npz"
    f_ckpt1.write_bytes(ckpt_bytes)
    f_ckpt2.write_bytes(b"critic-bytes")
    f_rep.write_bytes(rep_bytes)

    args = train.parse_args(["--checkpoint-dir", str(ckpt_dir), "--replays-dir", str(rep_dir)])
    with pytest.raises(FileExistsError) as exc_info:
        train.prepare_training_dirs(args)

    msg = str(exc_info.value)
    assert str(ckpt_dir) in msg
    assert str(rep_dir) in msg
    assert "2" in msg and "1" in msg and "3" in msg
    assert "--archive-first" in msg
    assert "--reset-checkpoints" in msg

    # Every file untouched byte for byte
    assert f_ckpt1.read_bytes() == ckpt_bytes
    assert f_ckpt2.read_bytes() == b"critic-bytes"
    assert f_rep.read_bytes() == rep_bytes

    # 2. Only replays populated -> still raises and preserves file
    empty_ckpt = tmp_path / "empty_ckpts"
    empty_ckpt.mkdir()
    (empty_ckpt / ".gitkeep").write_text("")
    args_rep_only = train.parse_args(["--checkpoint-dir", str(empty_ckpt), "--replays-dir", str(rep_dir)])
    with pytest.raises(FileExistsError) as exc_rep:
        train.prepare_training_dirs(args_rep_only)
    assert str(rep_dir) in str(exc_rep.value)
    assert f_rep.read_bytes() == rep_bytes

    # 3. Empty folders (only .gitkeep) start cleanly without flags
    empty_rep = tmp_path / "empty_replays"
    empty_rep.mkdir()
    (empty_rep / ".gitkeep").write_text("")
    args_empty = train.parse_args(["--checkpoint-dir", str(empty_ckpt), "--replays-dir", str(empty_rep)])
    train.prepare_training_dirs(args_empty)

    # 4. --archive-first moves files out safely
    monkeypatch.chdir(tmp_path)
    args_arch = train.parse_args(
        ["--checkpoint-dir", str(ckpt_dir), "--replays-dir", str(rep_dir), "--archive-first"]
    )
    train.prepare_training_dirs(args_arch)
    assert list(ckpt_dir.iterdir()) == []
    assert list(rep_dir.iterdir()) == []
    archived_ckpts = list((tmp_path / "archives").glob("archive_*/checkpoints/checkpoint_gen_0000.pt"))
    assert len(archived_ckpts) == 1 and archived_ckpts[0].read_bytes() == ckpt_bytes

    # 5. --reset-checkpoints without --resume deletes existing files explicitly
    f_ckpt1.write_bytes(ckpt_bytes)
    f_rep.write_bytes(rep_bytes)
    args_reset = train.parse_args(
        ["--checkpoint-dir", str(ckpt_dir), "--replays-dir", str(rep_dir), "--reset-checkpoints"]
    )
    train.prepare_training_dirs(args_reset)
    assert not f_ckpt1.exists() and not f_rep.exists()


def _run_two_gens(tmp_dir: Path, seed: int, num_workers: int) -> dict[str, Any]:
    ck = tmp_dir / "ck"
    rp = tmp_dir / "rp"
    seed_everything(seed)
    trainer = PPOTrainer(
        num_envs=4,
        num_workers=num_workers,
        rollout_steps=16,
        total_generations=2,
        num_epochs=2,
        minibatch_size=32,
        checkpoint_dir=str(ck),
        replays_dir=str(rp),
        device="cpu",
        use_async=True,
        seed=seed,
        max_episode_ticks=40,
        opponent_mix=(0.6, 0.2, 0.1, 0.1),
        sudden_death_start=2400,
        double_ko_tiebreak=True,
        stat_reward="gain",
    )
    try:
        trainer.train(generations=2)
    finally:
        trainer.close()

    replays = sorted(p.name for p in rp.glob("*.npz"))
    return {
        "policy_0": torch.load(ck / "checkpoint_gen_0000.pt", map_location="cpu"),
        "policy_1": torch.load(ck / "checkpoint_gen_0001.pt", map_location="cpu"),
        "critic_1": torch.load(ck / "critic_gen_0001.pt", map_location="cpu"),
        "critic_latest": torch.load(ck / "critic_latest.pt", map_location="cpu"),
        "optimizer_latest": torch.load(ck / "optimizer_latest.pt", map_location="cpu"),
        "replay_files": replays,
        "replay_hashes": {name: hash_replay_npz(str(rp / name)) for name in replays},
    }


def test_same_seed_reproduces_networks_optimizer_and_replays_across_workers(tmp_path: Path) -> None:
    """Same seed produces bit-identical networks, optimizer states, and replays after 2 gens with 1, 2, 3 workers."""
    # Note: 3 workers is tested in-process with num_workers=3 only sequentially (<= 3 short-lived workers?
    # Wait: run 1, 2, and 3 workers cleanly sequentially).
    ref = _run_two_gens(tmp_path / "w1", seed=42, num_workers=1)
    run_w2_a = _run_two_gens(tmp_path / "w2_a", seed=42, num_workers=2)
    run_w2_b = _run_two_gens(tmp_path / "w2_b", seed=42, num_workers=2)
    run_w3 = _run_two_gens(tmp_path / "w3", seed=42, num_workers=3)

    assert len(ref["replay_files"]) >= 2
    for label, other in (("w2_a", run_w2_a), ("w2_b", run_w2_b), ("w3", run_w3)):
        _assert_state_dicts_equal(ref["policy_0"], other["policy_0"], f"{label}.policy_0")
        _assert_state_dicts_equal(ref["policy_1"], other["policy_1"], f"{label}.policy_1")
        _assert_state_dicts_equal(ref["critic_1"], other["critic_1"], f"{label}.critic_1")
        _assert_state_dicts_equal(ref["critic_latest"], other["critic_latest"], f"{label}.critic_latest")
        _assert_state_dicts_equal(ref["optimizer_latest"], other["optimizer_latest"], f"{label}.optimizer_latest")
        assert other["replay_files"] == ref["replay_files"], label
        assert other["replay_hashes"] == ref["replay_hashes"], label


def test_different_seeds_and_no_shared_boards_across_envs_or_matches() -> None:
    """Different run seeds yield different boards; no two envs or consecutive matches share a board; seed=None is random."""
    def collect_boards(seed: int | None, num_envs: int = 4, num_workers: int = 2) -> list[list[bytes]]:
        venv = AsyncVectorEnv(
            num_envs=num_envs,
            num_workers=num_workers,
            seed=seed,
            max_episode_ticks=16,
            opponent_mix=(1.0, 0.0, 0.0, 0.0),
        )
        try:
            obs_0, _, _, _, _ = venv.reset()
            # Channel 2 is CH_BRICK (9x9)
            per_env: list[list[bytes]] = [[obs_0["spatial"][i, 2].tobytes()] for i in range(num_envs)]
            noop = np.zeros((num_envs, 2), dtype=np.int64)
            # Each match ends in 2 steps (16 ticks / 8 ticks per decision); run 6 steps -> 3 matches per env
            for _ in range(6):
                obs_0, _, terms, truncs, _, _, _, _ = venv.step(noop, noop)
                for i in range(num_envs):
                    if terms[i] or truncs[i]:
                        per_env[i].append(obs_0["spatial"][i, 2].tobytes())
            return per_env
        finally:
            venv.close()

    boards_42 = collect_boards(seed=42)
    boards_42_again = collect_boards(seed=42)
    boards_99 = collect_boards(seed=99)

    assert boards_42 == boards_42_again
    assert boards_42 != boards_99

    # All 4 initial boards + all consecutive matches across all envs must be distinct
    all_42 = [b for env_boards in boards_42 for b in env_boards]
    assert len(all_42) == 16  # 4 envs * (initial + 3 resets)
    assert len(set(all_42)) == len(all_42), "No two environments or consecutive matches may share a board"

    # Also verify SyncVectorEnv matches AsyncVectorEnv for the same seed
    svec = SyncVectorEnv(num_envs=4, seed=42, max_episode_ticks=16, opponent_mix=(1.0, 0.0, 0.0, 0.0))
    so0, _, _, _, _ = svec.reset()
    sync_initial = [so0["spatial"][i, 2].tobytes() for i in range(4)]
    assert sync_initial == [boards_42[i][0] for i in range(4)]

    # seed=None produces random boards across independent runs
    rand_a = collect_boards(seed=None, num_envs=2, num_workers=1)
    rand_b = collect_boards(seed=None, num_envs=2, num_workers=1)
    assert rand_a != rand_b


@pytest.mark.parametrize("num_workers", [None, 1, 2])
def test_boards_follow_the_generation_so_a_resumed_run_does_not_repeat_the_first_ones(num_workers: int | None) -> None:
    """The boards of a generation depend on seed and generation, not on when the environments were built."""
    def boards_from(generation: int, played_before: int = 0) -> list[bytes]:
        kwargs: dict[str, Any] = dict(num_envs=3, seed=42, max_episode_ticks=16, opponent_mix=(1.0, 0.0, 0.0, 0.0))
        venv = SyncVectorEnv(**kwargs) if num_workers is None else AsyncVectorEnv(num_workers=num_workers, **kwargs)
        try:
            for _ in range(played_before):
                venv.reset()
            venv.set_generation(generation)
            return [venv.reset()[0]["spatial"][i, 2].tobytes() for _ in range(2) for i in range(3)]
        finally:
            if num_workers is not None:
                venv.close()

    first = boards_from(0)
    resumed = boards_from(50)
    assert len(set(first + resumed)) == 12
    assert boards_from(50, played_before=3) == resumed


def test_run_settings_json_complete_and_second_start_adds_second_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """train.py writes a complete run settings JSON (all CLI args + git commit) and never overwrites it."""
    import train

    ck = tmp_path / "ck"
    rp = tmp_path / "rp"

    argv1 = [
        "train.py", "--sync", "--device", "cpu", "--num-envs", "2", "--num-workers", "1",
        "--rollout-steps", "4", "--total-generations", "0", "--lr", "0.0002", "--seed", "77",
        "--opponent-mix", "0.5,0.2,0.1,0.2",
        "--checkpoint-dir", str(ck), "--replays-dir", str(rp),
    ]
    monkeypatch.setattr(sys, "argv", argv1)
    assert train.main() == 0

    files1 = sorted(ck.glob("run_settings_*.json"))
    assert len(files1) == 1
    first_bytes = files1[0].read_bytes()
    rec1 = json.loads(first_bytes.decode("utf-8"))

    # Contains every CLI arg from parse_args plus git_commit
    expected_arg_keys = set(vars(train.parse_args(argv1[1:])).keys())
    assert expected_arg_keys <= set(rec1["args"].keys())
    assert rec1["args"]["lr"] == pytest.approx(0.0002)
    assert rec1["args"]["seed"] == 77
    assert rec1["args"]["opponent_mix"] == pytest.approx([0.5, 0.2, 0.1, 0.2])

    expected_commit = subprocess.check_output(
        ["git", "-C", str(Path(train.__file__).resolve().parent), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    assert rec1["git_commit"] == expected_commit

    # Second start adds a second file and leaves the first byte-for-byte untouched
    argv2 = [
        "train.py", "--sync", "--device", "cpu", "--num-envs", "2", "--num-workers", "1",
        "--rollout-steps", "4", "--total-generations", "0", "--lr", "0.0005", "--seed", "88",
        "--checkpoint-dir", str(ck), "--replays-dir", str(rp),
    ]
    monkeypatch.setattr(sys, "argv", argv2)
    assert train.main() == 0

    files2 = sorted(ck.glob("run_settings_*.json"))
    assert len(files2) == 2
    assert files1[0].read_bytes() == first_bytes
    second_file = [f for f in files2 if f != files1[0]][0]
    rec2 = json.loads(second_file.read_text(encoding="utf-8"))
    assert rec2["args"]["lr"] == pytest.approx(0.0005)
    assert rec2["args"]["seed"] == 88
    assert rec2["git_commit"] == expected_commit


def test_train_cli_same_seed_reproduces_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two train.py runs with the same --seed and different --num-workers yield identical checkpoints."""
    import train

    # Also verify seed_everything(None) is a safe no-op
    seed_everything(None)

    runs = []
    for label, nw in (("a_w1", "1"), ("b_w2", "2")):
        ck = tmp_path / label / "ck"
        rp = tmp_path / label / "rp"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "train.py", "--device", "cpu", "--num-envs", "2", "--num-workers", nw,
                "--rollout-steps", "8", "--total-generations", "2", "--num-epochs", "1",
                "--minibatch-size", "16", "--seed", "314",
                "--checkpoint-dir", str(ck), "--replays-dir", str(rp),
            ],
        )
        assert train.main() == 0
        runs.append(
            (
                torch.load(ck / "checkpoint_gen_0001.pt", map_location="cpu"),
                torch.load(ck / "optimizer_latest.pt", map_location="cpu"),
                torch.load(ck / "critic_latest.pt", map_location="cpu"),
            )
        )

    for idx in range(3):
        _assert_state_dicts_equal(runs[0][idx], runs[1][idx], f"cli_run[{idx}]")

