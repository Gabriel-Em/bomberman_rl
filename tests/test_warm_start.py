"""Tests for --init-from warm-start, in-training ladder + best_checkpoint, critic-only fit, and baseline parity."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from bomberman_rl.training.network import ActorCriticNetwork, CriticNetwork
from tests.fixtures.generate_fast_rollout_golden import hash_replay_npz


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _hash_torch_obj(obj: Any) -> str:
    h = hashlib.sha256()

    def _feed(x: Any) -> None:
        if isinstance(x, torch.Tensor):
            h.update(b"T")
            h.update(str(x.dtype).encode())
            h.update(str(tuple(x.shape)).encode())
            h.update(x.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(x, dict):
            h.update(b"D")
            for k in sorted(x.keys(), key=lambda z: str(z)):
                h.update(str(k).encode())
                _feed(x[k])
        elif isinstance(x, (list, tuple)):
            h.update(b"L")
            for v in x:
                _feed(v)
        else:
            h.update(b"S")
            h.update(repr(x).encode())

    _feed(obj)
    return h.hexdigest()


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


def _make_init_dir(init_dir: Path, generation: int = 5, *, include_critic_gen: bool = True) -> dict[str, Any]:
    """Create a warm-start directory with distinct actor and critic weights."""
    init_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(777)
    actor = ActorCriticNetwork()
    with torch.no_grad():
        actor.bit_proj.weight.fill_(0.03)
        actor.critic_head.weight.fill_(0.11)
        actor.critic_head.bias.fill_(0.22)

    torch.manual_seed(888)
    critic = CriticNetwork()
    with torch.no_grad():
        critic.bit_head.weight.copy_(torch.tensor([[-0.15, 0.14, 0.09, -0.08]]))
        critic.critic_head.weight.fill_(-0.07)
        critic.critic_head.bias.fill_(0.33)

    actor_path = init_dir / f"checkpoint_gen_{generation:04d}.pt"
    critic_gen_path = init_dir / f"critic_gen_{generation:04d}.pt"
    critic_latest_path = init_dir / "critic_latest.pt"

    torch.save(actor.state_dict(), actor_path)
    if include_critic_gen:
        torch.save(critic.state_dict(), critic_gen_path)
    opt = torch.optim.Adam(critic.parameters(), lr=3e-4)
    torch.save(
        {"generation": generation, "critic": critic.state_dict(), "optimizer": opt.state_dict()},
        critic_latest_path,
    )
    return {
        "actor": actor,
        "critic": critic,
        "actor_path": actor_path,
        "critic_gen_path": critic_gen_path,
        "critic_latest_path": critic_latest_path,
    }


def test_init_from_starts_from_exact_weights_empty_optimizers_and_preserves_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--init-from loads exact actor/critic at gen 0 with empty optimizers, logs SHA-256, and never touches DIR."""
    import train

    init_dir = tmp_path / "warm_src"
    bundle = _make_init_dir(init_dir, generation=5, include_critic_gen=True)

    # Snapshot every file in init_dir before running
    before_files = {p.name: p.read_bytes() for p in sorted(init_dir.iterdir())}
    expected_actor_sha = _sha256(bundle["actor_path"])
    expected_critic_sha = _sha256(bundle["critic_gen_path"])

    ck = tmp_path / "run_ck"
    rp = tmp_path / "run_rp"

    # 1. With --critic-calibration-generations 1, gen 0 takes zero optimizer steps,
    #    except finalize_calibration touches critic.bit_head; use --critic-warmup-generations 1
    #    for checking actor preservation and inspect gen-0 start via calibration=2 (gen 0 does not finalize!).
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--sync",
            "--device",
            "cpu",
            "--num-envs",
            "2",
            "--rollout-steps",
            "4",
            "--total-generations",
            "1",
            "--critic-calibration-generations",
            "2",
            "--seed",
            "19",
            "--init-from",
            str(init_dir),
            "--checkpoint-dir",
            str(ck),
            "--replays-dir",
            str(rp),
        ],
    )
    assert train.main() == 0

    # Generation counter started at 0 (not 6!)
    saved_actor_path = ck / "checkpoint_gen_0000.pt"
    saved_critic_path = ck / "critic_gen_0000.pt"
    assert saved_actor_path.is_file()
    assert saved_critic_path.is_file()
    assert not (ck / "checkpoint_gen_0006.pt").exists()

    # Exact weights carried into generation 0 (critic was NOT overwritten from actor's critic_head)
    saved_actor = torch.load(saved_actor_path, map_location="cpu")
    saved_critic = torch.load(saved_critic_path, map_location="cpu")
    _assert_state_dicts_equal(bundle["actor"].state_dict(), saved_actor, "init_actor")
    _assert_state_dicts_equal(bundle["critic"].state_dict(), saved_critic, "init_critic")

    # Optimizer states are completely empty (zero steps taken)
    opt_latest = torch.load(ck / "optimizer_latest.pt", map_location="cpu")
    crit_latest = torch.load(ck / "critic_latest.pt", map_location="cpu")
    assert opt_latest["generation"] == 0
    assert opt_latest["optimizer"]["state"] == {}
    assert crit_latest["generation"] == 0
    assert crit_latest["optimizer"]["state"] == {}

    # run_settings_*.json records DIR and exact SHA-256 of both files
    settings_files = list(ck.glob("run_settings_*.json"))
    assert len(settings_files) == 1
    settings = json.loads(settings_files[0].read_text(encoding="utf-8"))
    assert settings["args"]["init_from"] == str(init_dir)
    assert "init_from" in settings
    assert Path(settings["init_from"]["dir"]).resolve() == init_dir.resolve()
    assert settings["init_from"]["actor_sha256"] == expected_actor_sha
    assert settings["init_from"]["critic_sha256"] == expected_critic_sha

    # DIR was never modified
    after_files = {p.name: p.read_bytes() for p in sorted(init_dir.iterdir())}
    assert after_files == before_files

    # Non-empty checkpoint_dir is still refused as for any fresh run
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--sync",
            "--device",
            "cpu",
            "--num-envs",
            "2",
            "--rollout-steps",
            "4",
            "--total-generations",
            "1",
            "--init-from",
            str(init_dir),
            "--checkpoint-dir",
            str(ck),
            "--replays-dir",
            str(rp),
        ],
    )
    with pytest.raises(FileExistsError):
        train.main()


def test_init_from_refusals_and_critic_latest_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--init-from refuses --resume, missing files, and mismatched shapes; supports critic_latest.pt fallback."""
    import train

    good_dir = tmp_path / "good"
    _make_init_dir(good_dir, generation=0, include_critic_gen=True)

    # 1. Refused together with --resume
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--init-from",
            str(good_dir),
            "--resume",
            "latest",
            "--checkpoint-dir",
            str(tmp_path / "ck1"),
            "--replays-dir",
            str(tmp_path / "rp1"),
        ],
    )
    with pytest.raises(ValueError, match="--init-from"):
        train.main()
    assert not (tmp_path / "ck1").exists()

    # 2. Refused when DIR does not exist
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--init-from",
            str(tmp_path / "does_not_exist"),
            "--checkpoint-dir",
            str(tmp_path / "ck2"),
            "--replays-dir",
            str(tmp_path / "rp2"),
        ],
    )
    with pytest.raises(FileNotFoundError):
        train.main()

    # 3. Refused when DIR lacks critic file
    no_critic_dir = tmp_path / "no_critic"
    no_critic_dir.mkdir()
    torch.save(ActorCriticNetwork().state_dict(), no_critic_dir / "checkpoint_gen_0000.pt")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--init-from",
            str(no_critic_dir),
            "--checkpoint-dir",
            str(tmp_path / "ck3"),
            "--replays-dir",
            str(tmp_path / "rp3"),
        ],
    )
    with pytest.raises(FileNotFoundError):
        train.main()

    # 4. Refused when DIR lacks actor file
    no_actor_dir = tmp_path / "no_actor"
    no_actor_dir.mkdir()
    torch.save(CriticNetwork().state_dict(), no_actor_dir / "critic_gen_0000.pt")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--init-from",
            str(no_actor_dir),
            "--checkpoint-dir",
            str(tmp_path / "ck4"),
            "--replays-dir",
            str(tmp_path / "rp4"),
        ],
    )
    with pytest.raises(FileNotFoundError):
        train.main()

    # 5. Refused when actor tensor shapes do not match
    bad_actor_dir = tmp_path / "bad_actor"
    _make_init_dir(bad_actor_dir, generation=0, include_critic_gen=True)
    bad_sd = ActorCriticNetwork().state_dict()
    bad_sd["conv_in.weight"] = torch.zeros((64, 99, 3, 3))
    torch.save(bad_sd, bad_actor_dir / "checkpoint_gen_0000.pt")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--init-from",
            str(bad_actor_dir),
            "--checkpoint-dir",
            str(tmp_path / "ck5"),
            "--replays-dir",
            str(tmp_path / "rp5"),
        ],
    )
    with pytest.raises((RuntimeError, ValueError)):
        train.main()

    # 6. Refused when critic tensor shapes do not match
    bad_critic_dir = tmp_path / "bad_critic"
    _make_init_dir(bad_critic_dir, generation=0, include_critic_gen=True)
    bad_csd = CriticNetwork().state_dict()
    bad_csd["bit_head.weight"] = torch.zeros((1, 7))
    torch.save(bad_csd, bad_critic_dir / "critic_gen_0000.pt")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--init-from",
            str(bad_critic_dir),
            "--checkpoint-dir",
            str(tmp_path / "ck6"),
            "--replays-dir",
            str(tmp_path / "rp6"),
        ],
    )
    with pytest.raises((RuntimeError, ValueError)):
        train.main()

    # 7. Fallback to critic_latest.pt when critic_gen_0000.pt is absent works cleanly
    latest_only_dir = tmp_path / "latest_only"
    bundle = _make_init_dir(latest_only_dir, generation=0, include_critic_gen=False)
    ck7 = tmp_path / "ck7"
    rp7 = tmp_path / "rp7"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--sync",
            "--device",
            "cpu",
            "--num-envs",
            "1",
            "--rollout-steps",
            "4",
            "--total-generations",
            "1",
            "--critic-calibration-generations",
            "2",
            "--seed",
            "5",
            "--init-from",
            str(latest_only_dir),
            "--checkpoint-dir",
            str(ck7),
            "--replays-dir",
            str(rp7),
        ],
    )
    assert train.main() == 0
    _assert_state_dicts_equal(
        bundle["critic"].state_dict(),
        torch.load(ck7 / "critic_gen_0000.pt", map_location="cpu"),
        "critic_latest_fallback",
    )


def test_ladder_during_training_is_bit_identical_and_writes_jsonl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 2-generation run with --ladder-every 1 produces bit-identical weights, optimizers, and replays."""
    import train

    # Create a fixed opponent checkpoint to pass via --ladder-opponents
    opp_ckpt = tmp_path / "opp_checkpoint.pt"
    torch.manual_seed(999)
    torch.save(ActorCriticNetwork().state_dict(), opp_ckpt)

    def _run(label: str, extra_args: list[str]) -> dict[str, Any]:
        ck = tmp_path / label / "ck"
        rp = tmp_path / label / "rp"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "train.py",
                "--device",
                "cpu",
                "--num-envs",
                "2",
                "--num-workers",
                "2",
                "--rollout-steps",
                "8",
                "--total-generations",
                "2",
                "--num-epochs",
                "2",
                "--minibatch-size",
                "16",
                "--seed",
                "321",
                "--opponent-mix",
                "0.5,0.2,0.0,0.3",
                "--checkpoint-dir",
                str(ck),
                "--replays-dir",
                str(rp),
            ]
            + extra_args,
        )
        assert train.main() == 0
        replays = sorted(p.name for p in rp.glob("*.npz"))
        return {
            "ck": ck,
            "policy_0": torch.load(ck / "checkpoint_gen_0000.pt", map_location="cpu"),
            "policy_1": torch.load(ck / "checkpoint_gen_0001.pt", map_location="cpu"),
            "critic_1": torch.load(ck / "critic_gen_0001.pt", map_location="cpu"),
            "critic_latest": torch.load(ck / "critic_latest.pt", map_location="cpu"),
            "optimizer_latest": torch.load(ck / "optimizer_latest.pt", map_location="cpu"),
            "replay_files": replays,
            "replay_hashes": {name: hash_replay_npz(str(rp / name)) for name in replays},
        }

    base = _run("no_ladder", [])
    with_ladder = _run(
        "with_ladder",
        ["--ladder-every", "1", "--ladder-seeds", "2", "--ladder-opponents", str(opp_ckpt)],
    )

    _assert_state_dicts_equal(base["policy_0"], with_ladder["policy_0"], "policy_0")
    _assert_state_dicts_equal(base["policy_1"], with_ladder["policy_1"], "policy_1")
    _assert_state_dicts_equal(base["critic_1"], with_ladder["critic_1"], "critic_1")
    _assert_state_dicts_equal(base["critic_latest"], with_ladder["critic_latest"], "critic_latest")
    _assert_state_dicts_equal(base["optimizer_latest"], with_ladder["optimizer_latest"], "optimizer_latest")
    assert with_ladder["replay_files"] == base["replay_files"]
    assert with_ladder["replay_hashes"] == base["replay_hashes"]

    # Check ladder.jsonl next to metrics.jsonl
    assert not (base["ck"] / "ladder.jsonl").exists()
    ladder_path = with_ladder["ck"] / "ladder.jsonl"
    assert ladder_path.is_file()
    assert (with_ladder["ck"] / "metrics.jsonl").is_file()

    rows = [json.loads(line) for line in ladder_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 4  # 2 generations x 2 opponents (rule_bot + opp_ckpt)
    expected_pairs = [
        (0, "rule_bot"),
        (0, str(opp_ckpt)),
        (1, "rule_bot"),
        (1, str(opp_ckpt)),
    ]
    assert [(r["generation"], r["opponent"]) for r in rows] == expected_pairs
    for r in rows:
        for key in ("generation", "opponent", "wins", "losses", "draws", "margin", "standard_error"):
            assert key in r
        assert r["wins"] + r["losses"] + r["draws"] == 4  # 2 seeds x 2 seats
        assert r["margin"] == pytest.approx((r["wins"] - r["losses"]) / 4.0)
        assert r["standard_error"] >= 0.0

    # best_checkpoint.pt and best_checkpoint.json exist and match one of the evaluated generations
    best_pt = with_ladder["ck"] / "best_checkpoint.pt"
    best_json = with_ladder["ck"] / "best_checkpoint.json"
    assert best_pt.is_file()
    assert best_json.is_file()
    best_meta = json.loads(best_json.read_text(encoding="utf-8"))
    best_gen = best_meta["generation"]
    assert best_gen in (0, 1)
    assert best_pt.read_bytes() == (with_ladder["ck"] / f"checkpoint_gen_{best_gen:04d}.pt").read_bytes()


def test_best_checkpoint_selection_from_hand_made_results(tmp_path: Path) -> None:
    """best_checkpoint.pt tracks strictly highest margin vs rule_bot, ignoring other opponents and ties."""
    from bomberman_rl.training.ppo_trainer import update_best_rule_bot_checkpoint

    ck = tmp_path / "ck"
    ck.mkdir()

    # Hand-made distinct checkpoint files per generation
    ckpt_files = {}
    for g in range(5):
        p = ck / f"checkpoint_gen_{g:04d}.pt"
        p.write_bytes(f"weights-gen-{g}".encode("utf-8"))
        ckpt_files[g] = p

    # Gen 0: rule_bot = -0.30, other = +0.90 -> best becomes Gen 0 (-0.30)
    res0 = update_best_rule_bot_checkpoint(
        str(ck),
        generation=0,
        checkpoint_path=str(ckpt_files[0]),
        ladder_rows=[
            {"opponent": "rule_bot", "margin": -0.30, "standard_error": 0.05, "wins": 3, "losses": 6, "draws": 1, "seeds": 5},
            {"opponent": "ckpt_1154.pt", "margin": 0.90, "standard_error": 0.02, "wins": 9, "losses": 0, "draws": 1, "seeds": 5},
        ],
    )
    assert res0 is not None and res0["generation"] == 0
    assert (ck / "best_checkpoint.pt").read_bytes() == b"weights-gen-0"
    assert json.loads((ck / "best_checkpoint.json").read_text())["generation"] == 0

    # Gen 1: rule_bot = -0.10 (better!) -> best updates to Gen 1
    res1 = update_best_rule_bot_checkpoint(
        str(ck),
        generation=1,
        checkpoint_path=str(ckpt_files[1]),
        ladder_rows=[
            {"opponent": "rule_bot", "margin": -0.10, "standard_error": 0.06, "wins": 4, "losses": 5, "draws": 1, "seeds": 5},
            {"opponent": "ckpt_1154.pt", "margin": -0.50, "standard_error": 0.07, "wins": 2, "losses": 7, "draws": 1, "seeds": 5},
        ],
    )
    assert res1 is not None and res1["generation"] == 1
    assert (ck / "best_checkpoint.pt").read_bytes() == b"weights-gen-1"
    assert json.loads((ck / "best_checkpoint.json").read_text())["generation"] == 1

    # Gen 2: rule_bot = -0.10 (exact tie) -> best remains Gen 1
    res2 = update_best_rule_bot_checkpoint(
        str(ck),
        generation=2,
        checkpoint_path=str(ckpt_files[2]),
        ladder_rows=[
            {"opponent": "rule_bot", "margin": -0.10, "standard_error": 0.04, "wins": 4, "losses": 5, "draws": 1, "seeds": 5},
        ],
    )
    assert res2 is None
    assert (ck / "best_checkpoint.pt").read_bytes() == b"weights-gen-1"
    assert json.loads((ck / "best_checkpoint.json").read_text())["generation"] == 1

    # Gen 3: rule_bot = +0.25 -> best updates to Gen 3
    res3 = update_best_rule_bot_checkpoint(
        str(ck),
        generation=3,
        checkpoint_path=str(ckpt_files[3]),
        ladder_rows=[
            {"opponent": "rule_bot", "margin": 0.25, "standard_error": 0.05, "wins": 6, "losses": 3, "draws": 1, "seeds": 5},
        ],
    )
    assert res3 is not None and res3["generation"] == 3
    assert (ck / "best_checkpoint.pt").read_bytes() == b"weights-gen-3"
    meta3 = json.loads((ck / "best_checkpoint.json").read_text())
    assert meta3["generation"] == 3
    assert meta3["margin"] == pytest.approx(0.25)

    # Gen 4: rule_bot = +0.05 (worse than +0.25), other = +1.0 -> best remains Gen 3
    res4 = update_best_rule_bot_checkpoint(
        str(ck),
        generation=4,
        checkpoint_path=str(ckpt_files[4]),
        ladder_rows=[
            {"opponent": "rule_bot", "margin": 0.05, "standard_error": 0.05, "wins": 5, "losses": 4, "draws": 1, "seeds": 5},
            {"opponent": "ckpt_1154.pt", "margin": 1.00, "standard_error": 0.00, "wins": 10, "losses": 0, "draws": 0, "seeds": 5},
        ],
    )
    assert res4 is None
    assert (ck / "best_checkpoint.pt").read_bytes() == b"weights-gen-3"
    assert json.loads((ck / "best_checkpoint.json").read_text())["generation"] == 3


def test_default_options_match_reward_rework_bit_identically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With --init-from and --ladder-every off, a seeded run matches reward-rework (1f704d9) bit for bit."""
    import train

    ck = tmp_path / "ck"
    rp = tmp_path / "rp"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--device",
            "cpu",
            "--num-envs",
            "2",
            "--num-workers",
            "2",
            "--rollout-steps",
            "8",
            "--total-generations",
            "2",
            "--num-epochs",
            "2",
            "--minibatch-size",
            "16",
            "--seed",
            "1234",
            "--opponent-mix",
            "0.5,0.2,0.0,0.3",
            "--checkpoint-dir",
            str(ck),
            "--replays-dir",
            str(rp),
        ],
    )
    assert train.main() == 0

    # Ground-truth hashes recorded directly on unmodified reward-rework (1f704d9)
    assert _hash_torch_obj(torch.load(ck / "checkpoint_gen_0000.pt", map_location="cpu")) == (
        "357e84198580201ee886e6615329d3ded1675ad5ee5d694011f8d2bc04bcfdea"
    )
    assert _hash_torch_obj(torch.load(ck / "checkpoint_gen_0001.pt", map_location="cpu")) == (
        "c66ea297b8c02fe36de47b153f2d1fd917a21afe34abf2967c011c568cf50cfc"
    )
    assert _hash_torch_obj(torch.load(ck / "critic_gen_0001.pt", map_location="cpu")) == (
        "2e103e36fe32d420eeeb6cd1367e8ff910475efef89fda6e34bc2ab8324692bf"
    )
    assert _hash_torch_obj(torch.load(ck / "critic_latest.pt", map_location="cpu")) == (
        "c9e5384e5d5314aa99a269647081152ae4b7b68e2554d5348419d093cdcd5403"
    )
    assert _hash_torch_obj(torch.load(ck / "optimizer_latest.pt", map_location="cpu")) == (
        "efab50cd5d3860c51620f93069569a358f4781a2c12acadfa429153335dcc85b"
    )
    replays = sorted(p.name for p in rp.glob("*.npz"))
    assert replays == ["gen_0000_score_22.0.npz", "gen_0001_score_55.0.npz"]
    h0 = hash_replay_npz(str(rp / "gen_0000_score_22.0.npz"))
    h1 = hash_replay_npz(str(rp / "gen_0001_score_55.0.npz"))
    assert h0["player_pos"] == "68b663c3b8f9e83f121efce170db8fb2dfe9e7cdf0e602820549c750830d510b"
    assert h0["critic_values"] == "8d893874bb30d0cadbab978de02362b41d508887b16021c0a0bb9480f95a0749"
    assert h1["player_pos"] == "dc0f1eec57f5bbb211798c5f7675be35880c97757fd938067bfc9fb57cd0953a"
    assert h1["critic_values"] == "72698e0c1dc3022f1cc02d1d50d70349bd2a6f110e2f79a34fc0dca6ccb3090e"


def test_fit_critic_only_preserves_actor_bytes_and_linear_baseline(tmp_path: Path) -> None:
    """fit_critic_only keeps the actor file byte-identical; linear baseline matches exact OLS."""
    from bomberman_rl.training.imitation import fit_critic_only, fit_linear_critic_baseline

    # 1. Hand-solved linear baseline oracle: y = 2.0 * s0 - 3.0 * b0 + 0.5 with exact noiseless data -> EV = 1.0
    rng = np.random.default_rng(7)
    n_train, n_val = 60, 20
    n_total = n_train + n_val
    scalars = rng.normal(size=(n_total, 19)).astype(np.float16)
    bits = rng.integers(0, 2, size=(n_total, 4)).astype(np.uint8)
    s_f = scalars.astype(np.float32)
    b_f = bits.astype(np.float32)
    y = (2.0 * s_f[:, 0] - 3.0 * b_f[:, 0] + 0.5).astype(np.float32)
    syn_data = {
        "spatial": np.zeros((n_total, 23, 9, 9), dtype=np.float16),
        "scalars": scalars,
        "bits": bits,
        "move_mask": np.ones((n_total, 5), dtype=np.uint8),
        "bomb_mask": np.ones((n_total, 2), dtype=np.uint8),
        "action_label": np.zeros((n_total, 2), dtype=np.uint8),
        "match_id": np.concatenate([np.repeat(np.arange(6, dtype=np.int32), 10), np.repeat(np.arange(6, 8, dtype=np.int32), 10)]),
        "seat": np.zeros(n_total, dtype=np.uint8),
        "returns": y,
    }
    lin = fit_linear_critic_baseline(syn_data, np.arange(n_train), np.arange(n_train, n_total), ridge=1e-6)
    assert lin["val_explained_variance"] == pytest.approx(1.0, abs=1e-4)
    assert lin["val_mse"] < 1e-6

    # 2. fit_critic_only preserves source actor file byte-for-byte
    src_actor = tmp_path / "src_actor.pt"
    torch.manual_seed(10)
    torch.save(ActorCriticNetwork().state_dict(), src_actor)
    src_bytes = src_actor.read_bytes()

    out_dir = tmp_path / "critic_out"
    summary = fit_critic_only(
        dataset=syn_data,
        actor_checkpoint_path=str(src_actor),
        output_dir=str(out_dir),
        val_fraction=0.25,
        seed=0,
        epochs=5,
        patience=3,
        batch_size=16,
        lr=1e-3,
        device="cpu",
        verbose=False,
    )
    copied_actor = out_dir / "checkpoint_gen_0000.pt"
    assert copied_actor.read_bytes() == src_bytes
    assert (out_dir / "critic_gen_0000.pt").is_file()
    assert (out_dir / "critic_latest.pt").is_file()
    assert summary["actor_sha256"] == _sha256(src_actor)
    assert summary["val_critic_explained_variance"] > 0.0


@pytest.mark.parametrize("flag, expected", [("off", [0.0, 0.0]), ("on", [0.5, 0.495]), (None, [0.5, 0.495])])
def test_escape_guidance_can_be_switched_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: str | None, expected: list[float]
) -> None:
    """`off` masks no action for guidance from generation 0 on; the default keeps the anneal from 0.5 over 100 generations."""
    import train
    from bomberman_rl.training.vec_env import SyncVectorEnv

    env_probs: list[float] = []
    build, update = SyncVectorEnv.__init__, SyncVectorEnv.set_escape_guidance

    def recording_build(self: SyncVectorEnv, *args: Any, **kwargs: Any) -> None:
        env_probs.append(kwargs["escape_guidance_prob"])
        build(self, *args, **kwargs)

    def recording_update(self: SyncVectorEnv, prob: float) -> None:
        env_probs.append(prob)
        update(self, prob)

    monkeypatch.setattr(SyncVectorEnv, "__init__", recording_build)
    monkeypatch.setattr(SyncVectorEnv, "set_escape_guidance", recording_update)
    argv = ["train.py", "--device", "cpu", "--sync", "--num-envs", "2", "--rollout-steps", "8", "--total-generations", "2",
            "--num-epochs", "1", "--minibatch-size", "16", "--checkpoint-dir", str(tmp_path / "ck"),
            "--replays-dir", str(tmp_path / "rp")]
    monkeypatch.setattr(sys, "argv", argv + ([] if flag is None else ["--escape-guidance", flag]))
    assert train.main() == 0
    rows = [json.loads(line) for line in (tmp_path / "ck" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["escape_guidance_prob"] for r in rows] == pytest.approx(expected)
    assert env_probs == pytest.approx([expected[0], *expected])


def _fixed_opponent_argv(tmp_path: Path, label: str, extra_args: list[str]) -> list[str]:
    return [
        "train.py", "--sync", "--device", "cpu", "--num-envs", "2", "--rollout-steps", "4",
        "--total-generations", "3", "--num-epochs", "1", "--minibatch-size", "8", "--seed", "11",
        "--opponent-mix", "0.0,1.0,0.0,0.0",
        "--checkpoint-dir", str(tmp_path / label / "ck"), "--replays-dir", str(tmp_path / label / "rp"),
    ] + extra_args


def test_fixed_opponents_take_the_whole_checkpoint_share_in_every_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With --fixed-opponents the checkpoint share plays only the given files, from generation 0 on."""
    import train
    from bomberman_rl.training.ppo_trainer import PPOTrainer

    fixed = []
    for i in range(2):
        path = tmp_path / f"fixed_{i}.pt"
        torch.manual_seed(500 + i)
        torch.save(ActorCriticNetwork().state_dict(), path)
        fixed.append(str(path))

    pools: list[list[str]] = []
    opponents: set[tuple[str, str | None]] = set()

    class Capturing(PPOTrainer):
        def train_generation(self, generation: int) -> dict[str, Any]:
            result = super().train_generation(generation)
            for env in self.vec_env.envs:
                pools.append(env.past_checkpoint_paths)
                opponents.add((env.opponent_type, env.opponent_checkpoint_path))
            return result

    monkeypatch.setattr(train, "PPOTrainer", Capturing)

    monkeypatch.setattr(sys, "argv", _fixed_opponent_argv(tmp_path, "fixed", ["--fixed-opponents", *fixed]))
    assert train.main() == 0
    assert pools == [fixed] * 6
    assert opponents and all(kind == "checkpoint" and path in fixed for kind, path in opponents)

    # Without the option the pool is empty at generation 0 and then holds the run's own checkpoints
    pools.clear()
    monkeypatch.setattr(sys, "argv", _fixed_opponent_argv(tmp_path, "own", []))
    assert train.main() == 0
    own = [str(tmp_path / "own" / "ck" / f"checkpoint_gen_{g:04d}.pt") for g in range(2)]
    assert pools == [[], [], own[:1], own[:1], own, own]


def test_fixed_opponents_refuse_missing_and_unusable_files(tmp_path: Path) -> None:
    """A missing file or one that is not a policy network stops the run when the trainer is built."""
    from bomberman_rl.training.ppo_trainer import PPOTrainer

    dirs = {"checkpoint_dir": str(tmp_path / "ck"), "replays_dir": str(tmp_path / "rp")}
    with pytest.raises(FileNotFoundError, match="missing.pt"):
        PPOTrainer(num_envs=1, fixed_opponents=[str(tmp_path / "missing.pt")], **dirs)

    critic_file = tmp_path / "critic.pt"
    torch.save(CriticNetwork().state_dict(), critic_file)
    with pytest.raises(RuntimeError, match="state_dict"):
        PPOTrainer(num_envs=1, fixed_opponents=[str(critic_file)], **dirs)


def test_learning_rate_falls_linearly_to_the_final_value(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--lr 1e-3 --lr-final 1e-4 over 4 generations: 1e-3, 7e-4, 4e-4, 1e-4, in both optimizers, also after a resume."""
    import train
    from bomberman_rl.training.ppo_trainer import PPOTrainer

    used: dict[int, tuple[float, float]] = {}

    class Capturing(PPOTrainer):
        def train_generation(self, generation: int) -> dict[str, Any]:
            result = super().train_generation(generation)
            used[generation] = (self.optimizer.param_groups[0]["lr"], self.critic_optimizer.param_groups[0]["lr"])
            return result

    monkeypatch.setattr(train, "PPOTrainer", Capturing)
    base = [
        "train.py", "--sync", "--device", "cpu", "--num-envs", "1", "--rollout-steps", "4", "--num-epochs", "1",
        "--minibatch-size", "8", "--seed", "11", "--lr", "1e-3",
        "--checkpoint-dir", str(tmp_path / "ck"), "--replays-dir", str(tmp_path / "rp"),
    ]
    want = {0: 1e-3, 1: 7e-4, 2: 4e-4, 3: 1e-4}

    monkeypatch.setattr(sys, "argv", [*base, "--total-generations", "4", "--lr-final", "1e-4"])
    assert train.main() == 0
    assert {g: pair[0] for g, pair in used.items()} == pytest.approx(want)
    assert all(actor == critic for actor, critic in used.values())
    records = [json.loads(line) for line in (tmp_path / "ck" / "metrics.jsonl").read_text().splitlines()]
    assert [r["learning_rate"] for r in records] == pytest.approx(list(want.values()))

    for name in ("checkpoint_gen_0003.pt", "critic_gen_0003.pt"):
        (tmp_path / "ck" / name).unlink()
    used.clear()
    monkeypatch.setattr(sys, "argv", [*base, "--total-generations", "4", "--lr-final", "1e-4", "--resume",
                                      str(tmp_path / "ck" / "checkpoint_gen_0002.pt")])
    assert train.main() == 0
    assert used == {3: pytest.approx((1e-4, 1e-4))}


def test_learning_rate_is_constant_without_a_final_value(tmp_path: Path) -> None:
    from bomberman_rl.training.ppo_trainer import PPOTrainer

    trainer = PPOTrainer(num_envs=1, rollout_steps=4, total_generations=2, learning_rate=2e-4, num_epochs=1, minibatch_size=8,
                         checkpoint_dir=str(tmp_path / "ck"), replays_dir=str(tmp_path / "rp"))
    try:
        history = trainer.train()
    finally:
        trainer.close()
    assert trainer.optimizer.param_groups[0]["lr"] == trainer.critic_optimizer.param_groups[0]["lr"] == 2e-4
    assert all("learning_rate" not in record for record in history)


@pytest.mark.parametrize("bad", [0.0, -1e-5, float("nan"), float("inf"), 5e-4])
def test_final_learning_rate_must_be_positive_and_not_above_the_start(bad: float, tmp_path: Path) -> None:
    from bomberman_rl.training.ppo_trainer import PPOTrainer

    with pytest.raises(ValueError, match="final_learning_rate"):
        PPOTrainer(num_envs=1, learning_rate=3e-4, final_learning_rate=bad,
                   checkpoint_dir=str(tmp_path / "ck"), replays_dir=str(tmp_path / "rp"))
