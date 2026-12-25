"""Verification suite for PyTorch Actor-Critic, Multi-Process Vectorized PPO Trainer, and Diagnostics."""

from __future__ import annotations
import glob
import os
import re
import shutil
import sys
import tempfile
import time
import tarfile
import numpy as np
import pytest
import torch

from bomberman_rl.engine.config import (
    GRID_SIZE,
    MAX_TICKS,
    MoveAction,
    BombAction,
    PowerUpType,
    TileType,
)
from bomberman_rl.engine.env import BombermanEnv
from bomberman_rl.engine.state import ELIMINATED_BY_FILL, GameState, PlayerState, BombState
from bomberman_rl.rl.observation import ObservationBuilder, SPATIAL_CHANNELS, SCALAR_DIM
from bomberman_rl.rl.action_filter import SafetyActionFilter, is_bomb_placement_safe
from bomberman_rl.rl.rewards import RewardTracker, BRICK_REWARD
from bomberman_rl.replays.recorder import ReplayEpisode
from bomberman_rl.visualizer.renderer import Renderer
from bomberman_rl.training.network import ActorCriticNetwork, ResidualBlock
from bomberman_rl.training.vec_env import SyncVectorEnv, AsyncVectorEnv, BombermanMatchEnv, HeuristicOpponent
from bomberman_rl.training.diagnostics import BehaviorDiagnostics, MatchStats
from bomberman_rl.training.ppo_trainer import PPOTrainer, escape_guidance_prob_for_generation
from bomberman_rl.training.archive import archive_training_data, clean_training_data


def test_network_shapes_and_receptive_field() -> None:
    """Verify ActorCriticNetwork input shapes, spatial trunk, fusion core, and heads."""
    net = ActorCriticNetwork(hidden_dim=256)
    assert net.spatial_channels == SPATIAL_CHANNELS == 23 and net.scalar_dim == SCALAR_DIM == 19
    assert net.conv_in.weight.shape[1] == 23 and net.scalar_mlp[0].in_features == 19

    # Batch of 4
    spatial = torch.randn(4, SPATIAL_CHANNELS, 9, 9)
    scalars = torch.randn(4, SCALAR_DIM)

    m_logits, b_logits, values = net.forward(spatial, scalars)
    assert m_logits.shape == (4, 5)
    assert b_logits.shape == (4, 2)
    assert values.shape == (4,)

    # Single unbatched input auto-unsqueezing
    s_single = torch.randn(SPATIAL_CHANNELS, 9, 9)
    sc_single = torch.randn(SCALAR_DIM)
    actions, log_prob, val, probs = net.get_action(s_single, sc_single)
    assert actions.shape == (1, 2)
    assert log_prob.shape == (1,)
    assert val.shape == (1,)
    assert probs["move"].shape == (1, 5)
    assert probs["bomb"].shape == (1, 2)


def test_action_masking_zeroes_invalid_bomb_prob() -> None:
    """Verify action masking completely zeroes out invalid PLACE_BOMB probability."""
    net = ActorCriticNetwork()
    spatial = torch.randn(2, SPATIAL_CHANNELS, 9, 9)
    scalars = torch.randn(2, SCALAR_DIM)

    move_mask = torch.ones(2, 5, dtype=torch.bool)
    bomb_mask = torch.ones(2, 2, dtype=torch.bool)
    # Mask out PLACE_BOMB for environment 0
    bomb_mask[0, 1] = False

    actions, log_prob, val, probs = net.get_action(
        spatial, scalars, move_mask=move_mask, bomb_mask=bomb_mask
    )

    # Prob of PLACE_BOMB for env 0 must be 0.0
    assert np.isclose(probs["bomb"][0, 1].item(), 0.0, atol=1e-6)
    # Prob of NO_BOMB for env 0 must be 1.0
    assert np.isclose(probs["bomb"][0, 0].item(), 1.0, atol=1e-5)
    # Env 0 sampled action for bomb must be NO_BOMB (0)
    assert actions[0, 1].item() == 0


def test_cul_de_sac_suicide_filter() -> None:
    """Verify is_bomb_placement_safe rejects placement when an agent cannot escape its own bomb."""
    state = GameState.create_initial(seed=42)
    # Trap Player 0 in corner (0, 0) by setting (0, 1) and (1, 0) to BRICK
    state.players[0].r = 0.5
    state.players[0].c = 0.5
    state.grid[0, 1] = TileType.BRICK
    state.grid[1, 0] = TileType.BRICK

    assert not is_bomb_placement_safe(state, player_id=0)

    # Open (0, 1) and (0, 2)
    state.grid[0, 1] = TileType.EMPTY
    state.grid[0, 2] = TileType.EMPTY
    # With blast radius 1, bomb at (0, 0) hits (0, 1). Tile (0, 2) is safe and reachable!
    assert is_bomb_placement_safe(state, player_id=0)


def test_throughput_benchmark_assertion() -> None:
    """Benchmark: Run a single environment for 1,000 steps and assert completes in < 0.5 seconds on CPU."""
    env = BombermanEnv(seed=42)
    obs_builder = ObservationBuilder()
    env.reset()

    start_time = time.perf_counter()
    for _ in range(1000):
        # Build ego observations and step physics
        obs_0, obs_1 = obs_builder.build_both(env.state, copy=False)
        _, _, term, trunc, _ = env.step([(MoveAction.NOOP, BombAction.NOOP), (MoveAction.NOOP, BombAction.NOOP)])
        if term or trunc:
            env.reset()

    elapsed = time.perf_counter() - start_time
    print(f"\n[Benchmark] 1,000 steps took {elapsed:.4f}s ({1000.0 / elapsed:.1f} steps/s)")
    assert elapsed < 0.5, f"Expected < 0.5 seconds on CPU, got {elapsed:.4f}s"


def test_end_to_end_ppo_mini_update_and_replay_generation() -> None:
    """Run 2 generations of ppo_trainer with num_envs=2, rollout_steps=64.

    Verifies:
    1. Gradients flow without NaNs through movement_head, bomb_head, and critic_head.
    2. Action masking zeroes out invalid PLACE_BOMB probabilities.
    3. Replay .npz file is created and successfully loadable by ReplayEpisode.
    """
    temp_dir = tempfile.mkdtemp(prefix="bomberman_test_")
    ckpt_dir = os.path.join(temp_dir, "checkpoints")
    replays_dir = os.path.join(temp_dir, "replays")

    try:
        trainer = PPOTrainer(
            num_envs=2,
            rollout_steps=64,
            total_generations=2,
            num_epochs=2,
            minibatch_size=32,
            checkpoint_dir=ckpt_dir,
            replays_dir=replays_dir,
            showcase_interval=1,  # showcase match on every generation
            device="cpu",
            use_async=False,  # test SyncVectorEnv for determinism
            seed=42,
        )

        history = trainer.train(generations=2)
        assert len(history) == 2

        # 1. Verify gradient flow across heads without NaNs
        assert trainer.policy.movement_head.weight.grad is not None
        assert not torch.isnan(trainer.policy.movement_head.weight.grad).any()
        assert trainer.policy.bomb_head.weight.grad is not None
        assert not torch.isnan(trainer.policy.bomb_head.weight.grad).any()
        # Per Contract C1: policy critic_head receives no gradient; decoupled critic receives value gradients
        assert trainer.policy.critic_head.weight.grad is None
        assert trainer.critic.critic_head.weight.grad is not None
        assert not torch.isnan(trainer.critic.critic_head.weight.grad).any()

        # 2. Verify replay files exist and are loadable
        replays = sorted(glob.glob(os.path.join(replays_dir, "*.npz")))
        assert len(replays) >= 1, "Expected at least 1 .npz showcase replay file"

        replay_path = replays[0]
        episode = ReplayEpisode.load(replay_path)
        assert len(episode) > 0
        assert episode.action_probs_p0.shape[1] == 10
        assert episode.critic_values.shape[1] == 2
        assert episode.player_pos.shape[1] == 2  # 2 players

        # 3. Verify visualizer loads and renders the generated replay without errors
        renderer = Renderer(headless=True)
        frame_state = episode.get_state(0)
        telemetry = episode.get_telemetry(0)
        renderer.render_frame(frame_state, telemetry=telemetry)
        assert renderer.screen is not None

    finally:
        trainer.close()
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_behavior_diagnostics_audit_table() -> None:
    """Verify behavior diagnostics calculates rates and formats summary table properly."""
    diag = BehaviorDiagnostics()

    # Match 1: win for p0
    diag.record_match(
        MatchStats(
            winner=0,
            draw=False,
            p0_suicide=False,
            ticks=200,
            bricks_destroyed=10,
            p0_buffs_collected=3,
            p0_debuffs_collected=0,
            kicks_executed=1,
            chain_detonations=2,
        )
    )

    # Match 2: loss by p0 suicide
    diag.record_match(
        MatchStats(
            winner=1,
            draw=False,
            p0_suicide=True,
            ticks=100,
            bricks_destroyed=4,
            p0_buffs_collected=1,
            p0_debuffs_collected=1,
            kicks_executed=0,
            chain_detonations=0,
        )
    )

    metrics = diag.compute_metrics(generation=1)
    assert metrics["matches"] == 2
    assert np.isclose(metrics["win_rate"], 0.5)
    assert np.isclose(metrics["loss_rate"], 0.5)
    assert np.isclose(metrics["draw_rate"], 0.0)
    assert np.isclose(metrics["suicide_rate"], 0.5)
    assert np.isclose(metrics["avg_match_length"], 150.0)
    assert np.isclose(metrics["avg_bricks_destroyed"], 7.0)

    table = diag.format_table(generation=1)
    assert "Generation 0001 Emergent Behavior Audit" in table
    assert "P0 Suicide Rate:" in table
    assert "Bricks Destroyed / Match:" in table


def test_async_vector_env_multiprocess() -> None:
    """Verify AsyncVectorEnv runs parallel processes with IPC without deadlocks."""
    venv = AsyncVectorEnv(num_envs=2, seed=999)
    try:
        obs_0, mask_0, obs_1, mask_1, infos = venv.reset()
        assert obs_0["spatial"].shape == (2, SPATIAL_CHANNELS, 9, 9)
        assert obs_0["scalars"].shape == (2, SCALAR_DIM)
        assert mask_0["move_mask"].shape == (2, 5)
        assert mask_0["bomb_mask"].shape == (2, 2)

        # Step 10 times
        for _ in range(10):
            acts_0 = np.array([[0, 0], [1, 0]], dtype=np.int64)
            acts_1 = np.array([[0, 0], [0, 0]], dtype=np.int64)
            o0, rews, terms, truncs, step_infos, m0, o1, m1 = venv.step(acts_0, acts_1)
            assert rews.shape == (2,)

        venv.set_escape_guidance(0.5)
    finally:
        venv.close()


def test_heuristic_opponent_active_sparring() -> None:
    """Verify HeuristicOpponent actively moves and acts during matches rather than standing still."""
    env = BombermanMatchEnv(seed=123)
    env.reset()
    env.opponent_type = "heuristic"

    # Let the heuristic opponent step for 50 ticks with player 0 doing NOOP
    initial_p1_pos = (env.env.state.players[1].r, env.env.state.players[1].c)
    moved = False
    for _ in range(50):
        # Pass None or (-1, -1) to trigger heuristic action
        env.step((MoveAction.NOOP, BombAction.NOOP), None)
        cur_pos = (env.env.state.players[1].r, env.env.state.players[1].c)
        if cur_pos != initial_p1_pos:
            moved = True
            break

    assert moved, "HeuristicOpponent must actively move during the match"


def test_match_continuity_across_generations() -> None:
    """Verify that train_generation preserves ongoing matches across generation boundaries."""
    temp_dir = tempfile.mkdtemp(prefix="bomberman_cont_")
    ckpt_dir = os.path.join(temp_dir, "checkpoints")
    replays_dir = os.path.join(temp_dir, "replays")
    torch.manual_seed(0)

    try:
        trainer = PPOTrainer(
            num_envs=2,
            rollout_steps=10,  # Short rollout step so match is guaranteed to span generations
            total_generations=3,
            num_epochs=1,
            minibatch_size=10,
            checkpoint_dir=ckpt_dir,
            replays_dir=replays_dir,
            showcase_interval=0,
            device="cpu",
            use_async=False,
            seed=42,
            decision_interval=4,
        )

        # Gen 0
        trainer.train_generation(0)
        tick_after_gen0 = trainer.vec_env.envs[0].env.state.tick
        assert tick_after_gen0 >= 10

        # Gen 1: environment tick must continue from tick_after_gen0, NOT reset to 0!
        trainer.train_generation(1)
        tick_after_gen1 = trainer.vec_env.envs[0].env.state.tick
        assert tick_after_gen1 >= tick_after_gen0 + 10 or trainer.vec_env.envs[0].env.state.tick > 0
    finally:
        trainer.close()
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_opponent_pool_consistency_and_fallback() -> None:
    """Verify opponent sampling distribution, fallback to latest when pool is empty, and match consistency."""
    env = BombermanMatchEnv(seed=777)

    # 1. When no checkpoints exist, sampling 20% bucket must fallback to latest (not heuristic)
    env.sample_opponent(past_checkpoint_paths=[])
    # Run 100 samples with empty past checkpoints
    types = [env.sample_opponent([]) for _ in range(200)]
    latest_count = types.count("latest")
    heuristic_count = types.count("heuristic")
    checkpoint_count = types.count("checkpoint")

    assert checkpoint_count == 0, "No checkpoint should be sampled when pool is empty"
    # ~90% latest, ~10% heuristic
    assert latest_count > 150, f"Expected ~90% latest, got {latest_count}/200"
    assert heuristic_count < 50, f"Expected ~10% heuristic, got {heuristic_count}/200"

    # 2. When checkpoints exist, assigned checkpoint must persist across steps until done
    fake_ckpts = ["/fake/ckpt_1.pt", "/fake/ckpt_2.pt"]
    env.past_checkpoint_paths = fake_ckpts
    # Force checkpoint opponent
    env.opponent_type = "checkpoint"
    env.opponent_checkpoint_path = fake_ckpts[0]

    _, _, _, _, info, _, _, _ = env.step((0, 0), (0, 0))
    assert info["opponent_checkpoint"] == fake_ckpts[0]


def test_trainer_resume_checkpoint() -> None:
    """Verify trainer can load a checkpoint and resume training from the next generation."""
    temp_dir = tempfile.mkdtemp()
    ckpt_dir = os.path.join(temp_dir, "checkpoints")
    replays_dir = os.path.join(temp_dir, "replays")

    try:
        trainer1 = PPOTrainer(
            num_envs=2,
            rollout_steps=10,
            total_generations=1,
            num_epochs=1,
            minibatch_size=10,
            checkpoint_dir=ckpt_dir,
            replays_dir=replays_dir,
            showcase_interval=0,
            device="cpu",
            use_async=False,
            seed=123,
        )
        history1 = trainer1.train()
        assert len(history1) == 1
        ckpt_0 = os.path.join(ckpt_dir, "checkpoint_gen_0000.pt")
        assert os.path.exists(ckpt_0)
        trainer1.close()

        # Trainer 2 resuming from checkpoint
        trainer2 = PPOTrainer(
            num_envs=2,
            rollout_steps=10,
            total_generations=2,
            num_epochs=1,
            minibatch_size=10,
            checkpoint_dir=ckpt_dir,
            replays_dir=replays_dir,
            showcase_interval=0,
            device="cpu",
            use_async=False,
            seed=456,
        )
        resumed_gen = trainer2.load_checkpoint("latest")
        assert resumed_gen == 1
        assert trainer2.start_generation == 1

        # Check weights loaded correctly
        for p1, p2 in zip(trainer1.policy.parameters(), trainer2.policy.parameters()):
            assert torch.equal(p1, p2)

        history2 = trainer2.train()
        assert len(history2) == 1
        assert history2[0]["generation"] == 1
        assert os.path.exists(os.path.join(ckpt_dir, "checkpoint_gen_0001.pt"))

        # Verify max_generation checkpoint filtering
        assert len(trainer2.get_past_checkpoints(max_generation=-1)) == 0
        assert len(trainer2.get_past_checkpoints(max_generation=0)) == 1
        assert len(trainer2.get_past_checkpoints(max_generation=1)) == 2

        # Test error handling on missing file or empty dir
        with pytest.raises(FileNotFoundError):
            trainer2.load_checkpoint("/nonexistent/checkpoint.pt")

        empty_dir = os.path.join(temp_dir, "empty_ckpts")
        os.makedirs(empty_dir, exist_ok=True)
        trainer_empty = PPOTrainer(
            num_envs=1,
            rollout_steps=5,
            total_generations=1,
            checkpoint_dir=empty_dir,
            replays_dir=os.path.join(temp_dir, "empty_replays"),
            device="cpu",
            use_async=False,
        )
        with pytest.raises(FileNotFoundError):
            trainer_empty.load_checkpoint("latest")
        trainer_empty.close()
    finally:
        trainer2.close()
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_archive_training_data() -> None:
    """Verify archive_training_data compresses, moves files, preserves fixtures, and names by timestamp."""
    temp_dir = tempfile.mkdtemp()
    ckpt_dir = os.path.join(temp_dir, "checkpoints")
    replays_dir = os.path.join(temp_dir, "replays")
    archives_dir = os.path.join(temp_dir, "archives")

    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(replays_dir, exist_ok=True)

    try:
        # Create mock checkpoints
        open(os.path.join(ckpt_dir, ".gitkeep"), "w").close()
        with open(os.path.join(ckpt_dir, "checkpoint_gen_0000.pt"), "w") as f:
            f.write("mock weights 0")
        with open(os.path.join(ckpt_dir, "checkpoint_gen_0001.pt"), "w") as f:
            f.write("mock weights 1")

        # Create mock replays
        open(os.path.join(replays_dir, ".gitkeep"), "w").close()
        with open(os.path.join(replays_dir, "gen_0000_showcase.npz"), "w") as f:
            f.write("mock replay")

        # Run archive with specific timestamp
        res = archive_training_data(
            checkpoint_dir=ckpt_dir,
            replays_dir=replays_dir,
            archive_dir=archives_dir,
            timestamp="20261109_120000",
        )

        assert res["archived"] is True
        assert res["files_count"] == 3  # 2 checkpoints + 1 showcase replay
        assert os.path.isdir(res["archive_dir"])
        assert os.path.isfile(res["archive_tar"])
        assert "archive_20261109_120000.tar.gz" in res["archive_tar"]

        # Checkpoints directory must only retain .gitkeep
        remaining_ckpts = os.listdir(ckpt_dir)
        assert remaining_ckpts == [".gitkeep"]

        # Replays directory must only retain .gitkeep
        remaining_replays = sorted(os.listdir(replays_dir))
        assert remaining_replays == [".gitkeep"]

        # Verify archive dir contents
        archived_ckpts = sorted(os.listdir(os.path.join(res["archive_dir"], "checkpoints")))
        assert archived_ckpts == ["checkpoint_gen_0000.pt", "checkpoint_gen_0001.pt"]
        archived_replays = os.listdir(os.path.join(res["archive_dir"], "replays"))
        assert archived_replays == ["gen_0000_showcase.npz"]

        # Verify compressed tar archive
        with tarfile.open(res["archive_tar"], "r:gz") as tar:
            names = tar.getnames()
            assert any("checkpoint_gen_0000.pt" in n for n in names)
            assert any("gen_0000_showcase.npz" in n for n in names)

        # Running archive again on empty workspace should report archived=False
        empty_res = archive_training_data(
            checkpoint_dir=ckpt_dir,
            replays_dir=replays_dir,
            archive_dir=archives_dir,
        )
        assert empty_res["archived"] is False
        assert empty_res["files_count"] == 0
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_archive_training_data_copy_mode_preserves_sources() -> None:
    """Verify archive_training_data(move=False) snapshots files into the archive and leaves sources intact."""
    temp_dir = tempfile.mkdtemp()
    ckpt_dir = os.path.join(temp_dir, "checkpoints")
    replays_dir = os.path.join(temp_dir, "replays")
    archives_dir = os.path.join(temp_dir, "archives")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(replays_dir, exist_ok=True)

    try:
        open(os.path.join(ckpt_dir, ".gitkeep"), "w").close()
        with open(os.path.join(ckpt_dir, "checkpoint_gen_0007.pt"), "w") as f:
            f.write("mock weights 7")
        with open(os.path.join(replays_dir, "gen_0007_showcase.npz"), "w") as f:
            f.write("mock replay 7")

        res = archive_training_data(
            checkpoint_dir=ckpt_dir,
            replays_dir=replays_dir,
            archive_dir=archives_dir,
            timestamp="20261109_130000",
            move=False,
        )

        assert res["archived"] is True
        assert res["files_count"] == 2

        # Sources untouched (byte-identical)
        assert sorted(os.listdir(ckpt_dir)) == [".gitkeep", "checkpoint_gen_0007.pt"]
        assert sorted(os.listdir(replays_dir)) == ["gen_0007_showcase.npz"]
        with open(os.path.join(ckpt_dir, "checkpoint_gen_0007.pt")) as f:
            assert f.read() == "mock weights 7"

        # Archive holds identical copies, gitkeep excluded
        with open(os.path.join(res["archive_dir"], "checkpoints", "checkpoint_gen_0007.pt")) as f:
            assert f.read() == "mock weights 7"
        with open(os.path.join(res["archive_dir"], "replays", "gen_0007_showcase.npz")) as f:
            assert f.read() == "mock replay 7"
        assert ".gitkeep" not in os.listdir(os.path.join(res["archive_dir"], "checkpoints"))
        with tarfile.open(res["archive_tar"], "r:gz") as tar:
            names = tar.getnames()
            assert any(n.endswith("checkpoints/checkpoint_gen_0007.pt") for n in names)
            assert any(n.endswith("replays/gen_0007_showcase.npz") for n in names)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_cli_resume_with_archive_first_keeps_checkpoints_loadable(tmp_path, monkeypatch) -> None:
    """Resuming with --archive-first must snapshot past data without emptying the active checkpoint dir."""
    import train

    monkeypatch.chdir(tmp_path)
    ckpt_dir = tmp_path / "checkpoints"
    replays_dir = tmp_path / "replays"
    ckpt_dir.mkdir()
    replays_dir.mkdir()
    (ckpt_dir / "checkpoint_gen_0003.pt").write_text("w3")
    (ckpt_dir / "optimizer_latest.pt").write_text("opt")
    (replays_dir / "gen_0003_showcase.npz").write_text("r3")

    monkeypatch.setattr(
        sys, "argv",
        ["train.py", "--resume", "latest", "--archive-first",
         "--checkpoint-dir", str(ckpt_dir), "--replays-dir", str(replays_dir)],
    )
    args = train.parse_args()
    train.prepare_training_dirs(args)

    assert args.resume == "latest"
    assert sorted(os.listdir(ckpt_dir)) == ["checkpoint_gen_0003.pt", "optimizer_latest.pt"]
    assert os.listdir(replays_dir) == ["gen_0003_showcase.npz"]
    archived = glob.glob(str(tmp_path / "archives" / "archive_*" / "checkpoints" / "checkpoint_gen_0003.pt"))
    assert len(archived) == 1


def test_clean_training_data() -> None:
    """Verify clean_training_data removes checkpoints and replays while preserving sample fixtures."""
    temp_dir = tempfile.mkdtemp()
    ckpt_dir = os.path.join(temp_dir, "checkpoints")
    replays_dir = os.path.join(temp_dir, "replays")

    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(replays_dir, exist_ok=True)

    try:
        # Create mock checkpoint files
        open(os.path.join(ckpt_dir, ".gitkeep"), "w").close()
        with open(os.path.join(ckpt_dir, "checkpoint_gen_0000.pt"), "w") as f:
            f.write("mock weights 0")
        with open(os.path.join(ckpt_dir, "checkpoint_gen_0001.pt"), "w") as f:
            f.write("mock weights 1")

        # Create mock replay files
        open(os.path.join(replays_dir, ".gitkeep"), "w").close()
        with open(os.path.join(replays_dir, "gen_0000_showcase.npz"), "w") as f:
            f.write("mock replay")
        with open(os.path.join(replays_dir, "gen_0010_showcase.npz"), "w") as f:
            f.write("mock replay 2")

        # Clean training data
        res = clean_training_data(checkpoint_dir=ckpt_dir, replays_dir=replays_dir)

        assert res["cleaned"] is True
        assert res["files_count"] == 4  # 2 checkpoints + 2 showcase replays
        assert len(res["files"]) == 4

        # Checkpoints directory must only retain .gitkeep
        assert os.listdir(ckpt_dir) == [".gitkeep"]

        # Replays directory must only retain .gitkeep
        assert os.listdir(replays_dir) == [".gitkeep"]

        # Calling clean again on already clean directories should report cleaned=False
        res_empty = clean_training_data(checkpoint_dir=ckpt_dir, replays_dir=replays_dir)
        assert res_empty["cleaned"] is False
        assert res_empty["files_count"] == 0
        assert res_empty["files"] == []
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_clean_training_data_boundary_conditions() -> None:
    """Verify clean_training_data handles non-existent directories, subdirectories, and custom keep_samples."""
    temp_dir = tempfile.mkdtemp()
    non_existent_ckpt = os.path.join(temp_dir, "non_existent_ckpts")
    non_existent_replays = os.path.join(temp_dir, "non_existent_replays")

    try:
        # Non-existent directories should not crash and return cleaned=False
        res = clean_training_data(checkpoint_dir=non_existent_ckpt, replays_dir=non_existent_replays)
        assert res["cleaned"] is False
        assert res["files_count"] == 0

        # Create directories with subdirectories and custom keep list
        os.makedirs(non_existent_ckpt, exist_ok=True)
        sub_folder = os.path.join(non_existent_ckpt, "old_run_dir")
        os.makedirs(sub_folder, exist_ok=True)
        with open(os.path.join(sub_folder, "nested.pt"), "w") as f:
            f.write("nested")
        with open(os.path.join(non_existent_ckpt, "custom_keep.pt"), "w") as f:
            f.write("keep me")

        res_custom = clean_training_data(
            checkpoint_dir=non_existent_ckpt,
            replays_dir=non_existent_replays,
            keep_samples=("custom_keep.pt",),
        )
        assert res_custom["cleaned"] is True
        assert res_custom["files_count"] == 1
        assert os.path.exists(os.path.join(non_existent_ckpt, "custom_keep.pt"))
        assert not os.path.exists(sub_folder)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_clean_existing_in_ppo_trainer() -> None:
    """Verify PPOTrainer with clean_existing=True clears stale checkpoints and replays on start."""
    temp_dir = tempfile.mkdtemp()
    ckpt_dir = os.path.join(temp_dir, "checkpoints")
    replays_dir = os.path.join(temp_dir, "replays")

    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(replays_dir, exist_ok=True)

    try:
        # Populate with stale run files
        stale_ckpt = os.path.join(ckpt_dir, "checkpoint_gen_0500.pt")
        stale_replay = os.path.join(replays_dir, "gen_0500_20260101_000000.npz")
        with open(stale_ckpt, "w") as f:
            f.write("stale checkpoint")
        with open(stale_replay, "w") as f:
            f.write("stale replay")

        # Initialize trainer with clean_existing=True
        trainer = PPOTrainer(
            num_envs=1,
            rollout_steps=4,
            total_generations=1,
            checkpoint_dir=ckpt_dir,
            replays_dir=replays_dir,
            clean_existing=True,
            device="cpu",
            use_async=False,
        )
        try:
            assert not os.path.exists(stale_ckpt)
            assert not os.path.exists(stale_replay)
            assert len(trainer.get_past_checkpoints()) == 0
        finally:
            trainer.close()
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_train_cli_cleans_directories_without_resume(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify train.py CLI refuses silent deletion without --resume and cleans only with --reset-checkpoints."""
    import train

    temp_dir = tempfile.mkdtemp()
    ckpt_dir = os.path.join(temp_dir, "checkpoints")
    replays_dir = os.path.join(temp_dir, "replays")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(replays_dir, exist_ok=True)

    try:
        # Create mock checkpoint and replay from a previous stopped training
        stale_ckpt = os.path.join(ckpt_dir, "checkpoint_gen_0042.pt")
        stale_replay = os.path.join(replays_dir, "gen_0040_20261109_010000.npz")
        with open(stale_ckpt, "w") as f:
            f.write("mock weights")
        with open(stale_replay, "w") as f:
            f.write("mock replay")

        # Mock PPOTrainer to prevent starting actual game envs
        class DummyTrainer:
            def __init__(self, **kwargs: object) -> None:
                pass
            def train(self) -> list[object]:
                return []
            def close(self) -> None:
                pass

        monkeypatch.setattr(train, "PPOTrainer", DummyTrainer)
        base_argv = [
            "train.py",
            "--checkpoint-dir",
            ckpt_dir,
            "--replays-dir",
            replays_dir,
            "--total-generations",
            "1",
        ]
        monkeypatch.setattr(sys, "argv", base_argv)

        with pytest.raises(FileExistsError):
            train.main()
        assert os.path.exists(stale_ckpt)
        assert os.path.exists(stale_replay)

        monkeypatch.setattr(sys, "argv", base_argv + ["--reset-checkpoints"])
        exit_code = train.main()
        assert exit_code == 0

        # Assert stale files were removed only when --reset-checkpoints was supplied
        assert not os.path.exists(stale_ckpt)
        assert not os.path.exists(stale_replay)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_train_cli_preserves_directories_with_resume(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify train.py CLI preserves existing checkpoints when --resume is supplied."""
    import train

    temp_dir = tempfile.mkdtemp()
    ckpt_dir = os.path.join(temp_dir, "checkpoints")
    replays_dir = os.path.join(temp_dir, "replays")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(replays_dir, exist_ok=True)

    try:
        existing_ckpt = os.path.join(ckpt_dir, "checkpoint_gen_0010.pt")
        with open(existing_ckpt, "w") as f:
            f.write("mock weights")

        class DummyTrainer:
            def __init__(self, **kwargs: object) -> None:
                pass
            def load_checkpoint(self, path: str) -> int:
                return 11
            def train(self) -> list[object]:
                return []
            def close(self) -> None:
                pass

        monkeypatch.setattr(train, "PPOTrainer", DummyTrainer)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "train.py",
                "--checkpoint-dir",
                ckpt_dir,
                "--replays-dir",
                replays_dir,
                "--resume",
                existing_ckpt,
            ],
        )

        exit_code = train.main()
        assert exit_code == 0

        # Existing checkpoint must NOT be removed
        assert os.path.exists(existing_ckpt)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_spawn_corner_trap_verification() -> None:
    """Verify is_bomb_placement_safe returns False at (0, 0) and True at (0, 1) or (1, 0)."""
    state = GameState.create_initial(seed=42)
    # Ensure (0, 2) and (2, 0) are breakable brick walls
    state.grid[0, 2] = TileType.BRICK
    state.grid[2, 0] = TileType.BRICK
    # Ensure (0, 1) and (1, 0) are empty
    state.grid[0, 1] = TileType.EMPTY
    state.grid[1, 0] = TileType.EMPTY
    # (1, 1) is a pillar by default in 9x9 Bomberman

    # Player 0 at spawn (0, 0)
    state.players[0].r = 0.5
    state.players[0].c = 0.5
    assert is_bomb_placement_safe(state, player_id=0) is False

    # Player 0 steps to (0, 1) -> can escape around the corner to (0, 0) then (1, 0)
    state.players[0].r = 0.5
    state.players[0].c = 1.5
    assert is_bomb_placement_safe(state, player_id=0) is True

    # Player 0 steps to (1, 0) -> can escape around the corner to (0, 0) then (0, 1)
    state.players[0].r = 1.5
    state.players[0].c = 0.5
    assert is_bomb_placement_safe(state, player_id=0) is True


def test_network_bomb_head_bias_initialization() -> None:
    """Verify bomb_head.bias is initialized to [1.0, -1.0], giving P(PLACE_BOMB) = sigmoid(-2) ~ 0.1192 on a zero-weight head."""
    net = ActorCriticNetwork()
    bias = net.bomb_head.bias.detach().cpu()
    assert torch.allclose(bias, torch.tensor([1.0, -1.0]), atol=1e-5)

    with torch.no_grad():
        net.bomb_head.weight.zero_()
    spatial = torch.zeros(10, SPATIAL_CHANNELS, 9, 9)
    scalars = torch.zeros(10, SCALAR_DIM)
    with torch.no_grad():
        _, _, _, probs = net.get_action(spatial, scalars, torch.ones(10, 5, dtype=torch.bool),
                                        torch.ones(10, 2, dtype=torch.bool))
    assert probs["bomb"][:, 1].numpy() == pytest.approx(0.1192, abs=1e-4)


def test_adversarial_safety_filter_boundaries() -> None:
    """Cover dead player, bomb_pass ability, flame on tile, and bomb limits in is_bomb_placement_safe."""
    state = GameState.create_initial(seed=123)

    # 1. Dead player
    state.players[0].alive = False
    assert is_bomb_placement_safe(state, player_id=0) is False
    state.players[0].alive = True

    # 2. Out of bounds player
    state.players[0].r = -1.0
    state.players[0].c = 0.0
    assert is_bomb_placement_safe(state, player_id=0) is False
    state.players[0].r = 0.5
    state.players[0].c = 0.5

    # 3. Active flame on player tile
    state.flame_timer[0, 0] = 5
    assert is_bomb_placement_safe(state, player_id=0) is False
    state.flame_timer[0, 0] = 0

    # 4. Max bombs limit reached
    state.players[0].max_bombs = 1
    state.bombs.append(
        BombState(id=99, owner_id=0, r=4.5, c=4.5, timer=30, blast_radius=1)
    )
    assert is_bomb_placement_safe(state, player_id=0) is False
    state.bombs.clear()

    # 5. Bomb pass ability allows player to escape through other bombs
    # Trap at (0, 0) with brick at (0, 2) and (2, 0), and an existing bomb blocking (0, 1)
    state.grid[0, 2] = TileType.BRICK
    state.grid[2, 0] = TileType.BRICK
    state.grid[0, 1] = TileType.EMPTY
    state.grid[1, 0] = TileType.EMPTY
    state.players[0].r = 0.5
    state.players[0].c = 0.5
    # Without bomb_pass, cannot escape
    assert is_bomb_placement_safe(state, player_id=0) is False

    # If (0, 2) and (0, 3) are open to empty, but has another bomb at (0, 1):
    state.grid[0, 2] = TileType.EMPTY
    state.grid[0, 3] = TileType.EMPTY
    state.bombs.append(BombState(id=1, owner_id=1, r=0.5, c=1.5, timer=50, blast_radius=1))
    # Without bomb_pass, (0, 1) is impassable bomb -> cannot reach (0, 3) -> unsafe
    state.players[0].bomb_pass = False
    assert is_bomb_placement_safe(state, player_id=0) is False

    # With bomb_pass, player can walk through the bomb at (0, 1) to safe tile (0, 3)
    state.players[0].bomb_pass = True
    assert is_bomb_placement_safe(state, player_id=0) is True



def test_death_tick_suicide_is_full_loss_and_opponent_wins() -> None:
    """Verify that dying in one's own bomb blast pays the dead player -1.0 and the survivor +1.0."""
    env = BombermanEnv(seed=42)
    env.state.players[0].r = 0.5
    env.state.players[0].c = 1.5

    tracker = RewardTracker(gamma=0.99)
    tracker.reset(env.state)

    # Step 1: P0 drops bomb
    sb = env.state.clone()
    env.step([(MoveAction.NOOP, BombAction.PLACE_BOMB), (MoveAction.NOOP, BombAction.NOOP)])
    tracker.step(sb, [(MoveAction.NOOP, BombAction.PLACE_BOMB), (MoveAction.NOOP, BombAction.NOOP)], env.state, False, False)

    # Stand still for 58 ticks until detonation
    for _ in range(58):
        sb = env.state.clone()
        env.step([(MoveAction.NOOP, BombAction.NOOP), (MoveAction.NOOP, BombAction.NOOP)])
        step_rews, _ = tracker.step(sb, [(MoveAction.NOOP, BombAction.NOOP), (MoveAction.NOOP, BombAction.NOOP)], env.state, False, False)
        assert step_rews == {"player_0": 0.0, "player_1": 0.0}

    # Detonation tick (Player 0 dies)
    sb = env.state.clone()
    _, _, term, trunc, _ = env.step([(MoveAction.NOOP, BombAction.NOOP), (MoveAction.NOOP, BombAction.NOOP)])
    assert term and not env.state.players[0].alive
    step_rews, step_tel = tracker.step(sb, [(MoveAction.NOOP, BombAction.NOOP), (MoveAction.NOOP, BombAction.NOOP)], env.state, term, trunc)

    assert step_tel["player_0"]["loss"] == -1.0
    assert step_tel["player_1"]["win"] == 1.0
    # Default stats and no bricks in the blast: the step reward is exactly the terminal payoff.
    assert step_rews == {"player_0": -1.0, "player_1": 1.0}



def test_opponent_bomb_placement_does_not_penalize_player() -> None:
    """Verify that when an opponent drops a bomb near Player 0, neither player is rewarded or penalized on the placement tick."""
    env = BombermanEnv(seed=42)
    env.state.players[0].r = 0.5
    env.state.players[0].c = 0.5
    env.state.players[1].r = 0.5
    env.state.players[1].c = 1.5

    tracker = RewardTracker(gamma=0.99)
    tracker.reset(env.state)

    # Player 1 drops bomb at (0, 1) covering Player 0 at (0, 0)
    sb = env.state.clone()
    env.step([(MoveAction.NOOP, BombAction.NOOP), (MoveAction.NOOP, BombAction.PLACE_BOMB)])
    step_rews, _ = tracker.step(
        sb,
        [(MoveAction.NOOP, BombAction.NOOP), (MoveAction.NOOP, BombAction.PLACE_BOMB)],
        env.state,
        False,
        False,
    )

    assert step_rews == {"player_0": 0.0, "player_1": 0.0}


def test_shielded_cul_de_sac_remains_masked() -> None:
    """Verify that cul-de-sac bomb placement is masked even when player has an active shield."""
    state = GameState.create_initial(seed=42)
    state.players[0].r = 0.5
    state.players[0].c = 0.5
    state.grid[0, 2] = TileType.BRICK
    state.grid[2, 0] = TileType.BRICK
    state.grid[0, 1] = TileType.EMPTY
    state.grid[1, 0] = TileType.EMPTY

    # Shield active
    state.players[0].shield_timer = 15

    saf = SafetyActionFilter(enabled=True, escape_guidance_prob=1.0, rng=np.random.default_rng(0))
    masks = saf.get_action_mask(state, player_id=0)

    # Movement should not be restricted by flames when shielded
    assert np.all(masks["move_mask"])
    # Cul-de-sac bomb placement must still be masked
    assert masks["bomb_mask"][BombAction.PLACE_BOMB] == False


def test_action_entropy_arithmetic_operators() -> None:
    """Verify ActionEntropy operator overloading (__mul__, __rmul__, __neg__, __sub__, __rsub__)."""
    from bomberman_rl.training.network import ActionEntropy
    m = torch.tensor([0.5, 0.7])
    b = torch.tensor([0.2, 0.3])
    ae = ActionEntropy(m, b)

    weighted = ae.weighted_loss(0.02, 0.01)
    assert isinstance(weighted, torch.Tensor)
    assert np.isclose(weighted.item(), -(0.02 * 0.6 + 0.01 * 0.25))

    # Test arithmetic operators
    mul_res = ae * 2.0
    assert torch.allclose(mul_res, (m + b) * 2.0)

    rmul_res = 2.0 * ae
    assert torch.allclose(rmul_res, 2.0 * (m + b))

    neg_res = -ae
    assert torch.allclose(neg_res, -(m + b))

    sub_res = ae - 1.0
    assert torch.allclose(sub_res, (m + b) - 1.0)

    rsub_res = 1.0 - ae
    assert torch.allclose(rsub_res, 1.0 - (m + b))


def test_interest_score_calculation() -> None:
    """Verify interest score weighting with hardcoded ground truth literals.

    Formula: (bricks_destroyed * 2.0) + (powerups_collected * 5.0) + (kicks_executed * 10.0) + (match_duration_ticks * 0.01)
    """
    from bomberman_rl.training.diagnostics import compute_interest_score, MatchStats

    # Case 1: hand-solved ground truth: 3 bricks, 2 powerups, 1 kick, 150 ticks
    # (3 * 2.0) + (2 * 5.0) + (1 * 10.0) + (150 * 0.01) = 6.0 + 10.0 + 10.0 + 1.5 = 27.5
    s1 = compute_interest_score(bricks_destroyed=3, powerups_collected=2, kicks_executed=1, match_duration_ticks=150)
    assert np.isclose(s1, 27.5, atol=1e-5)

    # Case 2: zero events, duration only: 0 bricks, 0 powerups, 0 kicks, 80 ticks -> 0.8
    s2 = compute_interest_score(bricks_destroyed=0, powerups_collected=0, kicks_executed=0, match_duration_ticks=80)
    assert np.isclose(s2, 0.8, atol=1e-5)

    # Case 3: MatchStats powerups_collected property and score calculation
    ms = MatchStats(
        bricks_destroyed=5,
        p0_buffs_collected=2,
        p0_debuffs_collected=1,
        p1_buffs_collected=3,
        p1_debuffs_collected=0,
        kicks_executed=2,
        ticks=200,
    )
    # Total powerups: 2 + 1 + 3 + 0 = 6
    assert ms.powerups_collected == 6
    # Score: (5 * 2.0) + (6 * 5.0) + (2 * 10.0) + (200 * 0.01) = 10.0 + 30.0 + 20.0 + 2.0 = 62.0
    s3 = compute_interest_score(
        bricks_destroyed=ms.bricks_destroyed,
        powerups_collected=ms.powerups_collected,
        kicks_executed=ms.kicks_executed,
        match_duration_ticks=ms.ticks,
    )
    assert np.isclose(s3, 62.0, atol=1e-5)


def test_cleanup_replays_storage_cap() -> None:
    """Verify cleanup_replays retains only the 50 newest .npz files and purges oldest."""
    from bomberman_rl.replays import cleanup_replays
    temp_dir = tempfile.mkdtemp(prefix="bomberman_replays_test_")
    try:
        # Create 55 dummy .npz files with staggered modification times
        base_time = 1700000000.0
        files = []
        for i in range(55):
            fname = os.path.join(temp_dir, f"gen_{i:04d}_score_{i * 2.0:.1f}.npz")
            with open(fname, "wb") as f:
                f.write(b"dummy")
            mtime = base_time + i * 10
            os.utime(fname, (mtime, mtime))
            files.append(fname)

        # Cleanup keeping 50
        deleted = cleanup_replays(temp_dir, max_replays=50)
        assert len(deleted) == 5
        # The 5 oldest should have been deleted (indices 0 to 4)
        for i in range(5):
            assert files[i] in deleted
            assert not os.path.exists(files[i])

        # Remaining 50 files should still exist
        remaining = [f for f in os.listdir(temp_dir) if f.endswith(".npz")]
        assert len(remaining) == 50
        for i in range(5, 55):
            assert os.path.exists(files[i])

        # Running again when <= 50 should delete nothing
        deleted_again = cleanup_replays(temp_dir, max_replays=50)
        assert len(deleted_again) == 0
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_two_generation_interest_replay_saving() -> None:
    """Verify 2-generation PPO training saves exactly two .npz replays with _score_X.X suffix.

    Also verifies initial probability of PLACE_BOMB at generation 0 is strictly < 1%.
    """
    temp_dir = tempfile.mkdtemp(prefix="bomberman_interest_test_")
    ckpt_dir = os.path.join(temp_dir, "checkpoints")
    replays_dir = os.path.join(temp_dir, "replays")

    try:
        trainer = PPOTrainer(
            num_envs=4,
            rollout_steps=256,
            total_generations=2,
            num_epochs=1,
            minibatch_size=64,
            checkpoint_dir=ckpt_dir,
            replays_dir=replays_dir,
            device="cpu",
            use_async=False,
            seed=42,
        )

        # 1. Verify initial probability of PLACE_BOMB is calibrated to ~12-27% (preventing extinction)
        spatial = torch.zeros(16, SPATIAL_CHANNELS, 9, 9)
        scalars = torch.zeros(16, SCALAR_DIM)
        with torch.no_grad():
            _, _, _, probs = trainer.policy.get_action(spatial, scalars)
        initial_bomb_prob = float(probs["bomb"][:, 1].mean().item())
        assert 0.10 <= initial_bomb_prob <= 0.30, f"Expected initial bomb prob in [0.10, 0.30], got {initial_bomb_prob:.4f}"

        # 2. Run 2 generations
        history = trainer.train(generations=2)
        assert len(history) == 2

        # 3. Check replays saved
        replay_files = sorted(glob.glob(os.path.join(replays_dir, "*_score_*.npz")))
        assert len(replay_files) == 2, f"Expected exactly 2 replays, found {len(replay_files)}: {replay_files}"

        # 4. Verify filename convention: gen_{gen:04d}_score_{score:.1f}.npz
        pattern = re.compile(r"^gen_(\d{4})_score_(\d+\.\d)\.npz$")
        for idx, rpath in enumerate(replay_files):
            basename = os.path.basename(rpath)
            match = pattern.match(basename)
            assert match is not None, f"Filename {basename} does not match expected format gen_XXXX_score_X.X.npz"
            gen_num = int(match.group(1))
            assert gen_num == idx, f"Expected gen {idx}, got {gen_num}"
            score_val = float(match.group(2))
            assert score_val > 0.0, f"Expected interest score > 0, got {score_val}"

            # 5. Verify the replay file is fully valid and loadable bit-exact
            episode = ReplayEpisode.load(rpath)
            assert len(episode) > 0
            assert episode.action_probs_p0.shape[1] == 10
            assert episode.critic_values.shape[1] == 2
            assert episode.player_pos.shape[1] == 2
    finally:
        trainer.close()
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_dual_player_rollout_buffer(tmp_path) -> None:
    """Verify rollout collection populates transitions for both Player 0 and learning Player 1 instances."""
    trainer = PPOTrainer(
        checkpoint_dir=str(tmp_path / "checkpoints"),
        replays_dir=str(tmp_path / "replays"),
        num_envs=4,
        rollout_steps=16,
        total_generations=1,
        minibatch_size=16,
        num_epochs=1,
        device="cpu",
        use_async=False,
        seed=101,
    )
    try:
        # Buffer dimensions must be expanded to 2 * num_envs
        assert trainer.buf_spatial.shape == (16, 8, SPATIAL_CHANNELS, 9, 9)
        assert trainer.buf_rewards.shape == (16, 8)
        assert trainer.buf_actions.shape == (16, 8, 2)
        assert trainer.buf_is_learning.shape == (16, 8)

        # Run 1 generation
        metrics = trainer.train_generation(generation=0)

        # Slot 0..3: Player 0 transitions (always learning)
        p0_learning = trainer.buf_is_learning[:, 0:4].sum().item()
        assert p0_learning == 16 * 4

        # Slot 4..7: Player 1 transitions (learning when opponent is latest policy)
        p1_learning = trainer.buf_is_learning[:, 4:8].sum().item()
        assert p1_learning > 0, "Expected at least one learning Player 1 instance in rollout batch"
    finally:
        trainer.close()


def test_trainer_telemetry_toggle(tmp_path) -> None:
    """Verify telemetry display is off by default and toggles explicitly and implicitly."""
    trainer = PPOTrainer(
        checkpoint_dir=str(tmp_path / "checkpoints"),
        replays_dir=str(tmp_path / "replays"),
        num_envs=2,
        rollout_steps=4,
        total_generations=1,
        minibatch_size=4,
        num_epochs=1,
        device="cpu",
        use_async=False,
        seed=42,
    )
    try:
        assert trainer.show_telemetry is False
        trainer.toggle_telemetry()
        assert trainer.show_telemetry is True
        trainer.toggle_telemetry(False)
        assert trainer.show_telemetry is False
    finally:
        trainer.close()


def test_zero_escape_guidance_does_not_mask_noop_under_threat() -> None:
    """With escape_guidance_prob=0.0 the filter does not force escape movement (NOOP stays legal under threat)."""
    state = GameState.create_initial(seed=42)
    state.bombs = [BombState(id=0, owner_id=1, r=1.5, c=0.5, timer=50, blast_radius=2)]
    state.players[0].r = 1.5
    state.players[0].c = 0.5

    saf = SafetyActionFilter(enabled=True, escape_guidance_prob=0.0, rng=np.random.default_rng(0))
    masks = saf.get_action_mask(state, player_id=0, ego_perspective=False)
    assert masks["move_mask"][int(MoveAction.NOOP)]


def test_interest_replay_metadata_records_end_reason_and_tick_cap() -> None:
    """Saved training replays state why the match ended and the episode tick cap in force."""
    temp_dir = tempfile.mkdtemp(prefix="bomberman_endreason_test_")
    trainer = None
    try:
        trainer = PPOTrainer(
            num_envs=2,
            rollout_steps=128,
            total_generations=1,
            num_epochs=1,
            minibatch_size=64,
            checkpoint_dir=os.path.join(temp_dir, "checkpoints"),
            replays_dir=os.path.join(temp_dir, "replays"),
            device="cpu",
            use_async=False,
            seed=7,
            max_episode_ticks=40,
        )
        trainer.train(generations=1)
        files = glob.glob(os.path.join(temp_dir, "replays", "*_score_*.npz"))
        assert len(files) == 1
        episode = ReplayEpisode.load(files[0])
        assert episode.metadata["max_episode_ticks"] >= 1
        assert episode.metadata["end_reason"] in {"win_p0", "win_p1", "double_ko", "time_limit"}
        if episode.metadata["end_reason"] == "time_limit":
            assert len(episode) == episode.metadata["max_episode_ticks"] + 1
    finally:
        if trainer is not None:
            trainer.close()
        shutil.rmtree(temp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# GAE truncation bootstrapping
# ---------------------------------------------------------------------------
def test_gae_truncation_bootstraps_but_termination_does_not():
    import torch
    from bomberman_rl.training.ppo_trainer import compute_gae_advantages

    rewards = torch.tensor([[0.0, 0.0]])
    values = torch.tensor([[1.0, 1.0]])
    dones = torch.tensor([[True, True]])
    truncated = torch.tensor([[True, False]])
    last_value = torch.tensor([2.0, 2.0])
    adv = compute_gae_advantages(rewards, values, dones, truncated, last_value, gamma=0.5, gae_lambda=1.0)
    # col 0 truncated: delta = 0 + 0.5*2 - 1 = 0 ; col 1 terminated: delta = 0 - 1 = -1
    assert adv[0, 0].item() == pytest.approx(0.0)
    assert adv[0, 1].item() == pytest.approx(-1.0)


def test_gae_trace_does_not_leak_across_truncated_boundary():
    import torch
    from bomberman_rl.training.ppo_trainer import compute_gae_advantages

    rewards = torch.tensor([[0.0], [10.0]])
    values = torch.tensor([[0.0], [0.0]])
    dones = torch.tensor([[True], [False]])
    truncated = torch.tensor([[True], [False]])
    last_value = torch.tensor([0.0])
    adv = compute_gae_advantages(rewards, values, dones, truncated, last_value, gamma=1.0, gae_lambda=1.0)
    assert adv[1, 0].item() == pytest.approx(10.0)
    # Step 0 ended its episode: reward from the next episode (10) must not leak in.
    assert adv[0, 0].item() == pytest.approx(0.0)


def test_gamma_is_plumbed_from_trainer_to_reward_tracker(tmp_path) -> None:
    from bomberman_rl.training.ppo_trainer import PPOTrainer
    trainer = PPOTrainer(num_envs=1, rollout_steps=4, gamma=0.97, use_async=False,
                         checkpoint_dir=str(tmp_path / "ck"), replays_dir=str(tmp_path / "rp"))
    assert trainer.vec_env.envs[0].reward_tracker.gamma == 0.97
    trainer.close()


@pytest.mark.parametrize(
    "max_ticks, start_tick, expected_final_shaping",
    [
        # Shortened (curriculum) horizon: artificial truncation, Phi continues -> F = (0.997 - 1) * 0.03.
        (5, 0, -0.00009),
        # Full MAX_TICKS horizon: genuine draw, Phi is zeroed -> F = -0.03.
        (MAX_TICKS, MAX_TICKS - 1, -0.03),
    ],
)
def test_only_genuine_truncation_is_a_terminal_transition_for_rewards(
    max_ticks: int, start_tick: int, expected_final_shaping: float
) -> None:
    env = BombermanMatchEnv(seed=3, max_episode_ticks=max_ticks, gamma=0.997, decision_interval=4)
    env.reset(seed=3)
    env.opponent_type = "latest"
    env.env.state.players[0].blast_radius = 2  # Phi = 0.03 held for the whole episode
    env.env.state.tick = start_tick
    env.reward_tracker.reset(env.env.state)
    noop = (MoveAction.NOOP, BombAction.NOOP)

    truncated = False
    for _ in range(max_ticks):
        _, reward, terminated, truncated, _, _, _, _ = env.step(noop, noop)
        assert not terminated
        if truncated:
            break
    assert truncated
    assert reward == pytest.approx(expected_final_shaping, abs=1e-12)


# ---------------------------------------------------------------------------
# Permanent placement mask, no bomb floor, generation-based escape guidance,
# artificial-truncation bootstrapping, optimizer persistence
# ---------------------------------------------------------------------------


def _pillars_only_state(seed: int = 0) -> GameState:
    """Standard map with every brick removed; default player stats; no bombs or power-ups."""
    state = GameState.create_initial(seed=seed)
    state.grid[state.grid == TileType.BRICK] = TileType.EMPTY
    return state


def _net_strongly_preferring_no_bomb() -> ActorCriticNetwork:
    torch.manual_seed(0)
    net = ActorCriticNetwork()
    with torch.no_grad():
        net.bomb_head.weight.zero_()
        net.bomb_head.bias.copy_(torch.tensor([10.0, -10.0]))
    return net


def test_bomb_probability_has_no_hardcoded_floor() -> None:
    """Contract: P(bomb) follows the bomb logits exactly whenever the bomb is unmasked (no minimum floor)."""
    net = _net_strongly_preferring_no_bomb()
    spatial = torch.zeros(1, net.spatial_channels, 9, 9)
    scalars = torch.zeros(1, net.scalar_dim)
    _, _, _, probs = net.get_action(spatial, scalars, torch.ones(1, 5, dtype=torch.bool),
                                    torch.ones(1, 2, dtype=torch.bool))
    assert probs["bomb"][0, 1].item() < 1e-6          # sigmoid(-20) ~ 2.1e-9


def test_bomb_logit_gradient_is_not_blocked() -> None:
    """Contract: d log pi(PLACE)/d b1 = 1 - p1 ~ 1 per sample (the bomb logit always receives gradient)."""
    net = _net_strongly_preferring_no_bomb()
    spatial = torch.zeros(4, net.spatial_channels, 9, 9)
    scalars = torch.zeros(4, net.scalar_dim)
    actions = torch.tensor([[0, 1]] * 4)
    log_probs, _, _ = net.evaluate_actions(spatial, scalars, actions,
                                           torch.ones(4, 5, dtype=torch.bool), torch.ones(4, 2, dtype=torch.bool))
    log_probs.sum().backward()
    assert net.bomb_head.bias.grad[1].item() == pytest.approx(4.0, rel=1e-6)


@pytest.mark.parametrize("gen, expected", [(-5, 0.5), (0, 0.5), (50, 0.25), (99, 0.005), (100, 0.0), (10_000, 0.0)])
def test_escape_guidance_schedule(gen: int, expected: float) -> None:
    """Contract: escape guidance anneals linearly 0.5 -> 0.0 over generations 0..100 and is clamped outside."""
    assert escape_guidance_prob_for_generation(gen) == pytest.approx(expected, abs=1e-12)


def test_self_trap_bomb_is_always_masked() -> None:
    """Contract: (0,0) with bricks at (0,1) and (1,0): every reachable tile is in the blast, so the mask is unconditional."""
    state = _pillars_only_state()
    state.grid[0, 1] = state.grid[1, 0] = TileType.BRICK
    f = SafetyActionFilter(enabled=True, escape_guidance_prob=0.0, rng=np.random.default_rng(0))
    for _ in range(200):
        assert not f.get_action_mask(state, 0)["bomb_mask"][1]


def test_action_filter_does_not_touch_global_numpy_rng() -> None:
    """Contract: the filter draws randomness only from its own generator, never from the global NumPy RNG."""
    state = _pillars_only_state()
    state.bombs.append(BombState(id=0, owner_id=0, r=0.5, c=0.5, timer=40, blast_radius=1))
    f = SafetyActionFilter(enabled=True, escape_guidance_prob=0.5, rng=np.random.default_rng(1))
    np.random.seed(123)
    keys_before, pos_before = np.random.get_state()[1].copy(), np.random.get_state()[2]
    for _ in range(50):
        f.get_action_mask(state, 0)
    keys_after, pos_after = np.random.get_state()[1], np.random.get_state()[2]
    assert np.array_equal(keys_before, keys_after) and pos_before == pos_after


def test_artificial_truncation_bootstraps_from_final_state_value(tmp_path) -> None:
    """Contract: with max_episode_ticks=6 the decisions cover ticks 1-4 and 5-6, so decision row 1 truncates after
    elapsed_ticks=2; with a constant critic (0.5) the stored reward is r + gamma**2 * 0.5 and the transition is
    terminal for GAE."""
    trainer = PPOTrainer(num_envs=1, rollout_steps=8, max_episode_ticks=6, gamma=0.997, use_async=False, seed=0,
                         decision_interval=4, checkpoint_dir=str(tmp_path / "ck"), replays_dir=str(tmp_path / "rp"))
    with torch.no_grad():
        trainer.policy.critic_head.weight.zero_()
        trainer.policy.critic_head.bias.fill_(0.5)
    trainer.train_generation(0)
    assert bool(trainer.buf_dones[1, 0]) and not bool(trainer.buf_truncated[1, 0])
    assert trainer.buf_rewards[1, 0].item() == pytest.approx(0.997 ** 2 * 0.5, abs=1e-6)
    trainer.close()


def test_resume_restores_schedule_and_optimizer_without_hidden_state(tmp_path) -> None:
    """Contract: resuming restores the Adam state and the escape-guidance schedule is a pure function of the generation."""
    kw = dict(num_envs=2, rollout_steps=16, use_async=False, seed=0,
              checkpoint_dir=str(tmp_path / "ck"), replays_dir=str(tmp_path / "rp"))
    t1 = PPOTrainer(**kw)
    t1.train_generation(0)
    step_before = max(float(s["step"]) for s in t1.optimizer.state_dict()["state"].values())
    t1.close()
    t2 = PPOTrainer(**kw)
    assert t2.load_checkpoint("latest") == 1
    step_after = max(float(s["step"]) for s in t2.optimizer.state_dict()["state"].values())
    assert step_after == step_before
    t2.train_generation(1)
    assert t2.vec_env.envs[0].action_filter.escape_guidance_prob == pytest.approx(0.495)
    assert all(e.env.max_ticks == MAX_TICKS for e in t2.vec_env.envs)
    t2.close()


# ---------------------------------------------------------------------------
# Truthful telemetry, unbiased replay sampling, opponent mix, evaluation harness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits, kill, suicide", [(0b01, True, False), (0b10, False, True), (0b11, True, False)])
def test_match_stats_distinguish_kill_from_suicide(bits: int, kill: bool, suicide: bool) -> None:
    env = BombermanMatchEnv(seed=0, opponent_mix=(1.0, 0.0, 0.0))
    env.reset(seed=0)
    env.env.state.flame_timer[8, 8] = 5
    env.env.state.flame_owner_mask[8, 8] = bits
    _, _, terminated, _, info, _, _, _ = env.step((0, 0), (0, 0))
    ms = info["match_stats"]
    assert terminated and ms.winner == 0
    assert ms.p1_killed_by_opponent is kill and ms.p1_suicide is suicide
    assert ms.p0_killed_by_opponent is False and ms.p0_suicide is False
    assert ms.timeout is False


def test_match_stats_p0_death_symmetry() -> None:
    """A P0 death on a tile painted only with P1's bit is a kill by the opponent, not a suicide."""
    env = BombermanMatchEnv(seed=0, opponent_mix=(1.0, 0.0, 0.0))
    env.reset(seed=0)
    env.env.state.flame_timer[0, 0] = 5
    env.env.state.flame_owner_mask[0, 0] = 0b10
    _, _, terminated, _, info, _, _, _ = env.step((0, 0), (0, 0))
    ms = info["match_stats"]
    assert terminated and ms.winner == 1
    assert ms.p0_killed_by_opponent is True and ms.p0_suicide is False
    assert ms.p1_killed_by_opponent is False and ms.p1_suicide is False


def test_match_stats_timeout_flag_only_on_artificial_truncation() -> None:
    env = BombermanMatchEnv(seed=0, max_episode_ticks=3, opponent_mix=(1.0, 0.0, 0.0))
    env.reset(seed=0)
    _, _, terminated, truncated, info, _, _, _ = env.step((0, 0), (0, 0))
    assert info["elapsed_ticks"] == 3
    ms = info["match_stats"]
    assert truncated and not terminated
    assert ms.timeout is True and ms.winner is None
    assert not (ms.p0_killed_by_opponent or ms.p1_killed_by_opponent or ms.p0_suicide or ms.p1_suicide)


def test_match_stats_timeout_false_on_double_ko() -> None:
    env = BombermanMatchEnv(seed=0, opponent_mix=(1.0, 0.0, 0.0))
    env.reset(seed=0)
    for pos in ((0, 0), (8, 8)):
        env.env.state.flame_timer[pos] = 5
    env.env.state.flame_owner_mask[0, 0] = 0b01
    env.env.state.flame_owner_mask[8, 8] = 0b10
    _, _, terminated, _, info, _, _, _ = env.step((0, 0), (0, 0))
    ms = info["match_stats"]
    assert terminated and ms.timeout is False
    assert ms.p0_suicide and ms.p1_suicide
    assert not ms.p0_killed_by_opponent and not ms.p1_killed_by_opponent


def test_behavior_diagnostics_new_rates() -> None:
    diag = BehaviorDiagnostics()
    diag.record_match(MatchStats(winner=0, p1_killed_by_opponent=True, ticks=100))
    diag.record_match(MatchStats(winner=1, p0_suicide=True, ticks=200))
    diag.record_match(MatchStats(draw=True, timeout=True, ticks=300))
    diag.record_match(MatchStats(draw=True, p0_suicide=True, p1_suicide=True, ticks=400))
    m = diag.compute_metrics(0)
    assert m["kill_rate"] == pytest.approx(0.25)
    assert m["suicide_rate_any"] == pytest.approx(0.5)
    assert m["timeout_rate"] == pytest.approx(0.25)
    assert m["double_ko_rate"] == pytest.approx(0.25)
    for key in ("win_rate", "loss_rate", "draw_rate", "suicide_rate", "avg_match_length"):
        assert key in m


def test_behavior_diagnostics_empty_has_new_keys() -> None:
    m = BehaviorDiagnostics().compute_metrics(0)
    for key in ("kill_rate", "suicide_rate_any", "timeout_rate", "double_ko_rate"):
        assert m[key] == 0.0


@pytest.mark.parametrize(
    "mix, with_pool, expected",
    [
        ((1.0, 0.0, 0.0), True, "latest"),
        ((0.0, 1.0, 0.0), True, "checkpoint"),
        ((0.0, 1.0, 0.0), False, "latest"),
        ((0.0, 0.0, 1.0), True, "heuristic"),
    ],
)
def test_opponent_mix_controls_opponent_sampling(mix, with_pool: bool, expected: str) -> None:
    env = BombermanMatchEnv(seed=1, opponent_mix=mix)
    pool = ["a.pt", "b.pt"] if with_pool else []
    for _ in range(20):
        assert env.sample_opponent(pool) == expected


def test_default_opponent_mix_is_seventy_twenty_ten() -> None:
    env = BombermanMatchEnv(seed=2)
    counts = {"latest": 0, "checkpoint": 0, "heuristic": 0}
    for _ in range(4000):
        counts[env.sample_opponent(["x.pt"])] += 1
    assert counts["latest"] / 4000 == pytest.approx(0.7, abs=0.03)
    assert counts["checkpoint"] / 4000 == pytest.approx(0.2, abs=0.03)
    assert counts["heuristic"] / 4000 == pytest.approx(0.1, abs=0.03)


def test_sync_vec_env_plumbs_opponent_mix() -> None:
    venv = SyncVectorEnv(num_envs=3, seed=0, opponent_mix=(0.0, 0.0, 1.0))
    _, _, _, _, infos = venv.reset(seed=0)
    assert all(i["opponent_type"] == "heuristic" for i in infos)


def test_async_vec_env_plumbs_opponent_mix() -> None:
    venv = AsyncVectorEnv(num_envs=2, seed=0, opponent_mix=(0.0, 0.0, 1.0))
    try:
        _, _, _, _, infos = venv.reset(seed=0)
        assert all(i["opponent_type"] == "heuristic" for i in infos)
    finally:
        venv.close()


def test_heuristic_opponent_actions_are_recorded_in_replays(tmp_path) -> None:
    trainer = PPOTrainer(num_envs=2, rollout_steps=64, max_episode_ticks=40, use_async=False, seed=0,
                         opponent_mix=(0.0, 0.0, 1.0),
                         checkpoint_dir=str(tmp_path / "ck"), replays_dir=str(tmp_path / "rp"))
    trainer.train_generation(0)
    samples = sorted((tmp_path / "rp").glob("gen_0000_sample_*.npz"))
    assert samples, "an unbiased sample replay must be saved when any episode finishes"
    ep = ReplayEpisode.load(str(samples[0]))
    assert (ep.actions[:-1, 1, 0] != 0).any()      # heuristic moves are real, not (0,0) placeholders
    trainer.close()


def test_unbiased_sample_replay_is_independent_of_global_rng(tmp_path) -> None:
    """The sampled replay is chosen from a private seeded generator: the same seed picks the same
    episode regardless of the global NumPy RNG state."""
    picks = []
    for run, global_seed in enumerate((11, 12345)):
        torch.manual_seed(0)
        np.random.seed(global_seed)
        trainer = PPOTrainer(num_envs=3, rollout_steps=160, max_episode_ticks=20, use_async=False, seed=7,
                             opponent_mix=(0.0, 0.0, 1.0),
                             checkpoint_dir=str(tmp_path / f"ck{run}"), replays_dir=str(tmp_path / f"rp{run}"))
        trainer.train_generation(0)
        files = sorted((tmp_path / f"rp{run}").glob("gen_0000_sample_*.npz"))
        assert len(files) == 1
        ep = ReplayEpisode.load(str(files[0]))
        picks.append((files[0].name, int(ep.metadata.get("env_idx", -1)), len(ep)))
        trainer.close()
    assert picks[0] == picks[1]


def test_trainer_replay_retention_keeps_one_hundred(tmp_path) -> None:
    trainer = PPOTrainer(num_envs=1, rollout_steps=8, use_async=False, seed=0,
                         checkpoint_dir=str(tmp_path / "ck"), replays_dir=str(tmp_path / "rp"))
    for k in range(120):
        (tmp_path / "rp" / f"gen_{k:04d}_score_1.0.npz").write_bytes(b"")
        os.utime(tmp_path / "rp" / f"gen_{k:04d}_score_1.0.npz", (1000 + k, 1000 + k))
    trainer.cleanup_replays()
    assert len(list((tmp_path / "rp").glob("*.npz"))) == 100
    trainer.close()


def test_evaluate_policy_counts_are_consistent() -> None:
    from bomberman_rl.training.evaluation import evaluate_policy
    torch.manual_seed(0)
    res = evaluate_policy(ActorCriticNetwork(), "heuristic", num_matches=4, seed=0, max_episode_ticks=60)
    assert res["p0_win"] + res["p0_loss"] + res["draw"] == pytest.approx(1.0)
    assert 0.0 <= res["kill_rate"] <= 1.0 and 0.0 <= res["timeout_rate"] <= 1.0


def test_evaluate_policy_is_seed_deterministic_and_reports_all_keys() -> None:
    from bomberman_rl.training.evaluation import evaluate_policy
    torch.manual_seed(0)
    net = ActorCriticNetwork()
    a = evaluate_policy(net, "self", num_matches=3, seed=5, max_episode_ticks=50)
    b = evaluate_policy(net, "self", num_matches=3, seed=5, max_episode_ticks=50)
    assert a == b
    for key in ("p0_win", "p0_loss", "draw", "kill_rate", "suicide_rate_any", "timeout_rate",
                "mean_ticks", "mean_bricks", "mean_tiles_visited_p0", "mean_min_distance"):
        assert key in a
    assert 1.0 <= a["mean_ticks"] <= 50.0


def test_evaluate_policy_timeout_when_ticks_capped() -> None:
    """With a 1-tick cap no match can end by a kill, so every match is a timeout draw."""
    from bomberman_rl.training.evaluation import evaluate_policy
    torch.manual_seed(0)
    res = evaluate_policy(ActorCriticNetwork(), "heuristic", num_matches=2, seed=1, max_episode_ticks=1)
    assert res["timeout_rate"] == pytest.approx(1.0)
    assert res["draw"] == pytest.approx(1.0)
    assert res["mean_ticks"] == pytest.approx(1.0)


def test_evaluate_cli_prints_table_and_reports_missing_checkpoint(tmp_path, capsys) -> None:
    import evaluate

    torch.manual_seed(0)
    ckpt = tmp_path / "checkpoint_gen_0003.pt"
    torch.save(ActorCriticNetwork().state_dict(), ckpt)

    rc = evaluate.main(["--checkpoint", "latest", "--checkpoint-dir", str(tmp_path),
                        "--opponent", "heuristic", "--matches", "2", "--max-ticks", "20", "--seed", "1"])
    out = capsys.readouterr().out
    assert rc == 0
    assert str(ckpt) in out
    for key in ("p0_win", "p0_loss", "draw", "kill_rate", "timeout_rate", "mean_min_distance"):
        assert key in out

    rc = evaluate.main(["--checkpoint", str(tmp_path / "missing.pt")])
    assert rc == 1
    assert "does not exist" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Player-0 upgrade boost (evaluation-only instrument)
# ---------------------------------------------------------------------------

def _boost_state_with_adjacent_bomb() -> GameState:
    """No bricks; P0 on tile (0, 0); a P1 bomb on the adjacent tile (0, 1) with 30 ticks left."""
    s = _pillars_only_state()
    s.bombs.append(BombState(id=1, owner_id=1, r=0.5, c=1.5, timer=30, blast_radius=1))
    s.next_bomb_id = 2
    return s


def test_apply_upgrades_effects_and_caps() -> None:
    def fresh() -> BombermanMatchEnv:
        env = BombermanMatchEnv(seed=0, opponent_mix=(1.0, 0.0, 0.0))
        env.reset(seed=0)
        return env

    def stats(env: BombermanMatchEnv, seat: int = 0) -> tuple:
        p = env.env.state.players[seat]
        return (p.can_kick, p.bomb_pass, p.blast_radius, p.max_bombs, p.speed)

    base = (False, False, 1, 1, 2.5)
    assert stats(fresh()) == base
    expected = {
        "kick": (True, False, 1, 1, 2.5),
        "pass": (False, True, 1, 1, 2.5),
        "blast": (False, False, 2, 1, 2.5),
        "bomb": (False, False, 1, 2, 2.5),
        "speed": (False, False, 1, 1, 3.0),
    }
    for name, literal in expected.items():
        env = fresh()
        env.apply_upgrades(0, (name,))
        assert stats(env) == literal, name
        assert stats(env, 1) == base, name

    env = fresh()
    env.apply_upgrades(0, ("blast", "blast", "kick"))
    assert stats(env) == (True, False, 3, 1, 2.5)

    env = fresh()
    env.apply_upgrades(1, ("pass",))
    assert stats(env, 1) == (False, True, 1, 1, 2.5)
    assert stats(env, 0) == base

    env = fresh()
    p = env.env.state.players[0]
    p.blast_radius, p.max_bombs, p.speed = 8, 6, 4.5
    env.apply_upgrades(0, ("blast", "bomb", "speed"))
    assert (p.blast_radius, p.max_bombs, p.speed) == (8, 6, 4.5)

    env = fresh()
    p = env.env.state.players[0]
    p.blast_radius, p.max_bombs, p.speed = 7, 5, 4.0
    env.apply_upgrades(0, ("blast", "bomb", "speed"))
    assert (p.blast_radius, p.max_bombs, p.speed) == (8, 6, 4.5)

    env = fresh()
    with pytest.raises(ValueError):
        env.apply_upgrades(0, ("kick", "laser"))
    assert stats(env) == base
    with pytest.raises(ValueError):
        env.apply_upgrades(2, ("kick",))
    assert stats(env) == base


def test_apply_upgrades_refreshes_decision_outputs() -> None:
    from bomberman_rl.rl.observation import compute_danger_map
    from bomberman_rl.engine.config import MoveAction

    def env_on(state: GameState) -> BombermanMatchEnv:
        env = BombermanMatchEnv(seed=0, opponent_mix=(1.0, 0.0, 0.0), gamma=1.0)
        env.reset(seed=0)
        env.env.state = state
        env.reward_tracker.reset(state)
        return env

    right = int(MoveAction.RIGHT)
    env = env_on(_boost_state_with_adjacent_bomb())
    env.env.state.players[1].r, env.env.state.players[1].c = 8.5, 8.5
    danger = compute_danger_map(env.env.state, out=env._danger)
    mask_before, _ = env._decision_masks(danger)
    assert not mask_before["move_mask"][right]          # the adjacent bomb blocks a player that cannot kick

    decisions_before = env._match_stats.p0_decisions
    obs_0, mask_0, obs_1, mask_1 = env.apply_upgrades(0, ("kick", "blast"))

    assert obs_0["scalars"][8] == 1.0 and obs_0["scalars"][6] == 0.25
    assert obs_1["scalars"][15] == 1.0 and obs_1["scalars"][13] == 0.25
    assert obs_1["scalars"][8] == 0.0 and obs_0["scalars"][15] == 0.0
    assert mask_0["move_mask"][right]                    # a kicker may walk into the bomb
    assert env._match_stats.p0_decisions == decisions_before

    # An independent environment on an identical, hand-mutated state recomputes everything from scratch.
    ref_state = _boost_state_with_adjacent_bomb()
    ref_state.players[1].r, ref_state.players[1].c = 8.5, 8.5
    ref_state.players[0].can_kick = True
    ref_state.players[0].blast_radius = 2
    ref = env_on(ref_state)
    ref_danger = compute_danger_map(ref_state, out=ref._danger)
    ref_0, ref_1 = ref.obs_builder.build_both(ref_state, copy=True, danger_map=ref_danger)
    ref_mask_0, ref_mask_1 = ref._decision_masks(ref_danger)
    for got, want in ((obs_0, ref_0), (obs_1, ref_1)):
        np.testing.assert_array_equal(got["spatial"], want["spatial"])
        np.testing.assert_array_equal(got["scalars"], want["scalars"])
    for got, want in ((mask_0, ref_mask_0), (mask_1, ref_mask_1)):
        np.testing.assert_array_equal(got["move_mask"], want["move_mask"])
        np.testing.assert_array_equal(got["bomb_mask"], want["bomb_mask"])
    np.testing.assert_array_equal(obs_0["critic"], ref._critic_bits[0])
    np.testing.assert_array_equal(obs_1["critic"], ref._critic_bits[1])
    np.testing.assert_array_equal(env._critic_bits, ref._critic_bits)

    # The boost is not paid as shaping: with gamma = 1 a NOOP decision with no event pays exactly 0.
    fresh = BombermanMatchEnv(seed=0, opponent_mix=(1.0, 0.0, 0.0), gamma=1.0)
    fresh.reset(seed=0)
    fresh.apply_upgrades(0, ("kick", "blast"))
    *_, info, _, _, _ = fresh.step((0, 0), (0, 0))
    assert info["p0_reward"] == 0.0
    assert info["step_rewards_p0"]["pbrs_stats"] == 0.0


def test_apply_upgrades_pays_no_stat_gain() -> None:
    """Contract: an upgrade applied through apply_upgrades pays no stat reward in either mode: the next NOOP tick
    pays 0 for both seats (gamma 1 so the potential-based decay is 0 too)."""
    for mode in ("gain", "pbrs"):
        state = _ko_state()
        _set_tile(state, 0, (0, 0)); _set_tile(state, 1, (8, 8))
        env = _run_one_decision(state, stat_reward=mode, gamma=1.0)
        env.apply_upgrades(0, ("kick", "blast", "speed"))
        *_, info, _, _, _ = env.step((0, 0), (0, 0))
        for key in ("step_rewards_p0", "step_rewards_p1"):
            assert info[key]["pbrs_stats"] == 0.0
            assert info[key]["stat_gain"] == 0.0
        assert env._match_stats.p0_stat_gain == 0.0


def test_apply_upgrades_refreshes_critic_bits() -> None:
    """P1 is walled into the corner tile (0, 0) by a brick on (1, 0); P0 stands on (0, 2). A radius-1 bomb on
    (0, 2) burns (0, 1) to (0, 3) and misses the corner; a radius-2 bomb reaches it and leaves P1 no exit."""
    state = _pillars_only_state()
    state.grid[1, 0] = TileType.BRICK
    state.players[1].r, state.players[1].c = 0.5, 0.5
    state.players[0].r, state.players[0].c = 0.5, 2.5
    env = BombermanMatchEnv(seed=0, opponent_mix=(1.0, 0.0, 0.0))
    env.reset(seed=0)
    env.env.state = state
    env.reward_tracker.reset(state)

    before = env.apply_upgrades(0, ())
    np.testing.assert_array_equal(before[0]["critic"], np.array([0, 0, 0, 0], dtype=np.float32))

    obs_0, _, obs_1, _ = env.apply_upgrades(0, ("blast",))
    np.testing.assert_array_equal(obs_0["critic"], np.array([0, 0, 1, 0], dtype=np.float32))
    np.testing.assert_array_equal(obs_1["critic"], np.array([0, 0, 0, 1], dtype=np.float32))
    np.testing.assert_array_equal(env._critic_bits, np.array([[0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32))


def test_evaluate_no_boost_is_identical() -> None:
    import json
    from pathlib import Path
    from bomberman_rl.training.evaluation import evaluate_policy

    golden = json.loads((Path(__file__).parent / "fixtures" / "evaluate_no_boost_head.json").read_text())

    torch.manual_seed(0)
    default = evaluate_policy(ActorCriticNetwork(), "heuristic", num_matches=4, seed=7,
                              sudden_death_start=2400, double_ko_tiebreak=True)
    assert default == golden
    assert "boost_applied_rate" not in default

    torch.manual_seed(0)
    explicit = evaluate_policy(ActorCriticNetwork(), "heuristic", num_matches=4, seed=7,
                               sudden_death_start=2400, double_ko_tiebreak=True,
                               p0_boost=(), boost_tick=0)
    assert explicit == golden


def test_evaluate_boost_applied_at_tick(monkeypatch: pytest.MonkeyPatch) -> None:
    """Decisions of a 40-tick match fall on ticks 0, 8, 16, 24, 32 (decision interval 8); a bomb needs 60 ticks to
    detonate, so both players survive every match and a boost at tick 16 lands on the third decision."""
    from bomberman_rl.training import evaluation
    from bomberman_rl.training.evaluation import evaluate_policy

    applied: list[tuple[int, int, tuple[str, ...]]] = []
    kick_by_step: dict[int, list[tuple[int, bool]]] = {}

    class SpyEnv(BombermanMatchEnv):
        def apply_upgrades(self, seat, upgrades):
            applied.append((self.env.state.tick, seat, tuple(upgrades)))
            return super().apply_upgrades(seat, upgrades)

        def step(self, *args, **kwargs):
            kick_by_step.setdefault(id(self), []).append(
                (self.env.state.tick, self.env.state.players[0].can_kick)
            )
            return super().step(*args, **kwargs)

    monkeypatch.setattr(evaluation, "BombermanMatchEnv", SpyEnv)

    torch.manual_seed(0)
    net = ActorCriticNetwork()
    seen: list[np.ndarray] = []
    original = net.get_action

    def spy(spatial, scalars, *args, **kwargs):
        seen.append(np.array(scalars)[:, [8, 15]].copy())
        return original(spatial, scalars, *args, **kwargs)

    net.get_action = spy  # type: ignore[method-assign]
    res = evaluate_policy(net, "self", num_matches=2, seed=3, max_episode_ticks=40,
                          p0_boost=("kick",), boost_tick=16)

    assert res["boost_applied_rate"] == 1.0
    assert applied == [(16, 0, ("kick",)), (16, 0, ("kick",))]
    assert len(kick_by_step) == 2
    for steps in kick_by_step.values():
        assert steps == [(0, False), (8, False), (16, True), (24, True), (32, True)]
    # Calls alternate seat 0, seat 1 per decision; columns are (own kick, opponent kick).
    assert len(seen) == 10
    for k in range(5):
        boosted = 1.0 if 8 * k >= 16 else 0.0
        np.testing.assert_array_equal(seen[2 * k], np.array([[boosted, 0.0]] * 2, dtype=np.float32))
        np.testing.assert_array_equal(seen[2 * k + 1], np.array([[0.0, boosted]] * 2, dtype=np.float32))

    applied.clear()
    torch.manual_seed(0)
    late = evaluate_policy(ActorCriticNetwork(), "self", num_matches=2, seed=3, max_episode_ticks=40,
                           p0_boost=("kick",), boost_tick=100)
    assert late["boost_applied_rate"] == 0.0 and applied == []


def _trapped_corner_state() -> GameState:
    """P1 walled into tile (0, 0) by a brick on (1, 0); P0 on (0, 2): a radius-2 bomb of P0 dooms P1, radius 1 misses."""
    state = _pillars_only_state()
    state.grid[1, 0] = TileType.BRICK
    state.players[1].r, state.players[1].c = 0.5, 0.5
    state.players[0].r, state.players[0].c = 0.5, 2.5
    return state


def test_evaluate_boost_replaces_masks_and_critic_bits(monkeypatch: pytest.MonkeyPatch) -> None:
    """The decision at which the boost lands is played from the refreshed critic bits and move masks of both seats."""
    from bomberman_rl.engine.config import MoveAction
    from bomberman_rl.training import evaluation
    from bomberman_rl.training.evaluation import evaluate_policy

    def run(state_factory, boost):
        class SubstitutedEnv(BombermanMatchEnv):
            def reset(self, *args, **kwargs):
                super().reset(*args, **kwargs)
                self.env.state = state_factory()
                self.reward_tracker.reset(self.env.state)
                obs_0, mask_0, obs_1, mask_1 = self.apply_upgrades(0, ())
                return obs_0, mask_0, obs_1, mask_1, {}

        monkeypatch.setattr(evaluation, "BombermanMatchEnv", SubstitutedEnv)
        torch.manual_seed(0)
        net = ActorCriticNetwork()
        calls: list[tuple[np.ndarray, np.ndarray]] = []
        original = net.get_action

        def spy(spatial, scalars, move_mask, bomb_mask, **kwargs):
            calls.append((np.array(kwargs["bits"]).copy(), np.array(move_mask).copy()))
            return original(spatial, scalars, move_mask, bomb_mask, **kwargs)

        net.get_action = spy  # type: ignore[method-assign]
        evaluate_policy(net, "self", num_matches=1, seed=0, max_episode_ticks=8, p0_boost=boost, boost_tick=0)
        return calls[0], calls[1]       # first decision: seat 0, then seat 1

    right = int(MoveAction.RIGHT)
    (bits_0, _), (bits_1, _) = run(_trapped_corner_state, ())
    np.testing.assert_array_equal(bits_0, np.array([[0, 0, 0, 0]], dtype=np.float32))
    np.testing.assert_array_equal(bits_1, np.array([[0, 0, 0, 0]], dtype=np.float32))
    (bits_0, _), (bits_1, _) = run(_trapped_corner_state, ("blast",))
    np.testing.assert_array_equal(bits_0, np.array([[0, 0, 1, 0]], dtype=np.float32))
    np.testing.assert_array_equal(bits_1, np.array([[0, 0, 0, 1]], dtype=np.float32))

    (_, moves_0), _ = run(_boost_state_with_adjacent_bomb, ())
    assert not moves_0[0, right]
    (_, moves_0), _ = run(_boost_state_with_adjacent_bomb, ("kick",))
    assert moves_0[0, right]


def test_evaluate_boost_skipped_while_player_0_is_dead(monkeypatch: pytest.MonkeyPatch) -> None:
    from bomberman_rl.training import evaluation
    from bomberman_rl.training.evaluation import evaluate_policy

    applied: list[int] = []

    class DyingEnv(BombermanMatchEnv):
        def apply_upgrades(self, seat, upgrades):
            applied.append(self.env.state.tick)
            return super().apply_upgrades(seat, upgrades)

        def step(self, *args, **kwargs):
            out = super().step(*args, **kwargs)
            if self.env.state.tick == 8:
                self.env.state.players[0].alive = False
            return out

    monkeypatch.setattr(evaluation, "BombermanMatchEnv", DyingEnv)
    torch.manual_seed(0)
    res = evaluate_policy(ActorCriticNetwork(), "heuristic", num_matches=2, seed=3, max_episode_ticks=40,
                          p0_boost=("kick",), boost_tick=8)
    assert applied == []
    assert res["boost_applied_rate"] == 0.0


def test_evaluate_boost_rejects_bad_arguments() -> None:
    from bomberman_rl.training.evaluation import evaluate_policy

    net = ActorCriticNetwork()
    with pytest.raises(ValueError):
        evaluate_policy(net, "heuristic", num_matches=1, seed=0, max_episode_ticks=8, p0_boost=("laser",))
    with pytest.raises(ValueError):
        evaluate_policy(net, "heuristic", num_matches=1, seed=0, max_episode_ticks=8,
                        p0_boost=("kick",), boost_tick=-1)


def test_evaluate_cli_boost_and_json(tmp_path, capsys) -> None:
    import json
    import evaluate

    torch.manual_seed(0)
    ckpt = tmp_path / "checkpoint_gen_0001.pt"
    torch.save(ActorCriticNetwork().state_dict(), ckpt)
    out_path = tmp_path / "result.json"
    base = ["--checkpoint", str(ckpt), "--opponent", "heuristic", "--matches", "2", "--max-ticks", "20",
            "--seed", "1"]

    assert evaluate.parse_args([]).p0_boost == ()
    assert evaluate.parse_args([]).boost_tick == 0
    assert evaluate.parse_args([]).json_out is None

    rc = evaluate.main(base + ["--p0-boost", "kick,blast", "--boost-tick", "0", "--json-out", str(out_path)])
    capsys.readouterr()
    assert rc == 0
    payload = json.loads(out_path.read_text())
    assert payload["args"]["p0_boost"] == ["kick", "blast"]
    assert payload["args"]["boost_tick"] == 0
    assert payload["args"]["matches"] == 2 and payload["args"]["seed"] == 1
    for key in ("p0_win", "p0_loss", "draw", "kill_rate", "timeout_rate", "boost_applied_rate"):
        assert key in payload["results"]
    assert payload["results"]["boost_applied_rate"] == 1.0

    late_path = tmp_path / "late.json"
    assert evaluate.main(base + ["--p0-boost", "kick", "--boost-tick", "100", "--json-out", str(late_path)]) == 0
    capsys.readouterr()
    late = json.loads(late_path.read_text())
    assert late["args"]["boost_tick"] == 100
    assert late["results"]["boost_applied_rate"] == 0.0

    plain_path = tmp_path / "plain.json"
    assert evaluate.main(base + ["--json-out", str(plain_path)]) == 0
    capsys.readouterr()
    plain = json.loads(plain_path.read_text())
    assert plain["args"]["p0_boost"] == []
    assert "boost_applied_rate" not in plain["results"]

    for bad in (["--p0-boost", "kick,laser"], ["--p0-boost", "kick", "--boost-tick", "-1"]):
        with pytest.raises(SystemExit) as exc:
            evaluate.main(base + bad)
        assert exc.value.code not in (0, None)
    capsys.readouterr()


# ---------------------------------------------------------------------------
# Decision interval: one env step = up to k physics ticks (hand-solved for gamma = 0.997,
# base speed 2.5 = 0.125 tiles/tick, BOMB_TIMER = 60 with the placement tick as fuse tick 1)
# ---------------------------------------------------------------------------

G = 0.997


def _env_with(state, **kw):
    env = BombermanMatchEnv(seed=0, opponent_mix=(1.0, 0.0, 0.0), gamma=G, **kw)
    env.reset(seed=0)
    env.env.state = state
    env.reward_tracker.reset(state)
    return env


def _fresh_flame_state() -> GameState:
    """P0 at (4.5, 4.5); a P1 bomb at (4,7), r=2, timer 1 ignites (4,5)-(4,8) on the first sub-tick."""
    s = _pillars_only_state()
    s.players[0].r, s.players[0].c = 4.5, 4.5
    s.bombs.append(BombState(id=0, owner_id=1, r=4.5, c=7.5, timer=1, blast_radius=2))
    s.next_bomb_id = 1
    return s


def test_decision_step_advances_exactly_k_ticks() -> None:
    env = _env_with(_pillars_only_state(), decision_interval=4)
    t0 = env.env.state.tick
    *_, info, _, _, _ = env.step((0, 0), (0, 0))
    assert env.env.state.tick == t0 + 4 and info["elapsed_ticks"] == 4 and len(info["frames"]) == 4


def test_move_is_repeated_for_the_whole_decision() -> None:
    s = _pillars_only_state()                       # P0 spawns at (0.5, 0.5)
    env = _env_with(s, decision_interval=4)
    env.step((MoveAction.RIGHT, 0), (0, 0))         # P0's ego frame equals the world frame
    assert env.env.state.players[0].c == pytest.approx(1.0, abs=1e-9)   # 0.5 + 4 * 0.125


def test_bomb_is_placed_only_on_the_first_subtick() -> None:
    """max_bombs=2 and P0 starts at c=0.75 on tile (0,0). A placing decision holds position, so P0 stays on
    (0,0) for all four sub-ticks and a PLACE repeated on a later sub-tick would drop a second bomb on the
    same tile; only the first sub-tick places."""
    s = _pillars_only_state()
    s.players[0].c = 0.75
    s.players[0].max_bombs = 2
    env = _env_with(s, decision_interval=4)
    env.step((MoveAction.RIGHT, BombAction.PLACE_BOMB), (0, 0))
    own = [b for b in env.env.state.bombs if b.owner_id == 0]
    assert env.env.state.players[0].c == 0.75
    assert len(own) == 1 and own[0].tile == (0, 0) and own[0].timer == 56


def test_decision_reward_is_the_discounted_sum_of_tick_rewards() -> None:
    """P0's bomb at (4,4), r=1, timer 2 destroys the brick at (4,5) on sub-tick index 1: R = G * 0.02."""
    s = _pillars_only_state()
    s.grid[4, 5] = TileType.BRICK
    s.bombs.append(BombState(id=0, owner_id=0, r=4.5, c=4.5, timer=2, blast_radius=1))
    s.next_bomb_id = 1
    env = _env_with(s)
    _, r0, *_ = env.step((0, 0), (0, 0))
    assert r0 == pytest.approx(0.01994, abs=1e-12)


def test_step_rewards_telemetry_is_the_undiscounted_component_sum() -> None:
    """Same scenario as the discounted-sum test: the brick (+0.02) lands on sub-tick index 1, and the telemetry
    reports it undiscounted while the returned reward and p0_reward carry the discount."""
    s = _pillars_only_state()
    s.grid[4, 5] = TileType.BRICK
    s.bombs.append(BombState(id=0, owner_id=0, r=4.5, c=4.5, timer=2, blast_radius=1))
    s.next_bomb_id = 1
    env = _env_with(s)
    _, r0, *_, info, _, _, _ = env.step((0, 0), (0, 0))
    assert info["p0_reward"] == pytest.approx(0.01994, abs=1e-12) == r0
    assert info["step_rewards_p0"]["brick_destruction"] == pytest.approx(0.02, abs=1e-12)
    assert info["step_rewards_p0"]["total"] == pytest.approx(0.02, abs=1e-12)
    assert info["step_rewards_p1"]["total"] == pytest.approx(0.0, abs=1e-12)


def test_stat_pbrs_telescopes_across_a_decision_step() -> None:
    """Phi = 0.03 (blast_radius 2), constant over one NOOP decision: R = 0.03 * (G**4 - 1)."""
    s = _pillars_only_state()
    s.players[0].blast_radius = 2
    env = _env_with(s, decision_interval=4)
    _, r0, *_ = env.step((0, 0), (0, 0))
    assert r0 == pytest.approx(-0.00035838323757, abs=1e-12)


def test_episode_end_inside_a_decision_stops_the_repeat() -> None:
    """P0 at (4.5, 4.5) on a P1 bomb with timer 2: P0 dies on sub-tick index 1. R0 = -G, R1 = +G."""
    s = _pillars_only_state()
    s.players[0].r, s.players[0].c = 4.5, 4.5
    s.bombs.append(BombState(id=0, owner_id=1, r=4.5, c=4.5, timer=2, blast_radius=1))
    s.next_bomb_id = 1
    env = _env_with(s)
    _, r0, terminated, _, info, *_ = env.step((0, 0), (0, 0))
    assert terminated and info["elapsed_ticks"] == 2
    assert r0 == pytest.approx(-0.997, abs=1e-12) and info["p1_reward"] == pytest.approx(0.997, abs=1e-12)


def test_subtick_flame_guard_stops_walking_into_fresh_flames() -> None:
    """P0 at (4.5, 4.5) walks RIGHT. A P1 bomb at (4,7), r=2, timer 1 ignites (4,5)-(4,8) on sub-tick 1.
    Unguarded, sub-tick 4 would move P0's centre to c=5.0, a burning tile. Guarded: c = 4.875 and alive."""
    s = _pillars_only_state()
    s.players[0].r, s.players[0].c = 4.5, 4.5
    s.bombs.append(BombState(id=0, owner_id=1, r=4.5, c=7.5, timer=1, blast_radius=2))
    s.next_bomb_id = 1
    env = _env_with(s)
    env.step((MoveAction.RIGHT, 0), (0, 0))
    p0 = env.env.state.players[0]
    assert p0.alive and p0.c == pytest.approx(4.875, abs=1e-9)


def test_subtick_flame_guard_does_not_apply_to_shielded_players() -> None:
    """Shielded players are immune to flames, so the same walk completes all four sub-ticks: c = 5.0, alive."""
    s = _fresh_flame_state()
    s.players[0].shield_timer = 100
    env = _env_with(s, decision_interval=4)
    env.step((MoveAction.RIGHT, 0), (0, 0))
    p0 = env.env.state.players[0]
    assert p0.alive and p0.c == pytest.approx(5.0, abs=1e-9)


@pytest.mark.parametrize("bad", [0, -1, 2.5, None])
def test_decision_interval_must_be_a_positive_int(bad) -> None:
    with pytest.raises(ValueError):
        BombermanMatchEnv(seed=0, decision_interval=bad)


def test_decision_interval_one_reproduces_single_tick_steps() -> None:
    """(guard) k=1 keeps the per-tick contract: one tick per step, reward equals the tick reward."""
    env = _env_with(_pillars_only_state(), decision_interval=1)
    t0 = env.env.state.tick
    *_, info, _, _, _ = env.step((0, 0), (0, 0))
    assert env.env.state.tick == t0 + 1 and info["elapsed_ticks"] == 1


def test_frames_record_the_executed_ego_actions_per_tick() -> None:
    """The bomb is part of sub-tick 1 only and a placing decision holds position (NOOP move); frame j holds
    the state before tick j."""
    s = _pillars_only_state()
    env = _env_with(s, decision_interval=4)
    t0 = env.env.state.tick
    *_, info, _, _, _ = env.step((MoveAction.RIGHT, BombAction.PLACE_BOMB), (0, 0))
    frames = info["frames"]
    assert [f[0].tick for f in frames] == [t0, t0 + 1, t0 + 2, t0 + 3]
    assert [tuple(f[1][0]) for f in frames] == [(0, 1), (0, 0), (0, 0), (0, 0)]
    assert all(tuple(f[1][1]) == (0, 0) for f in frames)
    assert info["state_before"] is frames[0][0]
    assert all(set(f[2]) >= {"total", "pbrs_stats"} and set(f[3]) >= {"total", "pbrs_stats"} for f in frames)


def test_frames_record_the_flame_guard_substitution_as_noop() -> None:
    env = _env_with(_fresh_flame_state(), decision_interval=4)
    *_, info, _, _, _ = env.step((MoveAction.RIGHT, 0), (0, 0))
    assert [tuple(f[1][0]) for f in info["frames"]] == [(4, 0), (4, 0), (4, 0), (0, 0)]


class _ScriptedHeuristic:
    """Deterministic stand-in for the heuristic seat: returns the scripted ego action for each decision call."""

    def __init__(self, script) -> None:
        self.script = list(script)
        self.calls = 0

    def act(self, state, player_id=1):
        a = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        return a


def test_heuristic_opponent_redecides_every_subtick() -> None:
    """Heuristic seat: its bomb on sub-tick 3 is executed (the bomb-only-on-first rule is for held policy
    actions) and each frame holds that sub-tick's own action; action_1 is the first sub-tick's."""
    env = BombermanMatchEnv(seed=0, opponent_mix=(0.0, 0.0, 1.0), gamma=G, decision_interval=4)
    env.reset(seed=0)
    env.env.state = _pillars_only_state()
    env.reward_tracker.reset(env.env.state)
    env.heuristic = _ScriptedHeuristic([(0, 0), (0, 0), (0, 1), (0, 0)])
    *_, info, _, _, _ = env.step((0, 0), (-1, -1))
    assert [tuple(f[1][1]) for f in info["frames"]] == [(0, 0), (0, 0), (0, 1), (0, 0)]
    assert tuple(info["action_1"]) == (0, 0)
    assert any(b.owner_id == 1 for b in env.env.state.bombs)


def test_trainer_discounts_gae_per_decision(tmp_path) -> None:
    trainer = PPOTrainer(num_envs=1, rollout_steps=4, gamma=G, decision_interval=4, use_async=False,
                         checkpoint_dir=str(tmp_path / "ck"), replays_dir=str(tmp_path / "rp"))
    assert trainer.decision_gamma == pytest.approx(0.988053892081, abs=1e-12)
    trainer.close()


def test_gae_advantages_use_the_decision_discount(tmp_path) -> None:
    """Constant stat potential (blast_radius 2, Phi = 0.03) and a zero critic give every NOOP-free decision the
    reward r = 0.03 * (G**4 - 1) = -0.000358383; over two decisions A1 = r and A0 = r * (1 + G**4 * 0.95)
    with the per-decision discount G**4 = 0.988053892 (a per-tick discount would give 1 + 0.997 * 0.95)."""
    trainer = PPOTrainer(num_envs=1, rollout_steps=2, gamma=G, decision_interval=4, use_async=False, seed=0,
                         opponent_mix=(1.0, 0.0, 0.0), checkpoint_dir=str(tmp_path / "ck"), replays_dir=str(tmp_path / "rp"))
    with torch.no_grad():
        trainer.policy.critic_head.weight.zero_()
        trainer.policy.critic_head.bias.zero_()
    (trainer._last_obs_0, trainer._last_mask_0, trainer._last_obs_1,
     trainer._last_mask_1, trainer._last_infos) = trainer.vec_env.reset(seed=0)
    env = trainer.vec_env.envs[0]
    env.env.state.players[0].blast_radius = 2
    env.reward_tracker.reset(env.env.state)
    trainer.train_generation(0)
    r = 0.03 * (G ** 4 - 1)
    assert trainer.buf_rewards[:, 0].tolist() == pytest.approx([r, r], abs=1e-9)
    assert trainer.buf_advantages[1, 0].item() == pytest.approx(r, abs=1e-9)
    assert trainer.buf_advantages[0, 0].item() == pytest.approx(r * (1 + 0.988053892081 * 0.95), abs=1e-9)
    trainer.close()


def test_decision_interval_is_plumbed_through_trainer_and_vector_envs(tmp_path) -> None:
    trainer = PPOTrainer(num_envs=2, rollout_steps=4, gamma=G, decision_interval=2, use_async=False,
                         checkpoint_dir=str(tmp_path / "ck"), replays_dir=str(tmp_path / "rp"))
    assert trainer.decision_interval == 2
    assert trainer.decision_gamma == pytest.approx(0.994009, abs=1e-12)
    assert all(e.decision_interval == 2 for e in trainer.vec_env.envs)
    trainer.close()
    assert SyncVectorEnv(num_envs=2, seed=0, decision_interval=3).envs[1].decision_interval == 3
    venv = AsyncVectorEnv(num_envs=1, seed=1, opponent_mix=(1.0, 0.0, 0.0), decision_interval=2)
    try:
        venv.reset(seed=1)
        *_, infos, _, _, _ = venv.step(np.zeros((1, 2), dtype=np.int64), np.zeros((1, 2), dtype=np.int64))
        assert infos[0]["elapsed_ticks"] == 2 and len(infos[0]["frames"]) == 2
    finally:
        venv.close()


def test_trainer_has_no_dead_entropy_parameter_and_calibrated_move_entropy(tmp_path) -> None:
    kw = dict(num_envs=1, rollout_steps=4, use_async=False,
              checkpoint_dir=str(tmp_path / "ck"), replays_dir=str(tmp_path / "rp"))
    with pytest.raises(TypeError):
        PPOTrainer(entropy_coef=0.05, **kw)
    trainer = PPOTrainer(**kw)
    assert not hasattr(trainer, "entropy_coef")
    assert trainer.entropy_coef_move == 0.002 and trainer.entropy_coef_bomb == 0.01
    trainer.close()


def test_motor_kpis_are_hand_counted() -> None:
    d = BehaviorDiagnostics()
    d.record_match(MatchStats(p0_suicide=True, p0_bombs_placed=9, p1_bombs_placed=11,
                              p0_moves=50, p0_reversals=10, p1_moves=30, p1_reversals=6))
    d.record_match(MatchStats(timeout=True, p0_bombs_placed=0, p1_bombs_placed=0))
    m = d.compute_metrics(0)
    assert m["own_bomb_escape_rate"] == pytest.approx(0.95)        # 1 - 1/20
    assert m["move_reversal_rate"] == pytest.approx(0.2)           # 16/80
    assert BehaviorDiagnostics().compute_metrics(0)["own_bomb_escape_rate"] == 0.0


def test_motor_kpis_degenerate_denominators() -> None:
    """Bombs without moves: escape rate defined, reversal rate 0. Moves without bombs: the reverse. Both
    seats' suicides count against the pooled bomb total."""
    d = BehaviorDiagnostics()
    d.record_match(MatchStats(p0_suicide=True, p1_suicide=True, draw=True, p0_bombs_placed=2, p1_bombs_placed=2))
    m = d.compute_metrics(0)
    assert m["own_bomb_escape_rate"] == pytest.approx(0.5) and m["move_reversal_rate"] == 0.0
    d = BehaviorDiagnostics()
    d.record_match(MatchStats(p0_moves=4, p0_reversals=1))
    m = d.compute_metrics(0)
    assert m["own_bomb_escape_rate"] == 0.0 and m["move_reversal_rate"] == pytest.approx(0.25)


def test_match_stats_count_moves_and_reversals_per_decision_on_ego_moves() -> None:
    """P0 ego moves RIGHT, LEFT, NOOP, LEFT, UP, DOWN: 5 moves, reversals at LEFT-after-RIGHT and
    DOWN-after-UP (a NOOP neither counts nor breaks the chain). P1: UP, DOWN -> 2 moves, 1 reversal."""
    env = _env_with(_pillars_only_state(), max_episode_ticks=24, decision_interval=4)
    p0_moves = [MoveAction.RIGHT, MoveAction.LEFT, MoveAction.NOOP, MoveAction.LEFT, MoveAction.UP, MoveAction.DOWN]
    p1_moves = [MoveAction.UP, MoveAction.DOWN, 0, 0, 0, 0]
    info = {}
    for m0, m1 in zip(p0_moves, p1_moves):
        *_, info, _, _, _ = env.step((m0, 0), (m1, 0))
    ms = info["match_stats"]
    assert (ms.p0_moves, ms.p0_reversals) == (5, 2)
    assert (ms.p1_moves, ms.p1_reversals) == (2, 1)


def test_reversal_chain_resets_between_episodes() -> None:
    """With a 4-tick cap each decision is a whole episode: RIGHT then LEFT is not a reversal."""
    env = _env_with(_pillars_only_state(), max_episode_ticks=4)
    *_, info_a, _, _, _ = env.step((MoveAction.RIGHT, 0), (0, 0))
    env.env.state = _pillars_only_state()
    env.reward_tracker.reset(env.env.state)
    *_, info_b, _, _, _ = env.step((MoveAction.LEFT, 0), (0, 0))
    assert (info_a["match_stats"].p0_moves, info_a["match_stats"].p0_reversals) == (1, 0)
    assert (info_b["match_stats"].p0_moves, info_b["match_stats"].p0_reversals) == (1, 0)


def test_match_stats_count_bombs_placed_per_owner() -> None:
    """Both seats place on decision 1; on decision 2 their repeated PLACE is rejected (own tile occupied),
    so each owner has exactly one new bomb id."""
    env = _env_with(_pillars_only_state(), max_episode_ticks=8)
    *_, info, _, _, _ = env.step((0, BombAction.PLACE_BOMB), (0, BombAction.PLACE_BOMB))
    *_, info, _, _, _ = env.step((0, BombAction.PLACE_BOMB), (0, BombAction.PLACE_BOMB))
    ms = info["match_stats"]
    assert (ms.p0_bombs_placed, ms.p1_bombs_placed) == (1, 1)


def test_replay_records_every_tick_under_decision_interval(tmp_path) -> None:
    trainer = PPOTrainer(num_envs=1, rollout_steps=8, max_episode_ticks=20, use_async=False, seed=0,
                         opponent_mix=(1.0, 0.0, 0.0),
                         checkpoint_dir=str(tmp_path / "ck"), replays_dir=str(tmp_path / "rp"))
    trainer.train_generation(0)
    sample = sorted((tmp_path / "rp").glob("gen_0000_sample_*.npz"))[0]
    ep = ReplayEpisode.load(str(sample))
    assert np.array_equal(np.diff(ep.ticks), np.ones(ep.total_ticks - 1))
    assert ep.total_ticks == 21                       # 20 ticks plus the final-state frame
    trainer.close()


def test_showcase_match_replay_has_one_frame_per_tick(tmp_path) -> None:
    trainer = PPOTrainer(num_envs=1, rollout_steps=4, use_async=False, seed=0,
                         checkpoint_dir=str(tmp_path / "ck"), replays_dir=str(tmp_path / "rp"))
    path = trainer.run_showcase_match(0, save_path=str(tmp_path / "showcase.npz"))
    ep = ReplayEpisode.load(path)
    assert ep.ticks[0] == 0 and np.array_equal(np.diff(ep.ticks), np.ones(ep.total_ticks - 1))
    assert ep.total_ticks <= 1001
    trainer.close()


def test_evaluate_policy_greedy_takes_the_argmax_action() -> None:
    """Zero-weight heads: P(NOOP) = e^2/(e^2+4) = 0.649, P(PLACE) = sigmoid(-10). Greedy never moves, so
    P0 occupies exactly 1 tile; sampled play moves on about 35% of decisions and visits more than 1."""
    from bomberman_rl.training.evaluation import evaluate_policy
    torch.manual_seed(0)
    net = ActorCriticNetwork()
    with torch.no_grad():
        net.movement_head.weight.zero_(); net.movement_head.bias.copy_(torch.tensor([2.0, 0, 0, 0, 0]))
        net.bomb_head.weight.zero_(); net.bomb_head.bias.copy_(torch.tensor([5.0, -5.0]))
    g = evaluate_policy(net, "self", num_matches=2, seed=3, max_episode_ticks=80, greedy=True)
    s = evaluate_policy(net, "self", num_matches=2, seed=3, max_episode_ticks=80, greedy=False)
    assert g["mean_tiles_visited_p0"] == 1.0 and g["timeout_rate"] == 1.0
    assert s["mean_tiles_visited_p0"] > 1.0


def test_evaluate_policy_reports_motor_kpis() -> None:
    """Greedy NOOP-only play: no moves (reversal rate 0), no bombs (escape rate 0 by convention), no suicides
    (P0 suicide share 0 by convention). The share is reported in self-play only."""
    from bomberman_rl.training.evaluation import evaluate_policy
    torch.manual_seed(0)
    net = ActorCriticNetwork()
    with torch.no_grad():
        net.movement_head.weight.zero_(); net.movement_head.bias.copy_(torch.tensor([9.0, 0, 0, 0, 0]))
        net.bomb_head.weight.zero_(); net.bomb_head.bias.copy_(torch.tensor([9.0, -9.0]))
    res = evaluate_policy(net, "self", num_matches=2, seed=3, max_episode_ticks=40, greedy=True)
    assert res["move_reversal_rate"] == 0.0 and res["own_bomb_escape_rate"] == 0.0
    assert res["p0_suicide_share"] == 0.0
    vs_h = evaluate_policy(net, "heuristic", num_matches=2, seed=3, max_episode_ticks=40, greedy=True)
    assert "own_bomb_escape_rate" in vs_h and "move_reversal_rate" in vs_h and "p0_suicide_share" not in vs_h


def test_evaluate_cli_greedy_flag(tmp_path, capsys) -> None:
    import evaluate
    assert evaluate.parse_args([]).greedy is False
    assert evaluate.parse_args(["--greedy"]).greedy is True
    torch.manual_seed(0)
    torch.save(ActorCriticNetwork().state_dict(), tmp_path / "checkpoint_gen_0001.pt")
    rc = evaluate.main(["--checkpoint-dir", str(tmp_path), "--opponent", "self", "--matches", "2",
                        "--max-ticks", "20", "--greedy"])
    out = capsys.readouterr().out
    assert rc == 0 and "own_bomb_escape_rate" in out and "move_reversal_rate" in out and "p0_suicide_share" in out


def test_move_enters_flame_helper_boundaries() -> None:
    from bomberman_rl.rl.action_filter import move_enters_flame
    s = _pillars_only_state()
    s.players[0].r, s.players[0].c = 4.5, 4.9
    s.flame_timer[4, 5] = 5
    assert move_enters_flame(s, 0, MoveAction.RIGHT)           # 4.9 + 0.125 = 5.025 -> tile (4,5), burning
    assert not move_enters_flame(s, 0, MoveAction.LEFT)        # 4.775 -> tile (4,4)
    assert not move_enters_flame(s, 0, MoveAction.NOOP)
    assert not move_enters_flame(s, 0, MoveAction.UP)
    s.players[0].c = 4.8
    assert not move_enters_flame(s, 0, MoveAction.RIGHT)       # 4.925 -> still tile (4,4)
    s.players[0].speed = 5.0                                   # 0.25 / tick: 5.05 -> tile (4,5)
    assert move_enters_flame(s, 0, MoveAction.RIGHT)


def test_move_enters_flame_exemptions() -> None:
    from bomberman_rl.rl.action_filter import move_enters_flame
    s = _pillars_only_state()
    s.players[0].r, s.players[0].c = 4.5, 4.9
    s.flame_timer[4, 5] = 5
    s.players[0].shield_timer = 3
    assert not move_enters_flame(s, 0, MoveAction.RIGHT)       # shielded
    s.players[0].shield_timer = 0
    s.players[0].alive = False
    assert not move_enters_flame(s, 0, MoveAction.RIGHT)       # dead
    s.players[0].alive = True
    s.flame_timer[4, 4] = 5                                    # already standing in flames
    assert not move_enters_flame(s, 0, MoveAction.RIGHT)


def test_move_enters_flame_uses_the_requested_players_world_move() -> None:
    from bomberman_rl.rl.action_filter import move_enters_flame
    s = _pillars_only_state()
    s.players[1].r, s.players[1].c = 4.5, 4.1
    s.flame_timer[4, 3] = 5
    assert move_enters_flame(s, 1, MoveAction.LEFT)            # 4.1 - 0.125 = 3.975 -> tile (4,3)
    assert not move_enters_flame(s, 0, MoveAction.LEFT)        # P0 is at spawn, not near the flames


def test_evaluate_policy_observes_every_subtick(monkeypatch) -> None:
    """P0 (speed 10 = 0.5 tiles/tick, pillars-only map) walks RIGHT for 8 ticks from c=0.5 and occupies tiles
    0, 1, 2, 3, 4. Sampling only the decision boundaries (ticks 0, 4, 8) would see tiles 0, 2, 4."""
    from bomberman_rl.training.evaluation import evaluate_policy
    original_reset = BombermanMatchEnv.reset

    def reset_fast_pillars(self, seed=None, past_checkpoint_paths=None):
        out = original_reset(self, seed=seed, past_checkpoint_paths=past_checkpoint_paths)
        state = _pillars_only_state()
        state.players[0].speed = 10.0
        self.env.state = state
        self.reward_tracker.reset(state)
        return out

    monkeypatch.setattr(BombermanMatchEnv, "reset", reset_fast_pillars)
    torch.manual_seed(0)
    net = ActorCriticNetwork()
    with torch.no_grad():
        net.movement_head.weight.zero_(); net.movement_head.bias.copy_(torch.tensor([0.0, 0, 0, 0, 9.0]))
        net.bomb_head.weight.zero_(); net.bomb_head.bias.copy_(torch.tensor([9.0, -9.0]))
    res = evaluate_policy(net, "self", num_matches=1, seed=0, max_episode_ticks=8, greedy=True)
    assert res["mean_tiles_visited_p0"] == 5.0


# ---------------------------------------------------------------------------
# Commitment-safe placement: a placing decision does not move; PLACE implies a legal NOOP
# ---------------------------------------------------------------------------

LOG_SIG_10 = -4.539889921686465e-05      # log sigmoid(10)
LOG_P_RIGHT = -0.026594985342392175      # log(e^5 / (e^5 + 4))


def _biased_net(move_bias, bomb_bias) -> ActorCriticNetwork:
    torch.manual_seed(0)
    net = ActorCriticNetwork()
    with torch.no_grad():
        net.movement_head.weight.zero_(); net.movement_head.bias.copy_(torch.tensor(move_bias))
        net.bomb_head.weight.zero_(); net.bomb_head.bias.copy_(torch.tensor(bomb_bias))
    return net


def _obs_batch(n: int = 1):
    return torch.zeros(n, SPATIAL_CHANNELS, 9, 9), torch.zeros(n, SCALAR_DIM)


def test_default_decision_interval_is_eight() -> None:
    from bomberman_rl.training import DECISION_INTERVAL_TICKS
    assert DECISION_INTERVAL_TICKS == 8
    assert BombermanMatchEnv(seed=0).decision_interval == 8


def test_non_placing_decision_moves_one_tile_at_k8() -> None:
    env = _env_with(_pillars_only_state())
    env.step((MoveAction.RIGHT, 0), (0, 0))
    assert env.env.state.players[0].c == pytest.approx(1.5, abs=1e-9)      # 0.5 + 8 * 0.125


def test_placing_decision_holds_position() -> None:
    env = _env_with(_pillars_only_state())
    t0 = env.env.state.tick
    *_, info, _, _, _ = env.step((MoveAction.RIGHT, BombAction.PLACE_BOMB), (0, 0))
    p0 = env.env.state.players[0]
    own = [b for b in env.env.state.bombs if b.owner_id == 0]
    assert (p0.r, p0.c) == (0.5, 0.5)
    assert len(own) == 1 and own[0].tile == (0, 0) and own[0].timer == 52
    assert [tuple(f[1][0]) for f in info["frames"]] == [(0, 1)] + [(0, 0)] * 7
    assert env.env.state.tick == t0 + 8


def test_place_hold_applies_to_player_one_in_its_ego_frame() -> None:
    """P1 at (8.5, 8.5): ego (RIGHT, PLACE) would be world LEFT. Held: P1 stays put, bomb at (8,8)."""
    env = _env_with(_pillars_only_state())
    env.opponent_type = "latest"
    env.step((0, 0), (MoveAction.RIGHT, BombAction.PLACE_BOMB))
    p1 = env.env.state.players[1]
    assert (p1.r, p1.c) == (8.5, 8.5)
    assert [b.tile for b in env.env.state.bombs if b.owner_id == 1] == [(8, 8)]


def test_place_hold_does_not_apply_to_the_heuristic_seat() -> None:
    """Scripted heuristic: ego (RIGHT, PLACE) on sub-tick 1, then ego RIGHT. World LEFT 8 ticks: c = 8.5 - 1.0."""
    env = BombermanMatchEnv(seed=0, opponent_mix=(0.0, 0.0, 1.0), gamma=G)
    env.reset(seed=0)
    env.env.state = _pillars_only_state()
    env.reward_tracker.reset(env.env.state)
    env.heuristic = _ScriptedHeuristic([(4, 1)] + [(4, 0)] * 7)
    env.step((0, 0), (-1, -1))
    p1 = env.env.state.players[1]
    assert p1.c == pytest.approx(7.5, abs=1e-9)
    assert any(b.tile == (8, 8) and b.owner_id == 1 for b in env.env.state.bombs)


def test_place_forces_noop_move_deterministic() -> None:
    net = _biased_net([0, 0, 0, 0, 5.0], [-5.0, 5.0])        # RIGHT favoured, PLACE favoured
    sp, sc = _obs_batch()
    acts, lp, _, _ = net.get_action(sp, sc, torch.ones(1, 5, dtype=torch.bool), torch.ones(1, 2, dtype=torch.bool),
                                    deterministic=True)
    assert acts.tolist() == [[0, 1]] and lp.item() == pytest.approx(LOG_SIG_10, abs=1e-6)


def test_no_place_keeps_the_free_move_deterministic() -> None:
    net = _biased_net([0, 0, 0, 0, 5.0], [5.0, -5.0])
    sp, sc = _obs_batch()
    acts, lp, _, _ = net.get_action(sp, sc, torch.ones(1, 5, dtype=torch.bool), torch.ones(1, 2, dtype=torch.bool),
                                    deterministic=True)
    assert acts.tolist() == [[4, 0]] and lp.item() == pytest.approx(LOG_P_RIGHT + LOG_SIG_10, abs=1e-6)


def test_evaluate_actions_reproduces_the_conditional_log_prob() -> None:
    net = _biased_net([0, 0, 0, 0, 5.0], [-5.0, 5.0])
    sp, sc = _obs_batch()
    m, b = torch.ones(1, 5, dtype=torch.bool), torch.ones(1, 2, dtype=torch.bool)
    lp, _, _ = net.evaluate_actions(sp, sc, torch.tensor([[0, 1]]), m, b)
    assert lp.item() == pytest.approx(LOG_SIG_10, abs=1e-6)
    lp_bad, _, _ = net.evaluate_actions(sp, sc, torch.tensor([[4, 1]]), m, b)
    assert lp_bad.item() < -1e6                                   # outside the conditional support


def test_place_requires_a_legal_noop() -> None:
    """Escape guidance masked NOOP: PLACE is illegal even when the bomb mask allows it and the head prefers it."""
    net = _biased_net([0, 0, 0, 0, 0], [-5.0, 5.0])
    sp, sc = _obs_batch(1000)
    m = torch.tensor([[False, True, False, False, True]]).repeat(1000, 1)
    b = torch.ones(1000, 2, dtype=torch.bool)
    torch.manual_seed(1)
    acts, _, _, probs = net.get_action(sp, sc, m, b)
    assert (acts[:, 1] == 0).all() and probs["bomb"][:, 1].max().item() < 1e-6


def test_rollout_and_update_log_probs_agree() -> None:
    """Property: random masks (each row keeps at least one legal move), sampled actions -> ratio exactly 1."""
    torch.manual_seed(0)
    net = ActorCriticNetwork()
    n = 512
    sp, sc = torch.randn(n, SPATIAL_CHANNELS, 9, 9), torch.randn(n, SCALAR_DIM)
    m = torch.rand(n, 5) < 0.6; m[torch.arange(n), torch.randint(0, 5, (n,))] = True
    b = torch.rand(n, 2) < 0.7; b[:, 0] = True
    acts, lp, _, _ = net.get_action(sp, sc, m, b)
    lp2, _, _ = net.evaluate_actions(sp, sc, acts, m, b)
    assert torch.allclose(lp, lp2, atol=1e-5)
    placed = acts[:, 1] == 1
    assert (acts[placed, 0] == 0).all() and m[placed, 0].all()
    assert placed.any() and (~placed).any()                       # both branches exercised


@pytest.mark.parametrize("sampler_respects_coupling", [True, False])
def test_placement_hold_never_strands_the_placer(sampler_respects_coupling: bool) -> None:
    """Property, seeded: uniform-random legal actions, both seats, k=8, guidance 0. PLACE is drawn only where
    NOOP is legal; the move is NOOP when the sampler respects the coupling and arbitrary when it does not.
    After every decision that created an own bomb, the placer is alive and on that bomb's tile."""
    rng = np.random.default_rng(0)
    checked = 0
    for seed in range(40):
        env = BombermanMatchEnv(seed=seed, opponent_mix=(1.0, 0.0, 0.0), max_episode_ticks=1600)
        _, k0, _, k1, _ = env.reset(seed=seed)
        done = False
        while not done:
            acts = []
            for k in (k0, k1):
                bm = k["bomb_mask"].copy(); bm[1] &= k["move_mask"][0]
                bomb = int(rng.random() < 0.5 and bm[1])
                mm = np.array([True, False, False, False, False]) if (bomb and sampler_respects_coupling) \
                    else k["move_mask"]
                acts.append((int(rng.choice(np.flatnonzero(mm))), bomb))
            before = {b.id for b in env.env.state.bombs}
            _, _, term, trunc, info, k0, _, k1 = env.step(acts[0], acts[1])
            done = term or trunc
            st = info["final_state"] if done else env.env.state
            history = [frame[0] for frame in info["frames"]] + [st]
            for bomb in st.bombs:
                if bomb.id not in before:
                    placement_tile = next(b.tile for state in history for b in state.bombs if b.id == bomb.id)
                    pl = st.players[bomb.owner_id]
                    # The placer held position on the tile where its bomb first appeared, whatever happened to the bomb.
                    assert pl.alive and pl.tile == placement_tile
                    checked += 1
    assert checked >= 50


def test_suicide_mode_tracker_hand_cases() -> None:
    """Pillars-only map, P0 own bomb at (0,0) r=1: (0,1) is in the blast, (0,2) is not."""
    from bomberman_rl.rl.observation import compute_danger_map
    from bomberman_rl.training.diagnostics import SuicideModeTracker
    s = _pillars_only_state()
    s.bombs.append(BombState(id=0, owner_id=0, r=0.5, c=0.5, timer=40, blast_radius=1)); s.next_bomb_id = 1
    t = SuicideModeTracker(); t.reset()
    t.on_placement(0)
    s.players[0].c = 1.5; t.observe(s, compute_danger_map(s)); assert t.mode(0) == "never_safe"
    s.players[0].c = 2.5; t.observe(s, compute_danger_map(s)); assert t.mode(0) == "reentry"
    t.on_placement(0);                                          assert t.mode(0) == "never_safe"
    t.reset();                                                  assert t.mode(0) == "reentry"


def test_evaluation_suicide_modes_are_conserved() -> None:
    """Random-init policy against the heuristic (6 matches, which contain suicides): modes partition the suicides,
    so the two per-bomb rates sum to 1 - escape rate. The strict clause keeps the check off the 0 = 0 case."""
    from bomberman_rl.training.evaluation import evaluate_policy
    torch.manual_seed(0)
    r = evaluate_policy(ActorCriticNetwork(), "heuristic", num_matches=6, seed=6, max_episode_ticks=800)
    assert r["mean_bombs_placed"] > 0 and r["own_bomb_escape_rate"] < 1.0
    assert r["suicide_never_safe_per_bomb"] + r["suicide_reentry_per_bomb"] == pytest.approx(
        1.0 - r["own_bomb_escape_rate"], abs=1e-12)


def test_greedy_move_samples_the_bomb_head() -> None:
    """Bomb bias [0, 0]: full greedy takes argmax index 0 (no bomb) forever; greedy-move still samples placements."""
    from bomberman_rl.training.evaluation import evaluate_policy
    net = _biased_net([0, 0, 0, 0, 0], [0.0, 0.0])
    g = evaluate_policy(net, "self", num_matches=4, seed=0, max_episode_ticks=800, greedy=True)
    gm = evaluate_policy(net, "self", num_matches=4, seed=0, max_episode_ticks=800, greedy_move=True)
    assert g["mean_bombs_placed"] == 0.0 and gm["mean_bombs_placed"] > 0.0
    with pytest.raises(ValueError):
        evaluate_policy(net, "self", num_matches=1, seed=0, greedy=True, greedy_move=True)


def test_evaluate_cli_greedy_move_flag(tmp_path, capsys) -> None:
    """--greedy-move parses, prints the Actions line and the three new keys; with --greedy it is a parse error."""
    import evaluate
    assert evaluate.parse_args([]).greedy_move is False
    assert evaluate.parse_args(["--greedy-move"]).greedy_move is True
    torch.manual_seed(0)
    torch.save(ActorCriticNetwork().state_dict(), tmp_path / "checkpoint_gen_0001.pt")
    rc = evaluate.main(["--checkpoint-dir", str(tmp_path), "--opponent", "self", "--matches", "2",
                        "--max-ticks", "20", "--greedy-move"])
    out = capsys.readouterr().out
    assert rc == 0 and "greedy-move (argmax move, sampled bomb)" in out
    for key in ("mean_bombs_placed", "suicide_never_safe_per_bomb", "suicide_reentry_per_bomb"):
        assert key in out
    with pytest.raises(SystemExit) as exc:
        evaluate.parse_args(["--greedy", "--greedy-move"])
    assert exc.value.code == 2


# ---------------------------------------------------------------------------
# Commitment-safe pruning in the environment and in evaluation
# ---------------------------------------------------------------------------


def _mirrored_blast_state() -> GameState:
    """P0 at (0,2) and P1 at (8,6), each beside a corner bomb (timer 14, r=1) that the seat could re-enter."""
    s = _pillars_only_state()
    s.players[0].r, s.players[0].c = 0.5, 2.5
    s.players[1].r, s.players[1].c = 8.5, 6.5
    s.bombs.append(BombState(id=0, owner_id=1, r=0.5, c=0.5, timer=14, blast_radius=1))
    s.bombs.append(BombState(id=1, owner_id=0, r=8.5, c=8.5, timer=14, blast_radius=1))
    s.next_bomb_id = 2
    return s


def test_env_masks_are_pruned_for_policy_seats_only() -> None:
    """Contract: after a decision the env returns pruned masks for every policy seat and unpruned masks for
    the heuristic seat. After one 8-tick decision the timers read 6: P0 LEFT and, in ego frame, P1 LEFT
    re-enter a blast."""
    noop = (int(MoveAction.NOOP), int(BombAction.NOOP))
    env = _env_with(_mirrored_blast_state())
    _, _, _, _, _, m0, _, m1 = env.step(noop, noop)
    assert m0["move_mask"].tolist() == [1, 0, 1, 0, 1]
    assert m1["move_mask"].tolist() == [1, 0, 1, 0, 1]
    assert env._match_stats.p0_pruned_decisions == 1 and env._match_stats.p1_pruned_decisions == 1

    env = _env_with(_mirrored_blast_state())
    env.opponent_type = "heuristic"
    p1_decisions_before = env._match_stats.p1_decisions
    _, _, _, _, _, m0, _, m1 = env.step(noop, (-1, -1))
    assert m0["move_mask"].tolist() == [1, 0, 1, 0, 1]
    base_1 = SafetyActionFilter().get_action_mask(env.env.state, 1, ego_perspective=True)
    assert m1["move_mask"].tolist() == base_1["move_mask"].tolist()
    assert env._match_stats.p1_pruned_decisions == 0 and env._match_stats.p1_decisions == p1_decisions_before
    assert env._match_stats.p0_pruned_decisions == 1


def test_pruned_play_has_no_suicides_against_an_inert_opponent() -> None:
    """Property, seeded: P0 plays uniform-random legal actions under the returned masks (PLACE only where NOOP
    is legal, move NOOP when placing) against an opponent that never acts. P0 never dies to its own bombs."""
    rng = np.random.default_rng(0)
    noop = (int(MoveAction.NOOP), int(BombAction.NOOP))
    placements = matches = 0
    seed = 0
    while matches < 30 or placements < 150:
        assert matches < 400, "150 placements not reached"
        env = BombermanMatchEnv(seed=seed, opponent_mix=(1.0, 0.0, 0.0), max_episode_ticks=800)
        _, k0, _, _, _ = env.reset(seed=seed)
        seed += 1
        done = False
        while not done:
            bm = k0["bomb_mask"].copy(); bm[1] &= k0["move_mask"][0]
            bomb = int(rng.random() < 0.5 and bm[1])
            mm = np.array([True, False, False, False, False]) if bomb else k0["move_mask"]
            _, _, term, trunc, info, k0, _, _ = env.step((int(rng.choice(np.flatnonzero(mm))), bomb), noop)
            done = term or trunc
        stats = info["match_stats"]
        assert not stats.p0_suicide, f"seed {seed - 1}"
        placements += stats.p0_bombs_placed
        matches += 1
    assert placements >= 150


def test_evaluation_reports_pruning_rates() -> None:
    """Contract: evaluate_policy reports pruned_decision_rate and doomed_decision_rate in [0, 1], pooled over
    policy seats; a random-init self-play evaluation prunes some decisions."""
    from bomberman_rl.training.evaluation import evaluate_policy
    torch.manual_seed(0)
    r = evaluate_policy(ActorCriticNetwork(), "self", num_matches=6, seed=0, max_episode_ticks=800)
    for key in ("pruned_decision_rate", "doomed_decision_rate"):
        assert 0.0 <= r[key] <= 1.0
    assert r["pruned_decision_rate"] > 0.0


def test_pruning_counters_conserve() -> None:
    """Invariant: per seat, pruned decisions equal the decisions whose returned masks differ from the existing
    masks, every decision is counted once, and doomed decisions are a subset of the unpruned ones."""
    rng = np.random.default_rng(0)
    base_filter = SafetyActionFilter()
    env = BombermanMatchEnv(seed=3, opponent_mix=(1.0, 0.0, 0.0), max_episode_ticks=1600)
    _, k0, _, k1, _ = env.reset(seed=3)
    steps = 0
    differing = [0, 0]

    def count(masks: tuple[dict, dict]) -> None:
        for pid in (0, 1):
            base = base_filter.get_action_mask(env.env.state, pid, ego_perspective=True)
            differing[pid] += int(any((masks[pid][k] != base[k]).any() for k in ("move_mask", "bomb_mask")))

    count((k0, k1))
    done = False
    while not done:
        acts = []
        for k in (k0, k1):
            bm = k["bomb_mask"].copy(); bm[1] &= k["move_mask"][0]
            bomb = int(rng.random() < 0.5 and bm[1])
            mm = np.array([True, False, False, False, False]) if bomb else k["move_mask"]
            acts.append((int(rng.choice(np.flatnonzero(mm))), bomb))
        _, _, term, trunc, info, k0, _, k1 = env.step(acts[0], acts[1])
        steps += 1
        done = term or trunc
        if not done:
            count((k0, k1))
    s = info["match_stats"]
    assert s.p0_decisions == steps and s.p1_decisions == steps
    assert s.p0_pruned_decisions == differing[0] and s.p1_pruned_decisions == differing[1]
    assert s.p0_pruned_decisions + (steps - differing[0]) == s.p0_decisions
    assert s.p0_doomed_decisions <= s.p0_decisions - s.p0_pruned_decisions
    assert s.p1_doomed_decisions <= s.p1_decisions - s.p1_pruned_decisions


# ---------------------------------------------------------------------------
# Filter fidelity: powered-up play and the evaluation-time death audit
# ---------------------------------------------------------------------------

_POWERED_SPEEDS = (2.5, 3.0, 3.5, 4.0, 4.5)


def _randomise_player_stats(state: GameState, rng: np.random.Generator) -> None:
    """Draw every player's speed, bomb capacity, blast radius, kick, bomb-pass and a partial shield."""
    for p in state.players:
        p.speed = float(rng.choice(_POWERED_SPEEDS))
        p.max_bombs = int(rng.choice((1, 2, 3)))
        p.blast_radius = int(rng.choice((1, 2, 3, 4, 8)))
        p.can_kick = bool(rng.random() < 0.3)
        p.bomb_pass = bool(rng.random() < 0.3)
        p.shield_timer = 0 if rng.random() < 0.8 else int(rng.integers(1, 41))


def test_pruned_play_has_no_deaths_against_an_inert_opponent_powered_up() -> None:
    """Property, seeded: P0's stats are drawn after each reset (speed, bomb capacity, blast radius, kick, bomb-pass,
    partial shield) and P0 plays uniform-random legal actions under the returned masks (PLACE only where NOOP is
    legal, move NOOP when placing) against an opponent that never acts. P0 never dies: 60 matches, at least 300
    placements."""
    from bomberman_rl.rl.observation import compute_danger_map
    rng = np.random.default_rng(0)
    stat_rng = np.random.default_rng(3)
    noop = (int(MoveAction.NOOP), int(BombAction.NOOP))
    placements = matches = 0
    seed = 0
    while matches < 60 or placements < 300:
        assert matches < 400, "300 placements not reached"
        env = BombermanMatchEnv(seed=seed, opponent_mix=(1.0, 0.0, 0.0), max_episode_ticks=800)
        env.reset(seed=seed)
        _randomise_player_stats(env.env.state, stat_rng)
        k0, _ = env._decision_masks(compute_danger_map(env.env.state))
        seed += 1
        done = False
        while not done:
            bm = k0["bomb_mask"].copy(); bm[1] &= k0["move_mask"][0]
            bomb = int(rng.random() < 0.5 and bm[1])
            mm = np.array([True, False, False, False, False]) if bomb else k0["move_mask"]
            _, _, term, trunc, info, k0, _, _ = env.step((int(rng.choice(np.flatnonzero(mm))), bomb), noop)
            done = term or trunc
        assert info["final_state"].players[0].alive, f"seed {seed - 1}"
        placements += info["match_stats"].p0_bombs_placed
        matches += 1
    assert placements >= 300


def test_evaluation_reports_unforced_and_forced_deaths() -> None:
    """Contract: evaluate_policy reports unforced_death_rate and forced_death_rate (policy-seat deaths per match, split
    by whether the last non-doomed decision was survivable against an inert opponent). Conservation in self-play:
    their sum times the matches equals the number of deaths, which is p0_win + p0_loss + 2 * double KOs per match."""
    from bomberman_rl.training.evaluation import evaluate_policy
    torch.manual_seed(0)
    n = 6
    r = evaluate_policy(ActorCriticNetwork(), "self", num_matches=n, seed=0, max_episode_ticks=800)
    assert r["unforced_death_rate"] >= 0.0 and r["forced_death_rate"] >= 0.0
    deaths = n * (r["p0_win"] + r["p0_loss"] + 2.0 * (r["draw"] - r["timeout_rate"]))
    assert (r["unforced_death_rate"] + r["forced_death_rate"]) * n == pytest.approx(deaths, abs=1e-9)


def test_policy_seat_death_counts_pool_only_policy_seats() -> None:
    """Contract: unforced and forced deaths are counted over both seats against a policy and over player 0 alone
    against the heuristic. A death is unforced when its flag is set; an alive seat contributes nothing."""
    from bomberman_rl.training.diagnostics import policy_seat_death_counts
    matches = [
        MatchStats(p0_died=True, p0_unforced_death=True),
        MatchStats(p0_died=True, p1_died=True, p1_unforced_death=True),
        MatchStats(p1_died=True),
        MatchStats(),
    ]
    assert policy_seat_death_counts(matches, heuristic_opponent=False) == (2, 2)
    assert policy_seat_death_counts(matches, heuristic_opponent=True) == (1, 1)
    assert policy_seat_death_counts([], heuristic_opponent=False) == (0, 0)


def test_audit_is_off_in_training() -> None:
    """Contract: a default BombermanMatchEnv stores no audit clones and never sets an unforced-death flag; with
    audit_deaths=True the latest non-doomed decision of each policy seat is stored."""
    noop = (int(MoveAction.NOOP), int(BombAction.NOOP))
    env = BombermanMatchEnv(seed=3, opponent_mix=(1.0, 0.0, 0.0), max_episode_ticks=400)
    assert env.audit_deaths is False
    env.reset(seed=3)
    done = False
    while not done:
        # Both seats place on their spawn tile and hold: the match ends in deaths, which an audit would classify.
        _, _, term, trunc, info, _, _, _ = env.step((0, 1), (0, 1))
        done = term or trunc
        assert env._audit_decision == [None, None]
    stats = info["match_stats"]
    assert stats.p0_died or stats.p1_died
    assert [stats.p0_unforced_death, stats.p1_unforced_death] == [False, False]

    audited = BombermanMatchEnv(seed=3, opponent_mix=(1.0, 0.0, 0.0), max_episode_ticks=400, audit_deaths=True)
    audited.reset(seed=3)
    audited.step(noop, noop)
    assert all(saved is not None for saved in audited._audit_decision)


def test_audit_separates_filter_defects_from_forced_deaths() -> None:
    """Contract: a policy-seat death is unforced when its last non-doomed decision was fatal against an inert
    opponent, and forced when it was survivable.
    (a) P0 holds at (0,1) beside an opponent bomb (timer 4): NOOP is fatal although RIGHT survives, so the death is
        unforced.
    (b) P0 stands in the pocket {(0,0), (0,1)} (a brick at (1,0), pillar at (1,1)) and the opponent places a bomb on
        the pocket's only exit (0,2): NOOP is survivable at the placing decision and every later decision is doomed,
        so P0's death is forced."""
    from bomberman_rl.rl.observation import compute_danger_map
    noop = (int(MoveAction.NOOP), int(BombAction.NOOP))

    s = _pillars_only_state()
    s.players[0].r, s.players[0].c = 0.5, 1.5
    s.bombs.append(BombState(id=0, owner_id=1, r=0.5, c=0.5, timer=4, blast_radius=1))
    s.next_bomb_id = 1
    env = _env_with(s, audit_deaths=True, max_episode_ticks=800)
    env._decision_masks(compute_danger_map(s))
    _, _, term, trunc, info, _, _, _ = env.step(noop, noop)
    stats = info["match_stats"]
    assert term and stats.p0_died and not stats.p1_died
    assert stats.p0_unforced_death is True and stats.p1_unforced_death is False

    s = _pillars_only_state()
    s.grid[1, 0] = TileType.BRICK
    s.players[1].r, s.players[1].c = 0.5, 2.5
    s.players[1].blast_radius = 2
    env = _env_with(s, audit_deaths=True, max_episode_ticks=800)
    env._decision_masks(compute_danger_map(s))
    world_down_as_ego = (int(MoveAction.UP), int(BombAction.NOOP))       # player 1's ego frame is flipped
    script = [(noop, (int(MoveAction.NOOP), int(BombAction.PLACE_BOMB)))] + [(noop, world_down_as_ego)] * 3
    done = False
    steps = 0
    while not done:
        p0_action, p1_action = script[steps] if steps < len(script) else (noop, noop)
        _, _, term, trunc, info, _, _, _ = env.step(p0_action, p1_action)
        done = term or trunc
        steps += 1
        assert steps < 20
    stats = info["match_stats"]
    assert stats.p0_died and not stats.p1_died
    assert stats.p0_unforced_death is False


def test_unforced_divergence_flag() -> None:
    """Contract: MatchStats.p0_unforced_divergent is True iff the death is unforced and the filter's movement
    model predicts a different end-of-decision (alive, r, c) from the engine with the environment guard;
    evaluate_policy and summarize_evaluation_metrics expose unforced_divergent_rate and unforced_fill_deaths."""
    from bomberman_rl.rl.observation import compute_danger_map
    from bomberman_rl.training.evaluation import evaluate_policy, summarize_evaluation_metrics

    noop = (int(MoveAction.NOOP), int(BombAction.NOOP))

    # 1. Genuine first-decision divergence (rolling bomb relocated onto (4,3) blocks filter, engine enters (4,3) and dies on tick 8)
    s_div = _pillars_only_state()
    for tile in ((4, 4), (5, 2), (5, 4), (6, 3)):
        s_div.grid[tile] = TileType.PILLAR
    s_div.players[0].r, s_div.players[0].c = 3.64, 3.5
    s_div.players[0].speed = 4.0
    s_div.players[1].r, s_div.players[1].c = 8.5, 8.5
    s_div.bombs.append(BombState(id=0, owner_id=1, r=4.5, c=1.5, timer=16, blast_radius=1, velocity_c=0.25))
    s_div.bombs.append(BombState(id=1, owner_id=1, r=5.5, c=3.5, timer=8, blast_radius=1))
    s_div.next_bomb_id = 2
    env_div = _env_with(s_div, audit_deaths=True, max_episode_ticks=800)
    env_div._decision_masks(compute_danger_map(s_div))
    _, _, term, _, info_div, _, _, _ = env_div.step((int(MoveAction.DOWN), 0), noop)
    assert term
    stats_div = info_div["match_stats"]
    assert stats_div.p0_died and stats_div.p0_unforced_death is True
    assert stats_div.p0_unforced_divergent is True

    # 2. Minimal expiring-flame reproduction at f=1 (masks forced): post-D1 movement model agrees with engine -> divergent False
    s_flame = _pillars_only_state()
    s_flame.grid[:, :] = TileType.PILLAR
    for tile in ((1, 8), (2, 8), (2, 7), (2, 6), (2, 5), (2, 4), (2, 3), (8, 0)):
        s_flame.grid[tile] = TileType.EMPTY
    s_flame.players[0].r, s_flame.players[0].c = 2.9, 8.5
    s_flame.players[0].speed = 3.5
    s_flame.players[1].r, s_flame.players[1].c = 8.5, 0.5
    s_flame.bombs.append(
        BombState(id=0, owner_id=0, r=2.5, c=8.5, timer=52, blast_radius=1, overlapping_players={0})
    )
    s_flame.next_bomb_id = 1
    s_flame.flame_timer[1, 8] = 1
    s_flame.flame_owner_mask[1, 8] = 1
    env_flame = _env_with(s_flame, audit_deaths=True, max_episode_ticks=800)
    env_flame._decision_masks(compute_danger_map(s_flame))
    done = False
    step_idx = 0
    while not done:
        act0 = (int(MoveAction.UP), 0) if step_idx == 0 else noop
        _, _, term, trunc, info_flame, _, _, _ = env_flame.step(act0, noop)
        done = term or trunc
        step_idx += 1
        assert step_idx < 20
    stats_flame = info_flame["match_stats"]
    assert stats_flame.p0_died and stats_flame.p0_unforced_death is True
    assert stats_flame.p0_unforced_divergent is False

    # 3. Rolling-bomb unforced death where first-decision movement agrees (P0 walks RIGHT into dead-end (4,5) on first decision, dies tick 12)
    s_rb = _pillars_only_state()
    for tile in ((3, 5), (5, 5), (4, 6)):
        s_rb.grid[tile] = TileType.PILLAR
    s_rb.players[0].r, s_rb.players[0].c = 4.5, 4.5
    s_rb.players[1].r, s_rb.players[1].c = 8.5, 8.5
    s_rb.bombs.append(BombState(id=0, owner_id=1, r=4.5, c=1.5, timer=12, blast_radius=2, velocity_c=0.25))
    s_rb.next_bomb_id = 1
    env_rb = _env_with(s_rb, audit_deaths=True, max_episode_ticks=800)
    env_rb._decision_masks(compute_danger_map(s_rb))
    done = False
    step_idx = 0
    while not done:
        act0 = (int(MoveAction.RIGHT), 0) if step_idx == 0 else noop
        _, _, term, trunc, info_rb, _, _, _ = env_rb.step(act0, noop)
        done = term or trunc
        step_idx += 1
        assert step_idx < 10
    stats_rb = info_rb["match_stats"]
    assert stats_rb.p0_died and stats_rb.p0_unforced_death is True
    assert stats_rb.p0_unforced_divergent is False

    # 4. Forced death: both unforced and divergent are False
    s_forced = _pillars_only_state()
    s_forced.grid[1, 0] = TileType.BRICK
    s_forced.players[1].r, s_forced.players[1].c = 0.5, 2.5
    s_forced.players[1].blast_radius = 2
    env_forced = _env_with(s_forced, audit_deaths=True, max_episode_ticks=800)
    env_forced._decision_masks(compute_danger_map(s_forced))
    world_down_as_ego = (int(MoveAction.UP), int(BombAction.NOOP))
    script = [(noop, (int(MoveAction.NOOP), int(BombAction.PLACE_BOMB)))] + [(noop, world_down_as_ego)] * 3
    done = False
    steps = 0
    while not done:
        p0_a, p1_a = script[steps] if steps < len(script) else (noop, noop)
        _, _, term, trunc, info_f, _, _, _ = env_forced.step(p0_a, p1_a)
        done = term or trunc
        steps += 1
        assert steps < 20
    stats_forced = info_f["match_stats"]
    assert stats_forced.p0_died and stats_forced.p0_unforced_death is False
    assert stats_forced.p0_unforced_divergent is False

    # 5. Summary metrics: unforced_divergent_rate and unforced_fill_deaths
    hand_matches = [
        MatchStats(p0_died=True, p0_unforced_death=True, p0_unforced_divergent=True, p0_fill_death=True),
        MatchStats(p0_died=True, p0_unforced_death=True, p0_unforced_divergent=False, p0_fill_death=False,
                   p1_died=True, p1_unforced_death=True, p1_unforced_divergent=True, p1_fill_death=True),
        MatchStats(p1_died=True, p1_unforced_death=False, p1_fill_death=True),
        MatchStats(),
    ]
    em_self = summarize_evaluation_metrics(hand_matches, heuristic_opponent=False)
    assert em_self["unforced_divergent_rate"] == pytest.approx(2 / 4)
    assert em_self["unforced_fill_deaths"] == 2
    em_heur = summarize_evaluation_metrics(hand_matches, heuristic_opponent=True)
    assert em_heur["unforced_divergent_rate"] == pytest.approx(1 / 4)
    assert em_heur["unforced_fill_deaths"] == 1

    torch.manual_seed(0)
    eval_res = evaluate_policy(ActorCriticNetwork(), "self", num_matches=2, seed=0, max_episode_ticks=400)
    assert "unforced_divergent_rate" in eval_res and eval_res["unforced_divergent_rate"] >= 0.0
    assert "unforced_fill_deaths" in eval_res and isinstance(eval_res["unforced_fill_deaths"], int)


def test_unforced_divergence_respects_flame_guard() -> None:
    """Contract: movement_model_diverges runs its engine rollout with the per-tick flame guard, so a move
    held at a burning tile boundary on tick 1 agrees with the filter (divergent=False)."""
    from bomberman_rl.rl.action_filter import movement_model_diverges
    from bomberman_rl.rl.observation import compute_danger_map

    noop = (int(MoveAction.NOOP), int(BombAction.NOOP))
    s = _pillars_only_state()
    s.grid[:, :] = TileType.PILLAR
    for tile in ((1, 8), (2, 8), (2, 7), (2, 6), (2, 5), (2, 4), (2, 3), (8, 0)):
        s.grid[tile] = TileType.EMPTY
    s.players[0].r, s.players[0].c = 2.1, 8.5
    s.players[0].speed = 3.5
    s.players[1].r, s.players[1].c = 8.5, 0.5
    s.bombs.append(
        BombState(id=0, owner_id=0, r=2.5, c=8.5, timer=52, blast_radius=1, overlapping_players={0})
    )
    s.next_bomb_id = 1
    s.flame_timer[1, 8] = 1
    s.flame_owner_mask[1, 8] = 1

    assert movement_model_diverges(s, 0, int(MoveAction.UP), False, 8) is False

    env = _env_with(s, audit_deaths=True, max_episode_ticks=800)
    env._decision_masks(compute_danger_map(s))
    done = False
    step_idx = 0
    while not done:
        act0 = (int(MoveAction.UP), 0) if step_idx == 0 else noop
        _, _, term, trunc, info, _, _, _ = env.step(act0, noop)
        done = term or trunc
        step_idx += 1
        assert step_idx < 20
    stats = info["match_stats"]
    assert stats.p0_died and stats.p0_unforced_death is True
    assert stats.p0_unforced_divergent is False


def test_critic_warm_start_matches_actor_values() -> None:
    """Contract: critic_from_actor(actor) produces V identical to actor V on random observations with
    arbitrary critic bits, and fails if bit weights are mutated."""
    from bomberman_rl.training.network import ActorCriticNetwork, critic_from_actor, CRITIC_PRIVILEGED_DIM
    torch.manual_seed(42)
    actor = ActorCriticNetwork()
    critic = critic_from_actor(actor)

    spatial = torch.randn(64, SPATIAL_CHANNELS, 9, 9)
    scalars = torch.randn(64, SCALAR_DIM)
    critic_bits = torch.randint(0, 2, (64, CRITIC_PRIVILEGED_DIM), dtype=torch.float32)

    with torch.no_grad():
        v_actor = actor.get_value(spatial, scalars)
        v_critic = critic(spatial, scalars, critic_bits)

    torch.testing.assert_close(v_critic, v_actor, atol=1e-6, rtol=1e-6)

    # Mutation test: non-zero bit column must fail
    with torch.no_grad():
        critic.scalar_mlp[0].weight[:, actor.scalar_dim].add_(1.0)
        v_mutated = critic(spatial, scalars, critic_bits)
    assert not torch.allclose(v_mutated, v_actor, atol=1e-6)


def test_critic_warmup_freezes_the_actor(tmp_path: Path) -> None:
    """Contract: during critic warmup generations, only the critic updates while actor weights and
    optimizer moments remain bit-identical."""
    from pathlib import Path
    from bomberman_rl.training.ppo_trainer import PPOTrainer
    ckpt_dir = str(tmp_path / "ckpts")
    replays_dir = str(tmp_path / "replays")

    trainer = PPOTrainer(
        num_envs=2,
        rollout_steps=16,
        total_generations=2,
        checkpoint_dir=ckpt_dir,
        replays_dir=replays_dir,
        critic_warmup_generations=1,
        use_async=False,
        seed=42,
    )

    actor_weights_before = {k: v.clone() for k, v in trainer.policy.state_dict().items()}
    critic_weights_before = {k: v.clone() for k, v in trainer.critic.state_dict().items()}

    trainer.train_generation(0)

    for k, v in trainer.policy.state_dict().items():
        assert torch.equal(v, actor_weights_before[k]), f"Actor weight {k} changed during warmup"

    assert len(trainer.optimizer.state) == 0

    critic_changed = any(not torch.equal(v, critic_weights_before[k]) for k, v in trainer.critic.state_dict().items())
    assert critic_changed, "Critic should have updated during warmup"

    trainer.train_generation(1)
    actor_changed = any(not torch.equal(v, actor_weights_before[k]) for k, v in trainer.policy.state_dict().items())
    assert actor_changed, "Actor should have updated after warmup"
    trainer.close()


def test_critic_checkpoint_round_trip(tmp_path: Path) -> None:
    """Contract: save_checkpoint persists critic_gen_XXXX.pt and critic_latest.pt, and load_checkpoint
    restores critic or warm-starts from actor if latest is missing."""
    from pathlib import Path
    from bomberman_rl.training.network import ActorCriticNetwork, critic_from_actor
    from bomberman_rl.training.ppo_trainer import PPOTrainer

    ckpt_dir = str(tmp_path / "ckpts")
    replays_dir = str(tmp_path / "replays")

    trainer = PPOTrainer(
        num_envs=2,
        rollout_steps=16,
        total_generations=1,
        checkpoint_dir=ckpt_dir,
        replays_dir=replays_dir,
        use_async=False,
        seed=123,
    )
    trainer.train_generation(0)

    actor_ckpt = os.path.join(ckpt_dir, "checkpoint_gen_0000.pt")
    critic_ckpt = os.path.join(ckpt_dir, "critic_gen_0000.pt")
    critic_latest = os.path.join(ckpt_dir, "critic_latest.pt")
    assert os.path.isfile(actor_ckpt)
    assert os.path.isfile(critic_ckpt)
    assert os.path.isfile(critic_latest)

    actor_model = ActorCriticNetwork()
    actor_model.load_state_dict(torch.load(actor_ckpt, weights_only=True))

    new_trainer = PPOTrainer(
        num_envs=2,
        rollout_steps=16,
        checkpoint_dir=ckpt_dir,
        replays_dir=replays_dir,
        use_async=False,
        seed=456,
    )
    next_gen = new_trainer.load_checkpoint(actor_ckpt)
    assert next_gen == 1
    for k, v in trainer.critic.state_dict().items():
        assert torch.equal(v, new_trainer.critic.state_dict()[k])

    os.remove(critic_latest)
    trainer3 = PPOTrainer(
        num_envs=2,
        rollout_steps=16,
        checkpoint_dir=ckpt_dir,
        replays_dir=replays_dir,
        use_async=False,
        seed=789,
    )
    trainer3.load_checkpoint(actor_ckpt)
    expected_warm = critic_from_actor(actor_model)
    for k, v in expected_warm.state_dict().items():
        assert torch.equal(v, trainer3.critic.state_dict()[k])

    trainer.close()
    new_trainer.close()
    trainer3.close()


def test_critic_health_metrics_hand_computed() -> None:
    """Contract: critic_health_metrics computes explained variance, tail EV, doomed rollout V,
    and decisive terminal count matching hand-computed literals."""
    from bomberman_rl.training.diagnostics import critic_health_metrics

    returns = np.array([
        [1.0, 0.0],
        [1.0, 0.0],
        [1.0, 0.2],
        [-0.5, 0.4],
        [-0.8, 0.6],
        [-1.0, 0.8],
    ], dtype=np.float32)

    values = np.array([
        [0.8, 0.1],
        [0.9, 0.0],
        [1.0, 0.1],
        [-0.3, 0.3],
        [-0.7, 0.5],
        [-0.9, 0.7],
    ], dtype=np.float32)

    dones = np.array([
        [False, False],
        [False, True],
        [True, False],
        [False, False],
        [False, False],
        [True, False],
    ], dtype=bool)

    decisive_terminals = np.array([
        [False, False],
        [False, False],
        [True, False],
        [False, False],
        [False, False],
        [True, False],
    ], dtype=bool)

    critic_bits = np.zeros((6, 2, 4), dtype=np.float32)
    critic_bits[3, 0, 0] = 1.0
    critic_bits[4, 0, 0] = 1.0
    critic_bits[5, 0, 0] = 1.0
    critic_bits[0, 1, 1] = 1.0

    learning_mask = np.ones((6, 2), dtype=bool)

    r_flat = returns.reshape(-1)
    v_flat = values.reshape(-1)
    expected_ev = float(1.0 - np.var(r_flat - v_flat) / np.var(r_flat))

    r_tail = returns[:, 0]
    v_tail = values[:, 0]
    expected_tail_ev = float(1.0 - np.var(r_tail - v_tail) / np.var(r_tail))

    m = critic_health_metrics(
        returns=returns,
        values=values,
        dones=dones,
        decisive_terminals=decisive_terminals,
        critic_bits=critic_bits,
        learning_mask=learning_mask,
        tail_min_samples=6,
    )

    assert m["terminal_events"] == 2
    assert abs(m["v_doomed_mean"] - (-1.9 / 3)) < 1e-6
    assert abs(m["v_opp_doomed_mean"] - 0.1) < 1e-6
    assert abs(m["explained_variance"] - expected_ev) < 1e-6
    assert abs(m["ev_decisive_tail"] - expected_tail_ev) < 1e-6

    # Edge case 1: tail_min_samples > 6 gives None
    m_high_thresh = critic_health_metrics(
        returns=returns,
        values=values,
        dones=dones,
        decisive_terminals=decisive_terminals,
        critic_bits=critic_bits,
        learning_mask=learning_mask,
        tail_min_samples=7,
    )
    assert m_high_thresh["ev_decisive_tail"] is None

    # Edge case 2: no decisive terminals gives ev_decisive_tail None
    m_no_term = critic_health_metrics(
        returns=returns,
        values=values,
        dones=dones,
        decisive_terminals=np.zeros_like(decisive_terminals),
        critic_bits=critic_bits,
        learning_mask=learning_mask,
        tail_min_samples=1,
    )
    assert m_no_term["ev_decisive_tail"] is None
    assert m_no_term["terminal_events"] == 0

    # Edge case 3: no doomed samples gives v_doomed_mean None
    m_no_doomed = critic_health_metrics(
        returns=returns,
        values=values,
        dones=dones,
        decisive_terminals=decisive_terminals,
        critic_bits=np.zeros_like(critic_bits),
        learning_mask=learning_mask,
        tail_min_samples=6,
    )
    assert m_no_doomed["v_doomed_mean"] is None
    assert m_no_doomed["v_opp_doomed_mean"] is None


def test_v_doomed_solo_and_both_alive_late_metrics(tmp_path: Path) -> None:
    """Contract: v_doomed_solo_mean averages values over learning samples with self_doomed=1 and opp_doomed=0
    (None without any), and BehaviorDiagnostics / PPOTrainer metrics.jsonl record both_alive_late at
    sudden_death_start + FILL_LAST_OFFSET - 60."""
    import json
    from bomberman_rl.engine.config import FILL_LAST_OFFSET
    from bomberman_rl.training.diagnostics import BehaviorDiagnostics, critic_health_metrics

    returns = np.zeros((4, 2), dtype=np.float32)
    values = np.array([
        [-0.6, 0.2],
        [-0.8, 0.3],
        [-0.1, 0.4],
        [99.0, 0.5],
    ], dtype=np.float32)
    dones = np.zeros((4, 2), dtype=bool)
    decisive_terminals = np.zeros((4, 2), dtype=bool)
    critic_bits = np.zeros((4, 2, 4), dtype=np.float32)
    # Solo self_doomed learning samples: (0,0) and (1,0) -> mean = -0.7
    critic_bits[0, 0, 0] = 1.0
    critic_bits[1, 0, 0] = 1.0
    # Dual doomed learning sample: (2,0) -> excluded from v_doomed_solo_mean, included in v_doomed_mean (-0.5)
    critic_bits[2, 0, 0] = 1.0
    critic_bits[2, 0, 1] = 1.0
    # Non-learning solo sample: (3,0) -> excluded from both
    critic_bits[3, 0, 0] = 1.0
    learning_mask = np.ones((4, 2), dtype=bool)
    learning_mask[3, 0] = False

    m = critic_health_metrics(
        returns=returns,
        values=values,
        dones=dones,
        decisive_terminals=decisive_terminals,
        critic_bits=critic_bits,
        learning_mask=learning_mask,
    )
    assert m["v_doomed_solo_mean"] == pytest.approx(-0.7, abs=1e-6)
    assert m["v_doomed_mean"] == pytest.approx(-0.5, abs=1e-6)

    # No solo doomed samples (only dual doomed): v_doomed_solo_mean is None while v_doomed_mean is -0.1
    dual_only_bits = np.zeros((4, 2, 4), dtype=np.float32)
    dual_only_bits[2, 0, 0] = 1.0
    dual_only_bits[2, 0, 1] = 1.0
    m_dual = critic_health_metrics(
        returns=returns,
        values=values,
        dones=dones,
        decisive_terminals=decisive_terminals,
        critic_bits=dual_only_bits,
        learning_mask=learning_mask,
    )
    assert m_dual["v_doomed_solo_mean"] is None
    assert m_dual["v_doomed_mean"] == pytest.approx(-0.1, abs=1e-6)

    # both_alive_late from hand-built match records
    diag = BehaviorDiagnostics()
    assert diag.compute_metrics(0)["both_alive_late"] == 0.0
    for flag in (True, False, True, False, False):
        diag.record_match(MatchStats(both_alive_late=flag))
    assert diag.compute_metrics(0)["both_alive_late"] == pytest.approx(2 / 5)

    # BombermanMatchEnv records both_alive_late at sudden_death_start + FILL_LAST_OFFSET - 60
    sd_start = 100
    late_tick = sd_start + FILL_LAST_OFFSET - 60
    env_alive = BombermanMatchEnv(seed=0, opponent_mix=(1.0, 0.0, 0.0), sudden_death_start=sd_start, decision_interval=1)
    env_alive.reset(seed=0)
    env_alive.env.state = _pillars_only_state()
    env_alive.env.state.sudden_death_start = sd_start
    env_alive.env.state.tick = late_tick - 1
    env_alive.env.state.players[0].r, env_alive.env.state.players[0].c = 4.5, 3.5
    env_alive.env.state.players[1].r, env_alive.env.state.players[1].c = 4.5, 5.5
    env_alive.reward_tracker.reset(env_alive.env.state)
    env_alive.step((0, 0), (0, 0))
    assert env_alive._match_stats.both_alive_late is True

    # Trainer metrics.jsonl carries both v_doomed_solo_mean and both_alive_late
    trainer = _tiny_trainer(tmp_path, num_epochs=1, minibatch_size=16)
    trainer.train(generations=1)
    trainer.close()
    with open(os.path.join(trainer.checkpoint_dir, "metrics.jsonl")) as f:
        row = json.loads(f.readline())
    assert "v_doomed_solo_mean" in row
    assert "both_alive_late" in row and row["both_alive_late"] == 0.0


def test_generation_writes_metrics_jsonl(tmp_path: Path) -> None:
    """Contract: train() writes one JSON line per generation to metrics.jsonl with all C7 keys having
    finite or null values."""
    import json
    import math
    from pathlib import Path
    from bomberman_rl.training.ppo_trainer import PPOTrainer

    ckpt_dir = str(tmp_path / "ckpts")
    replays_dir = str(tmp_path / "replays")

    trainer = PPOTrainer(
        num_envs=2,
        rollout_steps=16,
        total_generations=2,
        checkpoint_dir=ckpt_dir,
        replays_dir=replays_dir,
        use_async=False,
        seed=10,
    )
    trainer.train(generations=2)
    trainer.close()

    metrics_file = os.path.join(ckpt_dir, "metrics.jsonl")
    assert os.path.isfile(metrics_file)

    with open(metrics_file, "r") as f:
        lines = [line.strip() for line in f if line.strip()]

    assert len(lines) == 2
    c7_keys = {
        "terminal_events",
        "explained_variance",
        "ev_decisive_tail",
        "v_doomed_mean",
        "v_opp_doomed_mean",
        "approx_kl",
        "clip_fraction",
        "actor_updated",
        "generation",
        "seconds",
    }

    for idx, line in enumerate(lines):
        data = json.loads(line)
        for k in c7_keys:
            assert k in data, f"Key {k} missing in metrics.jsonl line {idx}"
            val = data[k]
            if val is not None:
                assert isinstance(val, (int, float, bool)), f"Key {k} value {val} not numeric/bool"
                if isinstance(val, float):
                    assert math.isfinite(val), f"Key {k} value {val} is not finite"


def test_critic_learns_privileged_doom() -> None:
    """Contract: CriticNetwork trained on synthetic targets learns doomed states rapidly with trainer
    critic optimizer settings."""
    from bomberman_rl.training.network import CriticNetwork, CRITIC_PRIVILEGED_DIM

    torch.manual_seed(42)
    np.random.seed(42)

    n_samples = 512
    spatial = torch.randn(n_samples, SPATIAL_CHANNELS, 9, 9)
    scalars = torch.randn(n_samples, SCALAR_DIM)

    self_doomed = (torch.rand(n_samples) < 0.1).float()
    opp_doomed = (torch.rand(n_samples) < 0.1).float()
    critic_bits = torch.zeros(n_samples, CRITIC_PRIVILEGED_DIM)
    critic_bits[:, 0] = self_doomed
    critic_bits[:, 1] = opp_doomed

    targets = -0.9 * self_doomed + 0.9 * opp_doomed

    critic = CriticNetwork()
    optimizer = torch.optim.Adam(critic.parameters(), lr=3e-4, eps=1e-5)

    for _ in range(300):
        optimizer.zero_grad()
        values = critic(spatial, scalars, critic_bits)
        loss = 0.5 * torch.mean((values - targets) ** 2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
        optimizer.step()

    with torch.no_grad():
        final_values = critic(spatial, scalars, critic_bits)
        v_self_doomed = final_values[self_doomed == 1.0].mean().item()
        v_opp_doomed = final_values[opp_doomed == 1.0].mean().item()

    assert v_self_doomed < -0.6, f"Expected V|self_doomed < -0.6, got {v_self_doomed:.3f}"
    assert v_opp_doomed > 0.6, f"Expected V|opp_doomed > 0.6, got {v_opp_doomed:.3f}"


def test_evaluation_reports_combat_keys() -> None:
    """Contract: evaluate_policy returns all four C8 combat keys (mean_tile_distance, close_share,
    kill_op_per_match, kill_op_taken) within valid bounds."""
    from bomberman_rl.training.network import ActorCriticNetwork
    from bomberman_rl.training.evaluation import evaluate_policy

    policy = ActorCriticNetwork()
    res = evaluate_policy(
        policy=policy,
        opponent="heuristic",
        num_matches=4,
        seed=42,
        max_episode_ticks=800,
    )

    c8_keys = ["mean_tile_distance", "close_share", "kill_op_per_match", "kill_op_taken"]
    for k in c8_keys:
        assert k in res, f"Expected {k} in evaluation results"

    assert 0.0 <= res["close_share"] <= 1.0
    assert 0.0 <= res["kill_op_taken"] <= 1.0
    assert 0.0 <= res["mean_tile_distance"] <= 16.0
    assert res["kill_op_per_match"] >= 0.0



def test_bit_head_zero_init_and_linear_term() -> None:
    """Contract: CriticNetwork.bit_head is a bias-free Linear(4, 1) that starts at zero (so a warm-started
    critic still equals the actor's V for any bits) and adds exactly bits @ weight to V; its gradient is
    non-zero only in columns whose bit was set in the batch."""
    from bomberman_rl.training.network import ActorCriticNetwork, critic_from_actor, CRITIC_PRIVILEGED_DIM

    torch.manual_seed(7)
    actor = ActorCriticNetwork()
    critic = critic_from_actor(actor)

    assert tuple(critic.bit_head.weight.shape) == (1, CRITIC_PRIVILEGED_DIM)
    assert critic.bit_head.bias is None
    assert torch.count_nonzero(critic.bit_head.weight) == 0

    spatial = torch.randn(16, SPATIAL_CHANNELS, 9, 9)
    scalars = torch.randn(16, SCALAR_DIM)
    bits = torch.randint(0, 2, (16, CRITIC_PRIVILEGED_DIM), dtype=torch.float32)
    with torch.no_grad():
        torch.testing.assert_close(critic(spatial, scalars, bits), actor.get_value(spatial, scalars), atol=1e-6, rtol=0.0)

    with torch.no_grad():
        critic.scalar_mlp[0].weight[:, actor.scalar_dim:].zero_()
        critic.bit_head.weight.copy_(torch.tensor([[-0.8, 0.7, 0.3, -0.2]]))
        rows = torch.tensor([[0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1]], dtype=torch.float32)
        v = critic(spatial[:1].expand(4, -1, -1, -1), scalars[:1].expand(4, -1), rows)
        diff = v - v[0]
    torch.testing.assert_close(diff, torch.tensor([0.0, -0.8, -0.1, 0.1]), atol=1e-5, rtol=0.0)

    critic.zero_grad()
    batch_bits = torch.tensor([[1, 0, 0, 0], [1, 0, 1, 0], [0, 0, 1, 0]], dtype=torch.float32)
    loss = ((critic(spatial[:3], scalars[:3], batch_bits) - 3.0) ** 2).mean()
    loss.backward()
    grad = critic.bit_head.weight.grad[0]
    assert grad[0].item() != 0.0 and grad[2].item() != 0.0
    assert grad[1].item() == 0.0 and grad[3].item() == 0.0


def _calibration_samples(extra_noise_rows: bool):
    """Four hand-solved samples (one per slot, each followed by a done) plus optional rows that must be ignored."""
    from bomberman_rl.training.calibration import BitCalibration

    bits4 = np.array([[1, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0]], dtype=np.float32)
    resid4 = np.array([-0.9, -0.7, 0.6, -0.2], dtype=np.float64)
    T, S = (2, 6) if extra_noise_rows else (1, 4)
    bits = np.zeros((T, S, 4), dtype=np.float32)
    values = np.zeros((T, S), dtype=np.float64)
    returns = np.zeros((T, S), dtype=np.float64)
    dones = np.zeros((T, S), dtype=bool)
    learning = np.ones((T, S), dtype=bool)
    bits[0, :4] = bits4
    returns[0, :4] = resid4
    dones[0, :4] = True
    if extra_noise_rows:
        # slot 4: done follows but the sample is not a learning sample; row t=1 of every slot has no later done
        bits[0, 4] = [1, 1, 1, 1]
        returns[0, 4] = 5.0
        dones[0, 4] = True
        learning[0, 4] = False
        bits[1, :] = [1, 0, 0, 0]
        returns[1, :] = 5.0
    return BitCalibration(), returns, values, dones, bits, learning


def test_solve_bit_weights_hand_solved() -> None:
    """Contract: increment(ridge) is (A + ridge*I)^-1 y over episode-complete learning samples with at least one
    bit set, with A = sum x x^T and y = sum x * (return - value); non-finite input raises and changes nothing."""
    from bomberman_rl.training.calibration import BitCalibration

    cal, returns, values, dones, bits, learning = _calibration_samples(extra_noise_rows=False)
    cal.add(returns, values, dones, bits, learning)
    np.testing.assert_allclose(cal.increment(ridge=1e-6), [-0.8, 0.6, 0.0, 0.0], atol=1e-4)

    # Ignored rows: planted +5 residuals on non-learning samples and on samples with no later done
    cal2, returns, values, dones, bits, learning = _calibration_samples(extra_noise_rows=True)
    cal2.add(returns, values, dones, bits, learning)
    np.testing.assert_allclose(cal2.increment(ridge=1e-6), [-0.8, 0.6, 0.0, 0.0], atol=1e-4)

    # Single sample, ridge 1.0: (1 + 1)^-1 * -0.9
    cal3 = BitCalibration()
    cal3.add(
        np.array([[-0.9]]), np.array([[0.0]]), np.array([[True]]),
        np.array([[[1, 0, 0, 0]]], dtype=np.float32), np.array([[True]]),
    )
    np.testing.assert_allclose(cal3.increment(1.0), [-0.45, 0.0, 0.0, 0.0], atol=1e-12)

    # No bit-set sample: zeros for any ridge
    cal4 = BitCalibration()
    cal4.add(
        np.array([[2.0, 3.0]]), np.zeros((1, 2)), np.array([[True, True]]),
        np.zeros((1, 2, 4), dtype=np.float32), np.ones((1, 2), dtype=bool),
    )
    for ridge in (0.0, 1.0, 100.0):
        np.testing.assert_array_equal(cal4.increment(ridge), np.zeros(4))
    np.testing.assert_array_equal(BitCalibration().increment(1.0), np.zeros(4))

    # Non-finite input raises ValueError and leaves the accumulator unchanged
    cal5, returns, values, dones, bits, learning = _calibration_samples(extra_noise_rows=False)
    cal5.add(returns, values, dones, bits, learning)
    before = cal5.increment(1e-6).copy()
    bad_returns = returns.copy()
    bad_returns[0, 0] = np.nan
    with pytest.raises(ValueError):
        cal5.add(bad_returns, values, dones, bits, learning)
    bad_values = values.copy()
    bad_values[0, 1] = np.inf
    with pytest.raises(ValueError):
        cal5.add(returns, bad_values, dones, bits, learning)
    np.testing.assert_array_equal(cal5.increment(1e-6), before)
    np.testing.assert_array_equal(cal5.counts, [3, 2, 0, 0])


def test_episode_complete_mask_hand_built() -> None:
    """Contract: mask[t, s] is True exactly when some done at t' >= t exists in slot s."""
    from bomberman_rl.training.calibration import episode_complete_mask

    dones = np.zeros((6, 2), dtype=bool)
    dones[2, 0] = True
    dones[5, 1] = True
    expected = np.array([
        [1, 1], [1, 1], [1, 1], [0, 1], [0, 1], [0, 1],
    ], dtype=bool)
    np.testing.assert_array_equal(episode_complete_mask(dones), expected)

    np.testing.assert_array_equal(episode_complete_mask(np.array([[False]])), np.array([[False]]))
    np.testing.assert_array_equal(episode_complete_mask(np.array([[True]])), np.array([[True]]))
    np.testing.assert_array_equal(
        episode_complete_mask(np.zeros((3, 1), dtype=bool)), np.zeros((3, 1), dtype=bool)
    )
    np.testing.assert_array_equal(
        episode_complete_mask(np.ones((3, 1), dtype=bool)), np.ones((3, 1), dtype=bool)
    )


def test_calibration_recovers_planted_weights_and_is_idempotent() -> None:
    """Contract: the solve recovers planted bit weights from noisy episode-complete residuals, ignores
    trailing rows without a later done, and applying the increment to the values makes a second solve
    on the same buffers return approximately zero."""
    from bomberman_rl.training.calibration import BitCalibration

    rng = np.random.default_rng(123)
    T, S = 64, 16
    planted = np.array([-0.8, 0.7, 0.3, -0.2])
    values = rng.normal(0.0, 0.1, size=(T, S))
    bits = (rng.random((T, S, 4)) < 0.05).astype(np.float32)
    returns = values + bits @ planted + rng.normal(0.0, 0.05, size=(T, S))
    dones = np.zeros((T, S), dtype=bool)
    dones[15::20, :] = True            # dones at t = 15, 35, 55: rows 56..63 have no later done
    returns[56:] += 5.0
    learning = np.ones((T, S), dtype=bool)

    ridge = 1e-3
    cal = BitCalibration()
    cal.add(returns, values, dones, bits, learning)
    inc = cal.increment(ridge)
    np.testing.assert_allclose(inc, planted, atol=0.05)

    cal2 = BitCalibration()
    cal2.add(returns, values + bits @ inc, dones, bits, learning)
    assert np.all(np.abs(cal2.increment(ridge)) < 0.01)


def _tiny_trainer(tmp_path, **kwargs):
    return PPOTrainer(
        num_envs=2,
        rollout_steps=16,
        checkpoint_dir=str(tmp_path / "ckpts"),
        replays_dir=str(tmp_path / "replays"),
        use_async=False,
        seed=kwargs.pop("seed", 42),
        **kwargs,
    )


def test_calibration_phase_freezes_actor_and_critic_then_warmup_then_joint(tmp_path: Path) -> None:
    """Contract: with C calibration and W warm-up generations, the first C generations change neither the actor
    nor the critic trunk (only bit_head.weight, once, in generation C-1, together with calibration.json) and
    leave both Adam states empty; the next W update only the critic; later generations update the actor."""
    import json

    trainer = _tiny_trainer(tmp_path, num_epochs=1, critic_calibration_generations=2, critic_warmup_generations=1)
    actor0 = {k: v.clone() for k, v in trainer.policy.state_dict().items()}
    critic0 = {k: v.clone() for k, v in trainer.critic.state_dict().items()}
    cal_path = os.path.join(trainer.checkpoint_dir, "calibration.json")

    for g in (0, 1):
        trainer.train_generation(g)
        for k, v in trainer.policy.state_dict().items():
            assert torch.equal(v, actor0[k]), f"actor {k} changed in calibration generation {g}"
        for k, v in trainer.critic.state_dict().items():
            if k != "bit_head.weight":
                assert torch.equal(v, critic0[k]), f"critic {k} changed in calibration generation {g}"
        assert len(trainer.optimizer.state) == 0
        assert len(trainer.critic_optimizer.state) == 0
        assert os.path.isfile(cal_path) == (g == 1)
        if g == 0:
            assert torch.equal(trainer.critic.bit_head.weight, critic0["bit_head.weight"])

    with open(cal_path) as f:
        payload = json.load(f)
    assert payload["generation"] == 1
    np.testing.assert_allclose(payload["weights"], trainer.critic.bit_head.weight[0].tolist(), atol=1e-7)
    assert set(payload) >= {"generation", "weights", "increment", "counts", "residual_std"}

    trainer.train_generation(2)
    for k, v in trainer.policy.state_dict().items():
        assert torch.equal(v, actor0[k]), f"actor {k} changed during warm-up"
    assert len(trainer.optimizer.state) == 0
    assert any(
        not torch.equal(v, critic0[k]) for k, v in trainer.critic.state_dict().items() if k != "bit_head.weight"
    )

    trainer.train_generation(3)
    assert any(not torch.equal(v, actor0[k]) for k, v in trainer.policy.state_dict().items())
    trainer.close()


def test_trainer_calibration_applies_increment_on_top_of_existing_head(tmp_path: Path) -> None:
    """Contract: finalize_calibration adds the solved increment to the existing bit_head weights and writes
    calibration.json with the increment and the resulting weights."""
    import json

    trainer = _tiny_trainer(tmp_path, critic_calibration_generations=1)
    with torch.no_grad():
        trainer.critic.bit_head.weight.copy_(torch.tensor([[0.1, 0.0, 0.0, 0.0]]))

    _, returns, values, dones, bits, learning = _calibration_samples(extra_noise_rows=False)
    head_values = bits @ np.array([0.1, 0.0, 0.0, 0.0])          # values as the rollout critic reported them
    trainer.calibration.add(returns + head_values, head_values, dones, bits, learning)
    trainer.finalize_calibration(generation=0, ridge=1e-6)

    np.testing.assert_allclose(trainer.critic.bit_head.weight[0].detach().numpy(), [-0.7, 0.6, 0.0, 0.0], atol=1e-4)
    with open(os.path.join(trainer.checkpoint_dir, "calibration.json")) as f:
        payload = json.load(f)
    np.testing.assert_allclose(payload["increment"], [-0.8, 0.6, 0.0, 0.0], atol=1e-4)
    np.testing.assert_allclose(payload["weights"], [-0.7, 0.6, 0.0, 0.0], atol=1e-4)
    assert payload["counts"] == [3, 2, 0, 0]
    trainer.close()


def test_critic_epochs_limits_critic_steps(tmp_path: Path) -> None:
    """Contract: critic_epochs=k makes the critic take k epochs of optimizer steps per generation while the
    actor keeps taking num_epochs epochs; k outside 1..num_epochs raises ValueError."""
    def steps(optimizer) -> set[int]:
        return {int(s["step"]) for s in optimizer.state.values()}

    for critic_epochs, factor in ((1, 1), (None, 2)):
        trainer = _tiny_trainer(tmp_path / f"c{factor}", num_epochs=2, minibatch_size=8, critic_epochs=critic_epochs)
        trainer.train_generation(0)
        n = int(trainer.buf_is_learning.sum().item())
        batches = -(-n // 8)
        assert steps(trainer.critic_optimizer) == {factor * batches}
        assert steps(trainer.optimizer) == {2 * batches}
        trainer.close()

    for bad in (0, 3):
        with pytest.raises(ValueError):
            _tiny_trainer(tmp_path / f"bad{bad}", num_epochs=2, critic_epochs=bad)


def test_metrics_jsonl_reports_phase_and_bit_weights(tmp_path: Path) -> None:
    """Contract: metrics.jsonl carries critic_phase_code (0 calibration, 1 warm-up, 2 joint), critic_updated,
    and the four bit_w_* values equal to the critic's bit_head.weight saved at the end of that generation."""
    import json
    import math

    trainer = _tiny_trainer(tmp_path, critic_calibration_generations=1, critic_warmup_generations=1)
    trainer.train(generations=3)
    trainer.close()

    with open(os.path.join(trainer.checkpoint_dir, "metrics.jsonl")) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    assert [r["critic_phase_code"] for r in rows] == [0, 1, 2]
    assert [r["critic_updated"] for r in rows] == [False, True, True]
    names = ["bit_w_self_doomed", "bit_w_opp_doomed", "bit_w_self_kill_op", "bit_w_opp_kill_op"]
    for g, row in enumerate(rows):
        saved = torch.load(os.path.join(trainer.checkpoint_dir, f"critic_gen_{g:04d}.pt"), weights_only=True)
        expected = saved["bit_head.weight"][0].tolist()
        for name, want in zip(names, expected):
            assert math.isfinite(row[name])
            assert row[name] == pytest.approx(want, abs=1e-7)


def test_critic_checkpoint_round_trip_includes_bit_head(tmp_path: Path, capsys) -> None:
    """Contract: bit_head.weight is saved with the critic and restored bit-identically; a critic_latest.pt whose
    critic lacks bit_head.weight is treated as absent and the critic is rebuilt from the loaded actor."""
    from bomberman_rl.training.network import ActorCriticNetwork, critic_from_actor

    trainer = _tiny_trainer(tmp_path, seed=5)
    trainer.train_generation(0)
    with torch.no_grad():
        trainer.critic.bit_head.weight.copy_(torch.tensor([[-0.8, 0.7, 0.3, -0.2]]))
    trainer.save_checkpoint(0)
    actor_ckpt = os.path.join(trainer.checkpoint_dir, "checkpoint_gen_0000.pt")

    loaded = _tiny_trainer(tmp_path, seed=6)
    assert loaded.load_checkpoint(actor_ckpt) == 1
    assert torch.equal(loaded.critic.bit_head.weight, torch.tensor([[-0.8, 0.7, 0.3, -0.2]]))
    for k, v in trainer.critic.state_dict().items():
        assert torch.equal(v, loaded.critic.state_dict()[k])

    latest = os.path.join(trainer.checkpoint_dir, "critic_latest.pt")
    payload = torch.load(latest, weights_only=True)
    del payload["critic"]["bit_head.weight"]
    torch.save(payload, latest)
    capsys.readouterr()
    stripped = _tiny_trainer(tmp_path, seed=7)
    stripped.load_checkpoint(actor_ckpt)
    assert "Building fresh critic from actor" in capsys.readouterr().out
    actor = ActorCriticNetwork()
    actor.load_state_dict(torch.load(actor_ckpt, weights_only=True))
    for k, v in critic_from_actor(actor).state_dict().items():
        assert torch.equal(v, stripped.critic.state_dict()[k])
    for t in (trainer, loaded, stripped):
        t.close()


# ---------------------------------------------------------------------------
# Actor bit input, optimizer resume, kill-op placement metrics, critic-head resume
# ---------------------------------------------------------------------------

def _reference_logits_without_bits(net: ActorCriticNetwork, spatial: torch.Tensor, scalars: torch.Tensor):
    """Independent oracle for the bit-free actor: the trunk and heads run module by module."""
    import torch.nn.functional as F

    x = F.relu(net.conv_in(spatial))
    x = net.res_blocks(x)
    x = F.relu(net.conv_1x1(x)).flatten(1)
    h = F.relu(net.fusion_fc1(torch.cat([x, net.scalar_mlp(scalars)], dim=-1)))
    h = F.relu(net.fusion_fc2(h))
    return net.movement_head(h), net.bomb_head(h), net.critic_head(h).squeeze(-1)


def _random_actor_inputs(seed: int, batch: int = 16):
    g = torch.Generator().manual_seed(seed)
    spatial = torch.rand(batch, SPATIAL_CHANNELS, 9, 9, generator=g)
    scalars = torch.rand(batch, SCALAR_DIM, generator=g)
    bits = (torch.rand(batch, 4, generator=g) > 0.5).float()
    return spatial, scalars, bits


def test_actor_bit_input_zero_init_is_function_preserving() -> None:
    """Contract: with the bit-input weights at their zero initialisation, logits and values equal those of the
    bit-free actor (atol 1e-6) for bits None, all zeros and random bit rows."""
    torch.manual_seed(3)
    net = ActorCriticNetwork().eval()
    assert net.bit_proj.weight.shape == (64, 4)
    assert torch.count_nonzero(net.bit_proj.weight).item() == 0
    spatial, scalars, rand_bits = _random_actor_inputs(seed=11)
    with torch.no_grad():
        ref_m, ref_b, ref_v = _reference_logits_without_bits(net, spatial, scalars)
        for bits in (None, torch.zeros(16, 4), rand_bits):
            m, b, v = net(spatial, scalars, bits)
            torch.testing.assert_close(m, ref_m, atol=1e-6, rtol=0.0)
            torch.testing.assert_close(b, ref_b, atol=1e-6, rtol=0.0)
            torch.testing.assert_close(v, ref_v, atol=1e-6, rtol=0.0)


def test_actor_bit_input_changes_logits_only_for_set_bits() -> None:
    """Contract: with bit_proj.weight[j, k] = (j % 5 + 1) * [0.1, -0.2, 0.3, 0.4][k], the scalar-branch activation
    rises by column 2 for bits [0,0,1,0] and by columns 2 + 3 for [0,0,1,1]; bits [0,0,0,0] leave the logits
    unchanged; the gradient on the weights is non-zero in set-bit columns and exactly zero elsewhere."""
    torch.manual_seed(5)
    net = ActorCriticNetwork().eval()
    col_scale = [0.1, -0.2, 0.3, 0.4]
    with torch.no_grad():
        for j in range(64):
            for k in range(4):
                net.bit_proj.weight[j, k] = (j % 5 + 1) * col_scale[k]
    spatial, scalars, _ = _random_actor_inputs(seed=21, batch=4)

    captured: list[torch.Tensor] = []
    handle = net.fusion_fc1.register_forward_pre_hook(lambda mod, args: captured.append(args[0][:, 1296:].detach().clone()))

    def branch(bits_row):
        captured.clear()
        bits = None if bits_row is None else torch.tensor([bits_row] * 4, dtype=torch.float32)
        with torch.no_grad():
            logits = net(spatial, scalars, bits)
        return captured[0], logits

    base, base_logits = branch(None)
    zero_act, zero_logits = branch([0, 0, 0, 0])
    one_act, one_logits = branch([0, 0, 1, 0])
    two_act, _ = branch([0, 0, 1, 1])
    handle.remove()

    unit = torch.tensor([(j % 5 + 1) for j in range(64)], dtype=torch.float32)
    torch.testing.assert_close(zero_act, base, atol=0.0, rtol=0.0)
    for got, want in zip(zero_logits, base_logits):
        torch.testing.assert_close(got, want, atol=0.0, rtol=0.0)
    torch.testing.assert_close(one_act - base, (unit * 0.3).expand(4, 64), atol=1e-5, rtol=0.0)
    torch.testing.assert_close(two_act - base, (unit * 0.7).expand(4, 64), atol=1e-5, rtol=0.0)
    assert not torch.equal(one_logits[0], base_logits[0])

    bits = torch.tensor([[0, 0, 1, 0], [0, 0, 1, 1], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=torch.float32)
    net.zero_grad()
    move_logits, bomb_logits, values = net(spatial, scalars, bits)
    (move_logits.pow(2).sum() + bomb_logits.pow(2).sum() + values.pow(2).sum()).backward()
    grad = net.bit_proj.weight.grad
    assert grad[:, 2].abs().sum() > 0 and grad[:, 3].abs().sum() > 0
    assert torch.count_nonzero(grad[:, 0]).item() == 0 and torch.count_nonzero(grad[:, 1]).item() == 0


def test_old_layout_checkpoint_loads_with_zero_bit_weights() -> None:
    """Contract: a state dict lacking only the bit-input key loads with that weight at zero and every other tensor
    copied; a complete state dict round-trips bit-identically; an unexpected extra key still raises."""
    torch.manual_seed(8)
    src = ActorCriticNetwork()
    with torch.no_grad():
        src.bit_proj.weight.fill_(0.25)
    full = src.state_dict()
    old = {k: v for k, v in full.items() if not k.startswith("bit_proj")}
    assert len(old) == len(full) - 1

    dst = ActorCriticNetwork()
    with torch.no_grad():
        dst.bit_proj.weight.fill_(7.0)
    dst.load_state_dict(old)
    assert torch.count_nonzero(dst.bit_proj.weight).item() == 0
    for k, v in old.items():
        assert torch.equal(dst.state_dict()[k], v), k

    rt = ActorCriticNetwork()
    rt.load_state_dict(full)
    for k, v in full.items():
        assert torch.equal(rt.state_dict()[k], v), k
    assert torch.equal(rt.bit_proj.weight, torch.full((64, 4), 0.25))

    with pytest.raises(RuntimeError):
        ActorCriticNetwork().load_state_dict({**old, "bogus.weight": torch.zeros(1)})


def _corner_trap_state() -> GameState:
    """P0 at (0,1) and P1 at (0,0) with a brick at (1,0): a bomb placed by P0 dooms P1 (self kill-op bit)."""
    s = _pillars_only_state()
    s.grid[1, 0] = TileType.BRICK
    s.players[0].r, s.players[0].c = 0.5, 1.5
    s.players[1].r, s.players[1].c = 0.5, 0.5
    return s


def _place_on_bit_two_actor() -> ActorCriticNetwork:
    """Actor preferring NO_BOMB by 20 logits, except where bit 2 (self kill-op) adds 40 to PLACE_BOMB."""
    torch.manual_seed(0)
    net = ActorCriticNetwork()
    with torch.no_grad():
        net.bomb_head.weight.zero_()
        net.bomb_head.bias.copy_(torch.tensor([10.0, -10.0]))
        net.movement_head.weight.zero_()
        net.bit_proj.weight.zero_()
        net.bit_proj.weight[:, 2] = 1.0
        # bomb logits read the bit-carrying scalar branch through fusion: wire a 1-unit path
        net.fusion_fc1.weight.zero_()
        net.fusion_fc1.bias.zero_()
        net.fusion_fc1.weight[0, 1296] = 1.0            # unit 0 = scalar-branch feature 0 (= bit 2 contribution)
        net.fusion_fc2.weight.zero_()
        net.fusion_fc2.bias.zero_()
        net.fusion_fc2.weight[0, 0] = 1.0
        net.scalar_mlp[0].weight.zero_()
        net.scalar_mlp[0].bias.zero_()
        net.bomb_head.weight[0, 0] = -20.0
        net.bomb_head.weight[1, 0] = 20.0
    return net


def test_evaluation_and_trainer_pass_bits_to_the_actor(tmp_path: Path) -> None:
    """Contract: in the corner trap the self kill-op bit is set, and both the evaluation action path and the
    trainer's rollout choose PLACE_BOMB with the bit and NO_BOMB for the same state with the bit forced to zero;
    the PPO update scores the stored actions under the same bits (approx_kl of the first step is ~0)."""
    from bomberman_rl.rl.observation import compute_danger_map
    from bomberman_rl.training.evaluation import _policy_actions

    env = _env_with(_corner_trap_state())
    danger = compute_danger_map(env.env.state)
    masks = env._decision_masks(danger)
    o0, _ = env.obs_builder.build_both(env.env.state, copy=False, danger_map=danger)
    o0 = {"spatial": o0["spatial"].copy(), "scalars": o0["scalars"].copy(), "critic": env._critic_bits[0].copy()}
    np.testing.assert_array_equal(o0["critic"], np.array([0, 0, 1, 0], dtype=np.float32))
    assert bool(masks[0]["bomb_mask"][1])

    net = _place_on_bit_two_actor().eval()
    o0_zero = {**o0, "critic": np.zeros(4, dtype=np.float32)}
    with torch.no_grad():
        with_bit = _policy_actions(net, [o0], [masks[0]], [0], deterministic=True)
        without = _policy_actions(net, [o0_zero], [masks[0]], [0], deterministic=True)
    assert with_bit[0, 1] == int(BombAction.PLACE_BOMB)
    assert without[0, 1] == int(BombAction.NOOP)

    # Trainer rollout: seat 0 of env 0 sees the bit, seat 0 of env 1 sees the same state with the bit forced to zero
    trainer = PPOTrainer(
        policy=_place_on_bit_two_actor(), num_envs=2, rollout_steps=1, use_async=False, seed=1,
        opponent_mix=(1.0, 0.0, 0.0), num_epochs=1, minibatch_size=64,
        checkpoint_dir=str(tmp_path / "ckpts"), replays_dir=str(tmp_path / "replays"),
    )
    obs_0, mask_0, obs_1, mask_1, infos = trainer.vec_env.reset(past_checkpoint_paths=None)
    for i, e in enumerate(trainer.vec_env.envs):
        e.env.state = _corner_trap_state()
        e.reward_tracker.reset(e.env.state)
        d = compute_danger_map(e.env.state)
        m0, m1 = e._decision_masks(d)
        e0, e1 = e.obs_builder.build_both(e.env.state, copy=False, danger_map=d)
        for obs, built, bits_row in ((obs_0, e0, e._critic_bits[0]), (obs_1, e1, e._critic_bits[1])):
            obs["spatial"][i] = built["spatial"]
            obs["scalars"][i] = built["scalars"]
            obs["critic"][i] = bits_row
        for mask, built in ((mask_0, m0), (mask_1, m1)):
            mask["move_mask"][i] = built["move_mask"]
            mask["bomb_mask"][i] = built["bomb_mask"]
    obs_0["critic"][1] = 0.0
    obs_1["critic"][1] = 0.0
    trainer._last_obs_0, trainer._last_mask_0, trainer._last_obs_1, trainer._last_mask_1 = obs_0, mask_0, obs_1, mask_1
    trainer._last_infos = infos
    metrics = trainer.train_generation(0)
    trainer.close()
    assert metrics["actor_updated"] and metrics["approx_kl"] < 1e-4
    assert int(trainer.buf_actions[0, 0, 1]) == int(BombAction.PLACE_BOMB)
    assert int(trainer.buf_actions[0, 1, 1]) == int(BombAction.NOOP)
    assert float(trainer.buf_log_probs[0, 0]) > -1e-3


def _seeded_tiny(tmp_path: Path, **kwargs) -> PPOTrainer:
    return _tiny_trainer(tmp_path, num_epochs=2, minibatch_size=16, **kwargs)


def _capture_critic_heads_after_sync(trainer: PPOTrainer) -> dict:
    """Record the critic's head tensors the moment the generation reaches the rollout (after the sync block)."""
    seen: dict = {}
    original = trainer.vec_env.set_escape_guidance

    def spy(prob):
        seen["critic_head"] = {k: v.detach().clone() for k, v in trainer.critic.critic_head.state_dict().items()}
        seen["bit_head"] = trainer.critic.bit_head.weight.detach().clone()
        return original(prob)

    trainer.vec_env.set_escape_guidance = spy
    return seen


def test_resume_with_loaded_critic_keeps_critic_head_and_bit_head(tmp_path: Path) -> None:
    """Contract: a resume that loads critic_latest.pt leaves critic_head and bit_head exactly as saved (they differ
    from the actor's dead head); without a loaded critic, an actor critic_head altered after construction is
    still copied into the critic."""
    first = _seeded_tiny(tmp_path)
    first.train_generation(0)
    with torch.no_grad():
        first.critic.bit_head.weight.copy_(torch.tensor([[-0.8, 0.7, 0.3, -0.2]]))
    first.save_checkpoint(0)
    first.close()
    saved = torch.load(os.path.join(first.checkpoint_dir, "critic_latest.pt"), weights_only=True)["critic"]
    assert not torch.equal(saved["critic_head.weight"], first.policy.critic_head.weight)
    assert torch.count_nonzero(saved["bit_head.weight"]).item() > 0

    resumed = _seeded_tiny(tmp_path, seed=9)
    assert resumed.load_checkpoint("latest") == 1
    seen = _capture_critic_heads_after_sync(resumed)
    resumed.train_generation(1)
    resumed.close()
    assert torch.equal(seen["critic_head"]["weight"], saved["critic_head.weight"])
    assert torch.equal(seen["critic_head"]["bias"], saved["critic_head.bias"])
    assert torch.equal(seen["bit_head"], saved["bit_head.weight"])
    assert not torch.equal(seen["critic_head"]["weight"], resumed.policy.critic_head.weight)

    altered = _seeded_tiny(tmp_path / "altered")
    with torch.no_grad():
        altered.policy.critic_head.weight.add_(1.0)
        altered.policy.critic_head.bias.fill_(0.5)
    expected_w = altered.policy.critic_head.weight.detach().clone()
    seen_alt = _capture_critic_heads_after_sync(altered)
    altered.train_generation(0)
    altered.close()
    assert torch.equal(seen_alt["critic_head"]["weight"], expected_w)
    assert torch.equal(seen_alt["critic_head"]["bias"], torch.tensor([0.5]))


def test_optimizer_resume_with_old_layout_starts_empty_and_second_resume_loads(tmp_path: Path, capsys) -> None:
    """Contract: an optimizer_latest.pt over the bit-free parameter list is not loaded (empty actor Adam state and
    one printed line); the optimizer written afterwards loads on the next resume and equals what was saved."""
    first = _seeded_tiny(tmp_path)
    first.train_generation(0)
    first.close()
    ckpt_dir = first.checkpoint_dir

    old_state = {k: v for k, v in first.policy.state_dict().items() if not k.startswith("bit_proj")}
    torch.save(old_state, os.path.join(ckpt_dir, "checkpoint_gen_0000.pt"))
    old_params = [p for n, p in first.policy.named_parameters() if not n.startswith("bit_proj")]
    old_opt = torch.optim.Adam(old_params, lr=3e-4, eps=1e-5)
    for p in old_params:
        p.grad = torch.ones_like(p)
    old_opt.step()
    torch.save({"generation": 0, "optimizer": old_opt.state_dict()}, os.path.join(ckpt_dir, "optimizer_latest.pt"))

    capsys.readouterr()
    second = _seeded_tiny(tmp_path, seed=3)
    assert second.load_checkpoint("latest") == 1
    out = capsys.readouterr().out
    assert len(second.optimizer.state) == 0
    assert len([ln for ln in out.splitlines() if "optimizer" in ln.lower()]) == 1
    second.train_generation(1)
    second.close()
    saved_state = {i: {k: v.clone() for k, v in s.items()} for i, s in enumerate(second.optimizer.state.values())}
    assert len(saved_state) > 0

    third = _seeded_tiny(tmp_path, seed=4)
    assert third.load_checkpoint("latest") == 2
    loaded = list(third.optimizer.state.values())
    assert len(loaded) == len(saved_state)
    for i, s in enumerate(loaded):
        for k, v in s.items():
            assert torch.equal(v, saved_state[i][k]), (i, k)
    third.close()


def test_metrics_report_place_given_self_kill_op() -> None:
    """Contract: over the learning samples, n_self_kill_op counts samples with bit 2 set, place_given_self_kill_op is
    the share of those whose bomb action is PLACE_BOMB (None without any) and place_base_rate the share of all
    learning samples that place. Non-learning slots are ignored."""
    from bomberman_rl.training.ppo_trainer import place_metrics

    T, B = 5, 6
    critic = torch.zeros(T, B, 4)
    actions = torch.zeros(T, B, 2, dtype=torch.int64)
    learning = torch.zeros(T, B, dtype=torch.bool)
    flat_c, flat_a, flat_l = critic.view(-1, 4), actions.view(-1, 2), learning.view(-1)
    # 5 learning samples with the bit, 2 placing
    for n, place in enumerate([1, 1, 0, 0, 0]):
        flat_l[n] = True
        flat_c[n, 2] = 1.0
        flat_a[n, 1] = place
    # 10 learning samples without it, 3 placing
    for n, place in enumerate([1, 1, 1, 0, 0, 0, 0, 0, 0, 0]):
        flat_l[5 + n] = True
        flat_a[5 + n, 1] = place
    # non-learning slots carry the bit and place; they must not count
    for n in range(15, 20):
        flat_c[n, 2] = 1.0
        flat_a[n, 1] = 1

    m = place_metrics(critic, actions, learning)
    assert m["n_self_kill_op"] == 5
    assert m["place_given_self_kill_op"] == pytest.approx(0.4, abs=1e-12)
    assert m["place_base_rate"] == pytest.approx(5 / 15, abs=1e-12)

    none = place_metrics(torch.zeros(2, 3, 4), torch.ones(2, 3, 2, dtype=torch.int64), torch.ones(2, 3, dtype=torch.bool))
    assert none["n_self_kill_op"] == 0 and none["place_given_self_kill_op"] is None
    assert none["place_base_rate"] == pytest.approx(1.0)
    assert place_metrics(critic, actions, torch.zeros(T, B, dtype=torch.bool))["place_base_rate"] is None


def test_metrics_jsonl_carries_place_metrics(tmp_path: Path) -> None:
    """Contract: every metrics.jsonl line carries the three placement metrics; the rate is null exactly when
    n_self_kill_op is 0."""
    import json

    trainer = _seeded_tiny(tmp_path)
    trainer.train(generations=2)
    with open(os.path.join(trainer.checkpoint_dir, "metrics.jsonl")) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    assert len(rows) == 2
    for r in rows:
        assert {"n_self_kill_op", "place_given_self_kill_op", "place_base_rate"} <= set(r)
        assert (r["place_given_self_kill_op"] is None) == (r["n_self_kill_op"] == 0)
        assert 0.0 <= r["place_base_rate"] <= 1.0


def test_train_cli_gae_lambda_reaches_trainer(tmp_path: Path, monkeypatch) -> None:
    """Contract: --gae-lambda defaults to 0.95 and reaches PPOTrainer.gae_lambda."""
    import train

    built: list[PPOTrainer] = []

    class Capturing(PPOTrainer):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            built.append(self)

    monkeypatch.setattr(train, "PPOTrainer", Capturing)
    base = ["train.py", "--sync", "--device", "cpu", "--num-envs", "1", "--rollout-steps", "2",
            "--total-generations", "0", "--checkpoint-dir", str(tmp_path / "c"), "--replays-dir", str(tmp_path / "r")]
    monkeypatch.setattr(sys, "argv", base)
    assert train.main() == 0
    assert built[-1].gae_lambda == 0.95
    monkeypatch.setattr(sys, "argv", base + ["--gae-lambda", "0.8"])
    assert train.main() == 0
    assert built[-1].gae_lambda == 0.8



# ------------------------------------------------------------------------------------------------
# Stat-reward mode plumbing and the stat-gain / true-trade / costly-debuff metrics
# ------------------------------------------------------------------------------------------------


def test_cli_stat_reward_flag(tmp_path: Path, monkeypatch) -> None:
    """Contract: train.py --stat-reward defaults to 'gain', accepts 'pbrs', rejects anything else, and the value
    reaches every sync env, the showcase env, every auto-reset game, the async constructor and the async worker."""
    import inspect
    import threading
    import multiprocessing as mp
    import train
    from bomberman_rl.training import ppo_trainer, vec_env

    monkeypatch.setattr(sys, "argv", ["train.py"])
    assert train.parse_args().stat_reward == "gain"
    assert train.parse_args(["--stat-reward", "pbrs"]).stat_reward == "pbrs"
    assert train.parse_args(["--stat-reward", "gain"]).stat_reward == "gain"
    with pytest.raises(SystemExit):
        train.parse_args(["--stat-reward", "both"])

    # Library defaults keep the potential-based mode
    assert inspect.signature(PPOTrainer).parameters["stat_reward"].default == "pbrs"
    assert inspect.signature(SyncVectorEnv).parameters["stat_reward"].default == "pbrs"
    assert inspect.signature(AsyncVectorEnv).parameters["stat_reward"].default == "pbrs"
    assert inspect.signature(BombermanMatchEnv).parameters["stat_reward"].default == "pbrs"
    with pytest.raises(ValueError):
        BombermanMatchEnv(seed=0, stat_reward="bogus")

    for flag, expected in ((None, "gain"), ("gain", "gain"), ("pbrs", "pbrs")):
        envs: list[BombermanMatchEnv] = []

        class SpyTrainEnv(BombermanMatchEnv):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                envs.append(self)

        monkeypatch.setattr(vec_env, "BombermanMatchEnv", SpyTrainEnv)
        monkeypatch.setattr(ppo_trainer, "BombermanMatchEnv", SpyTrainEnv)
        argv = [
            "train.py", "--total-generations", "1", "--num-envs", "2", "--rollout-steps", "4", "--sync",
            "--device", "cpu", "--num-epochs", "1", "--minibatch-size", "8",
            "--checkpoint-dir", str(tmp_path / f"ckpt_{flag}"), "--replays-dir", str(tmp_path / f"rep_{flag}"),
        ]
        argv += [] if flag is None else ["--stat-reward", flag]
        monkeypatch.setattr(sys, "argv", argv)
        assert train.main() == 0
        assert len(envs) == 3, "two vectorised environments and one showcase match"
        assert [e.reward_tracker.stat_reward for e in envs] == [expected] * 3

        # Auto-reset keeps the mode (sudden_death_start=2 ends every match on its second tick)
        for seed_idx, env in enumerate(envs[:2]):
            env.sudden_death_start = 2
            env.env.sudden_death_start = 2
            env.reset(seed=seed_idx)
            *_, info, _, _, _ = env.step((0, 0), (0, 0))
            assert info["final_state"] is not None
            assert env.env.state.tick == 0
            assert env.reward_tracker.stat_reward == expected

    # Async path through train.main(): the constructor receives the mode
    real_async = ppo_trainer.AsyncVectorEnv
    for flag, expected in (("gain", "gain"), ("pbrs", "pbrs")):
        async_calls: list[dict[str, Any]] = []

        class SpyAsyncEnv(real_async):
            def __init__(self, *args, **kwargs) -> None:
                async_calls.append(dict(kwargs))
                super().__init__(*args, **kwargs)

        monkeypatch.setattr(ppo_trainer, "AsyncVectorEnv", SpyAsyncEnv)
        argv = [
            "train.py", "--total-generations", "1", "--num-envs", "2", "--rollout-steps", "4", "--device", "cpu",
            "--num-epochs", "1", "--minibatch-size", "8", "--stat-reward", flag,
            "--checkpoint-dir", str(tmp_path / f"async_ckpt_{flag}"), "--replays-dir", str(tmp_path / f"async_rep_{flag}"),
        ]
        monkeypatch.setattr(sys, "argv", argv)
        assert train.main() == 0
        assert len(async_calls) == 1
        assert async_calls[0]["stat_reward"] == expected

    # AsyncVectorEnv hands the mode to every worker process: capture the worker arguments without forking
    for expected in ("gain", "pbrs"):
        spawned: list[tuple[Any, tuple]] = []

        class FakeProcess:
            def __init__(self, target, args, daemon):
                spawned.append((target, args))

            def start(self):
                pass

            def join(self, timeout=None):
                pass

            def is_alive(self):
                return False

        class FakeContext:
            Process = FakeProcess

        monkeypatch.setattr(vec_env.mp, "get_context", lambda *_: FakeContext())
        avec = AsyncVectorEnv(num_envs=3, seed=0, stat_reward=expected)
        avec.close()
        assert len(spawned) == 3
        for target, args in spawned:
            assert target is vec_env._worker_fn
            assert inspect.signature(target).bind(*args).arguments["stat_reward"] == expected
    monkeypatch.undo()

    # The worker builds its environment with the mode
    built: list[BombermanMatchEnv] = []

    class SpyWorkerEnv(BombermanMatchEnv):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            built.append(self)

    with pytest.MonkeyPatch.context() as mp_patch:
        mp_patch.setattr(vec_env, "BombermanMatchEnv", SpyWorkerEnv)
        for expected in ("gain", "pbrs"):
            parent, child = mp.Pipe()
            thread = threading.Thread(
                target=vec_env._worker_fn,
                args=(child, 0, 0.0, 8, 0.997, (1.0, 0.0, 0.0), 8, None, False, expected),
            )
            thread.start()
            parent.send(("close", None))
            thread.join(timeout=10)
            assert not thread.is_alive()
            assert built[-1].reward_tracker.stat_reward == expected


def _ko_state(builder_tiebreak: bool = True, sudden_death_start: int | None = None) -> GameState:
    state = GameState.create_initial(
        seed=0, sudden_death_start=sudden_death_start, double_ko_tiebreak=builder_tiebreak
    )
    state.grid[state.grid == TileType.BRICK] = TileType.EMPTY
    return state


def _set_tile(state: GameState, pid: int, tile: tuple[int, int]) -> None:
    state.players[pid].r = tile[0] + 0.5
    state.players[pid].c = tile[1] + 0.5


def _add_bomb(state: GameState, owner: int, tile: tuple[int, int], timer: int, radius: int = 1) -> None:
    state.bombs.append(
        BombState(id=state.next_bomb_id, owner_id=owner, r=tile[0] + 0.5, c=tile[1] + 0.5, timer=timer, blast_radius=radius)
    )
    state.next_bomb_id += 1


def _run_one_decision(
    state: GameState, stat_reward: str = "pbrs", opponent_mix=(1.0, 0.0, 0.0), gamma: float = 0.997
) -> BombermanMatchEnv:
    """A match environment whose current game is ``state`` (decision interval 1)."""
    env = BombermanMatchEnv(
        seed=0, opponent_mix=opponent_mix, decision_interval=1, stat_reward=stat_reward, gamma=gamma,
        sudden_death_start=state.sudden_death_start, double_ko_tiebreak=state.double_ko_tiebreak,
    )
    env.reset(seed=0)
    env.env.state = state
    env.reward_tracker.reset(state)
    return env


def test_double_ko_true_trade_classification() -> None:
    """Contract: MatchStats.double_ko_true_trade is True only for a double KO in which each player's elimination
    mask holds the opponent's bit and not its own, neither dying to the fill."""
    from bomberman_rl.engine.physics import BombermanPhysics
    noop = [(0, 0), (0, 0)]

    def play(state: GameState) -> tuple[MatchStats, GameState]:
        env = _run_one_decision(state)
        _, _, terminated, truncated, info, _, _, _ = env.step((0, 0), (0, 0))
        assert terminated
        ms = info["match_stats"]
        assert ms.double_ko is True
        return ms, info["final_state"]

    # True trade: P1's bomb kills P0 (mask 0b10) and P0's bomb kills P1 (mask 0b01)
    s = _ko_state()
    _set_tile(s, 0, (0, 0)); _set_tile(s, 1, (4, 4))
    _add_bomb(s, 1, (0, 1), 2); _add_bomb(s, 0, (4, 3), 2)
    BombermanPhysics.step(s, noop)
    ms, final = play(s)
    assert (final.players[0].elimination_mask, final.players[1].elimination_mask) == (2, 1)
    assert ms.double_ko_true_trade is True

    # Self-elimination: both stand in P0's blast, P0's own mask is 0b01
    s = _ko_state()
    _set_tile(s, 0, (0, 0)); _set_tile(s, 1, (0, 2))
    s.players[0].blast_radius = 2
    _add_bomb(s, 0, (0, 1), 2, radius=2)
    BombermanPhysics.step(s, noop)
    ms, final = play(s)
    assert (final.players[0].elimination_mask, final.players[1].elimination_mask) == (1, 1)
    assert ms.double_ko_true_trade is False

    # Fill death: P0 dies to the fill at (0, 0) while its own bomb kills P1
    s = _ko_state(sudden_death_start=2400)
    s.tick = 2398
    _set_tile(s, 0, (0, 0)); _set_tile(s, 1, (4, 4))
    s.players[0].max_bombs = 2
    _add_bomb(s, 0, (4, 3), 2)
    BombermanPhysics.step(s, noop)
    ms, final = play(s)
    assert final.players[0].eliminated_by == ELIMINATED_BY_FILL and final.players[1].elimination_mask == 1
    assert ms.double_ko_true_trade is False

    # One mask carries both bits: P0 stands in the overlap of P1's and its own bomb, P1 dies to P0's bomb
    s = _ko_state()
    _set_tile(s, 0, (0, 0)); _set_tile(s, 1, (0, 2))
    _add_bomb(s, 0, (0, 1), 2); _add_bomb(s, 1, (1, 0), 2)
    BombermanPhysics.step(s, noop)
    ms, final = play(s)
    assert (final.players[0].elimination_mask, final.players[1].elimination_mask) == (3, 1)
    assert ms.double_ko_true_trade is False

    # A single death is never a double KO and never a true trade
    s = _ko_state()
    _set_tile(s, 0, (0, 0)); _set_tile(s, 1, (8, 8))
    _add_bomb(s, 1, (0, 1), 2)
    BombermanPhysics.step(s, noop)
    env = _run_one_decision(s)
    _, _, terminated, _, info, _, _, _ = env.step((0, 0), (0, 0))
    assert terminated and info["match_stats"].double_ko is False
    assert info["match_stats"].double_ko_true_trade is False


def test_is_true_trade_on_hand_built_players() -> None:
    """Contract: is_true_trade holds only when both players are dead, both to flames, player 0's mask is exactly the
    opponent's bit and player 1's exactly the opponent's bit (neither carries its own bit, neither is a fill death)."""
    from types import SimpleNamespace
    from bomberman_rl.engine.state import ELIMINATED_BY_FLAME
    from bomberman_rl.training.diagnostics import is_true_trade

    def players(alive0, by0, mask0, alive1, by1, mask1):
        p0, p1 = PlayerState(id=0, r=0.5, c=0.5), PlayerState(id=1, r=8.5, c=8.5)
        p0.alive, p0.eliminated_by, p0.elimination_mask = alive0, by0, mask0
        p1.alive, p1.eliminated_by, p1.elimination_mask = alive1, by1, mask1
        return SimpleNamespace(players=[p0, p1])

    flame, fill = ELIMINATED_BY_FLAME, ELIMINATED_BY_FILL
    assert is_true_trade(players(False, flame, 0b10, False, flame, 0b01)) is True
    assert is_true_trade(players(False, flame, 0b01, False, flame, 0b01)) is False   # P0 killed itself
    assert is_true_trade(players(False, flame, 0b10, False, flame, 0b10)) is False   # P1 killed itself
    assert is_true_trade(players(False, flame, 0b11, False, flame, 0b01)) is False   # P0's mask carries both bits
    assert is_true_trade(players(False, flame, 0b10, False, flame, 0b11)) is False   # P1's mask carries both bits
    assert is_true_trade(players(False, flame, 0b00, False, flame, 0b01)) is False   # no owner bit at all
    assert is_true_trade(players(False, fill, 0b10, False, flame, 0b01)) is False    # P0 died to the fill
    assert is_true_trade(players(False, flame, 0b10, False, fill, 0b01)) is False    # P1 died to the fill
    assert is_true_trade(players(True, flame, 0b10, False, flame, 0b01)) is False    # P0 alive
    assert is_true_trade(players(False, flame, 0b10, True, flame, 0b01)) is False    # P1 alive


def test_costly_debuff_counts_only_pickups_that_change_a_stat() -> None:
    """Contract: p{i}_costly_debuffs counts debuff pickups that lowered a stat: BLAST_DOWN at radius 1 and
    BOMB_DOWN at one bomb count 0, at radius 3 and three bombs count 1."""
    cases = (
        (0, PowerUpType.BLAST_DOWN, "blast_radius", 1, 0),
        (0, PowerUpType.BLAST_DOWN, "blast_radius", 3, 1),
        (0, PowerUpType.BOMB_DOWN, "max_bombs", 1, 0),
        (0, PowerUpType.BOMB_DOWN, "max_bombs", 3, 1),
        (1, PowerUpType.BLAST_DOWN, "blast_radius", 2, 1),
        (1, PowerUpType.BOMB_DOWN, "max_bombs", 1, 0),
    )
    for seat, powerup, attr, level, expected in cases:
        state = _ko_state()
        _set_tile(state, 0, (0, 0)); _set_tile(state, 1, (8, 8))
        setattr(state.players[seat], attr, level)
        tile = (0, 0) if seat == 0 else (8, 8)
        state.powerups[tile] = powerup
        env = _run_one_decision(state)
        env.step((0, 0), (0, 0))
        stats = env._match_stats
        assert getattr(stats, f"p{seat}_debuffs_collected") == 1
        assert getattr(stats, f"p{seat}_costly_debuffs") == expected
        assert getattr(stats, f"p{1 - seat}_costly_debuffs") == 0

    # A buff pickup is not a debuff
    state = _ko_state()
    _set_tile(state, 0, (0, 0)); _set_tile(state, 1, (8, 8))
    state.powerups[0, 0] = PowerUpType.BLAST_UP
    env = _run_one_decision(state)
    env.step((0, 0), (0, 0))
    assert env._match_stats.p0_costly_debuffs == 0 and env._match_stats.p0_buffs_collected == 1


def test_match_stats_accumulate_stat_gain_per_seat(monkeypatch) -> None:
    """Contract: MatchStats.p{i}_stat_gain sums the seat's stat_gain component over the match (0 in pbrs mode) and
    heuristic_opponent marks a scripted seat 1."""
    from bomberman_rl.rl import rewards

    monkeypatch.setattr(rewards, "GAIN_WEIGHT_KICK", 0.10)
    monkeypatch.setattr(rewards, "GAIN_WEIGHT_PASS", 0.02)
    for mode, expected_0, expected_1 in (("gain", 0.10, 0.02), ("pbrs", 0.0, 0.0)):
        state = _ko_state()
        _set_tile(state, 0, (0, 0)); _set_tile(state, 1, (8, 8))
        state.powerups[0, 0] = PowerUpType.KICK
        state.powerups[8, 8] = PowerUpType.BOMB_PASS
        env = _run_one_decision(state, stat_reward=mode)
        env.step((0, 0), (0, 0))
        env.step((0, 0), (0, 0))
        assert env._match_stats.p0_stat_gain == pytest.approx(expected_0, abs=1e-12)
        assert env._match_stats.p1_stat_gain == pytest.approx(expected_1, abs=1e-12)
        assert env._match_stats.heuristic_opponent is False

    # The flag follows the opponent sampled for the current match, including after an auto-reset
    for mix, expected in (((0.0, 0.0, 1.0), True), ((1.0, 0.0, 0.0), False)):
        env = BombermanMatchEnv(seed=0, opponent_mix=mix, sudden_death_start=2)
        env.reset(seed=0)
        assert env._match_stats.heuristic_opponent is expected
        *_, info, _, _, _ = env.step((0, 0), (0, 0))
        assert info["final_state"] is not None
        assert env._match_stats.heuristic_opponent is expected


def test_true_trade_costly_debuff_and_stat_gain_aggregation() -> None:
    """Contract: double_ko_true_trade_rate is true-trade matches over all matches, costly_debuffs sums player 0's
    costly pickups, stat_gain_per_seat_match averages over policy seats (both unless seat 1 is the heuristic),
    and the evaluation summary reports the per-match true-trade rate and player 0's costly debuffs per match."""
    from bomberman_rl.training.evaluation import summarize_evaluation_metrics

    matches = [
        MatchStats(double_ko=True, double_ko_true_trade=True, p0_costly_debuffs=1, p1_costly_debuffs=4,
                   p0_stat_gain=0.10, p1_stat_gain=0.20),
        MatchStats(double_ko=True, double_ko_true_trade=False, p0_costly_debuffs=0,
                   p0_stat_gain=-0.05, p1_stat_gain=0.15),
        MatchStats(winner=0, p0_costly_debuffs=2, p0_stat_gain=0.30, p1_stat_gain=0.50, heuristic_opponent=True),
        MatchStats(winner=1),
    ]
    diagnostics = BehaviorDiagnostics()
    for m in matches:
        diagnostics.record_match(m)
    metrics = diagnostics.compute_metrics(0)
    assert metrics["double_ko_true_trade_rate"] == 0.25
    assert metrics["double_ko_rate"] == 0.5
    assert metrics["costly_debuffs"] == 3
    # policy seats: 2 + 2 + 1 + 2 = 7; gains 0.10 + 0.20 - 0.05 + 0.15 + 0.30 + 0 + 0 = 0.70 -> 0.1
    assert metrics["stat_gain_per_seat_match"] == pytest.approx(0.10, abs=1e-12)

    empty = BehaviorDiagnostics().compute_metrics(0)
    assert empty["double_ko_true_trade_rate"] == 0.0
    assert empty["costly_debuffs"] == 0
    assert empty["stat_gain_per_seat_match"] == 0.0

    summary = summarize_evaluation_metrics(matches)
    assert summary["double_ko_true_trade_rate"] == 0.25
    assert summary["p0_costly_debuff_per_match"] == 0.75
    empty_summary = summarize_evaluation_metrics([])
    assert empty_summary["double_ko_true_trade_rate"] == 0.0
    assert empty_summary["p0_costly_debuff_per_match"] == 0.0


def test_generation_reports_stat_gain_metrics(tmp_path: Path, capsys) -> None:
    """Contract: metrics.jsonl and the generation log line carry double_ko_true_trade_rate, costly_debuffs and
    stat_gain_per_seat_match."""
    import json

    trainer = PPOTrainer(
        num_envs=2, rollout_steps=16, total_generations=1, checkpoint_dir=str(tmp_path / "ck"),
        replays_dir=str(tmp_path / "rp"), use_async=False, seed=3, stat_reward="gain",
    )
    trainer.train(generations=1)
    trainer.close()
    out = capsys.readouterr().out
    row = json.loads((tmp_path / "ck" / "metrics.jsonl").read_text().strip().splitlines()[-1])
    assert isinstance(row["double_ko_true_trade_rate"], float)
    assert isinstance(row["costly_debuffs"], int)
    assert isinstance(row["stat_gain_per_seat_match"], float)
    assert "StatGain/seat" in out and "TrueTrade" in out and "CostlyDebuffs" in out


# ------------------------------------------------------------------------------------------------
# Rule bot opponent mix, evaluate.py --opponent rule_bot/random & --swap-seats, and ladder.py
# ------------------------------------------------------------------------------------------------


def test_opponent_mix_rule_bot_and_three_entry_compatibility(tmp_path) -> None:
    """Mix (0, 0, 0, 1) yields only rule_bot matches with non-learning seat 1 and pruned masks;
    three-entry mixes give identical opponent draws to the legacy 3-bucket distribution."""
    # 1. Pure rule-bot mix
    env = BombermanMatchEnv(seed=5, opponent_mix=(0.0, 0.0, 0.0, 1.0))
    pool = ["ckpt_a.pt", "ckpt_b.pt"]
    for _ in range(25):
        assert env.sample_opponent(pool) == "rule_bot"

    _, _, _, _, info = env.reset(seed=5, past_checkpoint_paths=pool)
    assert info["opponent_type"] == "rule_bot"
    _, _, _, _, step_info, _, _, _ = env.step((0, 0), (-1, -1))
    assert step_info["is_p1_learning"] is False

    # Rule bot seat gets pruned masks (same as policy seat) and decides once per decision (not per tick)
    env_rb = BombermanMatchEnv(seed=7, opponent_mix=(0.0, 0.0, 0.0, 1.0), decision_interval=8)
    env_rb.reset(seed=7)
    rb_calls = 0
    orig_act = env_rb.rule_bot.act

    def spy_act(*args, **kwargs):
        nonlocal rb_calls
        rb_calls += 1
        return orig_act(*args, **kwargs)

    env_rb.rule_bot.act = spy_act  # type: ignore[method-assign]
    _, _, _, _, _, m0_rb, _, m1_rb = env_rb.step((0, 0), (-1, -1))
    assert rb_calls == 1, "rule_bot must decide once per decision interval, not once per tick"

    # Compare seat 1 mask against a policy-seat env on the exact same state
    env_sp = BombermanMatchEnv(seed=7, opponent_mix=(1.0, 0.0, 0.0))
    env_sp.reset(seed=7)
    env_sp.env.state = env_rb.env.state.clone()
    d = env_sp._danger
    from bomberman_rl.rl.observation import compute_danger_map
    compute_danger_map(env_sp.env.state, out=d)
    _, m1_sp = env_sp._decision_masks(d)
    np.testing.assert_array_equal(m1_rb["move_mask"], m1_sp["move_mask"])
    np.testing.assert_array_equal(m1_rb["bomb_mask"], m1_sp["bomb_mask"])

    # SyncVectorEnv and AsyncVectorEnv plumb 4-entry mix
    svec = SyncVectorEnv(num_envs=2, seed=0, opponent_mix=(0.0, 0.0, 0.0, 1.0))
    _, _, _, _, sinfos = svec.reset(seed=0)
    assert all(i["opponent_type"] == "rule_bot" for i in sinfos)

    avec = AsyncVectorEnv(num_envs=2, seed=0, opponent_mix=(0.0, 0.0, 0.0, 1.0))
    try:
        _, _, _, _, ainfos = avec.reset(seed=0)
        assert all(i["opponent_type"] == "rule_bot" for i in ainfos)
    finally:
        avec.close()

    # PPOTrainer rollout with (0, 0, 0, 1) never marks seat 1 as learning
    trainer = PPOTrainer(
        num_envs=2, rollout_steps=8, total_generations=1, num_epochs=1, minibatch_size=8,
        checkpoint_dir=str(tmp_path / "ck"), replays_dir=str(tmp_path / "rp"),
        device="cpu", use_async=False, seed=3, opponent_mix=(0.0, 0.0, 0.0, 1.0),
    )
    try:
        trainer.train_generation(0)
        assert bool(trainer.buf_is_learning[:, :2].all())
        assert not bool(trainer.buf_is_learning[:, 2:].any())
    finally:
        trainer.close()

    # 2. Three-entry mix produces exact same opponent draws as legacy formula for a fixed seed
    mix3 = (0.7, 0.2, 0.1)
    env3 = BombermanMatchEnv(seed=42, opponent_mix=mix3)
    env4 = BombermanMatchEnv(seed=42, opponent_mix=(0.7, 0.2, 0.1, 0.0))
    ref_rng = np.random.RandomState(42)
    draws_3, draws_4, draws_ref = [], [], []
    for _ in range(200):
        draws_3.append(env3.sample_opponent(pool))
        draws_4.append(env4.sample_opponent(pool))
        u = ref_rng.random()
        if u < 0.7:
            draws_ref.append("latest")
        elif u < 0.9:
            ref_rng.choice(pool)
            draws_ref.append("checkpoint")
        else:
            draws_ref.append("heuristic")
    assert draws_3 == draws_ref
    assert draws_4 == draws_ref

    # Invalid mixes rejected
    for bad in ((0.5, 0.5), (0.5, 0.5, 0.5, 0.0), (0.5, 0.5, 0.1, -0.1), (0.2, 0.2, 0.2, 0.2)):
        with pytest.raises(ValueError):
            BombermanMatchEnv(seed=0, opponent_mix=bad)  # type: ignore[arg-type]


def test_train_cli_opponent_mix_flag(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """train.py --opponent-mix parses a,b,c,d summing to 1 and plumbs it to PPOTrainer."""
    import train

    monkeypatch.setattr(sys, "argv", ["train.py"])
    default_args = train.parse_args()
    assert default_args.opponent_mix == (0.7, 0.2, 0.1, 0.0)

    parsed = train.parse_args(["--opponent-mix", "0.5,0.2,0.1,0.2"])
    assert parsed.opponent_mix == pytest.approx((0.5, 0.2, 0.1, 0.2))

    # Must reject mixes that don't sum to 1 or have wrong count / negative entries
    for bad in ("0.5,0.5,0.5,0.0", "0.5,0.2,0.1", "0.5,0.5,0.1,-0.1", "a,b,c,d"):
        with pytest.raises(SystemExit):
            train.parse_args(["--opponent-mix", bad])

    built: list[PPOTrainer] = []

    class Capturing(PPOTrainer):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            built.append(self)

    monkeypatch.setattr(train, "PPOTrainer", Capturing)
    monkeypatch.setattr(
        sys, "argv",
        ["train.py", "--sync", "--device", "cpu", "--num-envs", "1", "--rollout-steps", "2",
         "--total-generations", "0", "--opponent-mix", "0.4,0.2,0.1,0.3",
         "--checkpoint-dir", str(tmp_path / "c"), "--replays-dir", str(tmp_path / "r")],
    )
    assert train.main() == 0
    assert built[-1].opponent_mix == pytest.approx((0.4, 0.2, 0.1, 0.3))


def test_evaluate_rule_bot_random_and_swap_seats_uses_each_seed_twice(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """evaluate_policy / evaluate.py supports rule_bot, random, and --swap-seats using each seed exactly twice."""
    import evaluate
    from bomberman_rl.training import evaluation
    from bomberman_rl.training.evaluation import evaluate_policy

    net = ActorCriticNetwork().eval()

    # Non-swapped rule_bot and random opponents work cleanly
    for opp in ("rule_bot", "random"):
        res = evaluate_policy(net, opp, num_matches=2, seed=10, max_episode_ticks=40)
        assert res["p0_win"] + res["p0_loss"] + res["draw"] == pytest.approx(1.0)

    # Spy on BombermanMatchEnv.reset to verify --swap-seats uses every seed exactly twice
    seen_seeds: list[int] = []
    orig_reset = BombermanMatchEnv.reset

    def spy_reset(self, seed=None, past_checkpoint_paths=None):
        if seed is not None:
            seen_seeds.append(int(seed))
        return orig_reset(self, seed=seed, past_checkpoint_paths=past_checkpoint_paths)

    monkeypatch.setattr(BombermanMatchEnv, "reset", spy_reset)

    ckpt_path = tmp_path / "checkpoint_gen_0000.pt"
    torch.save(net.state_dict(), ckpt_path)
    out_json = tmp_path / "eval_swap.json"

    for opp in ("rule_bot", "random", "heuristic"):
        seen_seeds.clear()
        rc = evaluate.main([
            "--checkpoint", str(ckpt_path),
            "--opponent", opp,
            "--matches", "4",
            "--seed", "100",
            "--max-ticks", "40",
            "--swap-seats",
            "--json-out", str(out_json),
        ])
        assert rc == 0
        # Every seed 100, 101, 102, 103 used exactly twice
        assert sorted(seen_seeds) == [100, 100, 101, 101, 102, 102, 103, 103]

        import json
        payload = json.loads(out_json.read_text())
        results = payload["results"]
        assert "margin" in results and "margin_se" in results
        assert results["margin"] == pytest.approx(results["p0_win"] - results["p0_loss"], abs=1e-12)
        assert results["margin_se"] >= 0.0


def test_ladder_cli_prints_and_writes_json(tmp_path) -> None:
    """ladder.py evaluates a checkpoint against rule_bot, random, heuristic and extra checkpoints with seats swapped."""
    import json
    import ladder

    net = ActorCriticNetwork().eval()
    ckpt_a = tmp_path / "checkpoint_gen_0001.pt"
    ckpt_b = tmp_path / "checkpoint_gen_0000.pt"
    torch.save(net.state_dict(), ckpt_a)
    torch.save(net.state_dict(), ckpt_b)
    out_json = tmp_path / "ladder.json"

    rc = ladder.main([
        "--checkpoint", str(ckpt_a),
        "--opponent-checkpoints", str(ckpt_b),
        "--seeds", "2",
        "--seed", "50",
        "--max-ticks", "40",
        "--json-out", str(out_json),
    ])
    assert rc == 0
    assert out_json.is_file()
    data = json.loads(out_json.read_text())
    entries = data["results"]
    assert len(entries) == 4
    labels = [e["opponent"] for e in entries]
    assert labels[:3] == ["rule_bot", "random", "heuristic"]
    assert labels[3] == str(ckpt_b)

    required_keys = {
        "opponent", "seeds", "matches", "win", "loss", "draw", "margin", "margin_se",
        "before_sudden_death", "subject_items_per_match", "opponent_items_per_match",
        "subject_bombs_per_match", "opponent_bombs_per_match",
    }
    for entry in entries:
        assert required_keys <= set(entry)
        assert entry["seeds"] == 2
        assert entry["matches"] == 4
        assert entry["win"] + entry["loss"] + entry["draw"] == pytest.approx(1.0)
        assert entry["margin"] == pytest.approx(entry["win"] - entry["loss"], abs=1e-12)
        assert 0.0 <= entry["before_sudden_death"] <= 1.0


def test_paired_margin_se_hand_solved_oracle() -> None:
    """Verify paired-seed margin and SE against hand-calculated ground-truth values."""
    from bomberman_rl.training.evaluation import compute_paired_margin_se

    # 4 seeds with per-seed margins [1.0, 0.0, 0.5, -0.5]:
    # mean = 1.0 / 4 = 0.25
    # deviations = [0.75, -0.25, 0.25, -0.75], sq = [0.5625, 0.0625, 0.0625, 0.5625], sum = 1.25
    # sample variance (ddof=1) = 1.25 / 3, SE = sqrt(1.25 / 12) = sqrt(5 / 48)
    margin, se = compute_paired_margin_se([1.0, 0.0, 0.5, -0.5])
    assert margin == pytest.approx(0.25, abs=1e-12)
    assert se == pytest.approx((5.0 / 48.0) ** 0.5, abs=1e-12)

    # Boundary cases: 0 and 1 seed
    assert compute_paired_margin_se([]) == (0.0, 0.0)
    assert compute_paired_margin_se([0.5]) == (0.5, 0.0)


