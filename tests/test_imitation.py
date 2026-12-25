"""Tests for imitation data collection, loss masking/coupling, fitting, and PPOTrainer checkpoint round-trip."""

from __future__ import annotations

import os
import numpy as np
import pytest
import torch

from bomberman_rl.engine.config import (
    GRID_SIZE,
    BombAction,
    MoveAction,
    PowerUpType,
    TileType,
)
from bomberman_rl.engine.state import GameState
from bomberman_rl.rl.action_filter import SafetyActionFilter
from bomberman_rl.rl.observation import ObservationBuilder, compute_danger_map
from bomberman_rl.rl.rule_bot import RuleBot
from bomberman_rl.training.imitation import (
    collect,
    fit,
    imitation_actor_loss,
    load_imitation_dataset,
    save_imitation_dataset,
    split_by_match_id,
)
from bomberman_rl.training.network import ActorCriticNetwork, CriticNetwork
from bomberman_rl.training.ppo_trainer import PPOTrainer
from imitate import parse_args as parse_imitate_args


def test_imitation_actor_loss_matches_hand_computed_and_evaluate_actions():
    """Masks and bomb/move coupling must match both hand-computed NLLs and ActorCriticNetwork.evaluate_actions."""
    # Four hand-crafted cases covering:
    # 0: non-placing with partial move mask and both bomb choices legal
    # 1: placing (bomb=1, move=0) where move loss must contribute exactly 0.0 despite huge non-NOOP logits
    # 2: move_mask[0]=False with bomb_mask=[T, T] -> coupling must mask out PLACE_BOMB so bomb=0 has prob 1.0
    # 3: single legal move and PLACE_BOMB disallowed -> NLL must be 0.0
    move_logits = torch.tensor(
        [
            [1.0, 2.0, -0.5, 3.0, 0.0],
            [-2.0, 5.0, 4.0, 3.0, 2.0],
            [10.0, 0.0, 0.0, -5.0, 10.0],
            [0.0, 0.0, 0.0, 0.0, -3.0],
        ],
        dtype=torch.float32,
    )
    bomb_logits = torch.tensor(
        [
            [0.5, 1.5],
            [0.0, 0.0],
            [-4.0, 8.0],
            [-5.0, 5.0],
        ],
        dtype=torch.float32,
    )
    move_mask = torch.tensor(
        [
            [True, True, False, True, False],
            [True, True, True, True, True],
            [False, True, True, False, False],
            [False, False, False, False, True],
        ],
        dtype=torch.bool,
    )
    bomb_mask = torch.tensor(
        [
            [True, True],
            [True, True],
            [True, True],
            [True, False],
        ],
        dtype=torch.bool,
    )
    actions = torch.tensor(
        [
            [1, 0],
            [0, 1],
            [2, 0],
            [4, 0],
        ],
        dtype=torch.long,
    )

    # Hand-solved ground-truth per-sample negative log-probabilities:
    # Row 0: bomb_nll = ln(1 + e^1) = 1.3132616875182228
    #        move_nll = ln(e^-1 + 1 + e^1) = 1.4076059644443804
    #        total    = 2.7208676519626032
    # Row 1: bomb_nll = ln(2) = 0.6931471805599453; move_nll = 0.0 (bomb=1)
    # Row 2: bomb_nll = 0.0 (coupled out PLACE_BOMB); move_nll = ln(2) = 0.6931471805599453
    # Row 3: bomb_nll = 0.0; move_nll = 0.0
    expected_per_sample = torch.tensor(
        [
            2.7208676519626032,
            0.6931471805599453,
            0.6931471805599453,
            0.0,
        ],
        dtype=torch.float32,
    )
    expected_mean = expected_per_sample.mean()

    res = imitation_actor_loss(move_logits, bomb_logits, actions, move_mask, bomb_mask)
    assert torch.allclose(res["per_sample_loss"], expected_per_sample, atol=1e-5, rtol=1e-5)
    assert torch.allclose(res["loss"], expected_mean, atol=1e-5, rtol=1e-5)
    # Non-placing rows are rows 0, 2, 3 (3 rows)
    assert int(res["move_count"].item()) == 3

    # Verify exact agreement with ActorCriticNetwork.evaluate_actions on a real forward pass
    torch.manual_seed(123)
    policy = ActorCriticNetwork()
    policy.eval()
    spatial = torch.randn(4, 23, GRID_SIZE, GRID_SIZE)
    scalars = torch.randn(4, 19)
    bits = torch.tensor([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 1], [0, 0, 0, 0]], dtype=torch.float32)

    net_move_logits, net_bomb_logits, _ = policy(spatial, scalars, bits)
    loss_dict = imitation_actor_loss(net_move_logits, net_bomb_logits, actions, move_mask, bomb_mask)
    eval_log_probs, _, _ = policy.evaluate_actions(
        spatial, scalars, actions, move_mask=move_mask, bomb_mask=bomb_mask, bits=bits
    )
    assert torch.allclose(loss_dict["per_sample_loss"], -eval_log_probs, atol=1e-5, rtol=1e-5)
    assert torch.allclose(loss_dict["loss"], -eval_log_probs.mean(), atol=1e-5, rtol=1e-5)


def test_split_by_match_id_is_disjoint_and_exhaustive():
    """No match_id may appear in both train and validation splits; every row is assigned once."""
    # Non-contiguous match IDs with varying sample counts per match
    match_ids = np.concatenate([
        np.full(17, 10, dtype=np.int32),
        np.full(5, 22, dtype=np.int32),
        np.full(31, 7, dtype=np.int32),
        np.full(12, 99, dtype=np.int32),
        np.full(8, 3, dtype=np.int32),
        np.full(20, 41, dtype=np.int32),
        np.full(15, 55, dtype=np.int32),
    ])
    for seed in (0, 1, 7, 42):
        train_idx, val_idx = split_by_match_id(match_ids, val_fraction=0.25, seed=seed)
        assert len(train_idx) > 0 and len(val_idx) > 0
        train_matches = set(match_ids[train_idx].tolist())
        val_matches = set(match_ids[val_idx].tolist())
        assert train_matches.isdisjoint(val_matches)
        combined = np.sort(np.concatenate([train_idx, val_idx]))
        assert np.array_equal(combined, np.arange(len(match_ids)))

    # Boundary: 2 matches still splits 1 / 1 cleanly
    two = np.array([0, 0, 0, 1, 1], dtype=np.int32)
    tr, va = split_by_match_id(two, val_fraction=0.15, seed=0)
    assert set(two[tr].tolist()).isdisjoint(set(two[va].tolist()))
    assert len(set(two[tr].tolist())) == 1 and len(set(two[va].tolist())) == 1

    # Single match must fail loudly
    with pytest.raises(ValueError):
        split_by_match_id(np.zeros(10, dtype=np.int32), val_fraction=0.2, seed=0)

    # Invalid val_fraction must fail loudly
    with pytest.raises(ValueError):
        split_by_match_id(two, val_fraction=0.0, seed=0)
    with pytest.raises(ValueError):
        split_by_match_id(two, val_fraction=1.0, seed=0)


def test_seat1_labels_are_in_ego_frame_and_legal():
    """Seat 1 labels must be expressed in seat 1's 180-degree rotated ego frame and obey masks."""
    # Hand-built clean arena where seat 1 sits at (7, 7) with a BLAST_UP item directly above in world coords at (6, 7).
    # In world coords moving from (7, 7) to (6, 7) is UP (1); in seat 1's ego frame it is DOWN (2).
    state = GameState.create_initial(seed=0)
    state.grid[1 : GRID_SIZE - 1, 1 : GRID_SIZE - 1] = TileType.EMPTY
    state.powerups[:, :] = PowerUpType.NONE
    state.bombs.clear()
    state.players[0].r, state.players[0].c = 1.5, 1.5
    state.players[1].r, state.players[1].c = 7.5, 7.5
    state.powerups[6, 7] = PowerUpType.BLAST_UP

    danger = compute_danger_map(state)
    af = SafetyActionFilter(enabled=True, escape_guidance_prob=0.0)
    mask_1 = af.get_action_mask(state, player_id=1, ego_perspective=True, danger_map=danger)
    bot = RuleBot(seed=0, action_filter=af)
    ego_move, ego_bomb = bot.act(state, seat=1, masks=mask_1, danger=danger)
    assert (ego_move, ego_bomb) == (int(MoveAction.DOWN), int(BombAction.NOOP))

    # Also verify via collect() on real matches that seat 1 samples exist, have ego-frame legal labels,
    # and match RuleBot's ego-frame action semantics (including bomb coupling and compact dtypes).
    data, meta = collect(
        pairings=[("rule_bot", "random", 2), ("random", "rule_bot", 2)],
        seed=11,
        max_episode_ticks=80,
        sudden_death_start=2400,
    )
    assert data["spatial"].dtype == np.float16
    assert data["scalars"].dtype == np.float16
    assert data["bits"].dtype == np.uint8
    assert data["move_mask"].dtype == np.uint8
    assert data["bomb_mask"].dtype == np.uint8
    assert data["action_label"].dtype == np.uint8
    assert data["match_id"].dtype == np.int32
    assert data["seat"].dtype == np.uint8
    assert data["returns"].dtype == np.float32

    n = len(data["match_id"])
    assert n > 0
    assert np.any(data["seat"] == 0) and np.any(data["seat"] == 1)
    assert len(np.unique(data["match_id"])) == 4
    assert meta["quantization_error"]["bits_max_abs_err"] == 0.0
    assert meta["quantization_error"]["spatial_max_abs_err"] < 1e-2
    assert meta["quantization_error"]["scalars_max_abs_err"] < 1e-2

    # Every stored action label must obey its stored mask and bomb-NOOP coupling
    moves = data["action_label"][:, 0]
    bombs = data["action_label"][:, 1]
    rows = np.arange(n)
    assert np.all(data["move_mask"][rows, moves] == 1)
    assert np.all(data["bomb_mask"][rows, bombs] == 1)
    placing = bombs == int(BombAction.PLACE_BOMB)
    if np.any(placing):
        assert np.all(moves[placing] == int(MoveAction.NOOP))
        assert np.all(data["move_mask"][placing, int(MoveAction.NOOP)] == 1)

    # Confirm seat 1 ego frame on collected observations: in ego frame, self (CH_SELF=19) starts at (0, 0)
    # on tick 0 for BOTH seat 0 (world (0, 0)) and seat 1 (world (8, 8) rotated 180 degrees).
    first_s0 = np.where((data["match_id"] == 0) & (data["seat"] == 0))[0][0]
    first_s1 = np.where((data["match_id"] == 0) & (data["seat"] == 1))[0][0]
    assert data["spatial"][first_s0, 19, 0, 0] == 1.0
    assert data["spatial"][first_s1, 19, 0, 0] == 1.0
    # At tick 0 from ego (0, 0), UP (1) and LEFT (3) point into the outer wall and must be illegal
    assert data["move_mask"][first_s1, int(MoveAction.UP)] == 0
    assert data["move_mask"][first_s1, int(MoveAction.LEFT)] == 0
    assert data["action_label"][first_s1, 0] in (
        int(MoveAction.NOOP),
        int(MoveAction.DOWN),
        int(MoveAction.RIGHT),
    )


def test_tiny_dataset_fits_over_95_percent_and_loads_in_ppo_trainer(tmp_path):
    """A tiny dataset must fit to >95% agreement and round-trip cleanly through PPOTrainer.load_checkpoint."""
    data, meta = collect(
        pairings=[("rule_bot", "rule_bot", 1)],
        seed=5,
        max_episode_ticks=64,
        sudden_death_start=2400,
    )
    # Save and reload twice so two distinct match IDs share the tiny board distribution,
    # letting early stopping on held-out loss verify >95% agreement on both train and val.
    ds_path = str(tmp_path / "tiny.npz")
    save_imitation_dataset(ds_path, data, meta)
    merged_data, _ = load_imitation_dataset([ds_path, ds_path])
    assert len(np.unique(merged_data["match_id"])) == 2

    out_dir = str(tmp_path / "model_out")
    summary = fit(
        dataset=[ds_path, ds_path],
        output_dir=out_dir,
        val_fraction=0.5,
        seed=0,
        epochs=60,
        patience=15,
        batch_size=32,
        lr=3e-3,
        weight_decay=0.0,
        device="cpu",
        verbose=False,
    )

    # Verify both training and held-out splits reached >95% agreement on move and bomb heads
    assert summary["train_move_agreement"] > 0.95
    assert summary["train_bomb_agreement"] > 0.95
    assert summary["val_move_agreement"] > 0.95
    assert summary["val_bomb_agreement"] > 0.95

    # Verify all required checkpoint files exist
    ckpt_path = os.path.join(out_dir, "checkpoint_gen_0000.pt")
    critic_gen_path = os.path.join(out_dir, "critic_gen_0000.pt")
    critic_latest_path = os.path.join(out_dir, "critic_latest.pt")
    assert os.path.isfile(ckpt_path)
    assert os.path.isfile(critic_gen_path)
    assert os.path.isfile(critic_latest_path)

    # Load directly into standalone networks as ground truth
    direct_actor = ActorCriticNetwork()
    direct_actor.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    direct_actor.eval()
    direct_critic = CriticNetwork()
    direct_critic.load_state_dict(torch.load(critic_gen_path, map_location="cpu"))
    direct_critic.eval()

    # Load through PPOTrainer.load_checkpoint
    trainer = PPOTrainer(
        num_envs=1,
        rollout_steps=8,
        total_generations=1,
        checkpoint_dir=out_dir,
        replays_dir=str(tmp_path / "replays"),
        use_async=False,
        device="cpu",
        seed=0,
    )
    try:
        next_gen = trainer.load_checkpoint("latest")
        assert next_gen == 1
        assert trainer._critic_loaded_from_checkpoint is True

        trainer.policy.eval()
        trainer.critic.eval()

        # Compare outputs on a batch from the dataset
        k = min(8, len(data["match_id"]))
        sp = torch.as_tensor(data["spatial"][:k], dtype=torch.float32)
        sc = torch.as_tensor(data["scalars"][:k], dtype=torch.float32)
        bt = torch.as_tensor(data["bits"][:k], dtype=torch.float32)

        with torch.no_grad():
            m1, b1, v1 = direct_actor(sp, sc, bt)
            m2, b2, v2 = trainer.policy(sp, sc, bt)
            c1 = direct_critic(sp, sc, bt)
            c2 = trainer.critic(sp, sc, bt)

        assert torch.equal(m1, m2)
        assert torch.equal(b1, b2)
        assert torch.equal(v1, v2)
        assert torch.equal(c1, c2)
    finally:
        trainer.close()


def test_imitate_cli_arg_parsing():
    """imitate.py CLI parses collect and fit subcommands cleanly."""
    c_args = parse_imitate_args(
        ["collect", "--out", "/tmp/d.npz", "--pairings", "rule_bot:rule_bot:10", "rule_bot:random:4", "--seed", "7"]
    )
    assert c_args.command == "collect"
    assert c_args.out == "/tmp/d.npz"
    assert c_args.pairings == ["rule_bot:rule_bot:10", "rule_bot:random:4"]
    assert c_args.seed == 7

    f_args = parse_imitate_args(
        ["fit", "--data", "/tmp/d1.npz", "/tmp/d2.npz", "--out-dir", "/tmp/m", "--epochs", "20", "--patience", "4"]
    )
    assert f_args.command == "fit"
    assert f_args.data == ["/tmp/d1.npz", "/tmp/d2.npz"]
    assert f_args.out_dir == "/tmp/m"
    assert f_args.epochs == 20
    assert f_args.patience == 4
