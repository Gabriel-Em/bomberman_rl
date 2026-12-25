"""Behavioral cloning / imitation learning from RuleBot for 1v1 Bomberman.

Provides ``collect`` to record labeled decision trajectories (with exact training-reward
discounted returns) from self-play and mixed pairings, and ``fit`` to train an
``ActorCriticNetwork`` under the exact action masking and bomb/move coupling of
``ActorCriticNetwork.evaluate_actions`` alongside a ``CriticNetwork`` on returns.
Saved artifacts match the checkpoint layout expected by ``PPOTrainer.load_checkpoint``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from bomberman_rl.engine.config import GRID_SIZE, MAX_TICKS, SUDDEN_DEATH_START_TICK, BombAction, MoveAction
from bomberman_rl.rl.observation import SCALAR_DIM, SPATIAL_CHANNELS
from bomberman_rl.rl.rewards import DEFAULT_GAMMA
from bomberman_rl.rl.rule_bot import MaskedRandomBot, RuleBot
from bomberman_rl.training.network import (
    BOMB_NONE,
    BOMB_PLACE,
    CRITIC_PRIVILEGED_DIM,
    MOVE_NOOP,
    ActorCriticNetwork,
    CriticNetwork,
)
from bomberman_rl.training.vec_env import DECISION_INTERVAL_TICKS, BombermanMatchEnv

DATASET_KEYS: tuple[str, ...] = (
    "spatial",
    "scalars",
    "bits",
    "move_mask",
    "bomb_mask",
    "action_label",
    "match_id",
    "seat",
    "returns",
)

SCRIPTED_COLLECT_PLAYERS: frozenset[str] = frozenset({"rule_bot", "random"})


def masked_coupled_logits(
    move_logits: torch.Tensor,
    bomb_logits: torch.Tensor,
    move_mask: torch.Tensor,
    bomb_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply environment masks and PLACE_BOMB/NOOP coupling matching ``ActorCriticNetwork._masked_head_logits``."""
    move_mask_b = move_mask.to(device=move_logits.device, dtype=torch.bool)
    if move_mask_b.dim() == 1:
        move_mask_b = move_mask_b.unsqueeze(0)
    bomb_allowed = bomb_mask.to(device=bomb_logits.device, dtype=torch.bool)
    if bomb_allowed.dim() == 1:
        bomb_allowed = bomb_allowed.unsqueeze(0)
    bomb_allowed = bomb_allowed.clone()
    bomb_allowed[:, BOMB_PLACE] &= move_mask_b[:, MOVE_NOOP]

    masked_move = move_logits.masked_fill(~move_mask_b, -1e8)
    masked_bomb = bomb_logits.masked_fill(~bomb_allowed, -1e8)
    return masked_move, masked_bomb


def imitation_actor_loss(
    move_logits: torch.Tensor,
    bomb_logits: torch.Tensor,
    action_labels: torch.Tensor,
    move_mask: torch.Tensor,
    bomb_mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Masked and coupled behavioral-cloning cross-entropy matching ``-evaluate_actions`` log-probabilities.

    For each sample, ``per_sample_loss = -log P(bomb_act) - 1[bomb_act == 0] * log P(move_act)``,
    where ``P(bomb)`` uses the coupled bomb mask (``PLACE_BOMB`` legal only where ``NOOP`` is legal)
    and ``P(move)`` uses ``move_mask``. Placing samples incur zero move loss because a placing
    decision always executes ``NOOP`` with probability 1 under ``evaluate_actions``.
    """
    masked_move, masked_bomb = masked_coupled_logits(move_logits, bomb_logits, move_mask, bomb_mask)

    move_act = action_labels[..., 0].to(device=move_logits.device, dtype=torch.long)
    bomb_act = action_labels[..., 1].to(device=bomb_logits.device, dtype=torch.long)

    bomb_nll = F.cross_entropy(masked_bomb, bomb_act, reduction="none")
    non_place = bomb_act == BOMB_NONE
    move_nll_all = F.cross_entropy(masked_move, move_act, reduction="none")
    move_nll = torch.where(non_place, move_nll_all, torch.zeros_like(move_nll_all))

    per_sample_loss = bomb_nll + move_nll
    loss = per_sample_loss.mean()

    bomb_pred = masked_bomb.argmax(dim=-1)
    move_pred_uncond = masked_move.argmax(dim=-1)
    move_pred_cond = torch.where(
        bomb_pred == BOMB_PLACE,
        torch.full_like(move_pred_uncond, MOVE_NOOP),
        move_pred_uncond,
    )

    bomb_correct = (bomb_pred == bomb_act).sum()
    move_count = non_place.sum()
    move_correct = ((move_pred_uncond == move_act) & non_place).sum()
    joint_correct = ((bomb_pred == bomb_act) & (move_pred_cond == move_act)).sum()

    return {
        "loss": loss,
        "per_sample_loss": per_sample_loss,
        "bomb_nll_sum": bomb_nll.sum(),
        "move_nll_sum": move_nll.sum(),
        "bomb_correct": bomb_correct,
        "move_correct": move_correct,
        "move_count": move_count,
        "joint_correct": joint_correct,
    }


def split_by_match_id(
    match_ids: np.ndarray,
    val_fraction: float = 0.15,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Split sample indices into disjoint train and validation sets grouped strictly by ``match_id``."""
    if not (0.0 < float(val_fraction) < 1.0):
        raise ValueError(f"val_fraction must be strictly between 0 and 1, got {val_fraction!r}")
    ids = np.asarray(match_ids, dtype=np.int64)
    if ids.ndim != 1 or ids.size == 0:
        raise ValueError(f"match_ids must be a non-empty 1-D array, got shape {ids.shape}")
    unique_matches = np.unique(ids)
    if unique_matches.size < 2:
        raise ValueError(f"Need at least 2 unique matches to split, got {unique_matches.size}")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(unique_matches)
    n_val = int(round(unique_matches.size * float(val_fraction)))
    n_val = max(1, min(unique_matches.size - 1, n_val))

    val_matches = perm[:n_val]
    is_val = np.isin(ids, val_matches)
    val_idx = np.flatnonzero(is_val).astype(np.int64)
    train_idx = np.flatnonzero(~is_val).astype(np.int64)
    return train_idx, val_idx


def save_imitation_dataset(
    path: str,
    data: dict[str, np.ndarray],
    metadata: dict[str, Any] | None = None,
) -> str:
    """Save an imitation dataset dictionary and optional JSON metadata as a compressed ``.npz`` file."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload: dict[str, Any] = {k: data[k] for k in DATASET_KEYS}
    payload["metadata_json"] = np.array(json.dumps(metadata or {}, sort_keys=True))
    np.savez_compressed(path, **payload)
    return path


def load_imitation_dataset(
    paths: str | Sequence[str],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load one or more ``.npz`` imitation datasets, offsetting ``match_id`` so merged matches stay unique."""
    path_list = [paths] if isinstance(paths, str) else list(paths)
    if not path_list:
        raise ValueError("Expected at least one dataset path")

    chunks: dict[str, list[np.ndarray]] = {k: [] for k in DATASET_KEYS}
    source_metas: list[dict[str, Any]] = []
    next_match_offset = 0
    max_spatial_err = 0.0
    max_scalars_err = 0.0
    max_bits_err = 0.0

    for p in path_list:
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Imitation dataset not found: {p}")
        with np.load(p, allow_pickle=False) as npz:
            for k in DATASET_KEYS:
                if k not in npz.files:
                    raise KeyError(f"Dataset {p!r} is missing required array {k!r}")
            mids = np.asarray(npz["match_id"], dtype=np.int32)
            if mids.size > 0:
                _, remapped = np.unique(mids, return_inverse=True)
                remapped = remapped.astype(np.int32) + int(next_match_offset)
                next_match_offset = int(remapped.max()) + 1
            else:
                remapped = mids
            for k in DATASET_KEYS:
                chunks[k].append(remapped if k == "match_id" else npz[k])
            if "metadata_json" in npz.files:
                meta = json.loads(str(npz["metadata_json"].item()))
                source_metas.append(meta)
                qerr = meta.get("quantization_error", {})
                max_spatial_err = max(max_spatial_err, float(qerr.get("spatial_max_abs_err", 0.0)))
                max_scalars_err = max(max_scalars_err, float(qerr.get("scalars_max_abs_err", 0.0)))
                max_bits_err = max(max_bits_err, float(qerr.get("bits_max_abs_err", 0.0)))

    merged = {k: np.concatenate(chunks[k], axis=0) for k in DATASET_KEYS}
    merged_meta: dict[str, Any] = {
        "sources": path_list,
        "num_samples": int(len(merged["match_id"])),
        "num_matches": int(len(np.unique(merged["match_id"]))) if len(merged["match_id"]) > 0 else 0,
        "quantization_error": {
            "spatial_max_abs_err": max_spatial_err,
            "scalars_max_abs_err": max_scalars_err,
            "bits_max_abs_err": max_bits_err,
        },
        "source_metadata": source_metas,
    }
    return merged, merged_meta


def _load_policy_cached(
    spec: str,
    device: str,
    cache: dict[tuple[str, str], ActorCriticNetwork],
) -> tuple[str, ActorCriticNetwork | None]:
    if spec in SCRIPTED_COLLECT_PLAYERS:
        return spec, None
    if not os.path.isfile(spec):
        raise FileNotFoundError(f"Player checkpoint not found: {spec}")
    key = (os.path.abspath(spec), device)
    if key not in cache:
        model = ActorCriticNetwork().to(device)
        model.load_state_dict(torch.load(spec, map_location=device))
        model.eval()
        cache[key] = model
    return "policy", cache[key]


def _batched_policy_actions(
    policy: ActorCriticNetwork,
    obs_list: list[dict[str, np.ndarray]],
    mask_list: list[dict[str, np.ndarray]],
    indices: list[int],
    deterministic: bool = False,
) -> np.ndarray:
    sel_obs = [obs_list[i] for i in indices]
    sel_masks = [mask_list[i] for i in indices]
    with torch.no_grad():
        actions, _, _, _ = policy.get_action(
            np.stack([o["spatial"] for o in sel_obs], axis=0),
            np.stack([o["scalars"] for o in sel_obs], axis=0),
            np.stack([m["move_mask"] for m in sel_masks], axis=0),
            np.stack([m["bomb_mask"] for m in sel_masks], axis=0),
            deterministic=deterministic,
            bits=np.stack([o["critic"] for o in sel_obs], axis=0),
        )
    return actions.cpu().numpy()


def collect(
    pairings: Sequence[tuple[str, str, int]],
    *,
    seed: int = 0,
    max_episode_ticks: int = MAX_TICKS,
    gamma: float = DEFAULT_GAMMA,
    decision_interval: int = DECISION_INTERVAL_TICKS,
    sudden_death_start: int | None = SUDDEN_DEATH_START_TICK,
    double_ko_tiebreak: bool = True,
    stat_reward: str = "gain",
    device: str = "cpu",
    batch_size: int = 16,
    greedy_models: bool = False,
    output_path: str | None = None,
    label_with_rule_bot: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Collect RuleBot-labeled decision transitions and exact discounted returns across match pairings.

    Each entry in ``pairings`` is ``(seat0_spec, seat1_spec, num_matches)``, where each spec is
    ``"rule_bot"``, ``"random"``, or a path to an ``ActorCriticNetwork`` checkpoint. For every
    decision of every living seat in every match, records the seat's ego-frame observation,
    scalars, privileged bits, action masks, the action ``RuleBot`` chooses in that state, the
    match id, the seat, and the seat's exact discounted return under the training reward.
    """
    if not pairings:
        raise ValueError("pairings must be non-empty")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")

    t_start = time.perf_counter()
    decision_gamma = float(gamma) ** int(decision_interval)
    policy_cache: dict[tuple[str, str], ActorCriticNetwork] = {}

    resolved_pairings: list[tuple[str, str, int, tuple[str, ActorCriticNetwork | None], tuple[str, ActorCriticNetwork | None]]] = []
    for p0_spec, p1_spec, count in pairings:
        if int(count) <= 0:
            raise ValueError(f"Match count for pairing ({p0_spec!r}, {p1_spec!r}) must be > 0, got {count!r}")
        resolved_pairings.append(
            (
                p0_spec,
                p1_spec,
                int(count),
                _load_policy_cached(p0_spec, device, policy_cache),
                _load_policy_cached(p1_spec, device, policy_cache),
            )
        )

    chunks: dict[str, list[np.ndarray]] = {k: [] for k in DATASET_KEYS}
    spatial_max_err = 0.0
    scalars_max_err = 0.0
    bits_max_err = 0.0

    pairing_summaries: list[dict[str, Any]] = []
    next_match_id = 0

    cuda_devices = [torch.device(device)] if torch.device(device).type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(int(seed))
        for p0_spec, p1_spec, count, (p0_kind, p0_net), (p1_kind, p1_net) in resolved_pairings:
            pairing_samples = 0
            pairing_t0 = time.perf_counter()

            remaining = count
            while remaining > 0:
                b = min(batch_size, remaining)
                remaining -= b

                match_ids = [next_match_id + k for k in range(b)]
                next_match_id += b
                match_seeds = [int(seed) + mid for mid in match_ids]

                envs = [
                    BombermanMatchEnv(
                        seed=mseed,
                        escape_guidance_prob=0.0,
                        max_episode_ticks=max_episode_ticks,
                        gamma=gamma,
                        opponent_mix=(1.0, 0.0, 0.0, 0.0),
                        decision_interval=decision_interval,
                        audit_deaths=False,
                        sudden_death_start=sudden_death_start,
                        double_ko_tiebreak=double_ko_tiebreak,
                        stat_reward=stat_reward,
                        return_frames=False,
                    )
                    for mseed in match_seeds
                ]
                label_bots = [
                    [
                        RuleBot(
                            rng=np.random.default_rng(np.random.SeedSequence([mseed, 100 + s])),
                            action_filter=envs[k].action_filter,
                            decision_interval=decision_interval,
                        )
                        for s in (0, 1)
                    ]
                    for k, mseed in enumerate(match_seeds)
                ]
                random_bots = [
                    [
                        MaskedRandomBot(rng=np.random.default_rng(np.random.SeedSequence([mseed, 200 + s])))
                        for s in (0, 1)
                    ]
                    for mseed in match_seeds
                ]

                obs_seats: list[list[dict[str, np.ndarray]]] = [[{}, {}] for _ in range(b)]
                mask_seats: list[list[dict[str, np.ndarray]]] = [[{}, {}] for _ in range(b)]
                for k, (env, mseed) in enumerate(zip(envs, match_seeds)):
                    o0, m0, o1, m1, _ = env.reset(seed=mseed)
                    obs_seats[k][0], mask_seats[k][0] = o0, m0
                    obs_seats[k][1], mask_seats[k][1] = o1, m1

                # Per-match, per-seat trajectories accumulated until the match terminates
                traj_spatial: list[list[list[np.ndarray]]] = [[[], []] for _ in range(b)]
                traj_scalars: list[list[list[np.ndarray]]] = [[[], []] for _ in range(b)]
                traj_bits: list[list[list[np.ndarray]]] = [[[], []] for _ in range(b)]
                traj_mmask: list[list[list[np.ndarray]]] = [[[], []] for _ in range(b)]
                traj_bmask: list[list[list[np.ndarray]]] = [[[], []] for _ in range(b)]
                traj_label: list[list[list[tuple[int, int]]]] = [[[], []] for _ in range(b)]
                traj_rew: list[list[list[float]]] = [[[], []] for _ in range(b)]
                done = [False] * b

                for _ in range(max_episode_ticks + 1):
                    active = [k for k in range(b) if not done[k]]
                    if not active:
                        break

                    # Label every living seat with RuleBot and record pre-step observations
                    labels_step: dict[int, list[tuple[int, int]]] = {}
                    alive_before: dict[int, tuple[bool, bool]] = {}
                    for k in active:
                        env = envs[k]
                        state = env.env.state
                        danger = env._danger
                        a0_alive = bool(state.players[0].alive)
                        a1_alive = bool(state.players[1].alive)
                        alive_before[k] = (a0_alive, a1_alive)
                        lbls: list[tuple[int, int]] = [(int(MoveAction.NOOP), int(BombAction.NOOP))] * 2
                        for s in (0, 1):
                            if not state.players[s].alive:
                                continue
                            obs_s = obs_seats[k][s]
                            mask_s = mask_seats[k][s]
                            seat_kind = p0_kind if s == 0 else p1_kind
                            if label_with_rule_bot or seat_kind == "rule_bot":
                                opp_doomed = bool(obs_s["critic"][1] > 0.5)
                                lbl = label_bots[k][s].act(
                                    state,
                                    s,
                                    mask_s,
                                    danger=danger,
                                    action_filter=env.action_filter,
                                    decision_interval=decision_interval,
                                    opp_is_doomed=opp_doomed,
                                )
                                lbls[s] = (int(lbl[0]), int(lbl[1]))
                            else:
                                lbls[s] = (int(MoveAction.NOOP), int(BombAction.NOOP))
                            traj_spatial[k][s].append(obs_s["spatial"].copy())
                            traj_scalars[k][s].append(obs_s["scalars"].copy())
                            traj_bits[k][s].append(obs_s["critic"].copy())
                            traj_mmask[k][s].append(mask_s["move_mask"].copy())
                            traj_bmask[k][s].append(mask_s["bomb_mask"].copy())
                            traj_label[k][s].append(lbls[s])
                        labels_step[k] = lbls

                    # Choose executed actions for both seats (batched forward pass for neural players)
                    pol_acts_0: np.ndarray | None = None
                    pol_acts_1: np.ndarray | None = None
                    if p0_kind == "policy":
                        assert p0_net is not None
                        pol_acts_0 = _batched_policy_actions(
                            p0_net,
                            [obs_seats[i][0] for i in range(b)],
                            [mask_seats[i][0] for i in range(b)],
                            active,
                            deterministic=greedy_models,
                        )
                    if p1_kind == "policy":
                        assert p1_net is not None
                        pol_acts_1 = _batched_policy_actions(
                            p1_net,
                            [obs_seats[i][1] for i in range(b)],
                            [mask_seats[i][1] for i in range(b)],
                            active,
                            deterministic=greedy_models,
                        )

                    for pos, k in enumerate(active):
                        env = envs[k]
                        state = env.env.state
                        if p0_kind == "rule_bot":
                            act0 = labels_step[k][0]
                        elif p0_kind == "random":
                            act0 = random_bots[k][0].act(state, 0, mask_seats[k][0])
                        else:
                            assert pol_acts_0 is not None
                            act0 = (int(pol_acts_0[pos, 0]), int(pol_acts_0[pos, 1]))

                        if p1_kind == "rule_bot":
                            act1 = labels_step[k][1]
                        elif p1_kind == "random":
                            act1 = random_bots[k][1].act(state, 1, mask_seats[k][1])
                        else:
                            assert pol_acts_1 is not None
                            act1 = (int(pol_acts_1[pos, 0]), int(pol_acts_1[pos, 1]))

                        o0, r0, terminated, truncated, info, m0, o1, m1 = env.step(act0, act1)
                        a0_alive, a1_alive = alive_before[k]
                        if a0_alive:
                            traj_rew[k][0].append(float(r0))
                        if a1_alive:
                            traj_rew[k][1].append(float(info["p1_reward"]))

                        if terminated or truncated:
                            done[k] = True
                        else:
                            obs_seats[k][0], mask_seats[k][0] = o0, m0
                            obs_seats[k][1], mask_seats[k][1] = o1, m1

                # Convert completed batch matches to compact arrays with exact discounted returns
                for k in range(b):
                    mid = match_ids[k]
                    for s in (0, 1):
                        t_len = len(traj_rew[k][s])
                        if t_len == 0:
                            continue
                        rets = np.empty(t_len, dtype=np.float32)
                        g = 0.0
                        for t in range(t_len - 1, -1, -1):
                            g = traj_rew[k][s][t] + decision_gamma * g
                            rets[t] = g

                        sp_f32 = np.stack(traj_spatial[k][s], axis=0).astype(np.float32, copy=False)
                        sc_f32 = np.stack(traj_scalars[k][s], axis=0).astype(np.float32, copy=False)
                        bt_f32 = np.stack(traj_bits[k][s], axis=0).astype(np.float32, copy=False)

                        sp_f16 = sp_f32.astype(np.float16)
                        sc_f16 = sc_f32.astype(np.float16)
                        bt_u8 = np.rint(bt_f32).astype(np.uint8)

                        spatial_max_err = max(spatial_max_err, float(np.max(np.abs(sp_f32 - sp_f16.astype(np.float32)))))
                        scalars_max_err = max(scalars_max_err, float(np.max(np.abs(sc_f32 - sc_f16.astype(np.float32)))))
                        bits_max_err = max(bits_max_err, float(np.max(np.abs(bt_f32 - bt_u8.astype(np.float32)))))

                        mm_u8 = np.stack(traj_mmask[k][s], axis=0).astype(np.uint8)
                        bm_u8 = np.stack(traj_bmask[k][s], axis=0).astype(np.uint8)
                        lbl_u8 = np.asarray(traj_label[k][s], dtype=np.uint8)

                        chunks["spatial"].append(sp_f16)
                        chunks["scalars"].append(sc_f16)
                        chunks["bits"].append(bt_u8)
                        chunks["move_mask"].append(mm_u8)
                        chunks["bomb_mask"].append(bm_u8)
                        chunks["action_label"].append(lbl_u8)
                        chunks["match_id"].append(np.full(t_len, mid, dtype=np.int32))
                        chunks["seat"].append(np.full(t_len, s, dtype=np.uint8))
                        chunks["returns"].append(rets)
                        pairing_samples += t_len

            pairing_summaries.append(
                {
                    "seat0": p0_spec,
                    "seat1": p1_spec,
                    "matches": count,
                    "samples": pairing_samples,
                    "seconds": round(time.perf_counter() - pairing_t0, 2),
                }
            )

    if chunks["match_id"]:
        data = {k: np.concatenate(chunks[k], axis=0) for k in DATASET_KEYS}
    else:
        data = {
            "spatial": np.zeros((0, SPATIAL_CHANNELS, GRID_SIZE, GRID_SIZE), dtype=np.float16),
            "scalars": np.zeros((0, SCALAR_DIM), dtype=np.float16),
            "bits": np.zeros((0, CRITIC_PRIVILEGED_DIM), dtype=np.uint8),
            "move_mask": np.zeros((0, 5), dtype=np.uint8),
            "bomb_mask": np.zeros((0, 2), dtype=np.uint8),
            "action_label": np.zeros((0, 2), dtype=np.uint8),
            "match_id": np.zeros((0,), dtype=np.int32),
            "seat": np.zeros((0,), dtype=np.uint8),
            "returns": np.zeros((0,), dtype=np.float32),
        }

    metadata: dict[str, Any] = {
        "pairings": pairing_summaries,
        "num_matches": int(next_match_id),
        "num_samples": int(len(data["match_id"])),
        "seed": int(seed),
        "max_episode_ticks": int(max_episode_ticks),
        "gamma": float(gamma),
        "decision_interval": int(decision_interval),
        "decision_gamma": float(decision_gamma),
        "sudden_death_start": sudden_death_start,
        "double_ko_tiebreak": bool(double_ko_tiebreak),
        "stat_reward": str(stat_reward),
        "greedy_models": bool(greedy_models),
        "seconds": round(time.perf_counter() - t_start, 2),
        "quantization_error": {
            "spatial_max_abs_err": spatial_max_err,
            "scalars_max_abs_err": scalars_max_err,
            "bits_max_abs_err": bits_max_err,
        },
    }

    if output_path is not None:
        save_imitation_dataset(output_path, data, metadata)

    return data, metadata


def _eval_actor_split(
    policy: ActorCriticNetwork,
    data: dict[str, np.ndarray],
    indices: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    was_training = policy.training
    policy.eval()
    total_samples = 0
    loss_sum = 0.0
    bomb_nll_sum = 0.0
    move_nll_sum = 0.0
    bomb_correct = 0
    move_correct = 0
    move_count = 0
    joint_correct = 0

    try:
        with torch.no_grad():
            for start in range(0, len(indices), batch_size):
                idx = indices[start : start + batch_size]
                sp = torch.as_tensor(data["spatial"][idx], dtype=torch.float32, device=device)
                sc = torch.as_tensor(data["scalars"][idx], dtype=torch.float32, device=device)
                bt = torch.as_tensor(data["bits"][idx], dtype=torch.float32, device=device)
                mm = torch.as_tensor(data["move_mask"][idx], dtype=torch.bool, device=device)
                bm = torch.as_tensor(data["bomb_mask"][idx], dtype=torch.bool, device=device)
                act = torch.as_tensor(data["action_label"][idx], dtype=torch.long, device=device)

                move_logits, bomb_logits, _ = policy(sp, sc, bt)
                res = imitation_actor_loss(move_logits, bomb_logits, act, mm, bm)

                bs = len(idx)
                total_samples += bs
                loss_sum += float(res["per_sample_loss"].sum().item())
                bomb_nll_sum += float(res["bomb_nll_sum"].item())
                move_nll_sum += float(res["move_nll_sum"].item())
                bomb_correct += int(res["bomb_correct"].item())
                move_correct += int(res["move_correct"].item())
                move_count += int(res["move_count"].item())
                joint_correct += int(res["joint_correct"].item())
    finally:
        policy.train(was_training)

    denom = max(total_samples, 1)
    move_denom = max(move_count, 1)
    return {
        "loss": loss_sum / denom,
        "bomb_loss": bomb_nll_sum / denom,
        "move_loss": move_nll_sum / move_denom,
        "bomb_agreement": bomb_correct / denom,
        "move_agreement": move_correct / move_denom,
        "joint_agreement": joint_correct / denom,
        "samples": total_samples,
        "non_place_samples": move_count,
    }


def _eval_critic_split(
    critic: CriticNetwork,
    data: dict[str, np.ndarray],
    indices: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    was_training = critic.training
    critic.eval()
    preds: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    try:
        with torch.no_grad():
            for start in range(0, len(indices), batch_size):
                idx = indices[start : start + batch_size]
                sp = torch.as_tensor(data["spatial"][idx], dtype=torch.float32, device=device)
                sc = torch.as_tensor(data["scalars"][idx], dtype=torch.float32, device=device)
                bt = torch.as_tensor(data["bits"][idx], dtype=torch.float32, device=device)
                v = critic(sp, sc, bt)
                preds.append(v.cpu().numpy())
                targets.append(data["returns"][idx].astype(np.float32, copy=False))
    finally:
        critic.train(was_training)

    y_pred = np.concatenate(preds, axis=0) if preds else np.zeros(0, dtype=np.float32)
    y_true = np.concatenate(targets, axis=0) if targets else np.zeros(0, dtype=np.float32)
    if y_true.size == 0:
        return {"mse": 0.0, "rmse": 0.0, "explained_variance": 0.0, "samples": 0}
    diff = y_true - y_pred
    mse = float(np.mean(diff * diff))
    var_y = float(np.var(y_true))
    ev = float(1.0 - float(np.var(diff)) / var_y) if var_y > 1e-12 else 0.0
    return {
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "explained_variance": ev,
        "samples": int(y_true.size),
    }


def fit(
    dataset: dict[str, np.ndarray] | str | Sequence[str],
    output_dir: str,
    *,
    val_fraction: float = 0.15,
    seed: int = 0,
    epochs: int = 30,
    patience: int = 5,
    batch_size: int = 256,
    lr: float = 1e-3,
    critic_lr: float | None = None,
    weight_decay: float = 1e-4,
    max_grad_norm: float = 1.0,
    device: str = "cpu",
    init_actor_path: str | None = None,
    init_critic_path: str | None = None,
    generation: int = 0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Fit ``ActorCriticNetwork`` and ``CriticNetwork`` on an imitation dataset and save PPO-compatible checkpoints.

    Splits strictly by ``match_id``, applies early stopping on held-out loss independently for the
    actor and critic, and writes ``checkpoint_gen_{generation:04d}.pt``,
    ``critic_gen_{generation:04d}.pt``, ``critic_latest.pt`` (matching ``PPOTrainer.load_checkpoint``),
    and ``fit_summary.json`` into ``output_dir``.
    """
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs!r}")
    if patience < 1:
        raise ValueError(f"patience must be >= 1, got {patience!r}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")

    t_start = time.perf_counter()
    if isinstance(dataset, dict):
        data = dataset
        dataset_meta: dict[str, Any] = {}
    else:
        data, dataset_meta = load_imitation_dataset(dataset)

    train_idx, val_idx = split_by_match_id(data["match_id"], val_fraction=val_fraction, seed=seed)
    train_matches = int(len(np.unique(data["match_id"][train_idx])))
    val_matches = int(len(np.unique(data["match_id"][val_idx])))

    torch_device = torch.device(device)
    cuda_devices = [torch_device] if torch_device.type == "cuda" else []
    rng = np.random.default_rng(seed)

    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(int(seed))
        policy = ActorCriticNetwork().to(torch_device)
        if init_actor_path is not None:
            policy.load_state_dict(torch.load(init_actor_path, map_location=torch_device))

        critic = CriticNetwork().to(torch_device)
        if init_critic_path is not None:
            critic.load_state_dict(torch.load(init_critic_path, map_location=torch_device))

        actor_opt = torch.optim.AdamW(policy.parameters(), lr=float(lr), weight_decay=float(weight_decay))
        actor_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            actor_opt, mode="min", factor=0.5, patience=max(1, patience // 2)
        )

        # ---- Train Actor ----
        best_actor_val_loss = float("inf")
        best_actor_state = copy.deepcopy(policy.state_dict())
        best_actor_epoch = 0
        actor_bad_epochs = 0
        actor_history: list[dict[str, Any]] = []

        for epoch in range(1, epochs + 1):
            ep_t0 = time.perf_counter()
            policy.train()
            perm = train_idx[rng.permutation(len(train_idx))]
            for start in range(0, len(perm), batch_size):
                idx = perm[start : start + batch_size]
                sp = torch.as_tensor(data["spatial"][idx], dtype=torch.float32, device=torch_device)
                sc = torch.as_tensor(data["scalars"][idx], dtype=torch.float32, device=torch_device)
                bt = torch.as_tensor(data["bits"][idx], dtype=torch.float32, device=torch_device)
                mm = torch.as_tensor(data["move_mask"][idx], dtype=torch.bool, device=torch_device)
                bm = torch.as_tensor(data["bomb_mask"][idx], dtype=torch.bool, device=torch_device)
                act = torch.as_tensor(data["action_label"][idx], dtype=torch.long, device=torch_device)

                actor_opt.zero_grad(set_to_none=True)
                move_logits, bomb_logits, _ = policy(sp, sc, bt)
                loss = imitation_actor_loss(move_logits, bomb_logits, act, mm, bm)["loss"]
                loss.backward()
                if max_grad_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
                actor_opt.step()

            val_m = _eval_actor_split(policy, data, val_idx, batch_size, torch_device)
            actor_sched.step(val_m["loss"])
            ep_sec = time.perf_counter() - ep_t0

            actor_history.append(
                {
                    "epoch": epoch,
                    "lr": float(actor_opt.param_groups[0]["lr"]),
                    "val_loss": val_m["loss"],
                    "val_move_loss": val_m["move_loss"],
                    "val_bomb_loss": val_m["bomb_loss"],
                    "val_move_agreement": val_m["move_agreement"],
                    "val_bomb_agreement": val_m["bomb_agreement"],
                    "val_joint_agreement": val_m["joint_agreement"],
                    "seconds": round(ep_sec, 2),
                }
            )

            if val_m["loss"] < best_actor_val_loss - 1e-6:
                best_actor_val_loss = val_m["loss"]
                best_actor_state = copy.deepcopy(policy.state_dict())
                best_actor_epoch = epoch
                actor_bad_epochs = 0
            else:
                actor_bad_epochs += 1

            if verbose:
                print(
                    f"[actor  ep {epoch:02d}/{epochs}] val_loss={val_m['loss']:.4f} "
                    f"move_acc={val_m['move_agreement']:.4f} bomb_acc={val_m['bomb_agreement']:.4f} "
                    f"joint_acc={val_m['joint_agreement']:.4f} ({ep_sec:.1f}s)",
                    flush=True,
                )

            if actor_bad_epochs >= patience:
                break

        policy.load_state_dict(best_actor_state)
        final_train_actor = _eval_actor_split(policy, data, train_idx, batch_size, torch_device)
        final_val_actor = _eval_actor_split(policy, data, val_idx, batch_size, torch_device)

        # ---- Train Critic ----
        c_lr = float(lr if critic_lr is None else critic_lr)
        critic_opt = torch.optim.AdamW(critic.parameters(), lr=c_lr, weight_decay=float(weight_decay))
        critic_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            critic_opt, mode="min", factor=0.5, patience=max(1, patience // 2)
        )

        best_critic_val_mse = float("inf")
        best_critic_state = copy.deepcopy(critic.state_dict())
        best_critic_epoch = 0
        critic_bad_epochs = 0
        critic_history: list[dict[str, Any]] = []

        for epoch in range(1, epochs + 1):
            ep_t0 = time.perf_counter()
            critic.train()
            perm = train_idx[rng.permutation(len(train_idx))]
            for start in range(0, len(perm), batch_size):
                idx = perm[start : start + batch_size]
                sp = torch.as_tensor(data["spatial"][idx], dtype=torch.float32, device=torch_device)
                sc = torch.as_tensor(data["scalars"][idx], dtype=torch.float32, device=torch_device)
                bt = torch.as_tensor(data["bits"][idx], dtype=torch.float32, device=torch_device)
                ret = torch.as_tensor(data["returns"][idx], dtype=torch.float32, device=torch_device)

                critic_opt.zero_grad(set_to_none=True)
                pred = critic(sp, sc, bt)
                c_loss = F.mse_loss(pred, ret)
                c_loss.backward()
                if max_grad_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
                critic_opt.step()

            val_c = _eval_critic_split(critic, data, val_idx, batch_size, torch_device)
            critic_sched.step(val_c["mse"])
            ep_sec = time.perf_counter() - ep_t0

            critic_history.append(
                {
                    "epoch": epoch,
                    "lr": float(critic_opt.param_groups[0]["lr"]),
                    "val_mse": val_c["mse"],
                    "val_rmse": val_c["rmse"],
                    "val_explained_variance": val_c["explained_variance"],
                    "seconds": round(ep_sec, 2),
                }
            )

            if val_c["mse"] < best_critic_val_mse - 1e-6:
                best_critic_val_mse = val_c["mse"]
                best_critic_state = copy.deepcopy(critic.state_dict())
                best_critic_epoch = epoch
                critic_bad_epochs = 0
            else:
                critic_bad_epochs += 1

            if verbose:
                print(
                    f"[critic ep {epoch:02d}/{epochs}] val_mse={val_c['mse']:.4f} "
                    f"val_rmse={val_c['rmse']:.4f} val_ev={val_c['explained_variance']:.4f} ({ep_sec:.1f}s)",
                    flush=True,
                )

            if critic_bad_epochs >= patience:
                break

        critic.load_state_dict(best_critic_state)
        final_train_critic = _eval_critic_split(critic, data, train_idx, batch_size, torch_device)
        final_val_critic = _eval_critic_split(critic, data, val_idx, batch_size, torch_device)

    # Save checkpoints in the exact layout PPOTrainer.load_checkpoint reads
    os.makedirs(output_dir, exist_ok=True)
    actor_ckpt_path = os.path.join(output_dir, f"checkpoint_gen_{int(generation):04d}.pt")
    critic_ckpt_path = os.path.join(output_dir, f"critic_gen_{int(generation):04d}.pt")
    critic_latest_path = os.path.join(output_dir, "critic_latest.pt")

    torch.save(policy.state_dict(), actor_ckpt_path)
    torch.save(critic.state_dict(), critic_ckpt_path)
    fresh_ppo_critic_opt = torch.optim.Adam(critic.parameters(), lr=3e-4, eps=1e-5, foreach=True)
    torch.save(
        {
            "generation": int(generation),
            "critic": critic.state_dict(),
            "optimizer": fresh_ppo_critic_opt.state_dict(),
        },
        critic_latest_path,
    )

    summary: dict[str, Any] = {
        "output_dir": output_dir,
        "actor_checkpoint": actor_ckpt_path,
        "critic_checkpoint": critic_ckpt_path,
        "critic_latest": critic_latest_path,
        "generation": int(generation),
        "seed": int(seed),
        "val_fraction": float(val_fraction),
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
        "train_matches": train_matches,
        "val_matches": val_matches,
        "best_actor_epoch": best_actor_epoch,
        "best_critic_epoch": best_critic_epoch,
        "train_loss": final_train_actor["loss"],
        "train_move_loss": final_train_actor["move_loss"],
        "train_bomb_loss": final_train_actor["bomb_loss"],
        "train_move_agreement": final_train_actor["move_agreement"],
        "train_bomb_agreement": final_train_actor["bomb_agreement"],
        "train_joint_agreement": final_train_actor["joint_agreement"],
        "val_loss": final_val_actor["loss"],
        "val_move_loss": final_val_actor["move_loss"],
        "val_bomb_loss": final_val_actor["bomb_loss"],
        "val_move_agreement": final_val_actor["move_agreement"],
        "val_bomb_agreement": final_val_actor["bomb_agreement"],
        "val_joint_agreement": final_val_actor["joint_agreement"],
        "train_critic_mse": final_train_critic["mse"],
        "train_critic_explained_variance": final_train_critic["explained_variance"],
        "val_critic_mse": final_val_critic["mse"],
        "val_critic_rmse": final_val_critic["rmse"],
        "val_critic_explained_variance": final_val_critic["explained_variance"],
        "critic_bit_weights": [float(w) for w in critic.bit_head.weight.detach().cpu().reshape(-1)],
        "quantization_error": dataset_meta.get("quantization_error", {}),
        "seconds": round(time.perf_counter() - t_start, 2),
        "actor_history": actor_history,
        "critic_history": critic_history,
    }

    summary_path = os.path.join(output_dir, "fit_summary.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    return summary


def fit_linear_critic_baseline(
    data: dict[str, np.ndarray],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    *,
    ridge: float = 1e-4,
) -> dict[str, Any]:
    """Fit a ridge-regularized linear value baseline on ``[scalars, bits, 1]`` and report held-out metrics."""
    def _features(idx: np.ndarray) -> np.ndarray:
        sc = data["scalars"][idx].astype(np.float64)
        bt = data["bits"][idx].astype(np.float64)
        ones = np.ones((len(idx), 1), dtype=np.float64)
        return np.concatenate([sc, bt, ones], axis=1)

    x_tr = _features(train_idx)
    y_tr = data["returns"][train_idx].astype(np.float64)
    x_va = _features(val_idx)
    y_va = data["returns"][val_idx].astype(np.float64)

    d = x_tr.shape[1]
    reg = np.eye(d, dtype=np.float64) * float(ridge)
    reg[-1, -1] = 0.0  # Do not regularize intercept
    w = np.linalg.solve(x_tr.T @ x_tr + reg, x_tr.T @ y_tr)

    pred_tr = x_tr @ w
    pred_va = x_va @ w
    diff_tr = y_tr - pred_tr
    diff_va = y_va - pred_va
    var_tr = float(np.var(y_tr))
    var_va = float(np.var(y_va))
    return {
        "ridge": float(ridge),
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
        "train_mse": float(np.mean(diff_tr * diff_tr)),
        "train_explained_variance": float(1.0 - float(np.var(diff_tr)) / var_tr) if var_tr > 1e-12 else 0.0,
        "val_mse": float(np.mean(diff_va * diff_va)),
        "val_rmse": float(np.sqrt(float(np.mean(diff_va * diff_va)))),
        "val_explained_variance": float(1.0 - float(np.var(diff_va)) / var_va) if var_va > 1e-12 else 0.0,
        "weights": [float(v) for v in w],
    }


def fit_critic_only(
    dataset: dict[str, np.ndarray] | str | Sequence[str],
    actor_checkpoint_path: str,
    output_dir: str,
    *,
    val_fraction: float = 0.15,
    seed: int = 0,
    epochs: int = 20,
    patience: int = 5,
    batch_size: int = 512,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    max_grad_norm: float = 1.0,
    device: str = "cpu",
    init_critic_path: str | None = None,
    generation: int = 0,
    train_idx: np.ndarray | None = None,
    val_idx: np.ndarray | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Fit only ``CriticNetwork`` on returns while copying ``actor_checkpoint_path`` byte-identically."""
    if not os.path.isfile(actor_checkpoint_path):
        raise FileNotFoundError(f"Actor checkpoint not found: {actor_checkpoint_path}")
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs!r}")
    if patience < 1:
        raise ValueError(f"patience must be >= 1, got {patience!r}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")

    t_start = time.perf_counter()
    if isinstance(dataset, dict):
        data = dataset
        dataset_meta: dict[str, Any] = {}
    else:
        data, dataset_meta = load_imitation_dataset(dataset)

    if train_idx is None or val_idx is None:
        train_idx, val_idx = split_by_match_id(data["match_id"], val_fraction=val_fraction, seed=seed)
    else:
        train_idx = np.asarray(train_idx, dtype=np.int64)
        val_idx = np.asarray(val_idx, dtype=np.int64)
        if not set(data["match_id"][train_idx].tolist()).isdisjoint(set(data["match_id"][val_idx].tolist())):
            raise ValueError("train_idx and val_idx must not share any match_id")

    train_matches = int(len(np.unique(data["match_id"][train_idx])))
    val_matches = int(len(np.unique(data["match_id"][val_idx])))

    linear_baseline = fit_linear_critic_baseline(data, train_idx, val_idx)

    torch_device = torch.device(device)
    cuda_devices = [torch_device] if torch_device.type == "cuda" else []
    rng = np.random.default_rng(seed)

    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(int(seed))
        critic = CriticNetwork().to(torch_device)
        if init_critic_path is not None:
            payload = torch.load(init_critic_path, map_location=torch_device)
            sd = payload["critic"] if isinstance(payload, dict) and "critic" in payload else payload
            critic.load_state_dict(sd, strict=True)

        critic_opt = torch.optim.AdamW(critic.parameters(), lr=float(lr), weight_decay=float(weight_decay))
        critic_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            critic_opt, mode="min", factor=0.5, patience=max(1, patience // 2)
        )

        best_critic_val_mse = float("inf")
        best_critic_state = copy.deepcopy(critic.state_dict())
        best_critic_epoch = 0
        critic_bad_epochs = 0
        critic_history: list[dict[str, Any]] = []

        for epoch in range(1, epochs + 1):
            ep_t0 = time.perf_counter()
            critic.train()
            perm = train_idx[rng.permutation(len(train_idx))]
            for start in range(0, len(perm), batch_size):
                idx = perm[start : start + batch_size]
                sp = torch.as_tensor(data["spatial"][idx], dtype=torch.float32, device=torch_device)
                sc = torch.as_tensor(data["scalars"][idx], dtype=torch.float32, device=torch_device)
                bt = torch.as_tensor(data["bits"][idx], dtype=torch.float32, device=torch_device)
                ret = torch.as_tensor(data["returns"][idx], dtype=torch.float32, device=torch_device)

                critic_opt.zero_grad(set_to_none=True)
                pred = critic(sp, sc, bt)
                c_loss = F.mse_loss(pred, ret)
                c_loss.backward()
                if max_grad_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
                critic_opt.step()

            val_c = _eval_critic_split(critic, data, val_idx, batch_size, torch_device)
            critic_sched.step(val_c["mse"])
            ep_sec = time.perf_counter() - ep_t0

            critic_history.append(
                {
                    "epoch": epoch,
                    "lr": float(critic_opt.param_groups[0]["lr"]),
                    "val_mse": val_c["mse"],
                    "val_rmse": val_c["rmse"],
                    "val_explained_variance": val_c["explained_variance"],
                    "seconds": round(ep_sec, 2),
                }
            )

            if val_c["mse"] < best_critic_val_mse - 1e-6:
                best_critic_val_mse = val_c["mse"]
                best_critic_state = copy.deepcopy(critic.state_dict())
                best_critic_epoch = epoch
                critic_bad_epochs = 0
            else:
                critic_bad_epochs += 1

            if verbose:
                print(
                    f"[critic ep {epoch:02d}/{epochs}] val_mse={val_c['mse']:.5f} "
                    f"val_rmse={val_c['rmse']:.4f} val_ev={val_c['explained_variance']:.4f} ({ep_sec:.1f}s)",
                    flush=True,
                )

            if critic_bad_epochs >= patience:
                break

        critic.load_state_dict(best_critic_state)
        final_train_critic = _eval_critic_split(critic, data, train_idx, batch_size, torch_device)
        final_val_critic = _eval_critic_split(critic, data, val_idx, batch_size, torch_device)

    os.makedirs(output_dir, exist_ok=True)
    actor_ckpt_path = os.path.join(output_dir, f"checkpoint_gen_{int(generation):04d}.pt")
    critic_ckpt_path = os.path.join(output_dir, f"critic_gen_{int(generation):04d}.pt")
    critic_latest_path = os.path.join(output_dir, "critic_latest.pt")

    if os.path.abspath(actor_checkpoint_path) != os.path.abspath(actor_ckpt_path):
        shutil.copy2(actor_checkpoint_path, actor_ckpt_path)

    h_actor = hashlib.sha256()
    with open(actor_ckpt_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h_actor.update(chunk)
    actor_sha = h_actor.hexdigest()

    torch.save(critic.state_dict(), critic_ckpt_path)
    fresh_ppo_critic_opt = torch.optim.Adam(critic.parameters(), lr=3e-4, eps=1e-5, foreach=True)
    torch.save(
        {
            "generation": int(generation),
            "critic": critic.state_dict(),
            "optimizer": fresh_ppo_critic_opt.state_dict(),
        },
        critic_latest_path,
    )

    summary: dict[str, Any] = {
        "output_dir": output_dir,
        "source_actor_checkpoint": os.path.abspath(actor_checkpoint_path),
        "actor_checkpoint": actor_ckpt_path,
        "actor_sha256": actor_sha,
        "critic_checkpoint": critic_ckpt_path,
        "critic_latest": critic_latest_path,
        "generation": int(generation),
        "seed": int(seed),
        "val_fraction": float(val_fraction),
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
        "train_matches": train_matches,
        "val_matches": val_matches,
        "best_critic_epoch": best_critic_epoch,
        "train_critic_mse": final_train_critic["mse"],
        "train_critic_explained_variance": final_train_critic["explained_variance"],
        "val_critic_mse": final_val_critic["mse"],
        "val_critic_rmse": final_val_critic["rmse"],
        "val_critic_explained_variance": final_val_critic["explained_variance"],
        "critic_bit_weights": [float(w) for w in critic.bit_head.weight.detach().cpu().reshape(-1)],
        "linear_baseline": linear_baseline,
        "quantization_error": dataset_meta.get("quantization_error", {}),
        "seconds": round(time.perf_counter() - t_start, 2),
        "critic_history": critic_history,
    }

    summary_path = os.path.join(output_dir, "fit_summary.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    return summary
