"""Multi-Process Vectorized Self-Play PPO Trainer for 1v1 Bomberman.

Features:
- PPO with GAE (Generalized Advantage Estimation)
- Action Masking (syntax, self-trap placement filter, annealed threat-escape guidance)
- League Self-Play (70% latest, 20% past checkpoint, 10% heuristic)
- Escape-guidance schedule (threat-escape movement masking anneals 0.5 -> 0.0 over generations)
- Automatic Emergent Behavior Diagnostics
- Periodic Showcase Match Replay Recording (.npz)
"""

from __future__ import annotations
import glob
import hashlib
import json
import math
import os
import re
import shutil
import time
from datetime import datetime
from typing import Any, Sequence
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from bomberman_rl.engine.config import (
    MAX_TICKS,
    SUDDEN_DEATH_START_TICK,
    MoveAction,
    BombAction,
)
from bomberman_rl.rl.observation import SPATIAL_CHANNELS, SCALAR_DIM
from bomberman_rl.rl.rewards import DEFAULT_GAMMA
from bomberman_rl.replays.recorder import ReplayRecorder, ReplayEpisode, cleanup_replays
from bomberman_rl.training.evaluation import SCRIPTED_PLAYERS, run_ladder_evaluation
from bomberman_rl.training.network import (
    ActorCriticNetwork,
    BOMB_PLACE,
    CriticNetwork,
    critic_from_actor,
    CRITIC_PRIVILEGED_DIM,
)
from bomberman_rl.training.calibration import BitCalibration, DEFAULT_RIDGE
from bomberman_rl.training.diagnostics import (
    BehaviorDiagnostics,
    MatchStats,
    compute_interest_score,
    critic_health_metrics,
)
from bomberman_rl.training.vec_env import (
    DECISION_INTERVAL_TICKS,
    DEFAULT_OPPONENT_MIX,
    BombermanMatchEnv,
    SyncVectorEnv,
    AsyncVectorEnv,
    HeuristicOpponent,
    normalize_opponent_mix,
)
from bomberman_rl.training.archive import clean_training_data


ESCAPE_GUIDANCE_INITIAL_PROB: float = 0.5
ESCAPE_GUIDANCE_ANNEAL_GENERATIONS: int = 100

# Index of the "self kill-op" bit (the seat's own bomb would doom the opponent) in the privileged bits
SELF_KILL_OP_BIT: int = 2


def seed_everything(seed: int | None) -> None:
    """Seed the global NumPy and PyTorch random generators. No-op when ``seed`` is ``None``."""
    if seed is None:
        return
    s = int(seed)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def sha256_file(path: str) -> str:
    """Compute the SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_init_from_dir(init_dir: str) -> dict[str, Any]:
    """Locate the actor and critic checkpoint files in ``init_dir`` and compute their SHA-256 digests."""
    if not os.path.isdir(init_dir):
        raise FileNotFoundError(f"--init-from directory does not exist: {init_dir}")

    abs_dir = os.path.abspath(init_dir)
    actor_candidates: list[tuple[int, str]] = []
    for path in sorted(glob.glob(os.path.join(abs_dir, "checkpoint_gen_*.pt"))):
        m = re.search(r"checkpoint_gen_(\d+)\.pt$", os.path.basename(path))
        if m:
            actor_candidates.append((int(m.group(1)), path))
    if not actor_candidates:
        raise FileNotFoundError(
            f"No actor checkpoint ('checkpoint_gen_*.pt') found in --init-from directory '{init_dir}'."
        )
    actor_gen, actor_path = actor_candidates[-1]

    critic_gen_path = os.path.join(abs_dir, f"critic_gen_{actor_gen:04d}.pt")
    critic_latest_path = os.path.join(abs_dir, "critic_latest.pt")
    if os.path.isfile(critic_gen_path):
        critic_path = critic_gen_path
    elif os.path.isfile(critic_latest_path):
        critic_path = critic_latest_path
    else:
        raise FileNotFoundError(
            f"No critic checkpoint ('critic_gen_{actor_gen:04d}.pt' or 'critic_latest.pt') found in "
            f"--init-from directory '{init_dir}'."
        )

    return {
        "dir": abs_dir,
        "generation": actor_gen,
        "actor_path": actor_path,
        "critic_path": critic_path,
        "actor_sha256": sha256_file(actor_path),
        "critic_sha256": sha256_file(critic_path),
    }


def _extract_critic_state_dict(
    payload: Any,
    critic_path: str,
    expected_generation: int | None = None,
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError(f"Critic checkpoint '{critic_path}' is not a dict/state_dict.")
    if "critic" in payload and isinstance(payload["critic"], dict):
        if expected_generation is not None and "generation" in payload:
            if int(payload["generation"]) != int(expected_generation):
                raise ValueError(
                    f"Critic checkpoint '{critic_path}' has generation {payload['generation']}, "
                    f"expected {expected_generation}."
                )
        state_dict = payload["critic"]
    else:
        state_dict = payload
    if "bit_head.weight" not in state_dict:
        raise ValueError(f"Critic checkpoint '{critic_path}' is missing required 'bit_head.weight'.")
    return state_dict


def validate_init_from_dir(init_dir: str) -> dict[str, Any]:
    """Validate that ``init_dir`` contains loadable actor and critic checkpoints with matching shapes."""
    info = resolve_init_from_dir(init_dir)
    with torch.random.fork_rng():
        actor_sd = torch.load(info["actor_path"], map_location="cpu")
        if not isinstance(actor_sd, dict):
            raise ValueError(f"Actor checkpoint '{info['actor_path']}' is not a state_dict.")
        ActorCriticNetwork().load_state_dict(actor_sd, strict=True)

        critic_payload = torch.load(info["critic_path"], map_location="cpu")
        critic_sd = _extract_critic_state_dict(
            critic_payload, info["critic_path"], expected_generation=info["generation"]
        )
        CriticNetwork().load_state_dict(critic_sd, strict=True)
    return info


def update_best_rule_bot_checkpoint(
    checkpoint_dir: str,
    generation: int,
    checkpoint_path: str,
    ladder_rows: Sequence[dict[str, Any]],
) -> dict[str, Any] | None:
    """Update ``best_checkpoint.pt`` and ``best_checkpoint.json`` if this generation beats the best rule_bot margin."""
    rule_bot_row = next((r for r in ladder_rows if r.get("opponent") == "rule_bot"), None)
    if rule_bot_row is None:
        return None

    margin = float(rule_bot_row["margin"])
    meta_path = os.path.join(checkpoint_dir, "best_checkpoint.json")
    best_pt_path = os.path.join(checkpoint_dir, "best_checkpoint.pt")

    prev_margin: float | None = None
    if os.path.isfile(meta_path):
        with open(meta_path, "r", encoding="utf-8") as fh:
            prev_meta = json.load(fh)
        prev_margin = float(prev_meta["margin"])

    if prev_margin is not None and margin <= prev_margin:
        return None

    tmp_pt = best_pt_path + ".tmp"
    shutil.copy2(checkpoint_path, tmp_pt)
    os.replace(tmp_pt, best_pt_path)

    record = {
        "generation": int(generation),
        "opponent": "rule_bot",
        "margin": margin,
        "standard_error": float(rule_bot_row.get("standard_error", rule_bot_row.get("margin_se", 0.0))),
        "wins": int(rule_bot_row.get("wins", 0)),
        "losses": int(rule_bot_row.get("losses", 0)),
        "draws": int(rule_bot_row.get("draws", 0)),
        "seeds": int(rule_bot_row.get("seeds", 0)),
        "checkpoint": os.path.basename(checkpoint_path),
    }
    tmp_meta = meta_path + ".tmp"
    with open(tmp_meta, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp_meta, meta_path)
    return record


def escape_guidance_prob_for_generation(generation: int) -> float:
    """Linearly anneal escape-guidance masking from 0.5 at gen 0 to 0.0 at gen 100."""
    progress = min(1.0, max(0.0, generation / ESCAPE_GUIDANCE_ANNEAL_GENERATIONS))
    return ESCAPE_GUIDANCE_INITIAL_PROB * (1.0 - progress)


def place_metrics(
    critic_bits: torch.Tensor, actions: torch.Tensor, learning_mask: torch.Tensor
) -> dict[str, int | float | None]:
    """Bomb-placement statistics over the learning samples of a rollout.

    ``critic_bits`` is ``[..., CRITIC_PRIVILEGED_DIM]``, ``actions`` ``[..., 2]`` (move, bomb) and
    ``learning_mask`` ``[...]``. Returns ``n_self_kill_op`` (learning samples with the self kill-op bit set),
    ``place_given_self_kill_op`` (share of those whose bomb action is PLACE_BOMB, ``None`` without any) and
    ``place_base_rate`` (share of all learning samples that place, ``None`` without any).
    """
    mask = learning_mask.reshape(-1)
    placed = actions.reshape(-1, 2)[mask][:, 1] == BOMB_PLACE
    kill_op = critic_bits.reshape(-1, CRITIC_PRIVILEGED_DIM)[mask][:, SELF_KILL_OP_BIT] > 0.5
    n_learning, n_placed, n_kill_op, n_kill_op_placed = torch.stack(
        [
            torch.tensor(placed.numel()),
            placed.sum().cpu(),
            kill_op.sum().cpu(),
            (placed & kill_op).sum().cpu(),
        ]
    ).tolist()
    return {
        "n_self_kill_op": int(n_kill_op),
        "place_given_self_kill_op": n_kill_op_placed / n_kill_op if n_kill_op > 0 else None,
        "place_base_rate": n_placed / n_learning if n_learning > 0 else None,
    }


def compute_gae_advantages(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    truncated: torch.Tensor,
    last_value: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> torch.Tensor:
    """Generalized Advantage Estimation over ``[T, B]`` rollout buffers.

    A step is truly terminal only if ``done`` and not ``truncated``; truncated
    steps bootstrap from the next value estimate. The GAE trace is always cut at
    ``done`` so advantages never propagate across episode boundaries.
    """
    T = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros_like(last_value)
    for t in reversed(range(T)):
        next_val = last_value if t == T - 1 else values[t + 1]
        is_terminated = dones[t] & ~truncated[t]
        next_non_terminal = 1.0 - is_terminated.float()
        next_non_done = 1.0 - dones[t].float()
        delta = rewards[t] + gamma * next_val * next_non_terminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_non_done * last_gae
        advantages[t] = last_gae
    return advantages


def match_end_reason(stats: MatchStats, *, done: bool = True, truncated: bool = False) -> str:
    """Return the replay ``end_reason`` metadata label for a match."""
    if not done:
        return "time_limit"
    if stats.winner == 0:
        return "tiebreak_p0" if stats.tiebreak > 0 else "win_p0"
    if stats.winner == 1:
        return "tiebreak_p1" if stats.tiebreak > 0 else "win_p1"
    if truncated or stats.timeout:
        return "time_limit"
    return "double_ko"


class PPOTrainer:
    """Vectorized Self-Play PPO Trainer with League Opponent Pool.

    Does not mutate the global NumPy or PyTorch RNGs; callers who want a repeatable run must
    call ``seed_everything(seed)`` before constructing ``PPOTrainer(seed=seed)``. Match board
    seeds are derived independently per environment from ``(seed, env_idx, generation)`` via
    ``np.random.SeedSequence`` (or OS entropy when ``seed`` is ``None``).
    """

    def __init__(
        self,
        policy: ActorCriticNetwork | None = None,
        critic: CriticNetwork | None = None,
        critic_warmup_generations: int = 0,
        critic_calibration_generations: int = 0,
        critic_epochs: int | None = None,
        num_envs: int = 8,
        rollout_steps: int = 512,
        total_generations: int = 500,
        learning_rate: float = 3e-4,
        gamma: float = DEFAULT_GAMMA,
        gae_lambda: float = 0.95,
        clip_ratio: float = 0.2,
        value_loss_coef: float = 0.5,
        entropy_coef_move: float = 0.002,
        entropy_coef_bomb: float = 0.01,
        max_grad_norm: float = 0.5,
        num_epochs: int = 4,
        minibatch_size: int = 64,
        checkpoint_dir: str = "./checkpoints",
        replays_dir: str = "./replays",
        showcase_interval: int = 10,
        start_generation: int = 0,
        clean_existing: bool = False,
        device: str = "cpu",
        use_async: bool = False,
        seed: int | None = 42,
        show_telemetry: bool = False,
        max_episode_ticks: int = MAX_TICKS,
        opponent_mix: Sequence[float] = DEFAULT_OPPONENT_MIX,
        decision_interval: int = DECISION_INTERVAL_TICKS,
        sudden_death_start: int | None = None,
        double_ko_tiebreak: bool = False,
        stat_reward: str = "pbrs",
        num_workers: int | None = None,
        ladder_every: int = 0,
        ladder_opponents: Sequence[str] = (),
        ladder_seeds: int = 64,
        ladder_seed: int = 0,
        ladder_batch_size: int = 32,
        escape_guidance: bool = True,
        fixed_opponents: Sequence[str] = (),
        final_learning_rate: float | None = None,
    ) -> None:
        if num_workers is not None and num_workers < 1:
            raise ValueError(f"num_workers must be >= 1, got {num_workers!r}")
        if int(ladder_every) < 0:
            raise ValueError(f"ladder_every must be >= 0, got {ladder_every!r}")
        if int(ladder_seeds) < 1:
            raise ValueError(f"ladder_seeds must be >= 1, got {ladder_seeds!r}")
        self.device = torch.device(device)
        self.num_envs = num_envs
        self.num_workers = min(num_envs, 8) if num_workers is None else int(num_workers)
        self.ladder_every = int(ladder_every)
        self.ladder_seeds = int(ladder_seeds)
        self.ladder_seed = int(ladder_seed)
        self.ladder_batch_size = int(ladder_batch_size)
        # Off for a policy that already escapes on its own: under guidance it is not trained on the escapes it needs.
        self.escape_guidance = bool(escape_guidance)
        ordered_ladder_opps: list[str] = ["rule_bot"]
        for spec in ladder_opponents:
            if spec not in ordered_ladder_opps:
                if spec not in SCRIPTED_PLAYERS and not os.path.isfile(spec):
                    raise FileNotFoundError(f"Ladder opponent checkpoint does not exist: {spec}")
                ordered_ladder_opps.append(spec)
        self.ladder_opponents: list[str] = ordered_ladder_opps
        self._ladder_opponent_cache: dict[str, ActorCriticNetwork] = {}
        self.rollout_steps = rollout_steps
        self.total_generations = total_generations
        self.start_generation = start_generation
        self.critic_warmup_generations = int(critic_warmup_generations)
        self.critic_calibration_generations = int(critic_calibration_generations)
        if self.critic_calibration_generations < 0:
            raise ValueError("critic_calibration_generations must be non-negative")
        self.calibration = BitCalibration()
        self.learning_rate = learning_rate
        if final_learning_rate is not None and not 0.0 < final_learning_rate <= learning_rate:
            raise ValueError(
                f"final_learning_rate must be above 0 and at most the learning rate {learning_rate}, got {final_learning_rate}"
            )
        self.final_learning_rate = final_learning_rate
        self.gamma = gamma
        self.decision_interval = decision_interval
        # Discount per decision step: one decision spans decision_interval ticks of per-tick gamma
        self.decision_gamma = gamma ** decision_interval
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.value_loss_coef = value_loss_coef
        self.entropy_coef_move = entropy_coef_move
        self.entropy_coef_bomb = entropy_coef_bomb
        self.max_grad_norm = max_grad_norm
        self.num_epochs = num_epochs
        self.critic_epochs = num_epochs if critic_epochs is None else int(critic_epochs)
        if not 1 <= self.critic_epochs <= self.num_epochs:
            raise ValueError(f"critic_epochs must be in [1, num_epochs={self.num_epochs}], got {critic_epochs}")
        self.minibatch_size = minibatch_size
        self.checkpoint_dir = checkpoint_dir
        self.replays_dir = replays_dir
        self.showcase_interval = showcase_interval
        self.seed = seed
        self.show_telemetry = show_telemetry
        self.max_episode_ticks = max_episode_ticks
        self.sudden_death_start = sudden_death_start
        self.double_ko_tiebreak = bool(double_ko_tiebreak)
        self.stat_reward = stat_reward
        self.opponent_mix = normalize_opponent_mix(opponent_mix)
        # Private generator for unbiased replay sampling; never touches global NumPy state
        self._replay_rng = np.random.default_rng(seed)

        if clean_existing:
            clean_training_data(self.checkpoint_dir, self.replays_dir)

        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.replays_dir, exist_ok=True)

        if policy is None:
            self.policy = ActorCriticNetwork().to(self.device)
        else:
            self.policy = policy.to(self.device)

        if critic is None:
            self.critic = critic_from_actor(self.policy).to(self.device)
        else:
            self.critic = critic.to(self.device)

        self.optimizer = optim.Adam(self.policy.parameters(), lr=self.learning_rate, eps=1e-5, foreach=True)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=self.learning_rate, eps=1e-5, foreach=True)
        # True once critic_latest.pt has been loaded; the critic's heads are then never overwritten from the actor
        self._critic_loaded_from_checkpoint = False
        self.diagnostics = BehaviorDiagnostics()

        # Checkpoint cache for historical opponent pool
        self._checkpoint_cache: dict[str, ActorCriticNetwork] = {}
        self._heuristic_opponent = HeuristicOpponent(seed=seed)
        # When given, these files replace the run's own past checkpoints as opponents. Loaded here so that a bad
        # file stops the run before the first generation.
        self.fixed_opponents: list[str] = list(fixed_opponents)
        for path in self.fixed_opponents:
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Fixed opponent checkpoint does not exist: {path}")
            self.get_opponent_policy(path)

        # Persistent environment state across generations
        self._last_obs_0: dict[str, np.ndarray] | None = None
        self._last_mask_0: dict[str, np.ndarray] | None = None
        self._last_obs_1: dict[str, np.ndarray] | None = None
        self._last_mask_1: dict[str, np.ndarray] | None = None
        self._last_infos: list[dict[str, Any]] | None = None

        # Running episode trajectories for interest score calculation
        self._episode_trajectories: list[ReplayRecorder] = [
            ReplayRecorder(
                metadata={
                    "fps": 20,
                    "generation": self.start_generation,
                    "env_idx": i,
                    "agent_p0": f"policy_gen_{self.start_generation:04d}",
                    "agent_p1": f"policy_gen_{self.start_generation:04d}",
                }
            )
            for i in range(self.num_envs)
        ]

        # Pre-allocate rollout tensors for 2 * num_envs (Slot 0..N-1: Player 0, Slot N..2N-1: Player 1)
        buf_envs = 2 * self.num_envs
        self.buf_spatial = torch.zeros(
            (self.rollout_steps, buf_envs, SPATIAL_CHANNELS, 9, 9), dtype=torch.float32, device=self.device
        )
        self.buf_scalars = torch.zeros(
            (self.rollout_steps, buf_envs, SCALAR_DIM), dtype=torch.float32, device=self.device
        )
        self.buf_actions = torch.zeros(
            (self.rollout_steps, buf_envs, 2), dtype=torch.int64, device=self.device
        )
        self.buf_log_probs = torch.zeros(
            (self.rollout_steps, buf_envs), dtype=torch.float32, device=self.device
        )
        self.buf_values = torch.zeros(
            (self.rollout_steps, buf_envs), dtype=torch.float32, device=self.device
        )
        self.buf_rewards = torch.zeros(
            (self.rollout_steps, buf_envs), dtype=torch.float32, device=self.device
        )
        self.buf_dones = torch.zeros(
            (self.rollout_steps, buf_envs), dtype=torch.bool, device=self.device
        )
        self.buf_truncated = torch.zeros(
            (self.rollout_steps, buf_envs), dtype=torch.bool, device=self.device
        )
        self.buf_mask_move = torch.zeros(
            (self.rollout_steps, buf_envs, 5), dtype=torch.bool, device=self.device
        )
        self.buf_mask_bomb = torch.zeros(
            (self.rollout_steps, buf_envs, 2), dtype=torch.bool, device=self.device
        )
        self.buf_advantages = torch.zeros(
            (self.rollout_steps, buf_envs), dtype=torch.float32, device=self.device
        )
        self.buf_is_learning = torch.zeros(
            (self.rollout_steps, buf_envs), dtype=torch.bool, device=self.device
        )
        self.buf_critic = torch.zeros(
            (self.rollout_steps, buf_envs, CRITIC_PRIVILEGED_DIM), dtype=torch.float32, device=self.device
        )
        self.buf_decisive_terminal = torch.zeros(
            (self.rollout_steps, buf_envs), dtype=torch.bool, device=self.device
        )

        # Initialize Vectorized Environment (recording runs inside the workers during training)
        vec_kwargs: dict[str, Any] = dict(
            num_envs=num_envs,
            seed=seed,
            escape_guidance_prob=self._escape_guidance_prob(start_generation),
            max_episode_ticks=self.max_episode_ticks,
            gamma=self.gamma,
            opponent_mix=self.opponent_mix,
            decision_interval=self.decision_interval,
            sudden_death_start=self.sudden_death_start,
            double_ko_tiebreak=self.double_ko_tiebreak,
            stat_reward=self.stat_reward,
            record_replays=True,
            start_generation=self.start_generation,
        )
        if use_async:
            vec_kwargs["num_workers"] = self.num_workers
            self.vec_env: SyncVectorEnv | AsyncVectorEnv = AsyncVectorEnv(**vec_kwargs)
        else:
            self.vec_env = SyncVectorEnv(**vec_kwargs)

    def toggle_telemetry(self, show: bool | None = None) -> bool:
        """Toggle showing/hiding telemetry table during training."""
        if show is not None:
            self.show_telemetry = bool(show)
        else:
            self.show_telemetry = not self.show_telemetry
        return self.show_telemetry

    def get_past_checkpoints(self, max_generation: int | None = None) -> list[str]:
        """Retrieve sorted list of existing checkpoint files, optionally capped at max_generation."""
        pattern = os.path.join(self.checkpoint_dir, "checkpoint_gen_*.pt")
        ckpts = sorted(glob.glob(pattern))
        if max_generation is None:
            return ckpts
        filtered = []
        for c in ckpts:
            match = re.search(r"checkpoint_gen_(\d+)\.pt", os.path.basename(c))
            if match and int(match.group(1)) <= max_generation:
                filtered.append(c)
        return filtered

    def get_opponent_policy(self, checkpoint_path: str) -> ActorCriticNetwork:
        """Load and cache an opponent checkpoint policy."""
        if checkpoint_path not in self._checkpoint_cache:
            model = ActorCriticNetwork().to(self.device)
            state_dict = torch.load(checkpoint_path, map_location=self.device)
            model.load_state_dict(state_dict)
            model.eval()
            self._checkpoint_cache[checkpoint_path] = model
        return self._checkpoint_cache[checkpoint_path]

    def save_checkpoint(self, generation: int) -> str:
        """Save model checkpoint for the current generation."""
        path = os.path.join(self.checkpoint_dir, f"checkpoint_gen_{generation:04d}.pt")
        torch.save(self.policy.state_dict(), path)
        torch.save(
            {"generation": generation, "optimizer": self.optimizer.state_dict()},
            os.path.join(self.checkpoint_dir, "optimizer_latest.pt"),
        )
        torch.save(
            self.critic.state_dict(),
            os.path.join(self.checkpoint_dir, f"critic_gen_{generation:04d}.pt"),
        )
        torch.save(
            {
                "generation": generation,
                "critic": self.critic.state_dict(),
                "optimizer": self.critic_optimizer.state_dict(),
            },
            os.path.join(self.checkpoint_dir, "critic_latest.pt"),
        )
        return path

    def cleanup_replays(self, keep_count: int = 100) -> list[str]:
        """Keep only the most recent keep_count .npz files in replays_dir, purging older ones."""
        return cleanup_replays(self.replays_dir, max_replays=keep_count)

    @staticmethod
    def _optimizer_state_matches(optimizer: optim.Optimizer, saved: dict[str, Any]) -> bool:
        """Whether a saved optimizer state dict has the optimizer's parameter-group layout and tensor shapes."""
        saved_groups = saved.get("param_groups", [])
        groups = optimizer.param_groups
        if len(saved_groups) != len(groups):
            return False
        if any(len(sg["params"]) != len(g["params"]) for sg, g in zip(saved_groups, groups)):
            return False
        saved_ids = [pid for sg in saved_groups for pid in sg["params"]]
        params = [p for g in groups for p in g["params"]]
        for pid, param in zip(saved_ids, params):
            for value in saved.get("state", {}).get(pid, {}).values():
                if isinstance(value, torch.Tensor) and value.dim() > 0 and value.shape != param.shape:
                    return False
        return True

    def load_checkpoint(self, checkpoint_path_or_latest: str) -> int:
        """Load policy weights from a checkpoint file or the latest checkpoint in checkpoint_dir.

        Returns:
            The next generation number to resume training from.
        """
        if checkpoint_path_or_latest == "latest":
            ckpts = self.get_past_checkpoints()
            if not ckpts:
                raise FileNotFoundError(
                    f"No checkpoints found in {self.checkpoint_dir} matching 'checkpoint_gen_*.pt'."
                )
            path = ckpts[-1]
        else:
            path = checkpoint_path_or_latest

        if not os.path.isfile(path):
            raise FileNotFoundError(f"Checkpoint file does not exist: {path}")

        state_dict = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(state_dict)

        # Parse generation number from filename (e.g. checkpoint_gen_0042.pt)
        filename = os.path.basename(path)
        match = re.search(r"checkpoint_gen_(\d+)\.pt", filename)
        loaded_generation = int(match.group(1)) if match else None
        self.start_generation = loaded_generation + 1 if loaded_generation is not None else 0

        optimizer_path = os.path.join(self.checkpoint_dir, "optimizer_latest.pt")
        if os.path.isfile(optimizer_path):
            payload = torch.load(optimizer_path, map_location=self.device)
            if loaded_generation is not None and int(payload["generation"]) == loaded_generation:
                if self._optimizer_state_matches(self.optimizer, payload["optimizer"]):
                    self.optimizer.load_state_dict(payload["optimizer"])
                else:
                    print(
                        "Actor optimizer state in optimizer_latest.pt does not match the current parameters; "
                        "starting with empty Adam state."
                    )

        critic_latest_path = os.path.join(self.checkpoint_dir, "critic_latest.pt")
        loaded_critic = False
        if os.path.isfile(critic_latest_path):
            c_payload = torch.load(critic_latest_path, map_location=self.device)
            if (
                loaded_generation is not None
                and int(c_payload["generation"]) == loaded_generation
                and "bit_head.weight" in c_payload["critic"]
            ):
                self.critic.load_state_dict(c_payload["critic"])
                self.critic_optimizer.load_state_dict(c_payload["optimizer"])
                loaded_critic = True
        self._critic_loaded_from_checkpoint = loaded_critic

        if not loaded_critic:
            self.critic = critic_from_actor(self.policy).to(self.device)
            self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=self.learning_rate, eps=1e-5, foreach=True)
            print(f"Building fresh critic from actor at generation {loaded_generation}")

        return self.start_generation

    def init_from_dir(self, init_dir: str) -> dict[str, Any]:
        """Initialize actor and critic weights from ``init_dir`` for a fresh run at generation 0.

        Resets both optimizers to empty state and never modifies ``init_dir``.
        """
        info = resolve_init_from_dir(init_dir)
        actor_sd = torch.load(info["actor_path"], map_location=self.device)
        if not isinstance(actor_sd, dict):
            raise ValueError(f"Actor checkpoint '{info['actor_path']}' is not a state_dict.")
        self.policy.load_state_dict(actor_sd, strict=True)

        critic_payload = torch.load(info["critic_path"], map_location=self.device)
        critic_sd = _extract_critic_state_dict(
            critic_payload, info["critic_path"], expected_generation=info["generation"]
        )
        self.critic.load_state_dict(critic_sd, strict=True)

        self.optimizer = optim.Adam(self.policy.parameters(), lr=self.learning_rate, eps=1e-5, foreach=True)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=self.learning_rate, eps=1e-5, foreach=True)
        self.start_generation = 0
        self._critic_loaded_from_checkpoint = True
        return info

    def _escape_guidance_prob(self, generation: int) -> float:
        return escape_guidance_prob_for_generation(generation) if self.escape_guidance else 0.0

    def run_training_ladder(self, generation: int, ckpt_path: str) -> list[dict[str, Any]]:
        """Evaluate the current policy on the fixed ladder, append to ``ladder.jsonl``, and update ``best_checkpoint.pt``."""
        cuda_devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=cuda_devices):
            opponents: list[tuple[str | ActorCriticNetwork, str]] = []
            for spec in self.ladder_opponents:
                if spec in SCRIPTED_PLAYERS:
                    opponents.append((spec, spec))
                else:
                    if spec not in self._ladder_opponent_cache:
                        model = ActorCriticNetwork().to(self.device)
                        model.load_state_dict(torch.load(spec, map_location=self.device))
                        model.eval()
                        self._ladder_opponent_cache[spec] = model
                    opponents.append((self._ladder_opponent_cache[spec], spec))

        rows = run_ladder_evaluation(
            self.policy,
            opponents,
            num_seeds=self.ladder_seeds,
            seed=self.ladder_seed,
            max_episode_ticks=self.max_episode_ticks,
            device=str(self.device),
            greedy=False,
            greedy_move=False,
            sudden_death_start=SUDDEN_DEATH_START_TICK,
            double_ko_tiebreak=True,
            batch_size=self.ladder_batch_size,
        )

        ladder_path = os.path.join(self.checkpoint_dir, "ladder.jsonl")
        logged_rows: list[dict[str, Any]] = []
        with open(ladder_path, "a", encoding="utf-8") as fh:
            for r in rows:
                entry = {
                    "generation": int(generation),
                    "opponent": r["opponent"],
                    "seeds": int(r["seeds"]),
                    "matches": int(r["matches"]),
                    "wins": int(r["wins"]),
                    "losses": int(r["losses"]),
                    "draws": int(r["draws"]),
                    "margin": float(r["margin"]),
                    "standard_error": float(r["standard_error"]),
                    "before_sudden_death": float(r["before_sudden_death"]),
                    "seconds": float(r["seconds"]),
                }
                fh.write(json.dumps(entry) + "\n")
                logged_rows.append(entry)

        best_update = update_best_rule_bot_checkpoint(
            self.checkpoint_dir,
            generation=generation,
            checkpoint_path=ckpt_path,
            ladder_rows=logged_rows,
        )
        for entry in logged_rows:
            print(
                f" [Ladder Gen {generation:04d}] vs {entry['opponent']}: "
                f"W/L/D {entry['wins']}/{entry['losses']}/{entry['draws']} | "
                f"Margin {entry['margin']:+.3f} +- {entry['standard_error']:.3f} ({entry['seconds']:.1f}s)"
            )
        if best_update is not None:
            print(
                f" New best_checkpoint.pt at Gen {generation:04d} "
                f"(rule_bot margin {best_update['margin']:+.3f} +- {best_update['standard_error']:.3f})"
            )
        return logged_rows

    @property
    def bit_weights(self) -> list[float]:
        """The four weights of the critic's direct privileged-bit path."""
        return [float(w) for w in self.critic.bit_head.weight.detach().cpu().reshape(-1)]

    def finalize_calibration(self, generation: int, ridge: float = DEFAULT_RIDGE) -> dict[str, Any]:
        """Add the solved increment to ``critic.bit_head.weight`` and write ``calibration.json``.

        The increment is measured against the values the rollout critic reported, ``bit_head`` included, so
        it is applied on top of the existing weights. Returns the written record.
        """
        increment = self.calibration.increment(ridge)
        with torch.no_grad():
            head = self.critic.bit_head.weight
            head.add_(torch.as_tensor(increment, dtype=head.dtype, device=head.device).reshape_as(head))
        record = {
            "generation": int(generation),
            "weights": self.bit_weights,
            "increment": [float(x) for x in increment],
            "counts": [int(x) for x in self.calibration.counts],
            "residual_std": [float(x) for x in self.calibration.residual_std()],
        }
        with open(os.path.join(self.checkpoint_dir, "calibration.json"), "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)
        print(
            f"Critic calibration at generation {generation}: weights {np.round(record['weights'], 4).tolist()} | "
            f"increment {np.round(record['increment'], 4).tolist()} | counts {record['counts']} | "
            f"residual std {np.round(record['residual_std'], 4).tolist()}"
        )
        return record

    def run_showcase_match(
        self,
        generation: int,
        save_path: str | None = None,
    ) -> str:
        """Run an exhibition match with full telemetry recorded to a compressed .npz replay."""
        recorder = ReplayRecorder(
            metadata={
                "fps": 20,
                "generation": generation,
                "agent_p0": f"policy_gen_{generation:04d}",
                "agent_p1": f"policy_gen_{generation:04d}",
            },
        )

        showcase_seed = None if self.seed is None else self.seed + generation * 1000 + 7
        env = BombermanMatchEnv(
            seed=showcase_seed,
            escape_guidance_prob=0.0,
            opponent_mix=(1.0, 0.0, 0.0),
            gamma=self.gamma,
            decision_interval=self.decision_interval,
            sudden_death_start=self.sudden_death_start,
            double_ko_tiebreak=self.double_ko_tiebreak,
            stat_reward=self.stat_reward,
        )
        obs_0, mask_0, obs_1, mask_1, _ = env.reset(seed=showcase_seed)

        max_ticks = 1000
        done = False
        info: dict[str, Any] = {}

        self.policy.eval()
        self.critic.eval()

        while not done and env.env.state.tick < max_ticks:
            with torch.no_grad():
                act_0, _, _, probs_0 = self.policy.get_action(
                    obs_0["spatial"], obs_0["scalars"], mask_0["move_mask"], mask_0["bomb_mask"],
                    bits=obs_0["critic"],
                )
                act_1, _, _, probs_1 = self.policy.get_action(
                    obs_1["spatial"], obs_1["scalars"], mask_1["move_mask"], mask_1["bomb_mask"],
                    bits=obs_1["critic"],
                )
                v_0 = self.critic(obs_0["spatial"], obs_0["scalars"], obs_0["critic"])
                v_1 = self.critic(obs_1["spatial"], obs_1["scalars"], obs_1["critic"])

            p0_act = (int(act_0[0, 0].item()), int(act_0[0, 1].item()))
            p1_act = (int(act_1[0, 0].item()), int(act_1[0, 1].item()))

            p0_p = np.concatenate([probs_0["move"][0].cpu().numpy(), probs_0["bomb"][0].cpu().numpy()])
            p1_p = np.concatenate([probs_1["move"][0].cpu().numpy(), probs_1["bomb"][0].cpu().numpy()])
            val_0 = float(v_0[0].item() if v_0.dim() > 0 else v_0.item())
            val_1 = float(v_1[0].item() if v_1.dim() > 0 else v_1.item())

            obs_0, _, term, trunc, info, mask_0, obs_1, mask_1 = env.step(p0_act, p1_act)
            done = term or trunc

            # One frame per physics tick; the decision's probabilities and values repeat across its ticks
            for frame_state, frame_actions, tel_0, tel_1 in info["frames"]:
                recorder.record_frame(
                    state=frame_state,
                    actions=list(frame_actions),
                    action_probs_p0=p0_p,
                    action_probs_p1=p1_p,
                    value_p0=val_0,
                    value_p1=val_1,
                    rewards_p0=tel_0,
                    rewards_p1=tel_1,
                )

        # A finished match reports its statistics and final state; a match cut off by the tick cap is still running
        stats = info["match_stats"] if done else env._match_stats
        final_state = info["final_state"] if done else env.env.state
        recorder.metadata["end_reason"] = match_end_reason(stats, done=done)
        recorder.metadata["max_episode_ticks"] = int(env.max_episode_ticks)

        # Record final frame
        recorder.record_frame(
            state=final_state,
            actions=[(0, 0), (0, 0)],
            action_probs_p0=None,
            action_probs_p1=None,
            value_p0=0.0,
            value_p1=0.0,
            rewards_p0=None,
            rewards_p1=None,
        )

        score = compute_interest_score(
            bricks_destroyed=stats.bricks_destroyed,
            powerups_collected=stats.powerups_collected,
            kicks_executed=stats.kicks_executed,
            match_duration_ticks=stats.ticks,
        )
        if save_path is None:
            filename = f"gen_{generation:04d}_score_{score:.1f}.npz"
            save_path = os.path.join(self.replays_dir, filename)

        recorder.save(save_path)
        self.policy.train()
        self.critic.train()
        return save_path

    def _learning_rate_at(self, generation: int, final: float) -> float:
        """Linear from ``learning_rate`` at generation 0 to ``final`` at the last generation of the run."""
        progress = min(1.0, generation / max(1, self.total_generations - 1))
        return self.learning_rate + progress * (final - self.learning_rate)

    def train_generation(self, generation: int) -> dict[str, Any]:
        """Execute rollouts for 1 generation and perform PPO updates."""
        self.policy.train()
        self.critic.train()
        self.diagnostics.reset()

        if self.final_learning_rate is not None:
            scheduled_lr = self._learning_rate_at(generation, self.final_learning_rate)
            for group in (*self.optimizer.param_groups, *self.critic_optimizer.param_groups):
                group["lr"] = scheduled_lr

        if generation == self.start_generation and not self._critic_loaded_from_checkpoint:
            # Sync critic_head if caller or test fixture explicitly altered policy.critic_head after init
            if not torch.equal(self.policy.critic_head.weight, self.critic.critic_head.weight):
                with torch.no_grad():
                    self.critic.critic_head.weight.copy_(self.policy.critic_head.weight)
            if not torch.equal(self.policy.critic_head.bias, self.critic.critic_head.bias):
                with torch.no_grad():
                    self.critic.critic_head.bias.copy_(self.policy.critic_head.bias)

        calibration_end = self.start_generation + self.critic_calibration_generations
        calibrating = generation < calibration_end
        if calibrating and generation == self.start_generation:
            self.calibration.reset()

        # Track best episode trajectory by interest score for this generation
        highest_interest_score = 0.0
        best_episode_trajectory: ReplayEpisode | None = None

        # Uniform reservoir sample (size 1) over all episodes finished this generation
        finished_episodes = 0
        sample_episode: ReplayEpisode | None = None

        # Escape guidance is a pure function of the generation index, or off
        escape_guidance_prob = self._escape_guidance_prob(generation)
        self.vec_env.set_escape_guidance(escape_guidance_prob)
        self.vec_env.set_generation(generation)

        # Candidate pool of checkpoints: the fixed opponents, or up to 20 most recent prior to this generation
        past_checkpoints = self.fixed_opponents or self.get_past_checkpoints(max_generation=generation - 1)[-20:]
        self.vec_env.set_opponent_pool(past_checkpoints)

        # Initialize or continue persistent environments across generation boundaries
        if self._last_obs_0 is None:
            self._last_obs_0, self._last_mask_0, self._last_obs_1, self._last_mask_1, self._last_infos = (
                self.vec_env.reset(past_checkpoint_paths=past_checkpoints if past_checkpoints else None)
            )

        obs_0 = self._last_obs_0
        mask_0 = self._last_mask_0
        obs_1 = self._last_obs_1
        mask_1 = self._last_mask_1
        infos = self._last_infos

        # Rollout loop
        for step in range(self.rollout_steps):
            t_spatial_0 = torch.as_tensor(obs_0["spatial"], dtype=torch.float32, device=self.device)
            t_scalars_0 = torch.as_tensor(obs_0["scalars"], dtype=torch.float32, device=self.device)
            t_critic_0 = torch.as_tensor(obs_0["critic"], dtype=torch.float32, device=self.device)
            t_mask_move_0 = torch.as_tensor(mask_0["move_mask"], dtype=torch.bool, device=self.device)
            t_mask_bomb_0 = torch.as_tensor(mask_0["bomb_mask"], dtype=torch.bool, device=self.device)

            t_spatial_1 = torch.as_tensor(obs_1["spatial"], dtype=torch.float32, device=self.device)
            t_scalars_1 = torch.as_tensor(obs_1["scalars"], dtype=torch.float32, device=self.device)
            t_critic_1 = torch.as_tensor(obs_1["critic"], dtype=torch.float32, device=self.device)
            t_mask_move_1 = torch.as_tensor(mask_1["move_mask"], dtype=torch.bool, device=self.device)
            t_mask_bomb_1 = torch.as_tensor(mask_1["bomb_mask"], dtype=torch.bool, device=self.device)

            with torch.no_grad():
                # Batched computation of Player 1 actions
                actions_1_tensor = torch.zeros((self.num_envs, 2), dtype=torch.int64, device=self.device)
                log_probs_1_tensor = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
                values_1_tensor = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
                is_p1_learning = np.zeros(self.num_envs, dtype=bool)

                actions_1_list: list[tuple[int, int] | None] = [None] * self.num_envs
                probs_1_list: list[dict[str, np.ndarray] | None] = [None] * self.num_envs
                values_1_list: list[float] = [0.0] * self.num_envs

                # 1. Latest policy environments (batched with P0 for single forward pass)
                latest_indices = [
                    i for i in range(self.num_envs)
                    if infos[i].get("opponent_type", "latest") == "latest"
                ]
                if latest_indices:
                    t_sp_all = torch.cat([t_spatial_0, t_spatial_1[latest_indices]], dim=0)
                    t_sc_all = torch.cat([t_scalars_0, t_scalars_1[latest_indices]], dim=0)
                    t_mm_all = torch.cat([t_mask_move_0, t_mask_move_1[latest_indices]], dim=0)
                    t_mb_all = torch.cat([t_mask_bomb_0, t_mask_bomb_1[latest_indices]], dim=0)
                    t_bits_all = torch.cat([t_critic_0, t_critic_1[latest_indices]], dim=0)
                    all_acts, all_lps, _, all_probs = self.policy.get_action(
                        t_sp_all, t_sc_all, t_mm_all, t_mb_all, bits=t_bits_all
                    )
                    actions_0 = all_acts[:self.num_envs]
                    log_probs_0 = all_lps[:self.num_envs]
                    probs_0 = {
                        "move": all_probs["move"][:self.num_envs],
                        "bomb": all_probs["bomb"][:self.num_envs],
                    }

                    acts_1 = all_acts[self.num_envs:]
                    lps_1 = all_lps[self.num_envs:]
                    actions_1_tensor[latest_indices] = acts_1
                    log_probs_1_tensor[latest_indices] = lps_1

                    acts_1_np = acts_1.cpu().numpy()
                    p1_m_np = all_probs["move"][self.num_envs:].cpu().numpy()
                    p1_b_np = all_probs["bomb"][self.num_envs:].cpu().numpy()
                    for idx_pos, env_idx in enumerate(latest_indices):
                        is_p1_learning[env_idx] = True
                        actions_1_list[env_idx] = (int(acts_1_np[idx_pos, 0]), int(acts_1_np[idx_pos, 1]))
                        probs_1_list[env_idx] = {"move": p1_m_np[idx_pos], "bomb": p1_b_np[idx_pos]}
                else:
                    actions_0, log_probs_0, _, probs_0 = self.policy.get_action(
                        t_spatial_0, t_scalars_0, t_mask_move_0, t_mask_bomb_0, bits=t_critic_0
                    )

                # 2. Checkpoint policy environments (grouped by assigned match checkpoint)
                ckpt_envs_by_path: dict[str, list[int]] = {}
                for i in range(self.num_envs):
                    if infos[i].get("opponent_type") == "checkpoint":
                        cpath = infos[i].get("opponent_checkpoint")
                        if cpath and os.path.exists(cpath):
                            ckpt_envs_by_path.setdefault(cpath, []).append(i)
                        elif past_checkpoints:
                            cpath_fallback = past_checkpoints[-1]
                            ckpt_envs_by_path.setdefault(cpath_fallback, []).append(i)
                        else:
                            # Fallback to latest policy if no checkpoints exist yet
                            act_fb, lps_fb, _, probs_fb = self.policy.get_action(
                                t_spatial_1[i : i + 1],
                                t_scalars_1[i : i + 1],
                                t_mask_move_1[i : i + 1],
                                t_mask_bomb_1[i : i + 1],
                                bits=t_critic_1[i : i + 1],
                            )
                            actions_1_tensor[i : i + 1] = act_fb
                            log_probs_1_tensor[i] = lps_fb[0]
                            is_p1_learning[i] = True
                            actions_1_list[i] = (int(act_fb[0, 0].item()), int(act_fb[0, 1].item()))
                            probs_1_list[i] = {
                                "move": probs_fb["move"][0].cpu().numpy(),
                                "bomb": probs_fb["bomb"][0].cpu().numpy(),
                            }

                for cpath, env_indices in ckpt_envs_by_path.items():
                    ckpt_model = self.get_opponent_policy(cpath)
                    acts_c, _, v_c, probs_c = ckpt_model.get_action(
                        t_spatial_1[env_indices],
                        t_scalars_1[env_indices],
                        t_mask_move_1[env_indices],
                        t_mask_bomb_1[env_indices],
                        bits=t_critic_1[env_indices],
                    )
                    actions_1_tensor[env_indices] = acts_c
                    values_1_tensor[env_indices] = v_c
                    acts_c_np = acts_c.cpu().numpy()
                    v_c_np = v_c.cpu().numpy()
                    pc_m_np = probs_c["move"].cpu().numpy()
                    pc_b_np = probs_c["bomb"].cpu().numpy()
                    for idx_pos, env_idx in enumerate(env_indices):
                        actions_1_list[env_idx] = (int(acts_c_np[idx_pos, 0]), int(acts_c_np[idx_pos, 1]))
                        values_1_list[env_idx] = float(v_c_np[idx_pos])
                        probs_1_list[env_idx] = {"move": pc_m_np[idx_pos], "bomb": pc_b_np[idx_pos]}

                # Decoupled critic forward for P0 and learning P1 seats
                learning_p1_idx = np.nonzero(is_p1_learning)[0]
                if len(learning_p1_idx) > 0:
                    c_spatial = torch.cat([t_spatial_0, t_spatial_1[learning_p1_idx]], dim=0)
                    c_scalars = torch.cat([t_scalars_0, t_scalars_1[learning_p1_idx]], dim=0)
                    c_critic = torch.cat([t_critic_0, t_critic_1[learning_p1_idx]], dim=0)
                    all_crit_values = self.critic(c_spatial, c_scalars, c_critic)
                    values_0 = all_crit_values[:self.num_envs]
                    values_1_learn = all_crit_values[self.num_envs:]
                    values_1_tensor[learning_p1_idx] = values_1_learn
                    v1_learn_np = values_1_learn.cpu().numpy()
                    for idx_pos, env_idx in enumerate(learning_p1_idx):
                        values_1_list[env_idx] = float(v1_learn_np[idx_pos])
                else:
                    values_0 = self.critic(t_spatial_0, t_scalars_0, t_critic_0)

                # 3. For heuristic or rule_bot environments, sentinel (-1, -1) instructs env to act internally
                act_1_send = [
                    act if act is not None else (-1, -1)
                    for act in actions_1_list
                ]

            act_0_np = actions_0.cpu().numpy()
            act_1_np = np.array(act_1_send, dtype=np.int64)

            # Pack per-decision probabilities and values for worker-side replay recording
            p0_move_np = probs_0["move"].cpu().numpy()
            p0_bomb_np = probs_0["bomb"].cpu().numpy()
            p0_probs_np = np.concatenate([p0_move_np, p0_bomb_np], axis=1)
            p1_probs_send = [
                np.concatenate([p["move"], p["bomb"]]) if p is not None else None
                for p in probs_1_list
            ]
            v0_np = values_0.cpu().numpy()
            v1_np = np.asarray(values_1_list, dtype=np.float32)

            # Step vectorized environment
            (
                next_obs_0,
                rewards_0,
                terminateds,
                truncateds,
                step_infos,
                next_mask_0,
                next_obs_1,
                next_mask_1,
            ) = self.vec_env.step(
                act_0_np,
                act_1_np,
                replay_telemetry=(p0_probs_np, p1_probs_send, v0_np, v1_np),
            )

            dones = terminateds | truncateds
            # Artificial time-limit truncations are folded into the reward as gamma**elapsed_ticks * V(final state),
            # so every episode end is terminal for GAE.
            artificial_trunc = np.array([bool(info.get("truncated", False)) for info in step_infos], dtype=bool) & dones
            rewards_0 = np.asarray(rewards_0, dtype=np.float32).copy()
            rewards_1 = np.array([info.get("p1_reward", 0.0) for info in step_infos], dtype=np.float32)
            if artificial_trunc.any():
                idx = np.nonzero(artificial_trunc)[0]

                def _stack(key: str, part: str) -> torch.Tensor:
                    return torch.as_tensor(
                        np.stack([step_infos[i][key][part] for i in idx]),
                        dtype=torch.float32,
                        device=self.device,
                    )

                with torch.no_grad():
                    v0 = self.critic(
                        _stack("final_obs_0", "spatial"),
                        _stack("final_obs_0", "scalars"),
                        _stack("final_obs_0", "critic"),
                    ).cpu().numpy()
                    v1 = self.critic(
                        _stack("final_obs_1", "spatial"),
                        _stack("final_obs_1", "scalars"),
                        _stack("final_obs_1", "critic"),
                    ).cpu().numpy()
                elapsed = np.array([step_infos[i]["elapsed_ticks"] for i in idx], dtype=np.float64)
                bootstrap_discount = self.gamma ** elapsed
                rewards_0[idx] += bootstrap_discount * v0
                rewards_1[idx] += bootstrap_discount * v1
            truncated_t = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

            for i in range(self.num_envs):
                if act_1_send[i] == (-1, -1):
                    env_act_1 = step_infos[i].get("action_1", (0, 0))
                    actions_1_tensor[i, 0] = int(env_act_1[0])
                    actions_1_tensor[i, 1] = int(env_act_1[1])

            decisive_p0 = np.zeros(self.num_envs, dtype=bool)
            decisive_p1 = np.zeros(self.num_envs, dtype=bool)
            for i in range(self.num_envs):
                if dones[i]:
                    m_stats = step_infos[i].get("match_stats")
                    if m_stats is not None and m_stats.winner in (0, 1):
                        decisive_p0[i] = True
                        decisive_p1[i] = True

            N = self.num_envs
            # Store Player 0 transitions (Slot 0..N-1)
            self.buf_spatial[step, :N] = t_spatial_0
            self.buf_scalars[step, :N] = t_scalars_0
            self.buf_critic[step, :N] = t_critic_0
            self.buf_actions[step, :N] = actions_0
            self.buf_log_probs[step, :N] = log_probs_0
            self.buf_values[step, :N] = values_0
            self.buf_rewards[step, :N] = torch.as_tensor(rewards_0, dtype=torch.float32, device=self.device)
            self.buf_dones[step, :N] = torch.as_tensor(dones, dtype=torch.bool, device=self.device)
            self.buf_decisive_terminal[step, :N] = torch.as_tensor(decisive_p0, dtype=torch.bool, device=self.device)
            self.buf_truncated[step, :N] = truncated_t
            self.buf_mask_move[step, :N] = t_mask_move_0
            self.buf_mask_bomb[step, :N] = t_mask_bomb_0
            self.buf_is_learning[step, :N] = True

            # Store Player 1 transitions (Slot N..2N-1)
            self.buf_spatial[step, N:] = t_spatial_1
            self.buf_scalars[step, N:] = t_scalars_1
            self.buf_critic[step, N:] = t_critic_1
            self.buf_actions[step, N:] = actions_1_tensor
            self.buf_log_probs[step, N:] = log_probs_1_tensor
            self.buf_values[step, N:] = values_1_tensor
            self.buf_rewards[step, N:] = torch.as_tensor(rewards_1, dtype=torch.float32, device=self.device)
            self.buf_dones[step, N:] = torch.as_tensor(dones, dtype=torch.bool, device=self.device)
            self.buf_decisive_terminal[step, N:] = torch.as_tensor(decisive_p1, dtype=torch.bool, device=self.device)
            self.buf_truncated[step, N:] = truncated_t
            self.buf_mask_move[step, N:] = t_mask_move_1
            self.buf_mask_bomb[step, N:] = t_mask_bomb_1
            self.buf_is_learning[step, N:] = torch.as_tensor(is_p1_learning, dtype=torch.bool, device=self.device)

            # Record match telemetry
            for info in step_infos:
                m_stats = info.get("match_stats")
                if m_stats is not None:
                    self.diagnostics.record_match(m_stats)

            # Evaluate finished episodes for interest score / reservoir sampling; fetch from worker only when selected
            for i in range(self.num_envs):
                if dones[i]:
                    m_stats = step_infos[i].get("match_stats")
                    if m_stats is not None:
                        score = compute_interest_score(
                            bricks_destroyed=m_stats.bricks_destroyed,
                            powerups_collected=m_stats.powerups_collected,
                            kicks_executed=m_stats.kicks_executed,
                            match_duration_ticks=m_stats.ticks,
                        )
                        is_best = score > highest_interest_score
                        if is_best:
                            highest_interest_score = score
                        finished_episodes += 1
                        is_sample = (self._replay_rng.random() * finished_episodes) < 1.0
                        if is_best or is_sample:
                            ep = self.vec_env.fetch_episode(i)
                            if is_best:
                                best_episode_trajectory = ep
                            if is_sample:
                                sample_episode = ep

            obs_0 = next_obs_0
            mask_0 = next_mask_0
            obs_1 = next_obs_1
            mask_1 = next_mask_1
            infos = step_infos

        # Save latest persistent state across generations
        self._last_obs_0 = obs_0
        self._last_mask_0 = mask_0
        self._last_obs_1 = obs_1
        self._last_mask_1 = mask_1
        self._last_infos = infos

        # Compute GAE across all 2 * num_envs trajectories independently
        with torch.no_grad():
            last_value_0 = self.critic(
                torch.as_tensor(obs_0["spatial"], dtype=torch.float32, device=self.device),
                torch.as_tensor(obs_0["scalars"], dtype=torch.float32, device=self.device),
                torch.as_tensor(obs_0["critic"], dtype=torch.float32, device=self.device),
            )
            last_value_1 = self.critic(
                torch.as_tensor(obs_1["spatial"], dtype=torch.float32, device=self.device),
                torch.as_tensor(obs_1["scalars"], dtype=torch.float32, device=self.device),
                torch.as_tensor(obs_1["critic"], dtype=torch.float32, device=self.device),
            )
            last_value = torch.cat([last_value_0, last_value_1], dim=0)

        self.buf_advantages = compute_gae_advantages(
            self.buf_rewards,
            self.buf_values,
            self.buf_dones,
            self.buf_truncated,
            last_value,
            self.decision_gamma,
            self.gae_lambda,
        )

        returns = self.buf_advantages + self.buf_values

        if calibrating:
            # Monte-Carlo returns (lambda = 1) are unbiased by the critic being calibrated
            returns_mc = compute_gae_advantages(
                self.buf_rewards,
                self.buf_values,
                self.buf_dones,
                self.buf_truncated,
                last_value,
                self.decision_gamma,
                1.0,
            ) + self.buf_values
            self.calibration.add(
                returns_mc.cpu().numpy(),
                self.buf_values.cpu().numpy(),
                self.buf_dones.cpu().numpy(),
                self.buf_critic.cpu().numpy(),
                self.buf_is_learning.cpu().numpy(),
            )
            if generation == calibration_end - 1:
                self.finalize_calibration(generation)

        # Flatten batch and select all learning transitions (P0 steps + P1 steps where is_p1_learning)
        valid_mask = self.buf_is_learning.reshape(-1)

        b_spatial = self.buf_spatial.reshape(-1, SPATIAL_CHANNELS, 9, 9)[valid_mask]
        b_scalars = self.buf_scalars.reshape(-1, SCALAR_DIM)[valid_mask]
        b_critic = self.buf_critic.reshape(-1, CRITIC_PRIVILEGED_DIM)[valid_mask]
        b_actions = self.buf_actions.reshape(-1, 2)[valid_mask]
        b_log_probs = self.buf_log_probs.reshape(-1)[valid_mask]
        b_advantages = self.buf_advantages.reshape(-1)[valid_mask]
        b_returns = returns.reshape(-1)[valid_mask]
        b_mask_move = self.buf_mask_move.reshape(-1, 5)[valid_mask]
        b_mask_bomb = self.buf_mask_bomb.reshape(-1, 2)[valid_mask]

        # Normalize advantages across learning samples
        b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

        critic_update = not calibrating
        actor_update = generation >= (calibration_end + self.critic_warmup_generations)
        critic_phase_code = 0 if calibrating else (1 if not actor_update else 2)

        total_samples = b_spatial.shape[0]
        indices = np.arange(total_samples)

        actor_losses: list[float] = []
        critic_losses: list[float] = []
        entropy_losses: list[float] = []
        batch_kls: list[float] = []
        batch_clips: list[float] = []

        critic_params = list(self.critic.parameters())
        policy_params = list(self.policy.parameters())

        # Calibration generations take no optimizer step; critic-only generations run only the critic's epochs
        num_epochs_run = 0 if calibrating else (self.num_epochs if actor_update else self.critic_epochs)
        for epoch in range(num_epochs_run):
            np.random.shuffle(indices)
            critic_active = epoch < self.critic_epochs
            for start in range(0, total_samples, self.minibatch_size):
                end = min(start + self.minibatch_size, total_samples)
                mb_idx = indices[start:end]

                # Decoupled critic forward (skipped in epochs beyond critic_epochs)
                if critic_active:
                    new_values = self.critic(
                        b_spatial[mb_idx],
                        b_scalars[mb_idx],
                        b_critic[mb_idx],
                    )
                    critic_loss = 0.5 * ((new_values - b_returns[mb_idx]) ** 2).mean()

                # Actor step (frozen during warmup)
                if actor_update:
                    new_log_probs, entropy, _ = self.policy.evaluate_actions(
                        b_spatial[mb_idx],
                        b_scalars[mb_idx],
                        b_actions[mb_idx],
                        b_mask_move[mb_idx],
                        b_mask_bomb[mb_idx],
                        bits=b_critic[mb_idx],
                    )

                    log_ratio = new_log_probs - b_log_probs[mb_idx]
                    ratio = torch.exp(log_ratio)

                    mb_adv = b_advantages[mb_idx]
                    surr1 = ratio * mb_adv
                    surr2 = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * mb_adv
                    actor_loss = -torch.min(surr1, surr2).mean()

                    entropy_loss = entropy.weighted_loss(self.entropy_coef_move, self.entropy_coef_bomb)

                    self.optimizer.zero_grad(set_to_none=True)
                    if critic_active:
                        total_loss = critic_loss + actor_loss + entropy_loss
                        self.critic_optimizer.zero_grad(set_to_none=True)
                        total_loss.backward()
                        nn.utils.clip_grad_norm_(critic_params, self.max_grad_norm)
                        nn.utils.clip_grad_norm_(policy_params, self.max_grad_norm)
                        self.critic_optimizer.step()
                        self.optimizer.step()
                        critic_losses.append(float(critic_loss.item()))
                    else:
                        (actor_loss + entropy_loss).backward()
                        nn.utils.clip_grad_norm_(policy_params, self.max_grad_norm)
                        self.optimizer.step()

                    actor_losses.append(float(actor_loss.item()))
                    entropy_losses.append(float(entropy_loss.item()))

                    with torch.no_grad():
                        kl = (ratio - 1.0) - log_ratio
                        batch_kls.append(float(kl.mean().item()))
                        clipped = (torch.abs(ratio - 1.0) > self.clip_ratio).float()
                        batch_clips.append(float(clipped.mean().item()))
                elif critic_active:
                    self.critic_optimizer.zero_grad(set_to_none=True)
                    critic_loss.backward()
                    nn.utils.clip_grad_norm_(critic_params, self.max_grad_norm)
                    self.critic_optimizer.step()
                    critic_losses.append(float(critic_loss.item()))

        # Save checkpoint
        ckpt_path = self.save_checkpoint(generation)

        # Interest-based replay recording (save best trajectory per generation)
        replay_path = None
        if highest_interest_score > 0 and best_episode_trajectory is not None:
            filename = f"gen_{generation:04d}_score_{highest_interest_score:.1f}.npz"
            replay_path = os.path.join(self.replays_dir, filename)
            best_episode_trajectory.save(replay_path)
            self.cleanup_replays(keep_count=100)
        else:
            # Fallback showcase match if no episode finished during rollouts
            replay_path = self.run_showcase_match(generation)
            if replay_path:
                match = re.search(r"score_(\d+\.\d+)\.npz", replay_path)
                if match:
                    highest_interest_score = float(match.group(1))
            self.cleanup_replays(keep_count=100)

        if sample_episode is not None:
            end_reason = sample_episode.metadata.get("end_reason", "unknown")
            sample_episode.save(os.path.join(self.replays_dir, f"gen_{generation:04d}_sample_{end_reason}.npz"))
            self.cleanup_replays(keep_count=100)

        bit_weights = self.bit_weights
        health = critic_health_metrics(
            returns=returns,
            values=self.buf_values,
            dones=self.buf_dones,
            decisive_terminals=self.buf_decisive_terminal,
            critic_bits=self.buf_critic,
            learning_mask=self.buf_is_learning,
        )

        diag_metrics = self.diagnostics.compute_metrics(generation)
        diag_metrics.update(health)
        diag_metrics.update(place_metrics(self.buf_critic, self.buf_actions, self.buf_is_learning))
        diag_metrics.update({
            "approx_kl": float(np.mean(batch_kls)) if (actor_update and batch_kls) else 0.0,
            "clip_fraction": float(np.mean(batch_clips)) if (actor_update and batch_clips) else 0.0,
            "actor_updated": bool(actor_update),
            "critic_updated": bool(critic_update),
            "critic_phase_code": critic_phase_code,
            "bit_w_self_doomed": bit_weights[0],
            "bit_w_opp_doomed": bit_weights[1],
            "bit_w_self_kill_op": bit_weights[2],
            "bit_w_opp_kill_op": bit_weights[3],
            "actor_loss": float(np.mean(actor_losses)) if actor_losses else 0.0,
            "critic_loss": float(np.mean(critic_losses)) if critic_losses else 0.0,
            "entropy_loss": float(np.mean(entropy_losses)) if entropy_losses else 0.0,
            "checkpoint_path": ckpt_path,
            "replay_path": replay_path,
            "highest_interest_score": highest_interest_score,
            "escape_guidance_prob": escape_guidance_prob,
            "max_episode_ticks": self.max_episode_ticks,
        })

        return diag_metrics

    def train(self, generations: int | None = None) -> list[dict[str, Any]]:
        """Run complete multi-generation training loop."""
        total_gens = self.total_generations if generations is None else generations
        history = []

        print(
            f"Starting Bomberman PPO Self-Play Training from Gen {self.start_generation} to {total_gens}..."
        )
        print(f"Device: {self.device} | Num Envs: {self.num_envs} | Rollout Steps: {self.rollout_steps}")

        for gen in range(self.start_generation, total_gens):
            t0 = time.time()
            metrics = self.train_generation(gen)
            elapsed = time.time() - t0

            # Write metrics.jsonl
            json_record = {}
            for k, v in metrics.items():
                if isinstance(v, (int, float, bool)) or v is None:
                    json_record[k] = v
            json_record["generation"] = gen
            json_record["seconds"] = elapsed
            if self.final_learning_rate is not None:
                json_record["learning_rate"] = self.optimizer.param_groups[0]["lr"]
            metrics_path = os.path.join(self.checkpoint_dir, "metrics.jsonl")
            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(json_record) + "\n")

            # Terminal audit summary (controlled by show_telemetry toggle, off by default)
            if self.show_telemetry:
                table = self.diagnostics.format_table(gen)
                print(table)
            print(
                f"[Gen {gen:04d}] Time: {elapsed:.2f}s | "
                f"Actor Loss: {metrics['actor_loss']:.4f} | "
                f"Critic Loss: {metrics['critic_loss']:.4f} | "
                f"Escape Guidance: {metrics['escape_guidance_prob']:.2f}"
            )
            ev_tail_str = f"{metrics['ev_decisive_tail']:.2f}" if metrics.get('ev_decisive_tail') is not None else "N/A"
            v_doomed_str = f"{metrics['v_doomed_mean']:.3f}" if metrics.get('v_doomed_mean') is not None else "N/A"
            v_doomed_solo_str = f"{metrics['v_doomed_solo_mean']:.3f}" if metrics.get('v_doomed_solo_mean') is not None else "N/A"
            v_opp_doomed_str = f"{metrics['v_opp_doomed_mean']:.3f}" if metrics.get('v_opp_doomed_mean') is not None else "N/A"
            place_kill = metrics.get("place_given_self_kill_op")
            place_base = metrics.get("place_base_rate")
            place_kill_str = f"{place_kill:.3f}" if place_kill is not None else "N/A"
            place_base_str = f"{place_base:.3f}" if place_base is not None else "N/A"
            print(
                f" EV_tail {ev_tail_str} | V|doomed {v_doomed_str} | V|doomed_solo {v_doomed_solo_str} | V|opp_doomed {v_opp_doomed_str} | "
                f"KL {metrics.get('approx_kl', 0.0):.4f} | Terminals {metrics.get('terminal_events', 0)} | "
                f"Phase {metrics['critic_phase_code']} | "
                f"bit_w [{metrics['bit_w_self_doomed']:+.3f} {metrics['bit_w_opp_doomed']:+.3f} "
                f"{metrics['bit_w_self_kill_op']:+.3f} {metrics['bit_w_opp_kill_op']:+.3f}] | "
                f"n_self_kill_op {metrics['n_self_kill_op']} | "
                f"place|kill_op {place_kill_str} | place_base {place_base_str}"
            )
            print(
                f" Kills {metrics['kill_rate']:.0%} | Suicides {metrics['suicide_rate_any']:.0%} | "
                f"Timeouts {metrics['timeout_rate']:.0%} | "
                f"Bricks/match {metrics['avg_bricks_destroyed']:.1f} | Len {metrics['avg_match_length']:.0f} | "
                f"Escape {metrics['own_bomb_escape_rate']:.1%} | Reversal {metrics['move_reversal_rate']:.0%} | "
                f"StatGain/seat {metrics['stat_gain_per_seat_match']:+.4f} | "
                f"TrueTrade {metrics['double_ko_true_trade_rate']:.1%} | CostlyDebuffs {metrics['costly_debuffs']}"
            )
            if metrics.get("replay_path"):
                print(f" Interest Replay Saved: {metrics['replay_path']} (Score: {metrics.get('highest_interest_score', 0.0):.1f})")
            if self.ladder_every > 0 and (gen + 1) % self.ladder_every == 0:
                self.run_training_ladder(gen, ckpt_path=metrics["checkpoint_path"])
            history.append(metrics)

        self.vec_env.close()
        return history

    def close(self) -> None:
        self.vec_env.close()


if __name__ == "__main__":
    import sys
    from train import main

    sys.exit(main())

