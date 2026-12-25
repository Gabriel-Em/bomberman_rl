"""Vectorized Training and Reinforcement Learning Pipeline for 1v1 Bomberman."""

from bomberman_rl.training.network import (
    ActorCriticNetwork,
    ResidualBlock,
    CriticNetwork,
    critic_from_actor,
    CRITIC_PRIVILEGED_DIM,
)
from bomberman_rl.training.vec_env import (
    DECISION_INTERVAL_TICKS,
    SyncVectorEnv,
    AsyncVectorEnv,
    BombermanMatchEnv,
    HeuristicOpponent,
)
from bomberman_rl.training.calibration import BitCalibration, episode_complete_mask
from bomberman_rl.training.diagnostics import (
    BehaviorDiagnostics,
    MatchStats,
    compute_interest_score,
    critic_health_metrics,
)
from bomberman_rl.training.ppo_trainer import (
    PPOTrainer,
    escape_guidance_prob_for_generation,
    resolve_init_from_dir,
    seed_everything,
    sha256_file,
    update_best_rule_bot_checkpoint,
    validate_init_from_dir,
)
from bomberman_rl.training.archive import archive_training_data, clean_training_data

__all__ = [
    "DECISION_INTERVAL_TICKS",
    "ActorCriticNetwork",
    "ResidualBlock",
    "CriticNetwork",
    "critic_from_actor",
    "CRITIC_PRIVILEGED_DIM",
    "BitCalibration",
    "episode_complete_mask",
    "SyncVectorEnv",
    "AsyncVectorEnv",
    "BombermanMatchEnv",
    "HeuristicOpponent",
    "BehaviorDiagnostics",
    "MatchStats",
    "compute_interest_score",
    "critic_health_metrics",
    "PPOTrainer",
    "escape_guidance_prob_for_generation",
    "resolve_init_from_dir",
    "seed_everything",
    "sha256_file",
    "update_best_rule_bot_checkpoint",
    "validate_init_from_dir",
    "archive_training_data",
    "clean_training_data",
]
