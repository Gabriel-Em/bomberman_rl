"""Reinforcement Learning infrastructure for 1v1 Bomberman."""

from bomberman_rl.rl.observation import (
    SPATIAL_CHANNELS,
    DEFAULT_SCALAR_DIM,
    FULL_SCALAR_DIM,
    ObservationBuilder,
    compute_danger_map,
    compute_reachable_safe_tiles,
    flip_action_to_world,
    flip_action_to_ego,
)
from bomberman_rl.rl.rewards import (
    RewardTracker,
    PlayerRewardLog,
    compute_pbrs_potential,
    DEFAULT_GAMMA,
    BRICK_REWARD,
    TERMINAL_WIN,
    TERMINAL_LOSS,
    TERMINAL_DRAW,
    REWARD_COMPONENTS,
)
from bomberman_rl.rl.action_filter import (
    SafetyActionFilter,
    ActionFilter,
    is_cul_de_sac,
    is_bomb_placement_safe,
)

__all__ = [
    "SPATIAL_CHANNELS",
    "DEFAULT_SCALAR_DIM",
    "FULL_SCALAR_DIM",
    "ObservationBuilder",
    "compute_danger_map",
    "compute_reachable_safe_tiles",
    "flip_action_to_world",
    "flip_action_to_ego",
    "RewardTracker",
    "PlayerRewardLog",
    "compute_pbrs_potential",
    "DEFAULT_GAMMA",
    "BRICK_REWARD",
    "TERMINAL_WIN",
    "TERMINAL_LOSS",
    "TERMINAL_DRAW",
    "REWARD_COMPONENTS",
    "SafetyActionFilter",
    "ActionFilter",
    "is_cul_de_sac",
    "is_bomb_placement_safe",
]
