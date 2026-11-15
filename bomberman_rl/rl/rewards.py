"""Reward function for 1v1 Bomberman self-play.

For player i on a transition (s, a, s'):

    r_i = R_term_i(s') + R_brick_i(s, s') + F_i(s, s')

* R_term: zero-sum game outcome paid only on the terminal transition:
  +1 to the survivor and -1 to the eliminated player (independent of whose
  flame caused the elimination); 0 for a double KO or the MAX_TICKS draw.
* R_brick: bounded subsidy of BRICK_REWARD per brick destroyed by a flame
  carrying player i's owner bit. NUM_BRICK_WALLS * BRICK_REWARD < TERMINAL_WIN,
  so the subsidy can never outweigh the game outcome.
* F_i: stat shaping, selected by ``RewardTracker(stat_reward=...)``:

  - ``"pbrs"``: potential-based, F = gamma * Phi_i(s') - Phi_i(s), with Phi_i(s') = 0 on
    terminal transitions, so the discounted shaping return telescopes to -Phi_i(s_0) and the
    optimal policy is unchanged.
  - ``"gain"``: F = Phi_g(s') - Phi_g(s) on every transition, terminal included, with no
    discount. Phi_g counts only the first step of each stat (blast radius, bomb count, speed)
    plus kick and bomb pass, so over a match the payments sum to Phi_g(s_T) - Phi_g(s_0),
    which is bounded by the sum of the GAIN_WEIGHT_* constants. The sum is not discounted and
    has no terminal payback, so it is not potential-based and a value function cannot absorb
    it; it changes the objective by paying for acquiring stats.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import numpy as np

from bomberman_rl.engine.config import BASE_PLAYER_SPEED, SPEED_UP_INCREMENT, TileType
from bomberman_rl.engine.rules import resolve_winner
from bomberman_rl.engine.state import GameState, PlayerState

DEFAULT_GAMMA: float = 0.997

WEIGHT_BLAST: float = 0.03
WEIGHT_BOMBS: float = 0.03
WEIGHT_SPEED: float = 0.04
WEIGHT_KICK: float = 0.06
WEIGHT_PASS: float = 0.06
WEIGHT_SHIELD: float = 0.05

# Stat-gain mode weights: each stat pays once, for its first step above the default.
GAIN_WEIGHT_BLAST: float = 0.05
GAIN_WEIGHT_BOMBS: float = 0.0
GAIN_WEIGHT_SPEED: float = 0.0
GAIN_WEIGHT_KICK: float = 0.12
GAIN_WEIGHT_PASS: float = 0.10
GAIN_WEIGHT_SUM_MAX: float = 0.5

STAT_REWARD_MODES: tuple[str, ...] = ("pbrs", "gain")

BRICK_REWARD: float = 0.02
TERMINAL_WIN: float = 1.0
TERMINAL_LOSS: float = -1.0
TERMINAL_DRAW: float = 0.0

REWARD_COMPONENTS: tuple[str, ...] = (
    "win", "loss", "draw", "brick_destruction", "pbrs_stats", "stat_gain", "total",
)


def validate_gain_weights(blast: float, bombs: float, speed: float, kick: float, bomb_pass: float) -> None:
    """Raise ``ValueError`` unless every gain weight is finite and non-negative and their sum is at most
    ``GAIN_WEIGHT_SUM_MAX``."""
    weights = (blast, bombs, speed, kick, bomb_pass)
    if not all(np.isfinite(w) and w >= 0.0 for w in weights):
        raise ValueError(f"gain weights must be finite and non-negative, got {weights}")
    total = sum(weights)
    if total > GAIN_WEIGHT_SUM_MAX:
        raise ValueError(f"gain weights must sum to at most {GAIN_WEIGHT_SUM_MAX}, got {total}")


validate_gain_weights(GAIN_WEIGHT_BLAST, GAIN_WEIGHT_BOMBS, GAIN_WEIGHT_SPEED, GAIN_WEIGHT_KICK, GAIN_WEIGHT_PASS)


def compute_pbrs_potential(player: PlayerState) -> float:
    """Stat potential Phi(s) of a player; 0.0 at default stats."""
    phi = WEIGHT_BLAST * max(0, player.blast_radius - 1)
    phi += WEIGHT_BOMBS * max(0, player.max_bombs - 1)
    phi += WEIGHT_SPEED * max(0.0, (player.speed - BASE_PLAYER_SPEED) / SPEED_UP_INCREMENT)
    if player.can_kick:
        phi += WEIGHT_KICK
    if player.bomb_pass:
        phi += WEIGHT_PASS
    if player.shield_timer > 0:
        phi += WEIGHT_SHIELD
    return float(phi)


def compute_gain_potential(player: PlayerState) -> float:
    """Capped stat potential Phi_g(s) of a player; 0.0 at default stats and shield excluded.

    Blast radius, bomb count and speed each contribute their weight once, from the first step above the
    default; kick and bomb pass contribute theirs while held.
    """
    phi = 0.0
    if player.blast_radius > 1:
        phi += GAIN_WEIGHT_BLAST
    if player.max_bombs > 1:
        phi += GAIN_WEIGHT_BOMBS
    speed_steps = (player.speed - BASE_PLAYER_SPEED) / SPEED_UP_INCREMENT
    if speed_steps > 0.0:
        phi += GAIN_WEIGHT_SPEED * min(speed_steps, 1.0)
    if player.can_kick:
        phi += GAIN_WEIGHT_KICK
    if player.bomb_pass:
        phi += GAIN_WEIGHT_PASS
    return float(phi)


@dataclass
class PlayerRewardLog:
    """Per-component reward record for one player."""
    win: float = 0.0
    loss: float = 0.0
    draw: float = 0.0
    brick_destruction: float = 0.0
    pbrs_stats: float = 0.0
    stat_gain: float = 0.0
    total: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return {name: float(getattr(self, name)) for name in REWARD_COMPONENTS}


class RewardTracker:
    """Per-match reward calculator with per-component telemetry."""

    def __init__(self, gamma: float = DEFAULT_GAMMA, stat_reward: str = "pbrs") -> None:
        gamma = float(gamma)
        if not np.isfinite(gamma) or not (0.0 < gamma <= 1.0):
            raise ValueError(f"gamma must be in (0, 1], got {gamma}")
        if not isinstance(stat_reward, str) or stat_reward not in STAT_REWARD_MODES:
            raise ValueError(f"stat_reward must be one of {STAT_REWARD_MODES}, got {stat_reward!r}")
        self.gamma = gamma
        self.stat_reward = stat_reward
        self._gain = stat_reward == "gain"
        self.reset()

    def potential(self, player: PlayerState) -> float:
        """Stat potential of ``player`` in this tracker's mode (``Phi`` for ``"pbrs"``, ``Phi_g`` for ``"gain"``)."""
        return compute_gain_potential(player) if self._gain else compute_pbrs_potential(player)

    def reset(self, initial_state: GameState | None = None) -> None:
        """Reset per-match state; seeds Phi(s_0) from initial_state when given."""
        self.prev_potentials: list[float] = [0.0, 0.0]
        self.episode_logs: dict[int, PlayerRewardLog] = {0: PlayerRewardLog(), 1: PlayerRewardLog()}
        if initial_state is not None:
            for pid in (0, 1):
                self.prev_potentials[pid] = self.potential(initial_state.players[pid])

    def step(
        self,
        state_before: GameState,
        actions: Any,
        state_after: GameState,
        terminated: bool,
        truncated: bool,
    ) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
        """Return per-player rewards and per-component telemetry for one transition.

        ``truncated`` must be True only for the genuine MAX_TICKS time limit.
        Artificial (shortened-episode) truncations are bootstrapped by the
        trainer and must be passed as ``truncated=False``.
        ``actions`` is accepted for call-site compatibility and does not affect rewards.
        """
        done = bool(terminated or truncated)
        logs = (PlayerRewardLog(), PlayerRewardLog())

        destroyed = (state_before.grid == TileType.BRICK) & (state_after.grid == TileType.EMPTY)
        if destroyed.any():
            owners = state_after.flame_owner_mask[destroyed]
            for pid in (0, 1):
                logs[pid].brick_destruction = BRICK_REWARD * int(np.count_nonzero(owners & (1 << pid)))

        if self._gain:
            for pid in (0, 1):
                phi_next = compute_gain_potential(state_after.players[pid])
                logs[pid].stat_gain = phi_next - self.prev_potentials[pid]
                self.prev_potentials[pid] = phi_next
        else:
            for pid in (0, 1):
                phi_next = 0.0 if done else compute_pbrs_potential(state_after.players[pid])
                logs[pid].pbrs_stats = self.gamma * phi_next - self.prev_potentials[pid]
                self.prev_potentials[pid] = phi_next

        if done:
            winner = resolve_winner(state_after)
            if winner == 0:
                logs[0].win, logs[1].loss = TERMINAL_WIN, TERMINAL_LOSS
            elif winner == 1:
                logs[1].win, logs[0].loss = TERMINAL_WIN, TERMINAL_LOSS
            else:
                logs[0].draw = TERMINAL_DRAW
                logs[1].draw = TERMINAL_DRAW

        rewards: dict[str, float] = {}
        telemetry: dict[str, dict[str, float]] = {}
        for pid in (0, 1):
            log = logs[pid]
            log.total = log.win + log.loss + log.draw + log.brick_destruction + log.pbrs_stats + log.stat_gain
            episode_log = self.episode_logs[pid]
            for name in REWARD_COMPONENTS:
                setattr(episode_log, name, getattr(episode_log, name) + getattr(log, name))
            rewards[f"player_{pid}"] = float(log.total)
            telemetry[f"player_{pid}"] = log.as_dict()
        return rewards, telemetry
