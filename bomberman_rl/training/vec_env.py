"""Fast Vectorized Multi-Process and Synchronous Environments for 1v1 Bomberman.

Supports League Self-Play opponent distribution (configurable via ``opponent_mix``,
default 70% / 20% / 10%):
- Latest Policy vs. Latest Policy
- Latest Policy vs. Past Checkpoint
- Latest Policy vs. Heuristic Baseline
"""

from __future__ import annotations
import math
import multiprocessing as mp
import traceback
from typing import Any, Callable, NamedTuple, Sequence
import numpy as np
import torch

from bomberman_rl.engine.config import (
    FILL_LAST_OFFSET,
    GRID_SIZE,
    MAX_TICKS,
    TileType,
    PowerUpType,
    MoveAction,
    BombAction,
)
from bomberman_rl.engine.state import GameState
from bomberman_rl.engine.env import BombermanEnv
from collections import deque
from bomberman_rl.engine.physics import BombermanPhysics
from bomberman_rl.engine.rules import resolve_tiebreak
from bomberman_rl.rl.observation import (
    ObservationBuilder,
    SCALAR_DIM,
    SPATIAL_CHANNELS,
    compute_danger_map,
    flip_action_to_world,
)
from bomberman_rl.rl.rewards import DEFAULT_GAMMA, RewardTracker
from bomberman_rl.rl.action_filter import (
    SafetyActionFilter,
    _flame_lifetime_tables,
    commitment_rows,
    has_pending_threat,
    is_bomb_placement_safe,
    move_enters_flame,
    movement_model_diverges,
    prune_committed_fatal_actions,
)
from bomberman_rl.replays.recorder import ReplayEpisode, ReplayRecorder
from bomberman_rl.rl.lookahead import inert_opponent_survives
from bomberman_rl.rl.rule_bot import RuleBot
from bomberman_rl.rl.threats import placement_dooms
from bomberman_rl.training.diagnostics import MatchStats, is_true_trade


# Physics ticks executed per environment decision step.
DECISION_INTERVAL_TICKS: int = 8

# Upgrade names accepted by ``BombermanMatchEnv.apply_upgrades``; each applies one power-up of the mapped type.
UPGRADE_POWERUPS: dict[str, PowerUpType] = {
    "kick": PowerUpType.KICK,
    "pass": PowerUpType.BOMB_PASS,
    "blast": PowerUpType.BLAST_UP,
    "bomb": PowerUpType.BOMB_UP,
    "speed": PowerUpType.SPEED_UP,
}

# Opposite of each MoveAction (UP <-> DOWN, LEFT <-> RIGHT; NOOP maps to itself), invariant under the
# 180-degree ego flip.
_OPPOSITE_MOVE: tuple[int, ...] = (0, 2, 1, 4, 3)

# Opponent distribution as (latest policy, past checkpoint, heuristic, rule_bot) probabilities.
DEFAULT_OPPONENT_MIX: tuple[float, float, float, float] = (0.7, 0.2, 0.1, 0.0)


def normalize_opponent_mix(opponent_mix: Sequence[float]) -> tuple[float, float, float, float]:
    """Validate and normalize a 3- or 4-entry opponent mix to ``(latest, checkpoint, heuristic, rule_bot)``.

    A 3-entry mix means ``rule_bot = 0.0``. All entries must be finite, non-negative, and sum to 1.
    """
    vals = tuple(float(x) for x in opponent_mix)
    if len(vals) == 3:
        vals = (vals[0], vals[1], vals[2], 0.0)
    elif len(vals) != 4:
        raise ValueError(f"opponent_mix must have 3 or 4 entries, got {len(vals)}")
    if any(not math.isfinite(x) or x < 0.0 for x in vals):
        raise ValueError(f"opponent_mix entries must be finite and >= 0, got {vals!r}")
    total = sum(vals)
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(f"opponent_mix entries must sum to 1.0, got {total!r} ({vals!r})")
    return vals

BUFF_TYPES: set[PowerUpType] = {
    PowerUpType.BLAST_UP,
    PowerUpType.BOMB_UP,
    PowerUpType.SPEED_UP,
    PowerUpType.KICK,
    PowerUpType.BOMB_PASS,
    PowerUpType.SHIELD,
    PowerUpType.MAX_BLAST,
}

DEBUFF_TYPES: set[PowerUpType] = {
    PowerUpType.BLAST_DOWN,
    PowerUpType.BOMB_DOWN,
}
_NUM_POWERUP_TYPES: int = max(int(p) for p in PowerUpType) + 1
_IS_BUFF: tuple[bool, ...] = tuple(
    i in {int(p) for p in BUFF_TYPES} for i in range(_NUM_POWERUP_TYPES)
)
_IS_DEBUFF: tuple[bool, ...] = tuple(
    i in {int(p) for p in DEBUFF_TYPES} for i in range(_NUM_POWERUP_TYPES)
)


def _match_end_reason(stats: MatchStats, *, done: bool = True, truncated: bool = False) -> str:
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


class _FastEpisodeBuffer:
    """Lightweight worker-side episode frame buffer.

    Retains already-cloned pre-tick ``GameState`` snapshots and per-decision telemetry without
    running ``ReplayRecorder.record_frame`` during the rollout. Materializes an identical
    ``ReplayEpisode`` lazily via ``ReplayRecorder`` only when the episode is actually selected
    as the generation's best-score or reservoir-sample replay.
    """

    __slots__ = ("metadata", "frames", "final_state")

    def __init__(self, metadata: dict[str, Any]) -> None:
        self.metadata = metadata
        self.frames: list[tuple[GameState, list[tuple[int, int]], Any, Any, float, float, dict[str, float], dict[str, float]]] = []
        self.final_state: GameState | None = None

    def append_tick(
        self,
        state: GameState,
        actions: list[tuple[int, int]],
        ap0: Any,
        ap1: Any,
        v0: float,
        v1: float,
        tel0: dict[str, float],
        tel1: dict[str, float],
    ) -> None:
        self.frames.append((state, actions, ap0, ap1, v0, v1, tel0, tel1))

    def finish(self, final_state: GameState, end_reason: str, max_episode_ticks: int) -> None:
        self.final_state = final_state
        self.metadata["end_reason"] = end_reason
        self.metadata["max_episode_ticks"] = int(max_episode_ticks)

    def to_episode(self) -> ReplayEpisode:
        rec = ReplayRecorder(metadata=dict(self.metadata))
        for state, actions, ap0, ap1, v0, v1, tel0, tel1 in self.frames:
            rec.record_frame(
                state=state,
                actions=actions,
                action_probs_p0=ap0,
                action_probs_p1=ap1,
                value_p0=v0,
                value_p1=v1,
                rewards_p0=tel0,
                rewards_p1=tel1,
            )
        if self.final_state is not None:
            rec.record_frame(
                state=self.final_state,
                actions=[(0, 0), (0, 0)],
                action_probs_p0=None,
                action_probs_p1=None,
                value_p0=0.0,
                value_p1=0.0,
                rewards_p0=None,
                rewards_p1=None,
            )
        return rec.to_episode()


def _make_replay_recorder(generation: int, env_idx: int) -> _FastEpisodeBuffer:
    return _FastEpisodeBuffer(
        metadata={
            "fps": 20,
            "generation": int(generation),
            "env_idx": int(env_idx),
            "agent_p0": f"policy_gen_{int(generation):04d}",
            "agent_p1": f"policy_gen_{int(generation):04d}",
        }
    )


class TickResult(NamedTuple):
    """Outcome of one physics tick inside a decision step."""

    state_before: GameState
    w_act_0: tuple[int, int]
    w_act_1: tuple[int, int]
    rews: tuple[float, float]
    tel: tuple[dict[str, float], dict[str, float]]
    terminated: bool
    truncated: bool
    env_info: dict[str, Any]


class HeuristicOpponent:
    """Lightweight heuristic explorer baseline for league sparring with safe escape pathfinding."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.RandomState(seed)
        self.action_filter = SafetyActionFilter(
            enabled=True, escape_guidance_prob=1.0, rng=np.random.default_rng(seed)
        )

    def act(self, state: GameState, player_id: int = 1) -> tuple[int, int]:
        player = state.players[player_id]
        if not player.alive:
            return (int(MoveAction.NOOP), int(BombAction.NOOP))

        masks = self.action_filter.get_action_mask(state, player_id, ego_perspective=True)
        safe_moves = [m for m in range(5) if masks["move_mask"][m]]
        if not safe_moves:
            safe_moves = [int(MoveAction.NOOP)]

        pr, pc = player.tile
        danger_map = compute_danger_map(state)

        # Check bomb placement safety before placing
        can_bomb = (
            bool(masks["bomb_mask"][int(BombAction.PLACE_BOMB)])
            and is_bomb_placement_safe(state, player_id)
        )
        adjacent_brick = False
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = pr + dr, pc + dc
            if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE:
                if state.grid[nr, nc] == TileType.BRICK:
                    adjacent_brick = True
                    break

        bomb_act = (
            int(BombAction.PLACE_BOMB)
            if (can_bomb and adjacent_brick and self.rng.random() < 0.4)
            else int(BombAction.NOOP)
        )

        # Movement selection: if currently in blast zone, pathfind toward nearest safe tile
        if 0 <= pr < GRID_SIZE and 0 <= pc < GRID_SIZE and danger_map[pr, pc] > 0.0:
            # BFS for reachable safe tiles
            bomb_tiles = {b.tile for b in state.bombs}
            queue: deque[tuple[int, int, int]] = deque([(pr, pc, 0)])
            visited: set[tuple[int, int]] = {(pr, pc)}
            safe_tiles: list[tuple[int, int]] = []

            while queue:
                r, c, dist = queue.popleft()
                if (
                    danger_map[r, c] == 0.0
                    and state.flame_timer[r, c] == 0
                    and (r, c) not in bomb_tiles
                ):
                    safe_tiles.append((r, c))
                    # Stop expanding once closest layer of safe tiles is found
                    if len(safe_tiles) >= 3:
                        break

                if dist >= 6:
                    continue

                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE and (nr, nc) not in visited:
                        if (
                            state.grid[nr, nc] == TileType.EMPTY
                            and state.flame_timer[nr, nc] == 0
                            and (player.bomb_pass or (nr, nc) not in bomb_tiles)
                        ):
                            visited.add((nr, nc))
                            queue.append((nr, nc, dist + 1))

            if safe_tiles:
                # Find target safe tile center closest to player
                target_tile = min(
                    safe_tiles,
                    key=lambda st: abs(player.r - (st[0] + 0.5)) + abs(player.c - (st[1] + 0.5)),
                )
                tr_center, tc_center = target_tile[0] + 0.5, target_tile[1] + 0.5

                # Pick the safe ego action that minimizes distance to target
                best_move = safe_moves[0]
                best_dist = float("inf")
                step_dist = player.speed * 0.05

                for ego_m in safe_moves:
                    world_m, _ = flip_action_to_world((ego_m, 0), player_id) if player_id == 1 else (ego_m, 0)
                    dr, dc = 0.0, 0.0
                    if world_m == MoveAction.UP:
                        dr = -step_dist
                    elif world_m == MoveAction.DOWN:
                        dr = step_dist
                    elif world_m == MoveAction.LEFT:
                        dc = -step_dist
                    elif world_m == MoveAction.RIGHT:
                        dc = step_dist

                    cand_r = player.r + dr
                    cand_c = player.c + dc
                    cand_dist = abs(cand_r - tr_center) + abs(cand_c - tc_center)
                    if cand_dist < best_dist:
                        best_dist = cand_dist
                        best_move = ego_m

                move_act = int(best_move)
            else:
                move_act = int(self.rng.choice(safe_moves))
        else:
            move_act = int(self.rng.choice(safe_moves))

        return (move_act, bomb_act)


def match_seed_sequence(run_seed: int, env_idx: int, generation: int) -> np.random.SeedSequence:
    """Source of the match seeds that environment ``env_idx`` draws during ``generation`` of a run.

    The generation is part of the entropy so that a resumed run plays new boards instead of those of generation 0.
    """
    return np.random.SeedSequence([int(run_seed), int(env_idx), int(generation)])


class BombermanMatchEnv:
    """Single match environment encapsulating physics, ego-obs, rewards, and telemetry."""

    def __init__(
        self,
        seed: int | None = None,
        escape_guidance_prob: float = 0.0,
        checkpoint_dir: str = "./checkpoints",
        max_episode_ticks: int = MAX_TICKS,
        gamma: float = DEFAULT_GAMMA,
        opponent_mix: Sequence[float] = DEFAULT_OPPONENT_MIX,
        decision_interval: int = DECISION_INTERVAL_TICKS,
        audit_deaths: bool = False,
        sudden_death_start: int | None = None,
        double_ko_tiebreak: bool = False,
        stat_reward: str = "pbrs",
        seat0_heuristic: bool = False,
        return_frames: bool = True,
        match_seed_seq: np.random.SeedSequence | None = None,
    ) -> None:
        """``audit_deaths`` keeps, per policy seat, a clone of the state and the executed action of its latest
        non-doomed decision, and classifies each policy-seat death as unforced when that action was already
        fatal against an inert opponent (``MatchStats.p{i}_unforced_death``). Evaluation-only: it costs one
        state clone per policy-seat decision and one engine search per death. ``sudden_death_start`` is the tick of
        the first fill event of every match (``None`` = no sudden death). ``stat_reward`` selects the stat shaping
        of the reward (``"pbrs"`` or ``"gain"``, see ``RewardTracker``)."""
        if isinstance(decision_interval, bool) or not isinstance(decision_interval, int) or decision_interval < 1:
            raise ValueError(f"decision_interval must be an int >= 1, got {decision_interval!r}")
        self.decision_interval = decision_interval
        self.gamma = float(gamma)
        self.rng = np.random.RandomState(seed)
        if match_seed_seq is not None:
            self._match_seed_rng: np.random.Generator | None = np.random.default_rng(match_seed_seq)
        elif seed is not None:
            self._match_seed_rng = np.random.default_rng(np.random.SeedSequence(int(seed)))
        else:
            self._match_seed_rng = None
        self.opponent_mix = normalize_opponent_mix(opponent_mix)
        self.max_episode_ticks = max_episode_ticks
        self.sudden_death_start = sudden_death_start
        self._late_tick = None if sudden_death_start is None else sudden_death_start + FILL_LAST_OFFSET - 60
        self.double_ko_tiebreak = bool(double_ko_tiebreak)
        self.seat0_heuristic = bool(seat0_heuristic)
        self.return_frames = bool(return_frames)
        self.env = BombermanEnv(
            seed=seed,
            max_ticks=max_episode_ticks,
            sudden_death_start=sudden_death_start,
            double_ko_tiebreak=self.double_ko_tiebreak,
        )
        self.obs_builder = ObservationBuilder()
        self._danger = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
        self.reward_tracker = RewardTracker(gamma=gamma, stat_reward=stat_reward)
        self.action_filter = SafetyActionFilter(
            enabled=True, escape_guidance_prob=escape_guidance_prob, rng=np.random.default_rng(seed)
        )
        self.heuristic = HeuristicOpponent(seed=seed)
        self.rule_bot = RuleBot(seed=seed, action_filter=self.action_filter, decision_interval=decision_interval)
        self._last_mask_1: dict[str, np.ndarray] | None = None
        self.checkpoint_dir = checkpoint_dir

        self.past_checkpoint_paths: list[str] = []
        self.opponent_type = "latest"  # "latest", "checkpoint", "heuristic", or "rule_bot"
        self.opponent_checkpoint_path: str | None = None
        self.checkpoint_model: Any = None

        # Telemetry tracking for current match
        self._match_stats = MatchStats()
        self._prev_move = [int(MoveAction.NOOP), int(MoveAction.NOOP)]

        # Death audit: per seat, (state, world move, place) of the latest non-doomed decision
        self.audit_deaths = bool(audit_deaths)
        self._audit_decision: list[tuple[GameState, int, bool] | None] = [None, None]
        self._doomed = [False, False]
        self._critic_bits = np.zeros((2, 4), dtype=np.float32)

    def set_escape_guidance(self, prob: float) -> None:
        """Set the probability that threat-escape movement masking is applied on a given tick."""
        self.action_filter.escape_guidance_prob = float(np.clip(prob, 0.0, 1.0))

    def set_opponent_pool(self, past_checkpoint_paths: list[str] | None) -> None:
        """Update candidate checkpoint pool for subsequent opponent matchmaking."""
        self.past_checkpoint_paths = list(past_checkpoint_paths) if past_checkpoint_paths else []

    def sample_opponent(self, past_checkpoint_paths: list[str] | None = None) -> str:
        """Sample an opponent type from ``opponent_mix`` (latest, past checkpoint, heuristic, rule_bot).

        A checkpoint draw falls back to the latest policy when no checkpoint exists."""
        if past_checkpoint_paths is not None:
            self.past_checkpoint_paths = list(past_checkpoint_paths)

        u = self.rng.random()
        latest_p, checkpoint_p, heuristic_p, rule_bot_p = self.opponent_mix
        if u < latest_p:
            self.opponent_type = "latest"
            self.opponent_checkpoint_path = None
        elif u < latest_p + checkpoint_p:
            if self.past_checkpoint_paths:
                self.opponent_type = "checkpoint"
                self.opponent_checkpoint_path = str(self.rng.choice(self.past_checkpoint_paths))
            else:
                self.opponent_type = "latest"
                self.opponent_checkpoint_path = None
        elif rule_bot_p == 0.0 or u < latest_p + checkpoint_p + heuristic_p:
            self.opponent_type = "heuristic"
            self.opponent_checkpoint_path = None
        else:
            self.opponent_type = "rule_bot"
            self.opponent_checkpoint_path = None
        return self.opponent_type

    def set_match_seed_sequence(self, match_seed_seq: np.random.SeedSequence) -> None:
        """Draw the seeds of all following matches without an explicit seed from ``match_seed_seq``."""
        self._match_seed_rng = np.random.default_rng(match_seed_seq)

    def _next_match_seed(self) -> int | None:
        if self._match_seed_rng is None:
            return None
        return int(self._match_seed_rng.integers(0, 2**63 - 1))

    def reset(
        self,
        seed: int | None = None,
        past_checkpoint_paths: list[str] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.RandomState(seed)
            self.rule_bot.rng = np.random.default_rng(seed)
            self._match_seed_rng = np.random.default_rng(np.random.SeedSequence(int(seed)))
            board_seed: int | None = seed
        else:
            board_seed = self._next_match_seed()
        if past_checkpoint_paths is not None:
            self.past_checkpoint_paths = list(past_checkpoint_paths)

        self.env.reset_raw(seed=board_seed)
        self.reward_tracker.reset(self.env.state)
        self.sample_opponent(self.past_checkpoint_paths)
        self._match_stats = MatchStats(heuristic_opponent=self.opponent_type == "heuristic")
        self._observe_late_tick(self.env.state)
        self._prev_move = [int(MoveAction.NOOP), int(MoveAction.NOOP)]
        self._audit_decision = [None, None]

        danger = compute_danger_map(self.env.state, out=self._danger)
        obs_0, obs_1 = self.obs_builder.build_both(self.env.state, copy=False, danger_map=danger)
        mask_0, mask_1 = self._decision_masks(danger)
        self._last_mask_1 = mask_1
        obs_0["critic"] = self._critic_bits[0].copy()
        obs_1["critic"] = self._critic_bits[1].copy()

        info = {
            "opponent_type": self.opponent_type,
            "opponent_checkpoint": self.opponent_checkpoint_path,
            "tick": self.env.state.tick,
        }
        return obs_0, mask_0, obs_1, mask_1, info

    def apply_upgrades(
        self, seat: int, upgrades: tuple[str, ...]
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Give ``seat`` one power-up per name in ``upgrades`` (see ``UPGRADE_POWERUPS``) at a decision boundary.

        Every name goes through ``BombermanPhysics.apply_powerup``, so the engine's stat caps apply. The danger
        map, both observations, both action masks and both critic-bit vectors are then recomputed for the mutated
        state and returned as ``(obs_0, mask_0, obs_1, mask_1)``. The seat's reward potential is re-seeded to its
        current value so the upgrade pays no shaping reward, and the match's decision counters are left as they
        were. All names and the seat are validated before anything changes.
        """
        if seat not in (0, 1):
            raise ValueError(f"seat must be 0 or 1, got {seat!r}")
        powerups = []
        for name in upgrades:
            if name not in UPGRADE_POWERUPS:
                raise ValueError(f"unknown upgrade {name!r}; expected one of {sorted(UPGRADE_POWERUPS)}")
            powerups.append(UPGRADE_POWERUPS[name])

        state = self.env.state
        player = state.players[seat]
        for powerup in powerups:
            BombermanPhysics.apply_powerup(player, powerup)
        self.reward_tracker.prev_potentials[seat] = self.reward_tracker.potential(player)

        stats = self._match_stats
        counters = (
            stats.p0_decisions, stats.p0_pruned_decisions, stats.p0_doomed_decisions,
            stats.p1_decisions, stats.p1_pruned_decisions, stats.p1_doomed_decisions,
        )
        danger = compute_danger_map(state, out=self._danger)
        obs_0, obs_1 = self.obs_builder.build_both(state, copy=False, danger_map=danger)
        mask_0, mask_1 = self._decision_masks(danger)
        self._last_mask_1 = mask_1
        (
            stats.p0_decisions, stats.p0_pruned_decisions, stats.p0_doomed_decisions,
            stats.p1_decisions, stats.p1_pruned_decisions, stats.p1_doomed_decisions,
        ) = counters
        obs_0["critic"] = self._critic_bits[0].copy()
        obs_1["critic"] = self._critic_bits[1].copy()
        return obs_0, mask_0, obs_1, mask_1

    def _observe_late_tick(self, state: GameState) -> None:
        if self._late_tick is not None and state.tick == self._late_tick:
            if state.players[0].alive and state.players[1].alive:
                self._match_stats.both_alive_late = True

    def _compute_critic_bits_only(self, state: GameState, danger: np.ndarray) -> np.ndarray:
        """Compute the (2, 4) ego-frame critic bits without modifying match statistics."""
        rows = None
        flame_end = next_threat = None
        pending = has_pending_threat(state)
        doomed = [False, False]
        masks: list[dict[str, np.ndarray]] = []
        place_caches: list[dict[str, Any]] = [{}, {}]
        for seat in (0, 1):
            base = self.action_filter.get_action_mask(state, seat, ego_perspective=True, danger_map=danger)
            if rows is None and pending:
                rows = commitment_rows(state, danger)
                flame_end, next_threat = _flame_lifetime_tables(state)
            pruned_masks, _, seat_doom = prune_committed_fatal_actions(
                state, seat, base, danger, self.decision_interval, ego_perspective=True, rows=rows,
                flame_end=flame_end, next_threat=next_threat, place_cache=place_caches[seat],
            )
            doomed[seat] = seat_doom
            if (seat == 1 and self.opponent_type == "heuristic") or (seat == 0 and self.seat0_heuristic):
                masks.append(base)
            else:
                masks.append(pruned_masks)

        kill_op = [False, False]
        both_alive = state.players[0].alive and state.players[1].alive
        for seat in (0, 1):
            opp = 1 - seat
            if both_alive and not doomed[opp]:
                pc = place_caches[seat]
                kill_op[seat] = placement_dooms(
                    state, seat, self.action_filter, self.decision_interval, masks[seat],
                    danger=danger, opp_is_doomed=False,
                    hyp_state=pc.get("state"), hyp_danger=pc.get("danger"), hyp_rows=pc.get("rows"),
                )

        return np.array([
            [float(doomed[0]), float(doomed[1]), float(kill_op[0]), float(kill_op[1])],
            [float(doomed[1]), float(doomed[0]), float(kill_op[1]), float(kill_op[0])],
        ], dtype=np.float32)

    def _decision_masks(self, danger: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Action masks for the next decision of both seats.

        Every policy-controlled seat gets the existing masks with the actions that are fatal once
        committed for a whole decision removed (``prune_committed_fatal_actions``); the heuristic seat
        gets the existing masks. The seat decision, pruned-decision and doomed-decision counters of the
        current match are updated.
        """
        state = self.env.state
        stats = self._match_stats
        masks: list[dict[str, np.ndarray]] = []
        rows = None
        flame_end = next_threat = None
        pending = has_pending_threat(state)
        place_caches: list[dict[str, Any]] = [{}, {}]
        for seat in (0, 1):
            base = self.action_filter.get_action_mask(state, seat, ego_perspective=True, danger_map=danger)
            if rows is None and pending:
                rows = commitment_rows(state, danger)
                flame_end, next_threat = _flame_lifetime_tables(state)
            pruned_masks, pruned, doomed = prune_committed_fatal_actions(
                state, seat, base, danger, self.decision_interval, ego_perspective=True, rows=rows,
                flame_end=flame_end, next_threat=next_threat, place_cache=place_caches[seat],
            )
            self._doomed[seat] = doomed
            if (seat == 1 and self.opponent_type == "heuristic") or (seat == 0 and self.seat0_heuristic):
                masks.append(base)
            else:
                if seat == 0:
                    stats.p0_decisions += 1
                    stats.p0_pruned_decisions += int(pruned)
                    stats.p0_doomed_decisions += int(doomed)
                else:
                    stats.p1_decisions += 1
                    stats.p1_pruned_decisions += int(pruned)
                    stats.p1_doomed_decisions += int(doomed)
                masks.append(pruned_masks)

        kill_op = [False, False]
        both_alive = state.players[0].alive and state.players[1].alive
        for seat in (0, 1):
            opp = 1 - seat
            if both_alive and not self._doomed[opp]:
                if masks[seat]["bomb_mask"][int(BombAction.PLACE_BOMB)] > 0:
                    pc = place_caches[seat]
                    kill_op[seat] = placement_dooms(
                        state, seat, self.action_filter, self.decision_interval, masks[seat],
                        danger=danger, opp_is_doomed=False,
                        hyp_state=pc.get("state"), hyp_danger=pc.get("danger"), hyp_rows=pc.get("rows"),
                    )

        self._critic_bits[0, 0] = float(self._doomed[0])
        self._critic_bits[0, 1] = float(self._doomed[1])
        self._critic_bits[0, 2] = float(kill_op[0])
        self._critic_bits[0, 3] = float(kill_op[1])
        self._critic_bits[1, 0] = float(self._doomed[1])
        self._critic_bits[1, 1] = float(self._doomed[0])
        self._critic_bits[1, 2] = float(kill_op[1])
        self._critic_bits[1, 3] = float(kill_op[0])

        return masks[0], masks[1]

    def _save_audit_decision(self, seat: int, world_move: int, place: bool) -> None:
        """Keep a clone of the current state and the seat's executed action unless the decision was doomed."""
        if not self._doomed[seat]:
            self._audit_decision[seat] = (self.env.state.clone(), int(world_move), bool(place))

    def _audit_policy_deaths(self) -> None:
        """Flag each dead policy seat's death as unforced when its latest non-doomed decision was fatal against an
        inert opponent (a death with no such decision counts as unforced)."""
        stats = self._match_stats
        seats = tuple(
            s
            for s in (0, 1)
            if not (s == 0 and self.seat0_heuristic) and not (s == 1 and self.opponent_type == "heuristic")
        )
        for seat in seats:
            if self.env.state.players[seat].alive:
                continue
            saved = self._audit_decision[seat]
            unforced = saved is None or not inert_opponent_survives(
                saved[0], seat, saved[1], saved[2], self.decision_interval
            )
            divergent = (
                saved is not None
                and unforced
                and movement_model_diverges(saved[0], seat, saved[1], saved[2], self.decision_interval)
            )
            if seat == 0:
                stats.p0_unforced_death = unforced
                stats.p0_unforced_divergent = divergent
            else:
                stats.p1_unforced_death = unforced
                stats.p1_unforced_divergent = divergent

    def _heuristic_ego_action(self, seat: int = 1) -> tuple[int, int]:
        move, bomb = self.heuristic.act(self.env.state, seat)
        return int(move), int(bomb)

    def _record_chosen_move(self, seat: int, move: int) -> None:
        """Count one chosen ego move for the seat; a move opposite to the previous non-NOOP one is a reversal."""
        if move == int(MoveAction.NOOP):
            return
        stats = self._match_stats
        reversal = self._prev_move[seat] == _OPPOSITE_MOVE[move]
        if seat == 0:
            stats.p0_moves += 1
            stats.p0_reversals += int(reversal)
        else:
            stats.p1_moves += 1
            stats.p1_reversals += int(reversal)
        self._prev_move[seat] = move

    def _tick(self, w_act_0: tuple[int, int], w_act_1: tuple[int, int]) -> TickResult:
        """Advance the physics by one tick: rewards, per-tick match statistics and, when the episode
        ends on this tick, winner and death attribution."""
        state_before = self.env.state.clone(copy_rng=self.return_frames)
        terminated, truncated, winner, draw, artificial_trunc = self.env.step_raw(w_act_0, w_act_1)
        state_after = self.env.state

        genuine_truncation = bool(truncated and not artificial_trunc)
        step_rews, step_tel = self.reward_tracker.step(
            state_before, [w_act_0, w_act_1], state_after, terminated, genuine_truncation
        )

        stats = self._match_stats
        stats.ticks = state_after.tick
        stats.p0_stat_gain += step_tel["player_0"]["stat_gain"]
        stats.p1_stat_gain += step_tel["player_1"]["stat_gain"]
        self._observe_late_tick(state_after)

        # Track newly destroyed bricks and power-up spawns (bricks only break to EMPTY when flames are active)
        if state_after.flame_timer.any():
            new_bricks = int(np.count_nonzero((state_before.grid == TileType.BRICK) & (state_after.grid == TileType.EMPTY)))
            if new_bricks > 0:
                stats.bricks_destroyed += new_bricks
                spawned_mask = (state_before.powerups == PowerUpType.NONE) & (state_after.powerups != PowerUpType.NONE)
                if spawned_mask.any():
                    for pval in state_after.powerups[spawned_mask]:
                        p = int(pval)
                        if _IS_BUFF[p]:
                            stats.buffs_spawned += 1
                            if p == int(PowerUpType.KICK):
                                stats.kick_spawned += 1
                        elif _IS_DEBUFF[p]:
                            stats.debuffs_spawned += 1

        # Track powerups collected (record collected tile per seat so same-tick blasts don't count them as burned)
        collected_0: tuple[int, int] | None = None
        collected_1: tuple[int, int] | None = None
        for pid, player in enumerate(state_after.players):
            if not state_before.players[pid].alive:
                continue
            tr, tc = player.tile
            if 0 <= tr < GRID_SIZE and 0 <= tc < GRID_SIZE:
                if pid == 1 and collected_0 == (tr, tc):
                    continue
                consumed = int(state_before.powerups[tr, tc])
                if consumed != PowerUpType.NONE and state_after.powerups[tr, tc] == PowerUpType.NONE:
                    if pid == 0:
                        collected_0 = (tr, tc)
                    else:
                        collected_1 = (tr, tc)
                    if _IS_BUFF[consumed]:
                        if pid == 0:
                            stats.p0_buffs_collected += 1
                            if consumed == PowerUpType.KICK:
                                stats.p0_kick_collected += 1
                        else:
                            stats.p1_buffs_collected += 1
                            if consumed == PowerUpType.KICK:
                                stats.p1_kick_collected += 1
                    elif _IS_DEBUFF[consumed]:
                        before = state_before.players[pid]
                        costly = (
                            player.blast_radius != before.blast_radius
                            or player.max_bombs != before.max_bombs
                            or player.speed != before.speed
                        )
                        if pid == 0:
                            stats.p0_debuffs_collected += 1
                            stats.p0_costly_debuffs += int(costly)
                        else:
                            stats.p1_debuffs_collected += 1
                            stats.p1_costly_debuffs += int(costly)

        # Track bomb placements, kicks, chain detonations and burned power-ups only when bombs exist
        if state_before.bombs or state_after.bombs:
            old_bombs = {ob.id: ob for ob in state_before.bombs}
            for b in state_after.bombs:
                old_b = old_bombs.get(b.id)
                if old_b is None:
                    if b.owner_id == 0:
                        stats.p0_bombs_placed += 1
                    else:
                        stats.p1_bombs_placed += 1
                elif (old_b.velocity_r == 0.0 and old_b.velocity_c == 0.0) and (b.velocity_r != 0.0 or b.velocity_c != 0.0):
                    stats.kicks_executed += 1

            detonated_ids = old_bombs.keys() - {b.id for b in state_after.bombs}
            if detonated_ids:
                for bid in detonated_ids:
                    if old_bombs[bid].timer > 1:
                        stats.chain_detonations += 1
                burned = (
                    (state_before.powerups != PowerUpType.NONE)
                    & (state_after.powerups == PowerUpType.NONE)
                    & (state_after.flame_owner_mask != 0)
                )
                if collected_0 is not None:
                    burned[collected_0] = False
                if collected_1 is not None:
                    burned[collected_1] = False
                if burned.any():
                    owners = state_after.flame_owner_mask[burned]
                    stats.p0_powerups_burned += int(np.count_nonzero(owners & 1))
                    stats.p1_powerups_burned += int(np.count_nonzero(owners & 2))

        if terminated or truncated:
            # Determine winner, tie-break metadata and death attribution
            stats.winner = winner
            stats.draw = draw
            stats.double_ko = bool(not state_after.players[0].alive and not state_after.players[1].alive)
            _, stats.tiebreak = resolve_tiebreak(state_after)
            stats.double_ko_true_trade = is_true_trade(state_after)
            stats.debuffs_avoided = max(0, stats.debuffs_spawned - stats.p0_debuffs_collected)

            for pid, player in enumerate(state_after.players):
                if player.alive:
                    continue
                tr, tc = player.tile
                in_bounds = 0 <= tr < GRID_SIZE and 0 <= tc < GRID_SIZE
                # A player on a tile that turned into a pillar this tick died to the fill: no flame credit
                fill_death = bool(
                    in_bounds
                    and state_after.grid[tr, tc] == TileType.PILLAR
                    and state_before.grid[tr, tc] != TileType.PILLAR
                )
                mask = int(state_after.flame_owner_mask[tr, tc]) if in_bounds and not fill_death else 0
                if mask == 0 and in_bounds and not fill_death:
                    mask = int(state_before.flame_owner_mask[tr, tc])
                killed_by_opponent = bool(mask & (1 << (1 - pid)))
                suicide = bool(mask & (1 << pid)) and not killed_by_opponent
                if pid == 0:
                    stats.p0_died = True
                    stats.p0_killed_by_opponent = killed_by_opponent
                    stats.p0_suicide = suicide
                    stats.p0_fill_death = fill_death
                else:
                    stats.p1_died = True
                    stats.p1_killed_by_opponent = killed_by_opponent
                    stats.p1_suicide = suicide
                    stats.p1_fill_death = fill_death
            stats.timeout = bool(truncated and state_after.players[0].alive and state_after.players[1].alive)

        return TickResult(
            state_before=state_before,
            w_act_0=w_act_0,
            w_act_1=w_act_1,
            rews=(float(step_rews["player_0"]), float(step_rews["player_1"])),
            tel=(step_tel["player_0"], step_tel["player_1"]),
            terminated=bool(terminated),
            truncated=bool(truncated),
            env_info={"winner": winner, "draw": draw, "truncated": artificial_trunc},
        )

    def step(
        self,
        action_p0: tuple[int, int] | list[int] | np.ndarray,
        action_p1: tuple[int, int] | list[int] | np.ndarray | None = None,
        *,
        replay_recorder: ReplayRecorder | _FastEpisodeBuffer | None = None,
        replay_telemetry: tuple[Any, Any, float, float] | None = None,
    ) -> tuple[
        dict[str, np.ndarray],
        float,
        bool,
        bool,
        dict[str, Any],
        dict[str, np.ndarray],
        dict[str, np.ndarray],
        dict[str, np.ndarray],
    ]:
        """Execute one decision: the ego actions are held for up to ``decision_interval`` physics ticks.

        A bomb is placed on the first tick only, and a policy-controlled seat whose bomb action is
        PLACE_BOMB holds position (its move is NOOP) for the whole decision. A held move is replaced by
        NOOP on any tick where it would put a policy-controlled player's centre on a burning tile. The
        heuristic opponent chooses a fresh action every tick. The returned reward is the per-tick reward
        sequence discounted by ``gamma ** j``. Stops early when the episode ends.
        """
        # Resolve Player 0 heuristic action when seat0_heuristic is enabled
        p0_heuristic = False
        if self.seat0_heuristic and (
            action_p0 is None
            or (
                isinstance(action_p0, (tuple, list, np.ndarray))
                and len(action_p0) >= 2
                and action_p0[0] == -1
                and action_p0[1] == -1
            )
        ):
            action_p0 = self.heuristic.act(self.env.state, 0)
            p0_heuristic = True

        # Resolve Player 1 action if not provided externally or if heuristic / rule_bot
        p1_heuristic = False
        if action_p1 is None or (isinstance(action_p1, (tuple, list, np.ndarray)) and len(action_p1) >= 2 and action_p1[0] == -1 and action_p1[1] == -1):
            if self.opponent_type == "heuristic":
                action_p1 = self.heuristic.act(self.env.state, 1)
                p1_heuristic = True
            elif self.opponent_type == "rule_bot":
                mask_1 = self._last_mask_1
                if mask_1 is None:
                    danger = compute_danger_map(self.env.state, out=self._danger)
                    _, mask_1 = self._decision_masks(danger)
                action_p1 = self.rule_bot.act(
                    self.env.state,
                    1,
                    mask_1,
                    danger=self._danger,
                    action_filter=self.action_filter,
                    decision_interval=self.decision_interval,
                    opp_is_doomed=self._doomed[0],
                )
            else:
                action_p1 = (int(MoveAction.NOOP), int(BombAction.NOOP))
        elif self.opponent_type == "heuristic" and isinstance(action_p1, (tuple, list, np.ndarray)) and action_p1[0] == 0 and action_p1[1] == 0:
            # Fallback for dummy (0, 0) when opponent is heuristic
            action_p1 = self.heuristic.act(self.env.state, 1)
            p1_heuristic = True

        # Ego (move, bomb) pairs; flip_action_to_world is the identity for player 0
        ego0_move, ego0_bomb = flip_action_to_world(action_p0, 0)
        ego1_move, ego1_bomb = flip_action_to_world(action_p1, 0)

        # A placing decision does not move: the placer ends the decision on its own bomb tile.
        place = int(BombAction.PLACE_BOMB)
        noop = int(MoveAction.NOOP)
        if ego0_bomb == place and not p0_heuristic:
            ego0_move = noop
        if ego1_bomb == place and not p1_heuristic:
            ego1_move = noop
        self._record_chosen_move(0, ego0_move)
        self._record_chosen_move(1, ego1_move)
        if self.audit_deaths:
            if not self.seat0_heuristic:
                self._save_audit_decision(0, ego0_move, ego0_bomb == place)
            if self.opponent_type != "heuristic":
                self._save_audit_decision(1, flip_action_to_world((ego1_move, 0), 1)[0], ego1_bomb == place)

        gamma = self.gamma
        discount = 1.0
        total_0 = total_1 = 0.0
        tel_sum_0: dict[str, float] = {}
        tel_sum_1: dict[str, float] = {}
        keep_frames = self.return_frames
        frames: list[tuple[GameState, tuple[tuple[int, int], tuple[int, int]], dict[str, float], dict[str, float]]] = []
        elapsed_ticks = 0
        ap0 = ap1 = None
        v0_val = v1_val = 0.0
        if replay_recorder is not None and replay_telemetry is not None:
            ap0, ap1, v0_val, v1_val = replay_telemetry
        res: TickResult | None = None

        for j in range(self.decision_interval):
            state = self.env.state
            if j > 0 and p0_heuristic:
                ego0_move, ego0_bomb = self._heuristic_ego_action(0)
            if j > 0 and p1_heuristic:
                ego1_move, ego1_bomb = self._heuristic_ego_action(1)

            exec0_move = ego0_move
            exec0_bomb = ego0_bomb if (j == 0 or p0_heuristic) else int(BombAction.NOOP)
            if not p0_heuristic and exec0_move != noop and move_enters_flame(state, 0, exec0_move):
                exec0_move = noop

            exec1_move = ego1_move
            exec1_bomb = ego1_bomb if (j == 0 or p1_heuristic) else int(BombAction.NOOP)
            if not p1_heuristic and exec1_move != noop:
                if move_enters_flame(state, 1, flip_action_to_world((exec1_move, 0), 1)[0]):
                    exec1_move = noop

            res = self._tick(
                (exec0_move, exec0_bomb),
                flip_action_to_world((exec1_move, exec1_bomb), 1),
            )
            elapsed_ticks += 1
            if keep_frames:
                frames.append((
                    res.state_before,
                    ((exec0_move, exec0_bomb), (exec1_move, exec1_bomb)),
                    res.tel[0],
                    res.tel[1],
                ))
            if replay_recorder is not None:
                if isinstance(replay_recorder, _FastEpisodeBuffer):
                    replay_recorder.append_tick(
                        res.state_before,
                        [(exec0_move, exec0_bomb), (exec1_move, exec1_bomb)],
                        ap0,
                        ap1,
                        v0_val,
                        v1_val,
                        res.tel[0],
                        res.tel[1],
                    )
                else:
                    replay_recorder.record_frame(
                        state=res.state_before,
                        actions=[(exec0_move, exec0_bomb), (exec1_move, exec1_bomb)],
                        action_probs_p0=ap0,
                        action_probs_p1=ap1,
                        value_p0=v0_val,
                        value_p1=v1_val,
                        rewards_p0=res.tel[0],
                        rewards_p1=res.tel[1],
                    )
            total_0 += discount * res.rews[0]
            total_1 += discount * res.rews[1]
            discount *= gamma
            if j == 0:
                tel_sum_0 = dict(res.tel[0])
                tel_sum_1 = dict(res.tel[1])
            else:
                for key in tel_sum_0:
                    tel_sum_0[key] += res.tel[0][key]
                    tel_sum_1[key] += res.tel[1][key]
            if res.terminated or res.truncated:
                break

        assert res is not None
        terminated, truncated = res.terminated, res.truncated
        env_info = res.env_info
        done = terminated or truncated
        match_stats_record = None
        final_state = None
        final_0 = final_1 = None

        if done:
            if self.audit_deaths:
                self._audit_policy_deaths()
            match_stats_record = MatchStats(**self._match_stats.__dict__)
            if replay_recorder is not None:
                end_reason = _match_end_reason(match_stats_record, done=True, truncated=bool(truncated))
                if isinstance(replay_recorder, _FastEpisodeBuffer):
                    replay_recorder.finish(
                        self.env.state.clone(copy_rng=False),
                        end_reason=end_reason,
                        max_episode_ticks=self.max_episode_ticks,
                    )
                else:
                    replay_recorder.record_frame(
                        state=self.env.state,
                        actions=[(0, 0), (0, 0)],
                        action_probs_p0=None,
                        action_probs_p1=None,
                        value_p0=0.0,
                        value_p1=0.0,
                        rewards_p0=None,
                        rewards_p1=None,
                    )
                    replay_recorder.metadata["end_reason"] = end_reason
                    replay_recorder.metadata["max_episode_ticks"] = int(self.max_episode_ticks)
            if keep_frames:
                final_state = self.env.state.clone()

            if bool(env_info.get("truncated", False)):
                final_0, final_1 = self.obs_builder.build_both(self.env.state, copy=True)
                final_danger = compute_danger_map(self.env.state)
                final_bits = self._compute_critic_bits_only(self.env.state, final_danger)
                final_0["critic"] = final_bits[0]
                final_1["critic"] = final_bits[1]

            # Auto-reset environment for the next match
            self.env.reset_raw(seed=self._next_match_seed())
            self.reward_tracker.reset(self.env.state)
            self.sample_opponent(self.past_checkpoint_paths)
            self._match_stats = MatchStats(heuristic_opponent=self.opponent_type == "heuristic")
            self._observe_late_tick(self.env.state)
            self._prev_move = [noop, noop]
            self._audit_decision = [None, None]

        danger = compute_danger_map(self.env.state, out=self._danger)
        obs_0, obs_1 = self.obs_builder.build_both(self.env.state, copy=False, danger_map=danger)
        mask_0, mask_1 = self._decision_masks(danger)
        self._last_mask_1 = mask_1
        obs_0["critic"] = self._critic_bits[0].copy()
        obs_1["critic"] = self._critic_bits[1].copy()

        info: dict[str, Any] = {
            "opponent_type": self.opponent_type,
            "opponent_checkpoint": self.opponent_checkpoint_path,
            "is_p1_learning": bool(self.opponent_type == "latest"),
            "match_stats": match_stats_record,
            "truncated": bool(env_info.get("truncated", False)),
            "p0_reward": float(total_0),
            "p1_reward": float(total_1),
            "tick": self.env.state.tick,
            "elapsed_ticks": elapsed_ticks,
            "final_obs_0": final_0,
            "final_obs_1": final_1,
            "step_rewards_p0": tel_sum_0,
            "step_rewards_p1": tel_sum_1,
            "action_0": action_p0,
            "action_1": action_p1,
        }
        if keep_frames:
            info["frames"] = frames
            info["state_before"] = frames[0][0]
            info["final_state"] = final_state

        return obs_0, float(total_0), terminated, truncated, info, mask_0, obs_1, mask_1


class SyncVectorEnv:
    """Synchronous in-process vectorized environment running N parallel matches."""

    def __init__(
        self,
        num_envs: int = 4,
        seed: int | None = 42,
        escape_guidance_prob: float = 0.0,
        max_episode_ticks: int = MAX_TICKS,
        gamma: float = DEFAULT_GAMMA,
        opponent_mix: Sequence[float] = DEFAULT_OPPONENT_MIX,
        decision_interval: int = DECISION_INTERVAL_TICKS,
        sudden_death_start: int | None = None,
        double_ko_tiebreak: bool = False,
        stat_reward: str = "pbrs",
        record_replays: bool = False,
        return_frames: bool | None = None,
        start_generation: int = 0,
    ) -> None:
        self.num_envs = num_envs
        self.record_replays = bool(record_replays)
        # In-process SyncVectorEnv has no IPC pipe, so keep frames/states by default for in-process callers and tests.
        self.return_frames = True if return_frames is None else bool(return_frames)
        self._generation = int(start_generation)
        self._run_seed = seed
        self.envs = [
            BombermanMatchEnv(
                seed=None if seed is None else seed + i,
                escape_guidance_prob=escape_guidance_prob,
                max_episode_ticks=max_episode_ticks,
                gamma=gamma,
                opponent_mix=opponent_mix,
                decision_interval=decision_interval,
                sudden_death_start=sudden_death_start,
                double_ko_tiebreak=double_ko_tiebreak,
                stat_reward=stat_reward,
                return_frames=self.return_frames,
                match_seed_seq=None if seed is None else match_seed_sequence(seed, i, start_generation),
            )
            for i in range(num_envs)
        ]
        self._recorders: list[_FastEpisodeBuffer] | None = (
            [_make_replay_recorder(self._generation, i) for i in range(num_envs)]
            if self.record_replays
            else None
        )
        self._finished_recorders: list[_FastEpisodeBuffer | None] = [None] * num_envs

    def set_generation(self, generation: int) -> None:
        self._generation = int(generation)
        if self._run_seed is not None:
            for i, env in enumerate(self.envs):
                env.set_match_seed_sequence(match_seed_sequence(self._run_seed, i, self._generation))

    def fetch_episode(self, env_idx: int) -> ReplayEpisode | None:
        rec = self._finished_recorders[env_idx]
        if rec is None:
            return None
        return rec.to_episode()

    def set_escape_guidance(self, prob: float) -> None:
        for env in self.envs:
            env.set_escape_guidance(prob)

    def set_opponent_pool(self, past_checkpoint_paths: list[str] | None) -> None:
        for env in self.envs:
            env.set_opponent_pool(past_checkpoint_paths)

    def reset(
        self,
        seed: int | None = None,
        past_checkpoint_paths: list[str] | None = None,
        seeds: Sequence[int | None] | None = None,
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, np.ndarray],
        dict[str, np.ndarray],
        dict[str, np.ndarray],
        list[dict[str, Any]],
    ]:
        obs_p0_spatial, obs_p0_scalars, obs_p0_critic = [], [], []
        masks_p0_move, masks_p0_bomb = [], []
        obs_p1_spatial, obs_p1_scalars, obs_p1_critic = [], [], []
        masks_p1_move, masks_p1_bomb = [], []
        infos = []

        if seeds is not None and len(seeds) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} seeds, got {len(seeds)}")

        for i, env in enumerate(self.envs):
            s = seeds[i] if seeds is not None else (None if seed is None else seed + i)
            o0, m0, o1, m1, info = env.reset(seed=s, past_checkpoint_paths=past_checkpoint_paths)
            if self._recorders is not None:
                self._recorders[i] = _make_replay_recorder(self._generation, i)
                self._finished_recorders[i] = None
            obs_p0_spatial.append(o0["spatial"])
            obs_p0_scalars.append(o0["scalars"])
            obs_p0_critic.append(o0["critic"])
            masks_p0_move.append(m0["move_mask"])
            masks_p0_bomb.append(m0["bomb_mask"])

            obs_p1_spatial.append(o1["spatial"])
            obs_p1_scalars.append(o1["scalars"])
            obs_p1_critic.append(o1["critic"])
            masks_p1_move.append(m1["move_mask"])
            masks_p1_bomb.append(m1["bomb_mask"])
            infos.append(info)

        obs_0 = {
            "spatial": np.stack(obs_p0_spatial, axis=0),
            "scalars": np.stack(obs_p0_scalars, axis=0),
            "critic": np.stack(obs_p0_critic, axis=0),
        }
        mask_0 = {
            "move_mask": np.stack(masks_p0_move, axis=0),
            "bomb_mask": np.stack(masks_p0_bomb, axis=0),
        }
        obs_1 = {
            "spatial": np.stack(obs_p1_spatial, axis=0),
            "scalars": np.stack(obs_p1_scalars, axis=0),
            "critic": np.stack(obs_p1_critic, axis=0),
        }
        mask_1 = {
            "move_mask": np.stack(masks_p1_move, axis=0),
            "bomb_mask": np.stack(masks_p1_bomb, axis=0),
        }
        return obs_0, mask_0, obs_1, mask_1, infos

    def step(
        self,
        actions_p0: np.ndarray | list[Any],
        actions_p1: np.ndarray | list[Any] | None = None,
        replay_telemetry: tuple[Any, Any, Any, Any] | None = None,
    ) -> tuple[
        dict[str, np.ndarray],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        list[dict[str, Any]],
        dict[str, np.ndarray],
        dict[str, np.ndarray],
        dict[str, np.ndarray],
    ]:
        obs_p0_spatial, obs_p0_scalars, obs_p0_critic = [], [], []
        masks_p0_move, masks_p0_bomb = [], []
        obs_p1_spatial, obs_p1_scalars, obs_p1_critic = [], [], []
        masks_p1_move, masks_p1_bomb = [], []
        rewards = []
        terminateds = []
        truncateds = []
        infos = []

        p0_probs_batch = p1_probs_batch = v0_batch = v1_batch = None
        if replay_telemetry is not None:
            p0_probs_batch, p1_probs_batch, v0_batch, v1_batch = replay_telemetry

        for i, env in enumerate(self.envs):
            act_0 = actions_p0[i]
            act_1 = actions_p1[i] if actions_p1 is not None else None
            rec = self._recorders[i] if self._recorders is not None else None
            tel = None
            if rec is not None and replay_telemetry is not None:
                ap0 = p0_probs_batch[i] if p0_probs_batch is not None else None
                ap1 = p1_probs_batch[i] if p1_probs_batch is not None else None
                v0 = float(v0_batch[i]) if v0_batch is not None else 0.0
                v1 = float(v1_batch[i]) if v1_batch is not None else 0.0
                tel = (ap0, ap1, v0, v1)
            o0, r0, term, trunc, info, m0, o1, m1 = env.step(
                act_0, act_1, replay_recorder=rec, replay_telemetry=tel
            )
            if rec is not None and (term or trunc):
                self._finished_recorders[i] = rec
                assert self._recorders is not None
                self._recorders[i] = _make_replay_recorder(self._generation, i)

            obs_p0_spatial.append(o0["spatial"])
            obs_p0_scalars.append(o0["scalars"])
            obs_p0_critic.append(o0["critic"])
            masks_p0_move.append(m0["move_mask"])
            masks_p0_bomb.append(m0["bomb_mask"])

            obs_p1_spatial.append(o1["spatial"])
            obs_p1_scalars.append(o1["scalars"])
            obs_p1_critic.append(o1["critic"])
            masks_p1_move.append(m1["move_mask"])
            masks_p1_bomb.append(m1["bomb_mask"])

            rewards.append(r0)
            terminateds.append(term)
            truncateds.append(trunc)
            infos.append(info)

        obs_0 = {
            "spatial": np.stack(obs_p0_spatial, axis=0),
            "scalars": np.stack(obs_p0_scalars, axis=0),
            "critic": np.stack(obs_p0_critic, axis=0),
        }
        mask_0 = {
            "move_mask": np.stack(masks_p0_move, axis=0),
            "bomb_mask": np.stack(masks_p0_bomb, axis=0),
        }
        obs_1 = {
            "spatial": np.stack(obs_p1_spatial, axis=0),
            "scalars": np.stack(obs_p1_scalars, axis=0),
            "critic": np.stack(obs_p1_critic, axis=0),
        }
        mask_1 = {
            "move_mask": np.stack(masks_p1_move, axis=0),
            "bomb_mask": np.stack(masks_p1_bomb, axis=0),
        }
        return (
            obs_0,
            np.array(rewards, dtype=np.float32),
            np.array(terminateds, dtype=bool),
            np.array(truncateds, dtype=bool),
            infos,
            mask_0,
            obs_1,
            mask_1,
        )

    def close(self) -> None:
        pass


def _worker_fn(
    pipe: mp.connection.Connection,
    seed: int | None,
    escape_guidance_prob: float,
    max_episode_ticks: int = MAX_TICKS,
    gamma: float = DEFAULT_GAMMA,
    opponent_mix: Sequence[float] = DEFAULT_OPPONENT_MIX,
    decision_interval: int = DECISION_INTERVAL_TICKS,
    sudden_death_start: int | None = None,
    double_ko_tiebreak: bool = False,
    stat_reward: str = "pbrs",
    record_replays: bool = False,
    return_frames: bool = True,
    env_indices: Sequence[int] | None = None,
    seeds: Sequence[int | None] | None = None,
    start_generation: int = 0,
    run_seed: int | None = None,
) -> None:
    idxs = (0,) if env_indices is None else tuple(int(i) for i in env_indices)
    env_seeds = (seed,) if seeds is None else tuple(seeds)
    k = len(idxs)
    envs = [
        BombermanMatchEnv(
            seed=env_seeds[j],
            escape_guidance_prob=escape_guidance_prob,
            max_episode_ticks=max_episode_ticks,
            gamma=gamma,
            opponent_mix=opponent_mix,
            decision_interval=decision_interval,
            sudden_death_start=sudden_death_start,
            double_ko_tiebreak=double_ko_tiebreak,
            stat_reward=stat_reward,
            return_frames=return_frames,
            match_seed_seq=(
                None if run_seed is None else match_seed_sequence(run_seed, idxs[j], start_generation)
            ),
        )
        for j in range(k)
    ]
    generation = int(start_generation)
    recorders: list[_FastEpisodeBuffer] | None = (
        [_make_replay_recorder(generation, idxs[j]) for j in range(k)] if record_replays else None
    )
    finished_recorders: list[_FastEpisodeBuffer | None] = [None] * k

    # Pre-allocated stacked output buffers sent once per worker per step/reset.
    sp0 = np.empty((k, SPATIAL_CHANNELS, GRID_SIZE, GRID_SIZE), dtype=np.float32)
    sc0 = np.empty((k, SCALAR_DIM), dtype=np.float32)
    cr0 = np.empty((k, 4), dtype=np.float32)
    mm0 = np.empty((k, 5), dtype=bool)
    mb0 = np.empty((k, 2), dtype=bool)
    sp1 = np.empty((k, SPATIAL_CHANNELS, GRID_SIZE, GRID_SIZE), dtype=np.float32)
    sc1 = np.empty((k, SCALAR_DIM), dtype=np.float32)
    cr1 = np.empty((k, 4), dtype=np.float32)
    mm1 = np.empty((k, 5), dtype=bool)
    mb1 = np.empty((k, 2), dtype=bool)
    rews = np.empty(k, dtype=np.float32)
    terms = np.empty(k, dtype=bool)
    truncs = np.empty(k, dtype=bool)

    while True:
        try:
            cmd, data = pipe.recv()
        except EOFError:
            break

        if cmd == "close":
            break

        try:
            if cmd == "reset":
                local_seeds = data["seeds"]
                past_checkpoints = data.get("past_checkpoints", None)
                infos: list[dict[str, Any]] = []
                for j, env in enumerate(envs):
                    o0, m0, o1, m1, info = env.reset(seed=local_seeds[j], past_checkpoint_paths=past_checkpoints)
                    if recorders is not None:
                        recorders[j] = _make_replay_recorder(generation, idxs[j])
                        finished_recorders[j] = None
                    sp0[j] = o0["spatial"]
                    sc0[j] = o0["scalars"]
                    cr0[j] = o0["critic"]
                    mm0[j] = m0["move_mask"]
                    mb0[j] = m0["bomb_mask"]
                    sp1[j] = o1["spatial"]
                    sc1[j] = o1["scalars"]
                    cr1[j] = o1["critic"]
                    mm1[j] = m1["move_mask"]
                    mb1[j] = m1["bomb_mask"]
                    infos.append(info)
                pipe.send(("ok", (sp0, sc0, cr0, mm0, mb0, sp1, sc1, cr1, mm1, mb1, infos)))
            elif cmd == "step":
                acts_0, acts_1, tel_batch = data
                infos = []
                p0_p = p1_p = v0_b = v1_b = None
                if tel_batch is not None:
                    p0_p, p1_p, v0_b, v1_b = tel_batch
                for j, env in enumerate(envs):
                    a0 = acts_0[j]
                    a1 = acts_1[j] if acts_1 is not None else None
                    rec = recorders[j] if recorders is not None else None
                    tel = None
                    if rec is not None and tel_batch is not None:
                        tel = (
                            p0_p[j] if p0_p is not None else None,
                            p1_p[j] if p1_p is not None else None,
                            float(v0_b[j]) if v0_b is not None else 0.0,
                            float(v1_b[j]) if v1_b is not None else 0.0,
                        )
                    o0, r0, term, trunc, info, m0, o1, m1 = env.step(
                        a0, a1, replay_recorder=rec, replay_telemetry=tel
                    )
                    if rec is not None and (term or trunc):
                        finished_recorders[j] = rec
                        assert recorders is not None
                        recorders[j] = _make_replay_recorder(generation, idxs[j])
                    sp0[j] = o0["spatial"]
                    sc0[j] = o0["scalars"]
                    cr0[j] = o0["critic"]
                    mm0[j] = m0["move_mask"]
                    mb0[j] = m0["bomb_mask"]
                    sp1[j] = o1["spatial"]
                    sc1[j] = o1["scalars"]
                    cr1[j] = o1["critic"]
                    mm1[j] = m1["move_mask"]
                    mb1[j] = m1["bomb_mask"]
                    rews[j] = r0
                    terms[j] = term
                    truncs[j] = trunc
                    infos.append(info)
                pipe.send(("ok", (sp0, sc0, cr0, rews, terms, truncs, infos, mm0, mb0, sp1, sc1, cr1, mm1, mb1)))
            elif cmd == "set_escape_guidance":
                for env in envs:
                    env.set_escape_guidance(data)
                pipe.send(("ok", True))
            elif cmd == "set_opponent_pool":
                for env in envs:
                    env.set_opponent_pool(data)
                pipe.send(("ok", True))
            elif cmd == "set_generation":
                generation = int(data)
                if run_seed is not None:
                    for idx, env in zip(idxs, envs):
                        env.set_match_seed_sequence(match_seed_sequence(run_seed, idx, generation))
                pipe.send(("ok", True))
            elif cmd == "fetch_episode":
                local_idx = int(data)
                rec = finished_recorders[local_idx]
                ep = rec.to_episode() if rec is not None else None
                pipe.send(("ok", ep))
            else:
                raise ValueError(f"Unknown worker command: {cmd!r}")
        except Exception:
            pipe.send(("err", traceback.format_exc()))
    pipe.close()


class AsyncVectorEnv:
    """Asynchronous multi-process vectorized environment running N parallel matches across W workers."""

    def __init__(
        self,
        num_envs: int = 4,
        seed: int | None = 42,
        escape_guidance_prob: float = 0.0,
        max_episode_ticks: int = MAX_TICKS,
        gamma: float = DEFAULT_GAMMA,
        opponent_mix: Sequence[float] = DEFAULT_OPPONENT_MIX,
        decision_interval: int = DECISION_INTERVAL_TICKS,
        sudden_death_start: int | None = None,
        double_ko_tiebreak: bool = False,
        stat_reward: str = "pbrs",
        record_replays: bool = False,
        return_frames: bool | None = None,
        start_generation: int = 0,
        num_workers: int | None = None,
    ) -> None:
        if num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs!r}")
        if num_workers is not None and num_workers < 1:
            raise ValueError(f"num_workers must be >= 1, got {num_workers!r}")
        self.num_envs = int(num_envs)
        self.num_workers = min(self.num_envs, 8) if num_workers is None else min(self.num_envs, int(num_workers))
        self.record_replays = bool(record_replays)
        self.return_frames = (not self.record_replays) if return_frames is None else bool(return_frames)
        self.closed = False
        self.pipes: list[mp.connection.Connection] = []
        self.workers: list[mp.Process] = []
        self._worker_slices: list[tuple[int, int]] = []
        self._env_to_worker: list[tuple[int, int]] = []

        ctx = mp.get_context("forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn")

        base, rem = divmod(self.num_envs, self.num_workers)
        offset = 0
        for w in range(self.num_workers):
            count = base + (1 if w < rem else 0)
            start, end = offset, offset + count
            self._worker_slices.append((start, end))
            for local_i in range(count):
                self._env_to_worker.append((w, local_i))
            offset = end

            env_indices = tuple(range(start, end))
            w_seeds = tuple(None if seed is None else seed + idx for idx in env_indices)
            parent_pipe, child_pipe = mp.Pipe()
            proc = ctx.Process(
                target=_worker_fn,
                args=(
                    child_pipe, w_seeds[0], escape_guidance_prob, max_episode_ticks, gamma, opponent_mix,
                    decision_interval, sudden_death_start, double_ko_tiebreak, stat_reward,
                    self.record_replays, self.return_frames, env_indices, w_seeds, int(start_generation),
                    seed,
                ),
                daemon=True,
            )
            proc.start()
            child_pipe.close()
            self.pipes.append(parent_pipe)
            self.workers.append(proc)

    def _recv_worker(self, worker_idx: int) -> Any:
        try:
            status, payload = self.pipes[worker_idx].recv()
        except EOFError as exc:
            raise RuntimeError(f"Worker {worker_idx} exited unexpectedly") from exc
        if status == "err":
            raise RuntimeError(f"Worker {worker_idx} raised an exception:\n{payload}")
        return payload

    def set_generation(self, generation: int) -> None:
        for pipe in self.pipes:
            pipe.send(("set_generation", int(generation)))
        for idx in range(len(self.pipes)):
            self._recv_worker(idx)

    def fetch_episode(self, env_idx: int) -> ReplayEpisode | None:
        worker_idx, local_idx = self._env_to_worker[env_idx]
        self.pipes[worker_idx].send(("fetch_episode", local_idx))
        return self._recv_worker(worker_idx)

    def set_escape_guidance(self, prob: float) -> None:
        for pipe in self.pipes:
            pipe.send(("set_escape_guidance", prob))
        for idx in range(len(self.pipes)):
            self._recv_worker(idx)

    def set_opponent_pool(self, past_checkpoint_paths: list[str] | None) -> None:
        for pipe in self.pipes:
            pipe.send(("set_opponent_pool", past_checkpoint_paths))
        for idx in range(len(self.pipes)):
            self._recv_worker(idx)

    def reset(
        self,
        seed: int | None = None,
        past_checkpoint_paths: list[str] | None = None,
        seeds: Sequence[int | None] | None = None,
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, np.ndarray],
        dict[str, np.ndarray],
        dict[str, np.ndarray],
        list[dict[str, Any]],
    ]:
        if seeds is not None and len(seeds) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} seeds, got {len(seeds)}")
        for w, pipe in enumerate(self.pipes):
            start, end = self._worker_slices[w]
            if seeds is not None:
                local_seeds = list(seeds[start:end])
            else:
                local_seeds = [None if seed is None else seed + idx for idx in range(start, end)]
            pipe.send(("reset", {"seeds": local_seeds, "past_checkpoints": past_checkpoint_paths}))

        results = [self._recv_worker(w) for w in range(len(self.pipes))]
        if len(results) == 1:
            sp0, sc0, cr0, mm0, mb0, sp1, sc1, cr1, mm1, mb1, infos = results[0]
            return (
                {"spatial": sp0, "scalars": sc0, "critic": cr0},
                {"move_mask": mm0, "bomb_mask": mb0},
                {"spatial": sp1, "scalars": sc1, "critic": cr1},
                {"move_mask": mm1, "bomb_mask": mb1},
                infos,
            )

        infos: list[dict[str, Any]] = []
        for r in results:
            infos.extend(r[10])
        return (
            {
                "spatial": np.concatenate([r[0] for r in results], axis=0),
                "scalars": np.concatenate([r[1] for r in results], axis=0),
                "critic": np.concatenate([r[2] for r in results], axis=0),
            },
            {
                "move_mask": np.concatenate([r[3] for r in results], axis=0),
                "bomb_mask": np.concatenate([r[4] for r in results], axis=0),
            },
            {
                "spatial": np.concatenate([r[5] for r in results], axis=0),
                "scalars": np.concatenate([r[6] for r in results], axis=0),
                "critic": np.concatenate([r[7] for r in results], axis=0),
            },
            {
                "move_mask": np.concatenate([r[8] for r in results], axis=0),
                "bomb_mask": np.concatenate([r[9] for r in results], axis=0),
            },
            infos,
        )

    def step(
        self,
        actions_p0: np.ndarray | list[Any],
        actions_p1: np.ndarray | list[Any] | None = None,
        replay_telemetry: tuple[Any, Any, Any, Any] | None = None,
    ) -> tuple[
        dict[str, np.ndarray],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        list[dict[str, Any]],
        dict[str, np.ndarray],
        dict[str, np.ndarray],
        dict[str, np.ndarray],
    ]:
        p0_probs_batch = p1_probs_batch = v0_batch = v1_batch = None
        if replay_telemetry is not None:
            p0_probs_batch, p1_probs_batch, v0_batch, v1_batch = replay_telemetry

        for w, pipe in enumerate(self.pipes):
            start, end = self._worker_slices[w]
            a0_slice = actions_p0[start:end]
            a1_slice = actions_p1[start:end] if actions_p1 is not None else None
            tel_slice = None
            if self.record_replays and replay_telemetry is not None:
                tel_slice = (
                    p0_probs_batch[start:end] if p0_probs_batch is not None else None,
                    p1_probs_batch[start:end] if p1_probs_batch is not None else None,
                    v0_batch[start:end] if v0_batch is not None else None,
                    v1_batch[start:end] if v1_batch is not None else None,
                )
            pipe.send(("step", (a0_slice, a1_slice, tel_slice)))

        results = [self._recv_worker(w) for w in range(len(self.pipes))]
        if len(results) == 1:
            sp0, sc0, cr0, rews, terms, truncs, infos, mm0, mb0, sp1, sc1, cr1, mm1, mb1 = results[0]
            return (
                {"spatial": sp0, "scalars": sc0, "critic": cr0},
                rews,
                terms,
                truncs,
                infos,
                {"move_mask": mm0, "bomb_mask": mb0},
                {"spatial": sp1, "scalars": sc1, "critic": cr1},
                {"move_mask": mm1, "bomb_mask": mb1},
            )

        infos: list[dict[str, Any]] = []
        for r in results:
            infos.extend(r[6])
        return (
            {
                "spatial": np.concatenate([r[0] for r in results], axis=0),
                "scalars": np.concatenate([r[1] for r in results], axis=0),
                "critic": np.concatenate([r[2] for r in results], axis=0),
            },
            np.concatenate([r[3] for r in results], axis=0),
            np.concatenate([r[4] for r in results], axis=0),
            np.concatenate([r[5] for r in results], axis=0),
            infos,
            {
                "move_mask": np.concatenate([r[7] for r in results], axis=0),
                "bomb_mask": np.concatenate([r[8] for r in results], axis=0),
            },
            {
                "spatial": np.concatenate([r[9] for r in results], axis=0),
                "scalars": np.concatenate([r[10] for r in results], axis=0),
                "critic": np.concatenate([r[11] for r in results], axis=0),
            },
            {
                "move_mask": np.concatenate([r[12] for r in results], axis=0),
                "bomb_mask": np.concatenate([r[13] for r in results], axis=0),
            },
        )

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        for pipe in self.pipes:
            try:
                pipe.send(("close", None))
            except Exception:
                pass
            try:
                pipe.close()
            except Exception:
                pass
        for proc in self.workers:
            proc.join(timeout=2.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=1.0)
