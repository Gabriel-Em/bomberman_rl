"""Unbiased policy evaluation: full matches under training-identical action masks.

Matches are advanced in lockstep so that each decision step (``decision_interval`` physics ticks)
costs one batched forward pass per seat, regardless of the number of matches. Actions are sampled
from the policy distributions (no exploration bonus, escape guidance disabled) using a private torch
generator state that is restored afterwards, or taken as the argmax when ``greedy`` is set. With
``greedy_move`` only the move head is argmax: the bomb head is still sampled, so rare placements
still occur.
"""

from __future__ import annotations
from typing import Any
import numpy as np
import torch

from bomberman_rl.engine.config import FILL_LAST_OFFSET, MAX_TICKS, BombAction
from bomberman_rl.rl.observation import compute_danger_map
from bomberman_rl.rl.threats import placement_dooms
from bomberman_rl.training.diagnostics import (
    BehaviorDiagnostics,
    MatchStats,
    SuicideModeTracker,
    policy_seat_death_counts,
    policy_seat_unforced_breakdown,
)
from bomberman_rl.training.network import ActorCriticNetwork
from bomberman_rl.training.vec_env import UPGRADE_POWERUPS, BombermanMatchEnv

HEURISTIC_SENTINEL: tuple[int, int] = (-1, -1)


def _stack_obs(obs_list: list[dict[str, np.ndarray]], key: str) -> np.ndarray:
    return np.stack([o[key] for o in obs_list], axis=0)


def _policy_actions(
    policy: ActorCriticNetwork,
    obs: list[dict[str, np.ndarray]],
    masks: list[dict[str, np.ndarray]],
    indices: list[int],
    deterministic: bool = False,
    deterministic_move: bool | None = None,
) -> np.ndarray:
    """One batched forward pass over the given match indices; returns int actions [len(indices), 2]."""
    sel_obs = [obs[i] for i in indices]
    sel_masks = [masks[i] for i in indices]
    actions, _, _, _ = policy.get_action(
        _stack_obs(sel_obs, "spatial"),
        _stack_obs(sel_obs, "scalars"),
        np.stack([m["move_mask"] for m in sel_masks], axis=0),
        np.stack([m["bomb_mask"] for m in sel_masks], axis=0),
        deterministic=deterministic,
        deterministic_move=deterministic_move,
        bits=_stack_obs(sel_obs, "critic"),
    )
    return actions.cpu().numpy()


def summarize_evaluation_metrics(
    stats: list[MatchStats],
    *,
    visited: list[set[tuple[int, int]]] | None = None,
    min_dist: np.ndarray | list[float] | None = None,
    never_safe_suicides: int = 0,
    reentry_suicides: int = 0,
    p0_tile_distances: list[int] | None = None,
    p0_kill_ops: int = 0,
    p0_kill_ops_taken: int = 0,
    heuristic_opponent: bool = False,
    include_p0_suicide_share: bool = False,
    alive_late: list[bool] | None = None,
    sudden_death_enabled: bool = False,
) -> dict[str, float]:
    """Aggregate completed match statistics into evaluation metrics.

    Pooled shares return ``0.0`` when their denominator is zero, and an empty ``stats`` list
    returns ``0.0`` for every metric.
    """
    if not stats:
        out = {
            "p0_win": 0.0,
            "p0_loss": 0.0,
            "draw": 0.0,
            "double_ko": 0.0,
            "double_ko_true_trade_rate": 0.0,
            "p0_costly_debuff_per_match": 0.0,
            "p0_win_by_tiebreak": 0.0,
            "p0_loss_by_tiebreak": 0.0,
            "both_alive_late": 0.0,
            "kill_rate": 0.0,
            "suicide_rate_any": 0.0,
            "timeout_rate": 0.0,
            "mean_ticks": 0.0,
            "mean_bricks": 0.0,
            "mean_tiles_visited_p0": 0.0,
            "mean_min_distance": 0.0,
            "own_bomb_escape_rate": 0.0,
            "move_reversal_rate": 0.0,
            "mean_bombs_placed": 0.0,
            "suicide_never_safe_per_bomb": 0.0,
            "suicide_reentry_per_bomb": 0.0,
            "pruned_decision_rate": 0.0,
            "doomed_decision_rate": 0.0,
            "unforced_death_rate": 0.0,
            "forced_death_rate": 0.0,
            "unforced_divergent_rate": 0.0,
            "unforced_fill_deaths": 0,
            "fill_death_rate": 0.0,
            "p0_win_by_fill": 0.0,
            "p0_loss_by_fill": 0.0,
            "p0_buff_pickup_share": 0.0,
            "p0_debuff_pickup_share": 0.0,
            "p0_kick_pickup_share": 0.0,
            "p0_powerup_burn_share": 0.0,
            "mean_tile_distance": 0.0,
            "close_share": 0.0,
            "kill_op_per_match": 0.0,
            "kill_op_taken": 0.0,
        }
        if include_p0_suicide_share:
            out["p0_suicide_share"] = 0.0
        return out

    n = float(len(stats))
    diagnostics = BehaviorDiagnostics()
    for m in stats:
        diagnostics.record_match(m)
    motor = diagnostics.compute_metrics(0)
    total_bombs = sum(m.p0_bombs_placed + m.p1_bombs_placed for m in stats)
    decisions = sum(m.p0_decisions + m.p1_decisions for m in stats)
    pruned = sum(m.p0_pruned_decisions + m.p1_pruned_decisions for m in stats)
    doomed = sum(m.p0_doomed_decisions + m.p1_doomed_decisions for m in stats)
    unforced_deaths, forced_deaths = policy_seat_death_counts(stats, heuristic_opponent)
    unforced_divergent, unforced_fill = policy_seat_unforced_breakdown(stats, heuristic_opponent)
    total_kick_spawned = sum(m.kick_spawned for m in stats)
    total_p0_kick = sum(m.p0_kick_collected for m in stats)
    total_powerups_spawned = sum(m.buffs_spawned + m.debuffs_spawned for m in stats)
    total_p0_burned = sum(m.p0_powerups_burned for m in stats)

    out = {
        "p0_win": sum(1 for m in stats if m.winner == 0) / n,
        "p0_loss": sum(1 for m in stats if m.winner == 1) / n,
        "draw": sum(1 for m in stats if m.winner is None) / n,
        "double_ko": float(motor["double_ko_rate"]),
        "double_ko_true_trade_rate": float(motor["double_ko_true_trade_rate"]),
        "p0_costly_debuff_per_match": sum(m.p0_costly_debuffs for m in stats) / n,
        "p0_win_by_tiebreak": sum(1 for m in stats if m.winner == 0 and m.tiebreak > 0) / n,
        "p0_loss_by_tiebreak": sum(1 for m in stats if m.winner == 1 and m.tiebreak > 0) / n,
        "both_alive_late": (
            sum(1 for flag in alive_late if flag) / n
            if sudden_death_enabled and alive_late is not None
            else 0.0
        ),
        "kill_rate": sum(1 for m in stats if m.p0_killed_by_opponent or m.p1_killed_by_opponent) / n,
        "suicide_rate_any": sum(1 for m in stats if m.p0_suicide or m.p1_suicide) / n,
        "timeout_rate": sum(1 for m in stats if m.timeout) / n,
        "mean_ticks": float(np.mean([m.ticks for m in stats])),
        "mean_bricks": float(np.mean([m.bricks_destroyed for m in stats])),
        "mean_tiles_visited_p0": float(np.mean([len(v) for v in visited])) if visited is not None else 0.0,
        "mean_min_distance": float(np.mean(min_dist)) if min_dist is not None else 0.0,
        "own_bomb_escape_rate": float(motor["own_bomb_escape_rate"]),
        "move_reversal_rate": float(motor["move_reversal_rate"]),
        "mean_bombs_placed": total_bombs / n,
        "suicide_never_safe_per_bomb": never_safe_suicides / total_bombs if total_bombs > 0 else 0.0,
        "suicide_reentry_per_bomb": reentry_suicides / total_bombs if total_bombs > 0 else 0.0,
        "pruned_decision_rate": pruned / decisions if decisions > 0 else 0.0,
        "doomed_decision_rate": doomed / decisions if decisions > 0 else 0.0,
        "unforced_death_rate": unforced_deaths / n,
        "forced_death_rate": forced_deaths / n,
        "unforced_divergent_rate": unforced_divergent / n,
        "unforced_fill_deaths": int(unforced_fill),
        "fill_death_rate": float(motor["fill_death_rate"]),
        "p0_win_by_fill": float(motor["p0_win_by_fill"]),
        "p0_loss_by_fill": float(motor["p0_loss_by_fill"]),
        "p0_buff_pickup_share": float(motor["buff_pickup_share"]),
        "p0_debuff_pickup_share": float(motor["debuff_pickup_share"]),
        "p0_kick_pickup_share": total_p0_kick / total_kick_spawned if total_kick_spawned > 0 else 0.0,
        "p0_powerup_burn_share": total_p0_burned / total_powerups_spawned if total_powerups_spawned > 0 else 0.0,
        "mean_tile_distance": float(np.mean(p0_tile_distances)) if p0_tile_distances else 0.0,
        "close_share": (
            float(sum(1 for d in p0_tile_distances if d <= 3) / len(p0_tile_distances))
            if p0_tile_distances
            else 0.0
        ),
        "kill_op_per_match": p0_kill_ops / n,
        "kill_op_taken": p0_kill_ops_taken / p0_kill_ops if p0_kill_ops > 0 else 0.0,
    }
    if include_p0_suicide_share:
        p0_suicides = sum(1 for m in stats if m.p0_suicide)
        all_suicides = p0_suicides + sum(1 for m in stats if m.p1_suicide)
        out["p0_suicide_share"] = p0_suicides / all_suicides if all_suicides > 0 else 0.0
    return out


def evaluate_policy(
    policy: ActorCriticNetwork,
    opponent: str | ActorCriticNetwork,
    num_matches: int,
    seed: int,
    max_episode_ticks: int = MAX_TICKS,
    device: str = "cpu",
    greedy: bool = False,
    greedy_move: bool = False,
    sudden_death_start: int | None = None,
    double_ko_tiebreak: bool = False,
    p0_boost: tuple[str, ...] = (),
    boost_tick: int = 0,
) -> dict[str, float]:
    """Play ``num_matches`` full matches with masks identical to training (escape guidance 0).

    ``opponent`` is ``"self"``, ``"heuristic"`` or a policy network. Player 0 is always ``policy``.
    With ``greedy`` every policy seat plays its argmax action instead of sampling. With ``greedy_move``
    every policy seat plays its argmax move and a sampled bomb action; the two options are exclusive.

    Returns rates and means over the matches: ``p0_win``, ``p0_loss``, ``draw``, ``kill_rate``
    (matches where a player died to the other's flames), ``suicide_rate_any``, ``timeout_rate``,
    ``mean_ticks``, ``mean_bricks`` (bricks destroyed by either player),
    ``mean_tiles_visited_p0`` (distinct tiles occupied by player 0) and ``mean_min_distance``
    (closest approach between the players, Euclidean, in tiles), ``own_bomb_escape_rate`` (one minus
    suicides per bomb placed, both seats pooled) and ``move_reversal_rate`` (share of chosen moves that
    reverse the previous chosen move). ``mean_bombs_placed`` is bombs placed per match (both seats
    pooled); ``suicide_never_safe_per_bomb`` and ``suicide_reentry_per_bomb`` split the suicides per
    bomb placed by whether the suicide victim had stood on a blast-free tile since its latest own
    placement ("reentry") or never had ("never_safe"); they sum to ``1 - own_bomb_escape_rate`` and are
    0.0 when no bomb was placed. In ``"self"`` mode ``p0_suicide_share`` is player 0's share of
    all suicides (0.0 when there are none). ``pruned_decision_rate`` is the share of policy-seat decisions
    at which commitment-safe pruning removed at least one action, and ``doomed_decision_rate`` the share
    at which every legal action was fatal and the masks were left unchanged (both 0.0 without decisions).
    ``unforced_death_rate`` and ``forced_death_rate`` are policy-seat deaths per match (both seats against a
    policy, player 0 alone against the heuristic). A death is unforced when the seat's latest non-doomed
    decision was already fatal against an inert opponent (an engine rollout decides), that is, when the
    action filter kept an action that could not be survived; it is forced otherwise, when the opponent's
    bombs or kicks decided it. ``unforced_death_rate`` is the filter-integrity metric.

    ``sudden_death_start`` is the tick of the first fill event of every match (``None`` = no sudden death;
    with it set the last fill comes before the tick limit, so no match times out). ``fill_death_rate`` is
    the share of matches in which a player died to the fill, ``p0_win_by_fill`` the share player 0 won
    because player 1 died to it and ``p0_loss_by_fill`` the share player 0 lost by dying to it.

    ``p0_boost`` is a tuple of upgrade names (``UPGRADE_POWERUPS``) given to player 0 once per match, at the
    first decision whose tick is at least ``boost_tick`` and at which player 0 is alive; the observations
    and masks of both seats at that decision already reflect it. With a non-empty ``p0_boost`` the result also
    holds ``boost_applied_rate``, the share of matches in which the boost was applied; an empty ``p0_boost``
    changes nothing.
    """
    if num_matches <= 0:
        raise ValueError("num_matches must be positive")
    if greedy and greedy_move:
        raise ValueError("greedy and greedy_move are mutually exclusive")
    if isinstance(opponent, str) and opponent not in ("self", "heuristic"):
        raise ValueError(f"opponent must be 'self', 'heuristic' or a policy, got {opponent!r}")
    p0_boost = tuple(p0_boost)
    unknown = [name for name in p0_boost if name not in UPGRADE_POWERUPS]
    if unknown:
        raise ValueError(f"unknown upgrade(s) {unknown}; expected names from {sorted(UPGRADE_POWERUPS)}")
    if boost_tick < 0:
        raise ValueError(f"boost_tick must be >= 0, got {boost_tick}")
    boost_enabled = bool(p0_boost)
    boosted = [False] * num_matches

    heuristic_opponent = isinstance(opponent, str) and opponent == "heuristic"
    opponent_policy: ActorCriticNetwork | None = (
        None if heuristic_opponent else (policy if isinstance(opponent, str) else opponent)
    )
    opponent_mix = (0.0, 0.0, 1.0) if heuristic_opponent else (1.0, 0.0, 0.0)

    policy_dev = torch.device(device)
    was_training = (policy.training, opponent_policy.training if opponent_policy is not None else False)
    policy.to(policy_dev).eval()
    if opponent_policy is not None:
        opponent_policy.to(policy_dev).eval()

    envs = [
        BombermanMatchEnv(
            seed=seed + i,
            escape_guidance_prob=0.0,
            max_episode_ticks=max_episode_ticks,
            opponent_mix=opponent_mix,
            audit_deaths=True,
            sudden_death_start=sudden_death_start,
            double_ko_tiebreak=double_ko_tiebreak,
        )
        for i in range(num_matches)
    ]
    obs_0: list[Any] = [None] * num_matches
    obs_1: list[Any] = [None] * num_matches
    mask_0: list[Any] = [None] * num_matches
    mask_1: list[Any] = [None] * num_matches
    visited: list[set[tuple[int, int]]] = [set() for _ in range(num_matches)]
    min_dist = np.full(num_matches, np.inf, dtype=np.float64)
    results: list[MatchStats | None] = [None] * num_matches
    trackers = [SuicideModeTracker() for _ in range(num_matches)]
    seen_bomb_ids: list[set[int]] = [set() for _ in range(num_matches)]
    late_tick = None if sudden_death_start is None else sudden_death_start + FILL_LAST_OFFSET - 60
    alive_late = [False] * num_matches
    never_safe_suicides = 0
    reentry_suicides = 0
    p0_tile_distances: list[int] = []
    p0_kill_ops = 0
    p0_kill_ops_taken = 0

    def observe(i: int, state: Any) -> None:
        p0, p1 = state.players
        visited[i].add(p0.tile)
        min_dist[i] = min(min_dist[i], float(np.hypot(p0.r - p1.r, p0.c - p1.c)))
        if late_tick is not None and state.tick == late_tick and p0.alive and p1.alive:
            alive_late[i] = True
        for bomb in state.bombs:
            if bomb.id not in seen_bomb_ids[i]:
                seen_bomb_ids[i].add(bomb.id)
                trackers[i].on_placement(bomb.owner_id)
        trackers[i].observe(state, compute_danger_map(state))

    for i, env in enumerate(envs):
        obs_0[i], mask_0[i], obs_1[i], mask_1[i], _ = env.reset(seed=seed + i)
        observe(i, env.env.state)

    cuda_devices = [policy_dev] if policy_dev.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=cuda_devices), torch.no_grad():
            torch.manual_seed(seed)
            for _ in range(max_episode_ticks + 1):
                active = [i for i in range(num_matches) if results[i] is None]
                if not active:
                    break

                if boost_enabled:
                    for i in active:
                        env = envs[i]
                        state = env.env.state
                        if not boosted[i] and state.tick >= boost_tick and state.players[0].alive:
                            boosted[i] = True
                            obs_0[i], mask_0[i], obs_1[i], mask_1[i] = env.apply_upgrades(0, p0_boost)

                move_greedy = True if greedy_move else None
                acts_0 = _policy_actions(policy, obs_0, mask_0, active, greedy, move_greedy)
                if opponent_policy is not None:
                    acts_1: np.ndarray | None = _policy_actions(
                        opponent_policy, obs_1, mask_1, active, greedy, move_greedy
                    )
                else:
                    acts_1 = None

                for pos, i in enumerate(active):
                    a0 = (int(acts_0[pos, 0]), int(acts_0[pos, 1]))
                    a1 = HEURISTIC_SENTINEL if acts_1 is None else (int(acts_1[pos, 0]), int(acts_1[pos, 1]))
                    env = envs[i]

                    # C8: P0 combat decision tracking
                    p0 = env.env.state.players[0]
                    p1 = env.env.state.players[1]
                    dist = abs(p0.tile[0] - p1.tile[0]) + abs(p0.tile[1] - p1.tile[1])
                    p0_tile_distances.append(dist)
                    if placement_dooms(env.env.state, 0, env.action_filter, env.decision_interval, mask_0[i]):
                        p0_kill_ops += 1
                        if a0[1] == int(BombAction.PLACE_BOMB):
                            p0_kill_ops_taken += 1

                    o0, _, terminated, truncated, info, m0, o1, m1 = env.step(a0, a1)
                    for frame in info["frames"]:
                        observe(i, frame[0])
                    if terminated or truncated:
                        results[i] = info["match_stats"]
                        observe(i, info["final_state"])
                        for seat, suicide in enumerate((results[i].p0_suicide, results[i].p1_suicide)):
                            if suicide:
                                if trackers[i].mode(seat) == "reentry":
                                    reentry_suicides += 1
                                else:
                                    never_safe_suicides += 1
                    else:
                        obs_0[i], mask_0[i], obs_1[i], mask_1[i] = o0, m0, o1, m1
                        observe(i, env.env.state)
    finally:
        policy.train(was_training[0])
        if opponent_policy is not None and opponent_policy is not policy:
            opponent_policy.train(was_training[1])

    stats = [r for r in results if r is not None]
    out = summarize_evaluation_metrics(
        stats,
        visited=visited,
        min_dist=min_dist,
        never_safe_suicides=never_safe_suicides,
        reentry_suicides=reentry_suicides,
        p0_tile_distances=p0_tile_distances,
        p0_kill_ops=p0_kill_ops,
        p0_kill_ops_taken=p0_kill_ops_taken,
        heuristic_opponent=heuristic_opponent,
        include_p0_suicide_share=isinstance(opponent, str) and opponent == "self",
        alive_late=alive_late,
        sudden_death_enabled=sudden_death_start is not None,
    )
    if boost_enabled:
        out["boost_applied_rate"] = sum(boosted) / num_matches
    return out
