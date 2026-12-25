"""Unbiased policy evaluation: full matches under training-identical action masks.

Matches are advanced in lockstep so that each decision step (``decision_interval`` physics ticks)
costs one batched forward pass per seat, regardless of the number of matches. Actions are sampled
from the policy distributions (no exploration bonus, escape guidance disabled) using a private torch
generator state that is restored afterwards, or taken as the argmax when ``greedy`` is set. With
``greedy_move`` only the move head is argmax: the bomb head is still sampled, so rare placements
still occur.
"""

from __future__ import annotations
import random
import time
from typing import Any, Sequence
import numpy as np
import torch

from bomberman_rl.engine.config import FILL_LAST_OFFSET, MAX_TICKS, SUDDEN_DEATH_START_TICK, BombAction
from bomberman_rl.rl.observation import compute_danger_map
from bomberman_rl.rl.rule_bot import MaskedRandomBot, RuleBot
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
SCRIPTED_PLAYERS: frozenset[str] = frozenset({"heuristic", "rule_bot", "random"})


def compute_paired_margin_se(seed_margins: Sequence[float] | np.ndarray) -> tuple[float, float]:
    """Return ``(mean_margin, standard_error)`` computed over per-seed margins (ddof=1 when n > 1)."""
    arr = np.asarray(seed_margins, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    mean = float(arr.mean())
    if arr.size <= 1:
        return mean, 0.0
    se = float(arr.std(ddof=1) / np.sqrt(arr.size))
    return mean, se


def _mirror_match_stats(m: MatchStats) -> MatchStats:
    """Return a copy of ``MatchStats`` with seat 0 and seat 1 fields swapped."""
    winner = 1 if m.winner == 0 else (0 if m.winner == 1 else None)
    return MatchStats(
        winner=winner,
        draw=m.draw,
        p0_suicide=m.p1_suicide,
        p1_suicide=m.p0_suicide,
        p0_killed_by_opponent=m.p1_killed_by_opponent,
        p1_killed_by_opponent=m.p0_killed_by_opponent,
        timeout=m.timeout,
        ticks=m.ticks,
        bricks_destroyed=m.bricks_destroyed,
        p0_buffs_collected=m.p1_buffs_collected,
        p0_debuffs_collected=m.p1_debuffs_collected,
        p1_buffs_collected=m.p0_buffs_collected,
        p1_debuffs_collected=m.p0_debuffs_collected,
        debuffs_spawned=m.debuffs_spawned,
        debuffs_avoided=max(0, m.debuffs_spawned - m.p1_debuffs_collected),
        kicks_executed=m.kicks_executed,
        chain_detonations=m.chain_detonations,
        p0_bombs_placed=m.p1_bombs_placed,
        p1_bombs_placed=m.p0_bombs_placed,
        p0_moves=m.p1_moves,
        p0_reversals=m.p1_reversals,
        p1_moves=m.p0_moves,
        p1_reversals=m.p0_reversals,
        p0_decisions=m.p1_decisions,
        p1_decisions=m.p0_decisions,
        p0_pruned_decisions=m.p1_pruned_decisions,
        p1_pruned_decisions=m.p0_pruned_decisions,
        p0_doomed_decisions=m.p1_doomed_decisions,
        p1_doomed_decisions=m.p0_doomed_decisions,
        p0_died=m.p1_died,
        p1_died=m.p0_died,
        p0_unforced_death=m.p1_unforced_death,
        p1_unforced_death=m.p0_unforced_death,
        p0_unforced_divergent=m.p1_unforced_divergent,
        p1_unforced_divergent=m.p0_unforced_divergent,
        p0_fill_death=m.p1_fill_death,
        p1_fill_death=m.p0_fill_death,
        both_alive_late=m.both_alive_late,
        double_ko=m.double_ko,
        tiebreak=m.tiebreak,
        buffs_spawned=m.buffs_spawned,
        kick_spawned=m.kick_spawned,
        p0_kick_collected=m.p1_kick_collected,
        p1_kick_collected=m.p0_kick_collected,
        p0_powerups_burned=m.p1_powerups_burned,
        p1_powerups_burned=m.p0_powerups_burned,
        double_ko_true_trade=m.double_ko_true_trade,
        p0_costly_debuffs=m.p1_costly_debuffs,
        p1_costly_debuffs=m.p0_costly_debuffs,
        p0_stat_gain=m.p1_stat_gain,
        p1_stat_gain=m.p0_stat_gain,
        heuristic_opponent=m.heuristic_opponent,
    )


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
    swap_seats: bool = False,
    batch_size: int | None = None,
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
    if isinstance(opponent, str) and opponent not in ("self", "heuristic", "rule_bot", "random"):
        raise ValueError(
            f"opponent must be 'self', 'heuristic', 'rule_bot', 'random' or a policy, got {opponent!r}"
        )
    p0_boost = tuple(p0_boost)
    unknown = [name for name in p0_boost if name not in UPGRADE_POWERUPS]
    if unknown:
        raise ValueError(f"unknown upgrade(s) {unknown}; expected names from {sorted(UPGRADE_POWERUPS)}")
    if boost_tick < 0:
        raise ValueError(f"boost_tick must be >= 0, got {boost_tick}")
    if swap_seats:
        opp_player: str | ActorCriticNetwork = policy if (isinstance(opponent, str) and opponent == "self") else opponent
        return evaluate_swapped_matchup(
            policy,
            opp_player,
            num_seeds=num_matches,
            seed=seed,
            max_episode_ticks=max_episode_ticks,
            device=device,
            greedy=greedy,
            greedy_move=greedy_move,
            sudden_death_start=sudden_death_start,
            double_ko_tiebreak=double_ko_tiebreak,
            subject_boost=p0_boost,
            boost_tick=boost_tick,
            batch_size=batch_size,
        )

    boost_enabled = bool(p0_boost)
    boosted = [False] * num_matches

    heuristic_opponent = isinstance(opponent, str) and opponent == "heuristic"
    rule_bot_opponent = isinstance(opponent, str) and opponent == "rule_bot"
    random_opponent = isinstance(opponent, str) and opponent == "random"
    opponent_policy: ActorCriticNetwork | None = (
        None
        if (heuristic_opponent or rule_bot_opponent or random_opponent)
        else (policy if isinstance(opponent, str) else opponent)
    )
    opponent_mix = (0.0, 0.0, 1.0) if heuristic_opponent else (1.0, 0.0, 0.0)
    rule_bots = (
        [RuleBot(rng=np.random.default_rng(np.random.SeedSequence([seed + i, 1]))) for i in range(num_matches)]
        if rule_bot_opponent
        else None
    )
    random_bots = (
        [MaskedRandomBot(rng=np.random.default_rng(np.random.SeedSequence([seed + i, 1]))) for i in range(num_matches)]
        if random_opponent
        else None
    )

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
                    env = envs[i]
                    if acts_1 is not None:
                        a1 = (int(acts_1[pos, 0]), int(acts_1[pos, 1]))
                    elif rule_bots is not None:
                        a1 = rule_bots[i].act(
                            env.env.state,
                            1,
                            mask_1[i],
                            danger=env._danger,
                            action_filter=env.action_filter,
                            decision_interval=env.decision_interval,
                            opp_is_doomed=env._doomed[0],
                        )
                    elif random_bots is not None:
                        a1 = random_bots[i].act(env.env.state, 1, mask_1[i])
                    else:
                        a1 = HEURISTIC_SENTINEL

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


def _validate_player_spec(player: str | ActorCriticNetwork) -> None:
    if isinstance(player, str) and player not in SCRIPTED_PLAYERS:
        raise ValueError(f"player must be one of {sorted(SCRIPTED_PLAYERS)} or an ActorCriticNetwork, got {player!r}")


def _run_seat_leg(
    player_0: str | ActorCriticNetwork,
    player_1: str | ActorCriticNetwork,
    seeds: Sequence[int],
    *,
    max_episode_ticks: int = MAX_TICKS,
    device: str = "cpu",
    greedy: bool = False,
    greedy_move: bool = False,
    sudden_death_start: int | None = None,
    double_ko_tiebreak: bool = False,
    boost_seat: int | None = None,
    boost_upgrades: tuple[str, ...] = (),
    boost_tick: int = 0,
    batch_size: int = 32,
    audit_deaths: bool = False,
    torch_seed: int = 0,
) -> list[MatchStats]:
    """Run one leg of matches with ``player_0`` in seat 0 and ``player_1`` in seat 1 across ``seeds``."""
    _validate_player_spec(player_0)
    _validate_player_spec(player_1)
    n = len(seeds)
    if n == 0:
        return []

    net_0 = player_0 if isinstance(player_0, ActorCriticNetwork) else None
    net_1 = player_1 if isinstance(player_1, ActorCriticNetwork) else None
    dev = torch.device(device)
    was_train_0 = net_0.training if net_0 is not None else False
    was_train_1 = net_1.training if net_1 is not None else False
    if net_0 is not None:
        net_0.to(dev).eval()
    if net_1 is not None and net_1 is not net_0:
        net_1.to(dev).eval()

    seat0_heuristic = isinstance(player_0, str) and player_0 == "heuristic"
    seat1_heuristic = isinstance(player_1, str) and player_1 == "heuristic"
    opponent_mix = (0.0, 0.0, 1.0, 0.0) if seat1_heuristic else (1.0, 0.0, 0.0, 0.0)
    move_greedy = True if greedy_move else None
    chunk = max(1, int(batch_size))
    all_stats: list[MatchStats] = []

    cuda_devices = [dev] if dev.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=cuda_devices), torch.no_grad():
            torch.manual_seed(torch_seed)
            for start in range(0, n, chunk):
                chunk_seeds = list(seeds[start : start + chunk])
                m = len(chunk_seeds)
                envs = [
                    BombermanMatchEnv(
                        seed=s,
                        escape_guidance_prob=0.0,
                        max_episode_ticks=max_episode_ticks,
                        opponent_mix=opponent_mix,
                        audit_deaths=audit_deaths,
                        sudden_death_start=sudden_death_start,
                        double_ko_tiebreak=double_ko_tiebreak,
                        seat0_heuristic=seat0_heuristic,
                    )
                    for s in chunk_seeds
                ]
                bots_0: list[Any] | None = None
                bots_1: list[Any] | None = None
                if player_0 == "rule_bot":
                    bots_0 = [RuleBot(rng=np.random.default_rng(np.random.SeedSequence([s, 0]))) for s in chunk_seeds]
                elif player_0 == "random":
                    bots_0 = [MaskedRandomBot(rng=np.random.default_rng(np.random.SeedSequence([s, 0]))) for s in chunk_seeds]
                if player_1 == "rule_bot":
                    bots_1 = [RuleBot(rng=np.random.default_rng(np.random.SeedSequence([s, 1]))) for s in chunk_seeds]
                elif player_1 == "random":
                    bots_1 = [MaskedRandomBot(rng=np.random.default_rng(np.random.SeedSequence([s, 1]))) for s in chunk_seeds]

                obs_0: list[Any] = [None] * m
                obs_1: list[Any] = [None] * m
                mask_0: list[Any] = [None] * m
                mask_1: list[Any] = [None] * m
                done_stats: list[MatchStats | None] = [None] * m
                boosted = [False] * m

                for i, (env, s) in enumerate(zip(envs, chunk_seeds)):
                    o0, m0, o1, m1, _ = env.reset(seed=s)
                    obs_0[i] = {k: v.copy() for k, v in o0.items()}
                    obs_1[i] = {k: v.copy() for k, v in o1.items()}
                    mask_0[i] = m0
                    mask_1[i] = m1

                for _ in range(max_episode_ticks + 1):
                    active = [i for i in range(m) if done_stats[i] is None]
                    if not active:
                        break

                    if boost_upgrades and boost_seat is not None:
                        for i in active:
                            env = envs[i]
                            st = env.env.state
                            if not boosted[i] and st.tick >= boost_tick and st.players[boost_seat].alive:
                                boosted[i] = True
                                o0, m0, o1, m1 = env.apply_upgrades(boost_seat, boost_upgrades)
                                obs_0[i] = {k: v.copy() for k, v in o0.items()}
                                obs_1[i] = {k: v.copy() for k, v in o1.items()}
                                mask_0[i] = m0
                                mask_1[i] = m1

                    acts_0_net = (
                        _policy_actions(net_0, obs_0, mask_0, active, greedy, move_greedy)
                        if net_0 is not None
                        else None
                    )
                    acts_1_net = (
                        _policy_actions(net_1, obs_1, mask_1, active, greedy, move_greedy)
                        if net_1 is not None
                        else None
                    )

                    for pos, i in enumerate(active):
                        env = envs[i]
                        if acts_0_net is not None:
                            a0 = (int(acts_0_net[pos, 0]), int(acts_0_net[pos, 1]))
                        elif bots_0 is not None:
                            if isinstance(bots_0[i], RuleBot):
                                a0 = bots_0[i].act(
                                    env.env.state,
                                    0,
                                    mask_0[i],
                                    danger=env._danger,
                                    action_filter=env.action_filter,
                                    decision_interval=env.decision_interval,
                                    opp_is_doomed=env._doomed[1],
                                )
                            else:
                                a0 = bots_0[i].act(env.env.state, 0, mask_0[i])
                        else:
                            a0 = HEURISTIC_SENTINEL

                        if acts_1_net is not None:
                            a1 = (int(acts_1_net[pos, 0]), int(acts_1_net[pos, 1]))
                        elif bots_1 is not None:
                            if isinstance(bots_1[i], RuleBot):
                                a1 = bots_1[i].act(
                                    env.env.state,
                                    1,
                                    mask_1[i],
                                    danger=env._danger,
                                    action_filter=env.action_filter,
                                    decision_interval=env.decision_interval,
                                    opp_is_doomed=env._doomed[0],
                                )
                            else:
                                a1 = bots_1[i].act(env.env.state, 1, mask_1[i])
                        else:
                            a1 = HEURISTIC_SENTINEL

                        o0, _, term, trunc, info, m0, o1, m1 = env.step(a0, a1)
                        if term or trunc:
                            done_stats[i] = info["match_stats"]
                        else:
                            obs_0[i] = {k: v.copy() for k, v in o0.items()}
                            obs_1[i] = {k: v.copy() for k, v in o1.items()}
                            mask_0[i] = m0
                            mask_1[i] = m1

                all_stats.extend(s for s in done_stats if s is not None)
    finally:
        if net_0 is not None:
            net_0.train(was_train_0)
        if net_1 is not None and net_1 is not net_0:
            net_1.train(was_train_1)

    return all_stats


def evaluate_swapped_matchup(
    subject: str | ActorCriticNetwork,
    opponent: str | ActorCriticNetwork,
    num_seeds: int,
    seed: int = 0,
    *,
    max_episode_ticks: int = MAX_TICKS,
    device: str = "cpu",
    greedy: bool = False,
    greedy_move: bool = False,
    sudden_death_start: int | None = None,
    double_ko_tiebreak: bool = False,
    subject_boost: tuple[str, ...] = (),
    boost_tick: int = 0,
    batch_size: int | None = None,
) -> dict[str, float]:
    """Play ``num_seeds`` seeds once in each seat (``2 * num_seeds`` matches) and report paired margin and SE.

    ``subject`` and ``opponent`` may each be an ``ActorCriticNetwork`` or one of
    ``"rule_bot"``, ``"random"``, ``"heuristic"``.
    """
    if num_seeds <= 0:
        raise ValueError("num_seeds must be positive")
    if greedy and greedy_move:
        raise ValueError("greedy and greedy_move are mutually exclusive")
    _validate_player_spec(subject)
    _validate_player_spec(opponent)

    seeds = [seed + i for i in range(num_seeds)]
    effective_batch = 32 if batch_size is None else max(1, int(batch_size))

    # Leg 0: subject in seat 0, opponent in seat 1
    leg0 = _run_seat_leg(
        subject,
        opponent,
        seeds,
        max_episode_ticks=max_episode_ticks,
        device=device,
        greedy=greedy,
        greedy_move=greedy_move,
        sudden_death_start=sudden_death_start,
        double_ko_tiebreak=double_ko_tiebreak,
        boost_seat=0 if subject_boost else None,
        boost_upgrades=subject_boost,
        boost_tick=boost_tick,
        batch_size=effective_batch,
        torch_seed=seed,
    )
    # Leg 1: opponent in seat 0, subject in seat 1 (same seeds)
    leg1 = _run_seat_leg(
        opponent,
        subject,
        seeds,
        max_episode_ticks=max_episode_ticks,
        device=device,
        greedy=greedy,
        greedy_move=greedy_move,
        sudden_death_start=sudden_death_start,
        double_ko_tiebreak=double_ko_tiebreak,
        boost_seat=1 if subject_boost else None,
        boost_upgrades=subject_boost,
        boost_tick=boost_tick,
        batch_size=effective_batch,
        torch_seed=seed + 1,
    )

    seed_margins: list[float] = []
    combined_stats: list[MatchStats] = []
    for s0, s1 in zip(leg0, leg1):
        r0 = 1.0 if s0.winner == 0 else (-1.0 if s0.winner == 1 else 0.0)
        r1 = 1.0 if s1.winner == 1 else (-1.0 if s1.winner == 0 else 0.0)
        seed_margins.append(0.5 * (r0 + r1))
        combined_stats.append(s0)
        combined_stats.append(_mirror_match_stats(s1))

    margin, margin_se = compute_paired_margin_se(seed_margins)
    total = float(len(combined_stats))
    wins = sum(1 for m in combined_stats if m.winner == 0)
    losses = sum(1 for m in combined_stats if m.winner == 1)
    draws = sum(1 for m in combined_stats if m.winner is None)

    before_sd = (
        sum(1 for m in combined_stats if m.ticks < sudden_death_start) / total
        if sudden_death_start is not None
        else 0.0
    )

    subj_buffs = sum(m.p0_buffs_collected for m in combined_stats) / total
    subj_debuffs = sum(m.p0_debuffs_collected for m in combined_stats) / total
    opp_buffs = sum(m.p1_buffs_collected for m in combined_stats) / total
    opp_debuffs = sum(m.p1_debuffs_collected for m in combined_stats) / total
    subj_bombs = sum(m.p0_bombs_placed for m in combined_stats) / total
    opp_bombs = sum(m.p1_bombs_placed for m in combined_stats) / total

    summary = summarize_evaluation_metrics(
        combined_stats,
        heuristic_opponent=(subject == "heuristic" or opponent == "heuristic"),
        sudden_death_enabled=sudden_death_start is not None,
    )
    summary.update(
        {
            "p0_win": wins / total,
            "p0_loss": losses / total,
            "draw": draws / total,
            "win": wins / total,
            "loss": losses / total,
            "wins": int(wins),
            "losses": int(losses),
            "draws": int(draws),
            "margin": margin,
            "margin_se": margin_se,
            "seeds": float(num_seeds),
            "total_matches": total,
            "before_sudden_death": before_sd,
            "subject_items_per_match": subj_buffs + subj_debuffs,
            "opponent_items_per_match": opp_buffs + opp_debuffs,
            "subject_buffs_per_match": subj_buffs,
            "subject_debuffs_per_match": subj_debuffs,
            "opponent_buffs_per_match": opp_buffs,
            "opponent_debuffs_per_match": opp_debuffs,
            "subject_bombs_per_match": subj_bombs,
            "opponent_bombs_per_match": opp_bombs,
        }
    )
    return summary


def run_ladder_evaluation(
    subject: str | ActorCriticNetwork,
    opponents: Sequence[tuple[str | ActorCriticNetwork, str]],
    *,
    num_seeds: int = 64,
    seed: int = 0,
    max_episode_ticks: int = MAX_TICKS,
    device: str = "cpu",
    greedy: bool = False,
    greedy_move: bool = False,
    sudden_death_start: int | None = SUDDEN_DEATH_START_TICK,
    double_ko_tiebreak: bool = True,
    batch_size: int = 32,
) -> list[dict[str, Any]]:
    """Run a fixed-seed swapped-seat ladder without perturbing global Python, NumPy, or PyTorch RNG state."""
    dev = torch.device(device)
    cuda_devices = [dev] if dev.type == "cuda" else []
    py_state = random.getstate()
    np_state = np.random.get_state()
    subj_was_training = subject.training if isinstance(subject, ActorCriticNetwork) else False

    rows: list[dict[str, Any]] = []
    try:
        with torch.random.fork_rng(devices=cuda_devices), torch.no_grad():
            for opp_player, opp_label in opponents:
                t0 = time.perf_counter()
                res = evaluate_swapped_matchup(
                    subject,
                    opp_player,
                    num_seeds=num_seeds,
                    seed=seed,
                    max_episode_ticks=max_episode_ticks,
                    device=device,
                    greedy=greedy,
                    greedy_move=greedy_move,
                    sudden_death_start=sudden_death_start,
                    double_ko_tiebreak=double_ko_tiebreak,
                    batch_size=batch_size,
                )
                elapsed = time.perf_counter() - t0
                rows.append(
                    {
                        "opponent": opp_label,
                        "seeds": int(num_seeds),
                        "matches": int(num_seeds * 2),
                        "wins": int(res["wins"]),
                        "losses": int(res["losses"]),
                        "draws": int(res["draws"]),
                        "win": float(res["win"]),
                        "loss": float(res["loss"]),
                        "draw": float(res["draw"]),
                        "margin": float(res["margin"]),
                        "margin_se": float(res["margin_se"]),
                        "standard_error": float(res["margin_se"]),
                        "before_sudden_death": float(res["before_sudden_death"]),
                        "subject_items_per_match": float(res["subject_items_per_match"]),
                        "opponent_items_per_match": float(res["opponent_items_per_match"]),
                        "subject_buffs_per_match": float(res["subject_buffs_per_match"]),
                        "subject_debuffs_per_match": float(res["subject_debuffs_per_match"]),
                        "opponent_buffs_per_match": float(res["opponent_buffs_per_match"]),
                        "opponent_debuffs_per_match": float(res["opponent_debuffs_per_match"]),
                        "subject_bombs_per_match": float(res["subject_bombs_per_match"]),
                        "opponent_bombs_per_match": float(res["opponent_bombs_per_match"]),
                        "mean_ticks": float(res["mean_ticks"]),
                        "seconds": float(elapsed),
                    }
                )
    finally:
        if isinstance(subject, ActorCriticNetwork):
            subject.train(subj_was_training)
        np.random.set_state(np_state)
        random.setstate(py_state)

    return rows
