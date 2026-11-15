"""Automated Emergent Behavior Audit & Telemetry Logging for 1v1 Bomberman.

Tracks win/loss/draw rates, self-inflicted suicide frequency, match durations,
brick destruction rates, power-up buffs vs debuffs ratios, kicks executed,
and recursive chain reaction detonations across training generations.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
import numpy as np

from bomberman_rl.engine.state import ELIMINATED_BY_FLAME


@dataclass
class MatchStats:
    """Individual match outcome telemetry for emergent behavior auditing."""
    winner: int | None = None
    draw: bool = False
    p0_suicide: bool = False
    p1_suicide: bool = False
    p0_killed_by_opponent: bool = False
    p1_killed_by_opponent: bool = False
    timeout: bool = False
    ticks: int = 0
    bricks_destroyed: int = 0
    p0_buffs_collected: int = 0
    p0_debuffs_collected: int = 0
    p1_buffs_collected: int = 0
    p1_debuffs_collected: int = 0
    debuffs_spawned: int = 0
    debuffs_avoided: int = 0
    kicks_executed: int = 0
    chain_detonations: int = 0
    p0_bombs_placed: int = 0
    p1_bombs_placed: int = 0
    p0_moves: int = 0
    p0_reversals: int = 0
    p1_moves: int = 0
    p1_reversals: int = 0
    p0_decisions: int = 0
    p1_decisions: int = 0
    p0_pruned_decisions: int = 0
    p1_pruned_decisions: int = 0
    p0_doomed_decisions: int = 0
    p1_doomed_decisions: int = 0
    p0_died: bool = False
    p1_died: bool = False
    p0_unforced_death: bool = False
    p1_unforced_death: bool = False
    p0_unforced_divergent: bool = False
    p1_unforced_divergent: bool = False
    p0_fill_death: bool = False
    p1_fill_death: bool = False
    both_alive_late: bool = False
    double_ko: bool = False
    tiebreak: int = 0
    buffs_spawned: int = 0
    kick_spawned: int = 0
    p0_kick_collected: int = 0
    p1_kick_collected: int = 0
    p0_powerups_burned: int = 0
    p1_powerups_burned: int = 0
    double_ko_true_trade: bool = False
    p0_costly_debuffs: int = 0
    p1_costly_debuffs: int = 0
    p0_stat_gain: float = 0.0
    p1_stat_gain: float = 0.0
    heuristic_opponent: bool = False

    @property
    def powerups_collected(self) -> int:
        """Total powerups (buffs and debuffs) collected by all players in the match."""
        return (
            self.p0_buffs_collected
            + self.p0_debuffs_collected
            + self.p1_buffs_collected
            + self.p1_debuffs_collected
        )


def is_true_trade(state: Any) -> bool:
    """True when both players are dead, each to flames carrying the opponent's owner bit and not its own.

    A fill death, a self-elimination and a flame whose mask carries both owner bits all disqualify the match.
    """
    p0, p1 = state.players
    if p0.alive or p1.alive:
        return False
    return (
        p0.eliminated_by == ELIMINATED_BY_FLAME
        and p1.eliminated_by == ELIMINATED_BY_FLAME
        and p0.elimination_mask == 0b10
        and p1.elimination_mask == 0b01
    )


def _iter_policy_seat_deaths(matches: list[MatchStats], heuristic_opponent: bool):
    """Yield ``(is_unforced, is_divergent, is_fill_death)`` for every dead policy seat in ``matches``."""
    for m in matches:
        seats = ((m.p0_died, m.p0_unforced_death, m.p0_unforced_divergent, m.p0_fill_death),) if heuristic_opponent else (
            (m.p0_died, m.p0_unforced_death, m.p0_unforced_divergent, m.p0_fill_death),
            (m.p1_died, m.p1_unforced_death, m.p1_unforced_divergent, m.p1_fill_death),
        )
        for died, is_unforced, is_divergent, is_fill in seats:
            if died:
                yield is_unforced, is_divergent, is_fill


def policy_seat_death_counts(matches: list[MatchStats], heuristic_opponent: bool) -> tuple[int, int]:
    """``(unforced, forced)`` policy-seat deaths over ``matches``.

    A death is unforced when the seat's latest non-doomed decision was fatal against an inert opponent
    (``p{i}_unforced_death``), forced otherwise. Both seats count unless the opponent is the heuristic,
    in which case only player 0 does.
    """
    unforced = forced = 0
    for is_unforced, _, _ in _iter_policy_seat_deaths(matches, heuristic_opponent):
        if is_unforced:
            unforced += 1
        else:
            forced += 1
    return unforced, forced


def policy_seat_unforced_breakdown(matches: list[MatchStats], heuristic_opponent: bool) -> tuple[int, int]:
    """``(unforced_divergent, unforced_fill)`` policy-seat counts over ``matches``."""
    divergent = fill = 0
    for is_unforced, is_divergent, is_fill in _iter_policy_seat_deaths(matches, heuristic_opponent):
        if is_unforced:
            if is_divergent:
                divergent += 1
            if is_fill:
                fill += 1
    return divergent, fill


class SuicideModeTracker:
    """Classifies a seat's suicide by whether it stood on a blast-free tile after its latest own placement.

    Each seat carries one flag: "has stood on a blast-free tile since the most recent own placement".
    A suicide with the flag set is a ``"reentry"`` (the seat reached safety and went back into danger);
    with the flag clear it is ``"never_safe"`` (the seat never left the blast of its own bomb).
    """

    def __init__(self) -> None:
        self._reached_safety = [True, True]

    def reset(self) -> None:
        """Start a new match: both seats count as having reached safety."""
        self._reached_safety[0] = self._reached_safety[1] = True

    def on_placement(self, seat: int) -> None:
        """Record that ``seat`` placed a bomb; it has not yet reached a blast-free tile."""
        self._reached_safety[seat] = False

    def observe(self, state: Any, danger_map: np.ndarray) -> None:
        """Mark every alive seat standing on a tile with no danger and no active flame as having reached safety."""
        for seat, player in enumerate(state.players):
            if not player.alive or self._reached_safety[seat]:
                continue
            r, c = player.tile
            if danger_map[r, c] == 0 and state.flame_timer[r, c] == 0:
                self._reached_safety[seat] = True

    def mode(self, seat: int) -> str:
        """``"reentry"`` when the seat has stood on a blast-free tile since its latest placement, else ``"never_safe"``."""
        return "reentry" if self._reached_safety[seat] else "never_safe"


def compute_interest_score(
    bricks_destroyed: int | float,
    powerups_collected: int | float,
    kicks_executed: int | float,
    match_duration_ticks: int | float,
) -> float:
    """Compute replay interest score.

    Formula:
        score = (bricks_destroyed * 2.0) + (powerups_collected * 5.0) + (kicks_executed * 10.0) + (match_duration_ticks * 0.01)
    """
    return float(
        (bricks_destroyed * 2.0)
        + (powerups_collected * 5.0)
        + (kicks_executed * 10.0)
        + (match_duration_ticks * 0.01)
    )


class BehaviorDiagnostics:
    """Aggregates and formats emergent behavior metrics across training generations."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Reset accumulated generation statistics."""
        self.matches: list[MatchStats] = []

    def record_match(self, stats: MatchStats) -> None:
        """Record statistics of a completed match."""
        self.matches.append(stats)

    @property
    def total_matches(self) -> int:
        return len(self.matches)

    def compute_metrics(self, generation: int = 0) -> dict[str, Any]:
        """Compute aggregated metrics for the current generation."""
        n = len(self.matches)
        if n == 0:
            return {
                "generation": generation,
                "matches": 0,
                "win_rate": 0.0,
                "loss_rate": 0.0,
                "draw_rate": 0.0,
                "suicide_rate": 0.0,
                "kill_rate": 0.0,
                "suicide_rate_any": 0.0,
                "timeout_rate": 0.0,
                "double_ko_rate": 0.0,
                "double_ko_true_trade_rate": 0.0,
                "tiebreak_rate": 0.0,
                "tiebreak_self_elim_rate": 0.0,
                "fill_death_rate": 0.0,
                "p0_win_by_fill": 0.0,
                "p0_loss_by_fill": 0.0,
                "avg_match_length": 0.0,
                "avg_bricks_destroyed": 0.0,
                "buffs_collected": 0,
                "debuffs_collected": 0,
                "debuffs_avoided": 0,
                "costly_debuffs": 0,
                "stat_gain_per_seat_match": 0.0,
                "buff_debuff_ratio": 0.0,
                "buff_pickup_share": 0.0,
                "debuff_pickup_share": 0.0,
                "avg_kicks": 0.0,
                "avg_chain_detonations": 0.0,
                "own_bomb_escape_rate": 0.0,
                "move_reversal_rate": 0.0,
                "both_alive_late": 0.0,
            }

        wins = sum(1 for m in self.matches if m.winner == 0)
        losses = sum(1 for m in self.matches if m.winner == 1)
        draws = sum(1 for m in self.matches if m.draw or m.winner is None)
        suicides = sum(1 for m in self.matches if m.p0_suicide)
        kills = sum(1 for m in self.matches if m.p0_killed_by_opponent or m.p1_killed_by_opponent)
        suicides_any = sum(1 for m in self.matches if m.p0_suicide or m.p1_suicide)
        timeouts = sum(1 for m in self.matches if m.timeout)
        # Count every double elimination (resolved or draw), preserving draw-and-not-timeout when double_ko is unset
        double_kos = sum(1 for m in self.matches if m.double_ko or (m.draw and not m.timeout))
        true_trades = sum(1 for m in self.matches if m.double_ko_true_trade)
        tiebreaks = sum(1 for m in self.matches if m.tiebreak > 0)
        tiebreak_self_elims = sum(1 for m in self.matches if m.tiebreak == 1)
        fill_deaths = sum(1 for m in self.matches if m.p0_fill_death or m.p1_fill_death)
        wins_by_fill = sum(1 for m in self.matches if m.winner == 0 and m.p1_fill_death)
        losses_by_fill = sum(1 for m in self.matches if m.winner == 1 and m.p0_fill_death)

        total_ticks = sum(m.ticks for m in self.matches)
        total_bricks = sum(m.bricks_destroyed for m in self.matches)
        total_buffs = sum(m.p0_buffs_collected for m in self.matches)
        total_debuffs = sum(m.p0_debuffs_collected for m in self.matches)
        total_costly_debuffs = sum(m.p0_costly_debuffs for m in self.matches)
        policy_seats = sum(1 if m.heuristic_opponent else 2 for m in self.matches)
        total_stat_gain = sum(m.p0_stat_gain + (0.0 if m.heuristic_opponent else m.p1_stat_gain) for m in self.matches)
        total_buffs_spawned = sum(m.buffs_spawned for m in self.matches)
        total_debuffs_spawned = sum(m.debuffs_spawned for m in self.matches)
        total_debuffs_avoided = sum(
            m.debuffs_avoided if m.debuffs_avoided > 0 else max(0, m.debuffs_spawned - m.p0_debuffs_collected)
            for m in self.matches
        )
        total_kicks = sum(m.kicks_executed for m in self.matches)
        total_chains = sum(m.chain_detonations for m in self.matches)
        total_bombs = sum(m.p0_bombs_placed + m.p1_bombs_placed for m in self.matches)
        total_self_kills = sum(int(m.p0_suicide) + int(m.p1_suicide) for m in self.matches)
        total_moves = sum(m.p0_moves + m.p1_moves for m in self.matches)
        total_reversals = sum(m.p0_reversals + m.p1_reversals for m in self.matches)

        # Ratio of buffs collected vs debuffs encountered/avoided
        buff_ratio = float(total_buffs) / max(1.0, float(total_debuffs))
        buff_pickup_share = total_buffs / total_buffs_spawned if total_buffs_spawned > 0 else 0.0
        debuff_pickup_share = total_debuffs / total_debuffs_spawned if total_debuffs_spawned > 0 else 0.0

        return {
            "generation": generation,
            "matches": n,
            "win_rate": wins / n,
            "loss_rate": losses / n,
            "draw_rate": draws / n,
            "suicide_rate": suicides / n,
            "kill_rate": kills / n,
            "suicide_rate_any": suicides_any / n,
            "timeout_rate": timeouts / n,
            "double_ko_rate": double_kos / n,
            "double_ko_true_trade_rate": true_trades / n,
            "tiebreak_rate": tiebreaks / n,
            "tiebreak_self_elim_rate": tiebreak_self_elims / n,
            "fill_death_rate": fill_deaths / n,
            "p0_win_by_fill": wins_by_fill / n,
            "p0_loss_by_fill": losses_by_fill / n,
            "avg_match_length": total_ticks / n,
            "avg_bricks_destroyed": total_bricks / n,
            "buffs_collected": total_buffs,
            "debuffs_collected": total_debuffs,
            "debuffs_avoided": total_debuffs_avoided,
            "costly_debuffs": total_costly_debuffs,
            "stat_gain_per_seat_match": total_stat_gain / policy_seats,
            "buff_debuff_ratio": buff_ratio,
            "buff_pickup_share": buff_pickup_share,
            "debuff_pickup_share": debuff_pickup_share,
            "avg_kicks": total_kicks / n,
            "avg_chain_detonations": total_chains / n,
            "own_bomb_escape_rate": 1.0 - total_self_kills / total_bombs if total_bombs > 0 else 0.0,
            "move_reversal_rate": total_reversals / total_moves if total_moves > 0 else 0.0,
            "both_alive_late": sum(1 for m in self.matches if m.both_alive_late) / n,
        }

    def format_table(self, generation: int = 0) -> str:
        """Format metrics into a clean terminal report table."""
        metrics = self.compute_metrics(generation)
        n = metrics["matches"]
        if n == 0:
            return f"Generation {generation:04d}: No matches completed."

        win_pct = metrics["win_rate"] * 100.0
        loss_pct = metrics["loss_rate"] * 100.0
        draw_pct = metrics["draw_rate"] * 100.0
        suicide_pct = metrics["suicide_rate"] * 100.0
        avg_len = metrics["avg_match_length"]
        avg_sec = avg_len * 0.05
        avg_bricks = metrics["avg_bricks_destroyed"]
        buffs = metrics["buffs_collected"]
        debuffs = metrics["debuffs_collected"]
        avoided = metrics["debuffs_avoided"]
        ratio = metrics["buff_debuff_ratio"]
        avg_kicks = metrics["avg_kicks"]
        avg_chains = metrics["avg_chain_detonations"]

        lines = [
            "=" * 72,
            f" Generation {generation:04d} Emergent Behavior Audit (Matches: {n})",
            "-" * 72,
            f" Win / Loss / Draw Rate:     {win_pct:5.1f}% / {loss_pct:5.1f}% / {draw_pct:5.1f}%",
            f" P0 Suicide Rate:            {suicide_pct:5.1f}%",
            f" Avg Match Duration:         {avg_len:5.1f} ticks ({avg_sec:4.1f}s)",
            f" Bricks Destroyed / Match:   {avg_bricks:5.1f}",
            f" Power-ups Buff/Debuff:      {ratio:5.2f}x ({buffs} buffs vs {debuffs} debuffs, {avoided} avoided)",
            f" Kicks Executed / Match:     {avg_kicks:5.2f}",
            f" Chain Detonations / Match:  {avg_chains:5.2f}",
            "=" * 72,
        ]
        return "\n".join(lines)


def critic_health_metrics(
    returns: np.ndarray | Any,
    values: np.ndarray | Any,
    dones: np.ndarray | Any,
    decisive_terminals: np.ndarray | Any,
    critic_bits: np.ndarray | Any,
    learning_mask: np.ndarray | Any,
    tail_min_samples: int = 20,
    tail_steps: int = 8,
) -> dict[str, Any]:
    """Compute per-generation critic health metrics over learning samples."""
    if hasattr(returns, "detach"):
        returns = returns.detach().cpu().numpy()
    else:
        returns = np.asarray(returns)

    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    else:
        values = np.asarray(values)

    if hasattr(dones, "detach"):
        dones = dones.detach().cpu().numpy()
    else:
        dones = np.asarray(dones, dtype=bool)

    if hasattr(decisive_terminals, "detach"):
        decisive_terminals = decisive_terminals.detach().cpu().numpy()
    else:
        decisive_terminals = np.asarray(decisive_terminals, dtype=bool)

    if hasattr(critic_bits, "detach"):
        critic_bits = critic_bits.detach().cpu().numpy()
    else:
        critic_bits = np.asarray(critic_bits)

    if hasattr(learning_mask, "detach"):
        learning_mask = learning_mask.detach().cpu().numpy()
    else:
        learning_mask = np.asarray(learning_mask, dtype=bool)

    terminal_events = int(np.count_nonzero(decisive_terminals & learning_mask))

    r_learn = returns[learning_mask]
    v_learn = values[learning_mask]
    if len(r_learn) >= 2:
        var_r = float(np.var(r_learn))
        if var_r > 1e-8:
            ev: float | None = float(1.0 - np.var(r_learn - v_learn) / var_r)
        else:
            ev = 0.0
    else:
        ev = None

    T, S = returns.shape[:2]
    tail_mask = np.zeros((T, S), dtype=bool)

    for s in range(S):
        for t in range(T):
            if not learning_mask[t, s]:
                continue
            in_tail = False
            for step_ahead in range(t, min(t + tail_steps, T)):
                if dones[step_ahead, s]:
                    if decisive_terminals[step_ahead, s]:
                        in_tail = True
                    break
            tail_mask[t, s] = in_tail

    tail_r = returns[tail_mask]
    tail_v = values[tail_mask]
    if len(tail_r) >= tail_min_samples:
        var_tail_r = float(np.var(tail_r))
        if var_tail_r > 1e-8:
            ev_tail: float | None = float(1.0 - np.var(tail_r - tail_v) / var_tail_r)
        else:
            ev_tail = 0.0
    else:
        ev_tail = None

    self_doomed = (critic_bits[..., 0] == 1.0) & learning_mask
    opp_doomed = (critic_bits[..., 1] == 1.0) & learning_mask
    doomed_solo = self_doomed & ~opp_doomed

    if np.count_nonzero(self_doomed) > 0:
        v_doomed_mean: float | None = float(np.mean(values[self_doomed]))
    else:
        v_doomed_mean = None

    if np.count_nonzero(doomed_solo) > 0:
        v_doomed_solo_mean: float | None = float(np.mean(values[doomed_solo]))
    else:
        v_doomed_solo_mean = None

    if np.count_nonzero(opp_doomed) > 0:
        v_opp_doomed_mean: float | None = float(np.mean(values[opp_doomed]))
    else:
        v_opp_doomed_mean = None

    return {
        "terminal_events": terminal_events,
        "explained_variance": ev,
        "ev_decisive_tail": ev_tail,
        "v_doomed_mean": v_doomed_mean,
        "v_doomed_solo_mean": v_doomed_solo_mean,
        "v_opp_doomed_mean": v_opp_doomed_mean,
    }

