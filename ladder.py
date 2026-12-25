#!/usr/bin/env python3
"""Fixed strength ladder for 1v1 Bomberman.

Plays a subject (checkpoint or scripted bot) against ``rule_bot``, ``random``, ``heuristic``,
and any number of additional checkpoints with seats swapped, printing a summary table and
optionally writing the full results to JSON.

Examples:
    python ladder.py --checkpoint checkpoints/checkpoint_gen_1154.pt --seeds 256 --json-out ladder.json
    python ladder.py --checkpoint latest --opponent-checkpoints checkpoints/checkpoint_gen_0500.pt --seeds 64
"""

from __future__ import annotations
import argparse
import json
import sys
import time
from typing import Any

from bomberman_rl.engine.config import MAX_TICKS, SUDDEN_DEATH_START_TICK
from bomberman_rl.training.evaluation import SCRIPTED_PLAYERS, evaluate_swapped_matchup
from bomberman_rl.training.network import ActorCriticNetwork
from evaluate import load_policy, resolve_checkpoint

DEFAULT_LADDER_OPPONENTS: tuple[str, ...] = ("rule_bot", "random", "heuristic")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a checkpoint against rule_bot, random, heuristic and optional checkpoints (seats swapped)."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="latest",
        help="Subject checkpoint path, 'latest', or a scripted bot ('rule_bot', 'random', 'heuristic') (default: latest)",
    )
    parser.add_argument(
        "--opponent-checkpoints",
        nargs="*",
        default=[],
        help="Additional checkpoint paths to evaluate against after rule_bot, random, heuristic",
    )
    parser.add_argument(
        "--opponents",
        nargs="+",
        default=None,
        help="Explicit opponent list overriding the default (rule_bot, random, heuristic + --opponent-checkpoints)",
    )
    parser.add_argument(
        "--seeds",
        "--matches",
        dest="seeds",
        type=int,
        default=64,
        help="Number of seeds per opponent (each played in both seats = 2 * seeds matches) (default: 64)",
    )
    parser.add_argument("--seed", type=int, default=0, help="Starting seed (default: 0)")
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="./checkpoints",
        help="Directory searched for 'latest' (default: ./checkpoints)",
    )
    parser.add_argument(
        "--max-ticks",
        type=int,
        default=None,
        help="Episode tick limit (default: engine MAX_TICKS)",
    )
    parser.add_argument("--device", type=str, default="cpu", help="Compute device (default: cpu)")
    parser.add_argument(
        "--sudden-death-start",
        type=int,
        default=SUDDEN_DEATH_START_TICK,
        help=f"Tick of first sudden-death fill; -1 disables (default: {SUDDEN_DEATH_START_TICK})",
    )
    parser.add_argument(
        "--double-ko-tiebreak",
        choices=("on", "off"),
        default="on",
        help="Resolve same-tick double eliminations by self-elimination then upgrade level (default: on)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Lockstep batch size per seat leg (default: 32)",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Path to write ladder results as JSON",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--greedy", action="store_true", help="Argmax actions for neural policies")
    mode.add_argument("--greedy-move", action="store_true", help="Argmax move, sampled bomb for neural policies")
    return parser.parse_args(argv)


def _resolve_player(spec: str, checkpoint_dir: str, device: str) -> tuple[str | ActorCriticNetwork, str]:
    if spec in SCRIPTED_PLAYERS:
        return spec, spec
    path = resolve_checkpoint(spec, checkpoint_dir)
    return load_policy(path, device), path


def format_ladder_table(rows: list[dict[str, Any]]) -> str:
    header = (
        f"{'Opponent':<32}  {'Win':>6}  {'Loss':>6}  {'Draw':>6}  "
        f"{'Margin':>8}  {'SE':>6}  {'PreSD':>6}  "
        f"{'Items(S/O)':>11}  {'Bombs(S/O)':>11}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in rows:
        opp_name = r["opponent"]
        if len(opp_name) > 32:
            opp_name = "..." + opp_name[-29:]
        items_str = f"{r['subject_items_per_match']:.2f}/{r['opponent_items_per_match']:.2f}"
        bombs_str = f"{r['subject_bombs_per_match']:.1f}/{r['opponent_bombs_per_match']:.1f}"
        lines.append(
            f"{opp_name:<32}  {r['win']:6.3f}  {r['loss']:6.3f}  {r['draw']:6.3f}  "
            f"{r['margin']:+8.3f}  {r['margin_se']:6.3f}  {r['before_sudden_death']:6.3f}  "
            f"{items_str:>11}  {bombs_str:>11}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        subject, subject_label = _resolve_player(args.checkpoint, args.checkpoint_dir, args.device)
        opponent_specs = (
            list(args.opponents)
            if args.opponents is not None
            else list(DEFAULT_LADDER_OPPONENTS) + list(args.opponent_checkpoints)
        )
        opponents = [_resolve_player(spec, args.checkpoint_dir, args.device) for spec in opponent_specs]
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    sudden_death_start = None if args.sudden_death_start < 0 else args.sudden_death_start
    double_ko_tiebreak = args.double_ko_tiebreak == "on"
    max_ticks = MAX_TICKS if args.max_ticks is None else args.max_ticks

    print(f"Subject: {subject_label}")
    print(f"Seeds:   {args.seeds} ({args.seeds * 2} matches per opponent, seats swapped, starting seed {args.seed})")
    print(f"Sudden death: {'off' if sudden_death_start is None else f'from tick {sudden_death_start}'}")

    rows: list[dict[str, Any]] = []
    for opp_player, opp_label in opponents:
        t0 = time.perf_counter()
        res = evaluate_swapped_matchup(
            subject,
            opp_player,
            num_seeds=args.seeds,
            seed=args.seed,
            max_episode_ticks=max_ticks,
            device=args.device,
            greedy=args.greedy,
            greedy_move=args.greedy_move,
            sudden_death_start=sudden_death_start,
            double_ko_tiebreak=double_ko_tiebreak,
            batch_size=args.batch_size,
        )
        elapsed = time.perf_counter() - t0
        row = {
            "opponent": opp_label,
            "seeds": int(args.seeds),
            "matches": int(args.seeds * 2),
            "win": float(res["win"]),
            "loss": float(res["loss"]),
            "draw": float(res["draw"]),
            "margin": float(res["margin"]),
            "margin_se": float(res["margin_se"]),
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
        rows.append(row)

    print(format_ladder_table(rows))

    if args.json_out is not None:
        payload = {
            "subject": subject_label,
            "args": vars(args),
            "results": rows,
        }
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
