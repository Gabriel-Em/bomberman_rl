#!/usr/bin/env python3
"""CLI for the item approach probe: how a policy's move toward an adjacent power-up depends on its type.

Examples:
    python probe_items.py --collect-with checkpoints/checkpoint_gen_1154.pt --matches 48 --seed 5000 \\
        --save-states /tmp/states.npz --json-out /tmp/probe.json
    python probe_items.py --states /tmp/states.npz --checkpoint checkpoints/checkpoint_gen_1099.pt
    python probe_items.py --states /tmp/states.npz --checkpoint checkpoints/checkpoint_gen_1154.pt \\
        --compare checkpoints/checkpoint_gen_1099.pt --json-out /tmp/compare.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

from bomberman_rl.engine.config import MAX_TICKS, SUDDEN_DEATH_START_TICK
from bomberman_rl.training.item_probe import (
    TYPE_NAMES,
    collect_item_records,
    load_records,
    paired_policy_difference,
    save_records,
    type_swap_probe,
)
from evaluate import load_policy, resolve_checkpoint


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure how a policy's move onto an adjacent power-up depends on the power-up's type."
    )
    parser.add_argument("--collect-with", type=str, default=None, metavar="CKPT",
                        help="Play self-play matches with this checkpoint and record the adjacent-item decisions")
    parser.add_argument("--matches", type=int, default=48, help="Matches to collect (default: 48)")
    parser.add_argument("--seed", type=int, default=0, help="Collection seed (default: 0)")
    parser.add_argument("--max-ticks", type=int, default=MAX_TICKS,
                        help="Episode tick limit of the collected matches (default: the engine's MAX_TICKS)")
    parser.add_argument("--sudden-death-start", type=int, default=SUDDEN_DEATH_START_TICK,
                        help=f"Tick of the first sudden-death fill; -1 disables it (default: {SUDDEN_DEATH_START_TICK})")
    parser.add_argument("--double-ko-tiebreak", choices=("on", "off"), default="on",
                        help="Resolve same-tick double eliminations by tie-break (default: on)")
    parser.add_argument("--save-states", type=str, default=None, metavar="PATH",
                        help="Write the collected records to this .npz file")
    parser.add_argument("--states", type=str, default=None, metavar="PATH",
                        help="Load records from an .npz file written by --save-states")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Policy to probe: a checkpoint path or 'latest' (default with --collect-with: that "
                        "checkpoint)")
    parser.add_argument("--compare", type=str, default=None, metavar="CKPT_B",
                        help="Second policy; adds the per-record paired difference of the probe, A minus B")
    parser.add_argument("--checkpoint-dir", type=str, default="./checkpoints",
                        help="Directory searched for 'latest' (default: ./checkpoints)")
    parser.add_argument("--json-out", type=str, default=None,
                        help="Write the arguments and the results to this JSON file")
    args = parser.parse_args(argv)
    if (args.collect_with is None) == (args.states is None):
        parser.error("give exactly one of --collect-with and --states")
    if args.collect_with is None and args.checkpoint is None:
        parser.error("--states needs --checkpoint")
    if args.collect_with is None and args.save_states is not None:
        parser.error("--save-states needs --collect-with")
    if args.matches <= 0:
        parser.error("--matches must be positive")
    return args


def format_summary(label: str, res: dict[str, Any]) -> str:
    """One line per type: delta of the move probability against NONE, with its cluster standard error."""
    lines = [f"{label}: {res['n_records']} records from {res['n_matches']} matches, P(onto | NONE) = {res['p']['NONE']:.3f}"]
    for name in TYPE_NAMES:
        mean, se, n, m = res["delta"][name]
        lines.append(f"  delta {name:<10} {mean:+.4f} +- {se:.4f}  (n={n}, m={m})")
    for name, (mean, se, n, m) in res["delta_eligible"].items():
        lines.append(f"  eligible {name:<10} {mean:+.4f} +- {se:.4f}  (n={n}, m={m})")
    mean, se, n, m = res["delta_rewarded_eligible"]
    lines.append(f"  rewarded eligible {mean:+.4f} +- {se:.4f}  (n={n}, m={m})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.collect_with is not None:
            collect_path = resolve_checkpoint(args.collect_with, args.checkpoint_dir)
            probe_spec = args.checkpoint if args.checkpoint is not None else collect_path
        else:
            collect_path = None
            probe_spec = args.checkpoint
        probe_path = resolve_checkpoint(probe_spec, args.checkpoint_dir)
        compare_path = None if args.compare is None else resolve_checkpoint(args.compare, args.checkpoint_dir)
        if collect_path is None:
            records = load_records(args.states)
        else:
            started = time.time()
            records = collect_item_records(
                load_policy(collect_path, "cpu"),
                args.matches,
                args.seed,
                sudden_death_start=None if args.sudden_death_start < 0 else args.sudden_death_start,
                double_ko_tiebreak=args.double_ko_tiebreak == "on",
                max_episode_ticks=args.max_ticks,
            )
            print(f"Collected {len(records)} records from {args.matches} matches in {time.time() - started:.1f}s")
            if args.save_states is not None:
                save_records(args.save_states, records)
        policy = load_policy(probe_path, "cpu")
        policy_b = None if compare_path is None else load_policy(compare_path, "cpu")
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    results: dict[str, Any] = {"n_records": len(records), "checkpoint": probe_path}
    results["probe"] = type_swap_probe(policy, records)
    print(format_summary(f"Policy {probe_path}", results["probe"]))
    if policy_b is not None:
        results["compare_checkpoint"] = compare_path
        results["probe_b"] = type_swap_probe(policy_b, records)
        results["paired"] = paired_policy_difference(policy, policy_b, records)
        print(format_summary(f"Policy {compare_path}", results["probe_b"]))
        print(format_summary("Paired difference (A - B)", results["paired"]))
    if args.json_out is not None:
        with open(args.json_out, "w") as fh:
            json.dump({"args": vars(args), "results": results}, fh, indent=2, sort_keys=True)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
