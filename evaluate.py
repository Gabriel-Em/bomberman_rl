#!/usr/bin/env python3
"""CLI entry point for unbiased evaluation of a trained Bomberman policy.

Examples:
    python evaluate.py                                   # latest checkpoint vs. heuristic, 32 matches
    python evaluate.py --opponent self --matches 64
    python evaluate.py --opponent self --greedy          # argmax actions instead of sampling
    python evaluate.py --opponent self --greedy-move     # argmax move, sampled bomb
    python evaluate.py --checkpoint checkpoints/checkpoint_gen_0100.pt --opponent checkpoints/checkpoint_gen_0050.pt
    python evaluate.py --p0-boost kick,blast --boost-tick 1200 --json-out boost.json   # upgrade player 0 mid-match
"""

from __future__ import annotations
import argparse
import glob
import json
import os
import sys
import torch

from bomberman_rl.engine.config import SUDDEN_DEATH_START_TICK
from bomberman_rl.training.evaluation import evaluate_policy
from bomberman_rl.training.network import ActorCriticNetwork
from bomberman_rl.training.vec_env import UPGRADE_POWERUPS


def _upgrade_list(text: str) -> tuple[str, ...]:
    """Parse a comma-separated list of upgrade names; the empty string is the empty list."""
    names = tuple(part.strip() for part in text.split(",") if part.strip())
    unknown = [name for name in names if name not in UPGRADE_POWERUPS]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown upgrade(s) {', '.join(unknown)}; choose from {', '.join(UPGRADE_POWERUPS)}"
        )
    return names


def _non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {value}")
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a policy over full matches with training-identical action masks."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="latest",
        help="Checkpoint file path or 'latest' (newest in --checkpoint-dir) (default: latest)",
    )
    parser.add_argument(
        "--opponent",
        type=str,
        default="heuristic",
        help="'self', 'heuristic', 'rule_bot', 'random', or a checkpoint file path (default: heuristic)",
    )
    parser.add_argument("--matches", type=int, default=32, help="Number of matches (or seeds with --swap-seats) (default: 32)")
    parser.add_argument(
        "--swap-seats",
        action="store_true",
        help="Play each seed once in each seat (2 * --matches games) and report margin +- SE over seeds",
    )
    parser.add_argument("--seed", type=int, default=0, help="Evaluation seed (default: 0)")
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
        help="Episode tick limit (default: the engine's MAX_TICKS)",
    )
    parser.add_argument("--device", type=str, default="cpu", help="Compute device (default: cpu)")
    parser.add_argument(
        "--sudden-death-start",
        type=int,
        default=SUDDEN_DEATH_START_TICK,
        help="Tick of the first sudden-death fill event of every match; -1 disables sudden death "
        f"(default: {SUDDEN_DEATH_START_TICK})",
    )
    parser.add_argument(
        "--double-ko-tiebreak",
        choices=("on", "off"),
        default="on",
        help="Resolve same-tick double eliminations by self-elimination then upgrade level (default: on)",
    )
    parser.add_argument(
        "--p0-boost",
        type=_upgrade_list,
        default=(),
        help=f"Comma-separated upgrades given to player 0 once per match ({', '.join(UPGRADE_POWERUPS)}); "
        "default: none",
    )
    parser.add_argument(
        "--boost-tick",
        type=_non_negative_int,
        default=0,
        help="Tick from which the first decision applies --p0-boost (default: 0)",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Write the result dict and the arguments to this JSON file",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--greedy",
        action="store_true",
        help="Play argmax actions instead of sampling from the policy distributions",
    )
    mode.add_argument(
        "--greedy-move",
        action="store_true",
        help="Play the argmax move but sample the bomb action, so rare placements still occur",
    )
    return parser.parse_args(argv)


def resolve_checkpoint(spec: str, checkpoint_dir: str) -> str:
    """Return the checkpoint path for ``spec`` ('latest' or an explicit file path)."""
    if spec == "latest":
        ckpts = sorted(glob.glob(os.path.join(checkpoint_dir, "checkpoint_gen_*.pt")))
        if not ckpts:
            raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir} matching 'checkpoint_gen_*.pt'.")
        return ckpts[-1]
    if not os.path.isfile(spec):
        raise FileNotFoundError(f"Checkpoint file does not exist: {spec}")
    return spec


def load_policy(path: str, device: str) -> ActorCriticNetwork:
    model = ActorCriticNetwork().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model


def format_table(results: dict[str, float]) -> str:
    width = max(len(k) for k in results)
    return "\n".join(f"{k:<{width}}  {v:10.4f}" for k, v in results.items())


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        ckpt_path = resolve_checkpoint(args.checkpoint, args.checkpoint_dir)
        policy = load_policy(ckpt_path, args.device)
        if args.opponent in ("self", "heuristic", "rule_bot", "random"):
            opponent: str | ActorCriticNetwork = args.opponent
            opponent_label = args.opponent
        else:
            opp_path = resolve_checkpoint(args.opponent, args.checkpoint_dir)
            opponent = load_policy(opp_path, args.device)
            opponent_label = opp_path
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    kwargs = {} if args.max_ticks is None else {"max_episode_ticks": args.max_ticks}
    sudden_death_start = None if args.sudden_death_start < 0 else args.sudden_death_start
    double_ko_tiebreak = args.double_ko_tiebreak == "on"
    results = evaluate_policy(
        policy, opponent, num_matches=args.matches, seed=args.seed, device=args.device,
        greedy=args.greedy, greedy_move=args.greedy_move, sudden_death_start=sudden_death_start,
        double_ko_tiebreak=double_ko_tiebreak, p0_boost=args.p0_boost, boost_tick=args.boost_tick,
        swap_seats=args.swap_seats, **kwargs
    )
    if args.greedy:
        actions_label = "greedy (argmax)"
    elif args.greedy_move:
        actions_label = "greedy-move (argmax move, sampled bomb)"
    else:
        actions_label = "sampled"
    print(f"Policy:   {ckpt_path}")
    print(f"Opponent: {opponent_label}")
    if args.swap_seats:
        print(f"Matches:  {args.matches * 2} ({args.matches} seeds, seats swapped, seed {args.seed})")
        print(f"Margin:   {results['margin']:+.4f} +- {results['margin_se']:.4f}")
    else:
        print(f"Matches:  {args.matches} (seed {args.seed})")
    print(f"Actions:  {actions_label}")
    print(f"Sudden death: {'off' if sudden_death_start is None else f'from tick {sudden_death_start}'}")
    print(f"Double-KO tie-break: {'on' if double_ko_tiebreak else 'off'}")
    if args.p0_boost:
        print(f"Player 0 boost: {','.join(args.p0_boost)} from tick {args.boost_tick}")
    print(format_table(results))
    if args.json_out is not None:
        payload = {"args": {**vars(args), "p0_boost": list(args.p0_boost)}, "results": results}
        with open(args.json_out, "w") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
