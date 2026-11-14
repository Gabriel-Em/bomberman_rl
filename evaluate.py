#!/usr/bin/env python3
"""CLI entry point for unbiased evaluation of a trained Bomberman policy.

Examples:
    python evaluate.py                                   # latest checkpoint vs. heuristic, 32 matches
    python evaluate.py --opponent self --matches 64
    python evaluate.py --opponent self --greedy          # argmax actions instead of sampling
    python evaluate.py --opponent self --greedy-move     # argmax move, sampled bomb
    python evaluate.py --checkpoint checkpoints/checkpoint_gen_0100.pt --opponent checkpoints/checkpoint_gen_0050.pt
"""

from __future__ import annotations
import argparse
import glob
import os
import sys
import torch

from bomberman_rl.engine.config import SUDDEN_DEATH_START_TICK
from bomberman_rl.training.evaluation import evaluate_policy
from bomberman_rl.training.network import ActorCriticNetwork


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
        help="'self', 'heuristic', or a checkpoint file path (default: heuristic)",
    )
    parser.add_argument("--matches", type=int, default=32, help="Number of matches (default: 32)")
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
        if args.opponent in ("self", "heuristic"):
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
        double_ko_tiebreak=double_ko_tiebreak, **kwargs
    )
    if args.greedy:
        actions_label = "greedy (argmax)"
    elif args.greedy_move:
        actions_label = "greedy-move (argmax move, sampled bomb)"
    else:
        actions_label = "sampled"
    print(f"Policy:   {ckpt_path}")
    print(f"Opponent: {opponent_label}")
    print(f"Matches:  {args.matches} (seed {args.seed})")
    print(f"Actions:  {actions_label}")
    print(f"Sudden death: {'off' if sudden_death_start is None else f'from tick {sudden_death_start}'}")
    print(f"Double-KO tie-break: {'on' if double_ko_tiebreak else 'off'}")
    print(format_table(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
