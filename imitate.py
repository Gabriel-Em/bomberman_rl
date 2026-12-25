#!/usr/bin/env python3
"""CLI for imitation learning from RuleBot: ``imitate.py collect|fit``.

Examples:
    python imitate.py collect --out /path/to/dataset.npz \\
        --pairings rule_bot:rule_bot:80 rule_bot:checkpoints/checkpoint_gen_1154.pt:40 \\
                   checkpoints/checkpoint_gen_1154.pt:rule_bot:40 rule_bot:random:20 random:rule_bot:20
    python imitate.py fit --data /path/to/dataset.npz --out-dir /path/to/model_dir
"""

from __future__ import annotations

import argparse
import json
import sys

from bomberman_rl.engine.config import MAX_TICKS, SUDDEN_DEATH_START_TICK
from bomberman_rl.rl.rewards import DEFAULT_GAMMA
from bomberman_rl.training.imitation import collect, fit
from bomberman_rl.training.vec_env import DECISION_INTERVAL_TICKS


def parse_pairing_spec(spec: str) -> tuple[str, str, int]:
    """Parse ``seat0:seat1:matches`` into ``(seat0, seat1, int(matches))``."""
    parts = spec.rsplit(":", 2)
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            f"Pairing must have the form 'seat0:seat1:matches', got {spec!r}"
        )
    p0, p1, count_str = parts[0].strip(), parts[1].strip(), parts[2].strip()
    if not p0 or not p1:
        raise argparse.ArgumentTypeError(f"Empty player spec in pairing {spec!r}")
    try:
        count = int(count_str)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Match count must be an integer in {spec!r}") from exc
    if count <= 0:
        raise argparse.ArgumentTypeError(f"Match count must be > 0 in {spec!r}")
    return (p0, p1, count)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect RuleBot imitation datasets and fit actor/critic networks.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ---- collect ----
    p_col = subparsers.add_parser("collect", help="Play matches and label every living seat's decisions with RuleBot.")
    p_col.add_argument("--out", type=str, required=True, help="Output .npz dataset path")
    p_col.add_argument(
        "--pairings",
        nargs="+",
        required=True,
        help="One or more 'seat0:seat1:matches' specs (each seat is 'rule_bot', 'random', or a checkpoint path)",
    )
    p_col.add_argument("--seed", type=int, default=0, help="Base seed for match generation (default: 0)")
    p_col.add_argument("--max-ticks", type=int, default=MAX_TICKS, help=f"Max ticks per match (default: {MAX_TICKS})")
    p_col.add_argument("--gamma", type=float, default=DEFAULT_GAMMA, help=f"Per-tick discount (default: {DEFAULT_GAMMA})")
    p_col.add_argument(
        "--decision-interval",
        type=int,
        default=DECISION_INTERVAL_TICKS,
        help=f"Physics ticks per decision (default: {DECISION_INTERVAL_TICKS})",
    )
    p_col.add_argument(
        "--sudden-death-start",
        type=int,
        default=SUDDEN_DEATH_START_TICK,
        help=f"Sudden-death start tick; -1 disables (default: {SUDDEN_DEATH_START_TICK})",
    )
    p_col.add_argument(
        "--double-ko-tiebreak",
        choices=("on", "off"),
        default="on",
        help="Double-KO tiebreak mode (default: on)",
    )
    p_col.add_argument(
        "--stat-reward",
        choices=("gain", "pbrs"),
        default="gain",
        help="Training reward shaping mode for returns (default: gain)",
    )
    p_col.add_argument("--batch-size", type=int, default=16, help="Lockstep match batch size (default: 16)")
    p_col.add_argument("--device", type=str, default="cpu", help="Compute device for neural players (default: cpu)")
    p_col.add_argument(
        "--greedy-models",
        action="store_true",
        help="Use argmax instead of sampling when a neural checkpoint is playing",
    )

    # ---- fit ----
    p_fit = subparsers.add_parser("fit", help="Fit ActorCriticNetwork and CriticNetwork on collected .npz datasets.")
    p_fit.add_argument("--data", nargs="+", required=True, help="One or more .npz dataset paths to combine and fit")
    p_fit.add_argument("--out-dir", type=str, required=True, help="Directory to write checkpoints and fit_summary.json")
    p_fit.add_argument("--val-fraction", type=float, default=0.15, help="Fraction of matches held out for validation (default: 0.15)")
    p_fit.add_argument("--seed", type=int, default=0, help="Split and training seed (default: 0)")
    p_fit.add_argument("--epochs", type=int, default=30, help="Maximum epochs per network (default: 30)")
    p_fit.add_argument("--patience", type=int, default=5, help="Early-stopping patience on val loss (default: 5)")
    p_fit.add_argument("--batch-size", type=int, default=256, help="Minibatch size (default: 256)")
    p_fit.add_argument("--lr", type=float, default=1e-3, help="Actor learning rate (default: 1e-3)")
    p_fit.add_argument("--critic-lr", type=float, default=None, help="Critic learning rate (default: --lr)")
    p_fit.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay (default: 1e-4)")
    p_fit.add_argument("--max-grad-norm", type=float, default=1.0, help="Gradient clipping norm (default: 1.0)")
    p_fit.add_argument("--init-actor", type=str, default=None, help="Optional actor checkpoint path to warm-start from")
    p_fit.add_argument("--init-critic", type=str, default=None, help="Optional critic checkpoint path to warm-start from")
    p_fit.add_argument("--generation", type=int, default=0, help="Saved checkpoint generation index (default: 0)")
    p_fit.add_argument("--device", type=str, default="cpu", help="Compute device (default: cpu)")
    p_fit.add_argument("--quiet", action="store_true", help="Suppress per-epoch progress lines")

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "collect":
        pairings = [parse_pairing_spec(spec) for spec in args.pairings]
        sudden_death_start = None if args.sudden_death_start < 0 else args.sudden_death_start
        _, meta = collect(
            pairings=pairings,
            seed=args.seed,
            max_episode_ticks=args.max_ticks,
            gamma=args.gamma,
            decision_interval=args.decision_interval,
            sudden_death_start=sudden_death_start,
            double_ko_tiebreak=(args.double_ko_tiebreak == "on"),
            stat_reward=args.stat_reward,
            device=args.device,
            batch_size=args.batch_size,
            greedy_models=args.greedy_models,
            output_path=args.out,
        )
        print(json.dumps(meta, indent=2))
        return 0

    if args.command == "fit":
        summary = fit(
            dataset=args.data,
            output_dir=args.out_dir,
            val_fraction=args.val_fraction,
            seed=args.seed,
            epochs=args.epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            lr=args.lr,
            critic_lr=args.critic_lr,
            weight_decay=args.weight_decay,
            max_grad_norm=args.max_grad_norm,
            device=args.device,
            init_actor_path=args.init_actor,
            init_critic_path=args.init_critic,
            generation=args.generation,
            verbose=not args.quiet,
        )
        brief = {k: v for k, v in summary.items() if k not in ("actor_history", "critic_history")}
        print(json.dumps(brief, indent=2))
        return 0

    raise ValueError(f"Unknown command: {args.command!r}")


if __name__ == "__main__":
    sys.exit(main())
