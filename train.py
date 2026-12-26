#!/usr/bin/env python3
"""CLI Entry point for Bomberman 1v1 Multi-Process Vectorized Self-Play PPO Training."""

from __future__ import annotations
import argparse
from datetime import datetime
import json
import os
import subprocess
import sys
import torch

from bomberman_rl.engine.config import SUDDEN_DEATH_START_TICK
from bomberman_rl.training import (
    PPOTrainer,
    ActorCriticNetwork,
    archive_training_data,
    clean_training_data,
    seed_everything,
    validate_init_from_dir,
)
from bomberman_rl.training.vec_env import DEFAULT_OPPONENT_MIX, normalize_opponent_mix


def _parse_opponent_mix(text: str) -> tuple[float, float, float, float]:
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(
            f"--opponent-mix expects 4 comma-separated floats a,b,c,d (latest,checkpoint,heuristic,rule_bot), got {text!r}"
        )
    try:
        vals = [float(p) for p in parts]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float in --opponent-mix {text!r}") from exc
    try:
        return normalize_opponent_mix(vals)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def _non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {value}")
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train 1v1 Bomberman via Multi-Process Vectorized Self-Play PPO."
    )
    parser.add_argument(
        "--total-generations",
        "--generations",
        dest="total_generations",
        type=int,
        default=500,
        help="Total self-play training generations (default: 500)",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=8,
        help="Number of parallel environment games on CPU (default: 8)",
    )
    parser.add_argument(
        "--num-workers",
        type=_positive_int,
        default=None,
        help="Number of worker processes for AsyncVectorEnv (default: min(num_envs, 8))",
    )
    parser.add_argument(
        "--rollout-steps",
        type=int,
        default=512,
        help="Rollout steps per environment per generation (default: 512)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4,
        help="Adam learning rate (default: 3e-4)",
    )
    parser.add_argument(
        "--lr-final",
        type=float,
        default=None,
        help="Let the learning rate of actor and critic fall linearly from --lr at generation 0 to this value at the "
        "last generation of --total-generations (default: constant --lr)",
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=4,
        help="PPO optimization epochs per generation (default: 4)",
    )
    parser.add_argument(
        "--minibatch-size",
        type=int,
        default=64,
        help="Minibatch size for PPO gradient updates (default: 64)",
    )
    parser.add_argument(
        "--gae-lambda",
        type=float,
        default=0.95,
        help="GAE lambda of the advantage estimator (default: 0.95)",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="./checkpoints",
        help="Directory to save snapshot pool checkpoints (default: ./checkpoints)",
    )
    parser.add_argument(
        "--replays-dir",
        type=str,
        default="./replays",
        help="Directory to save showcase replay trajectories (default: ./replays)",
    )
    parser.add_argument(
        "--showcase-interval",
        type=int,
        default=10,
        help="Generations between automated showcase replay recordings (default: 10)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Compute device (default: cuda if available, else cpu)",
    )
    parser.add_argument(
        "--sync",
        action="store_true",
        help="Force synchronous in-process vector env (default: False, uses AsyncVectorEnv)",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume training from checkpoint file path or 'latest'. Without --resume, non-empty checkpoint/replay folders stop with an error unless --archive-first or --reset-checkpoints is passed (default: None)",
    )
    parser.add_argument(
        "--init-from",
        type=str,
        default=None,
        help="Initialize a fresh run (gen 0, empty optimizers) from actor and critic weights in DIR. "
        "Cannot be combined with --resume (default: None)",
    )
    parser.add_argument(
        "--ladder-every",
        type=_non_negative_int,
        default=0,
        help="Evaluate current policy on fixed swapped-seat ladder after every N-th generation; 0 disables (default: 0)",
    )
    parser.add_argument(
        "--ladder-opponents",
        nargs="*",
        default=[],
        help="Additional opponent checkpoint files evaluated alongside rule_bot during --ladder-every",
    )
    parser.add_argument(
        "--ladder-seeds",
        type=_positive_int,
        default=64,
        help="Number of seeds per opponent in the in-training ladder (default: 64)",
    )
    parser.add_argument(
        "--ladder-seed",
        type=int,
        default=0,
        help="Starting seed for the in-training ladder (default: 0)",
    )
    parser.add_argument(
        "--archive-first",
        action="store_true",
        help="Archive existing checkpoints and replays before starting new training (default: False)",
    )
    parser.add_argument(
        "--reset-checkpoints",
        action="store_true",
        help="Reset and remove all existing checkpoints and replays, starting fresh from Gen 0 (default: False)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--critic-warmup-generations",
        type=int,
        default=0,
        help="Number of critic-only generations that follow the calibration generations, "
        "with the actor frozen (default: 0)",
    )
    parser.add_argument(
        "--critic-calibration-generations",
        type=int,
        default=0,
        help="Number of initial generations that freeze the actor and the critic while accumulating "
        "the closed-form calibration of the critic's privileged-bit weights (default: 0)",
    )
    parser.add_argument(
        "--critic-epochs",
        type=int,
        default=None,
        help="PPO epochs per generation in which the critic is updated, between 1 and --num-epochs "
        "(default: --num-epochs)",
    )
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
        "--escape-guidance",
        choices=("on", "off"),
        default="on",
        help="Force escape moves on part of the endangered decisions, from 50%% at generation 0 down to none at "
        "generation 100. Use off with --init-from a policy that already escapes by itself (default: on)",
    )
    parser.add_argument(
        "--stat-reward",
        choices=("pbrs", "gain"),
        default="gain",
        help="Stat shaping of the reward: 'gain' pays the first step of each stat undiscounted with no terminal "
        "payback, 'pbrs' is potential-based with the discount (default: gain)",
    )
    parser.add_argument(
        "--opponent-mix",
        type=_parse_opponent_mix,
        default=DEFAULT_OPPONENT_MIX,
        help="Opponent mix as a,b,c,d (latest,checkpoint,heuristic,rule_bot), summing to 1 "
        "(default: 0.7,0.2,0.1,0.0)",
    )
    parser.add_argument(
        "--fixed-opponents",
        nargs="+",
        default=[],
        help="Policy checkpoint files that play the whole checkpoint share of --opponent-mix, drawn uniformly, "
        "in place of the run's own 20 most recent checkpoints",
    )
    parser.add_argument(
        "--show-telemetry",
        action="store_true",
        default=False,
        help="Show detailed telemetry diagnostics tables during training (default: False, hidden)",
    )
    return parser.parse_args(argv)


RUN_SETTINGS_PREFIX: str = "run_settings_"


def _list_existing_training_files(
    directory: str,
    keep_samples: tuple[str, ...] = (".gitkeep",),
) -> list[str]:
    """Return existing checkpoint/replay artifacts in ``directory``, ignoring dotfiles and run-settings JSONs."""
    if not os.path.isdir(directory):
        return []
    found: list[str] = []
    for fname in sorted(os.listdir(directory)):
        if fname in keep_samples or fname.startswith("."):
            continue
        if fname.startswith(RUN_SETTINGS_PREFIX) and fname.endswith(".json"):
            continue
        found.append(fname)
    return found


def _get_git_commit(repo_dir: str | None = None) -> str | None:
    target = repo_dir if repo_dir is not None else os.path.dirname(os.path.abspath(__file__))
    try:
        return subprocess.check_output(
            ["git", "-C", target, "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def save_run_settings(
    args: argparse.Namespace,
    repo_dir: str | None = None,
    init_from_info: dict[str, object] | None = None,
) -> str:
    """Write all CLI arguments and git commit to a unique JSON file in ``checkpoint_dir``, never overwriting."""
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    serialized_args: dict[str, object] = {}
    for k, v in vars(args).items():
        serialized_args[k] = list(v) if isinstance(v, tuple) else v
    payload: dict[str, object] = {
        "started_at": datetime.now().isoformat(timespec="microseconds"),
        "git_commit": _get_git_commit(repo_dir),
        "args": serialized_args,
    }
    if init_from_info is not None:
        payload["init_from"] = {
            "dir": init_from_info["dir"],
            "actor_path": init_from_info["actor_path"],
            "actor_sha256": init_from_info["actor_sha256"],
            "critic_path": init_from_info["critic_path"],
            "critic_sha256": init_from_info["critic_sha256"],
        }
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    base_name = f"{RUN_SETTINGS_PREFIX}{ts}"
    suffix = 0
    while True:
        fname = f"{base_name}.json" if suffix == 0 else f"{base_name}_{suffix:02d}.json"
        path = os.path.join(args.checkpoint_dir, fname)
        try:
            with open(path, "x", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, sort_keys=True)
                fh.write("\n")
            return path
        except FileExistsError:
            suffix += 1


def prepare_training_dirs(args: argparse.Namespace) -> None:
    """Check, archive, or reset checkpoint/replay directories according to CLI flags.

    A fresh start (``args.resume is None``) refuses to proceed if ``checkpoint_dir`` or
    ``replays_dir`` already contains checkpoints or replays, unless ``--archive-first`` or
    ``--reset-checkpoints`` is explicitly passed. Resumed runs with ``--archive-first`` copy a
    snapshot so the active checkpoint pool stays loadable; ``--reset-checkpoints`` clears
    ``args.resume`` and removes previous artifacts.
    """
    if getattr(args, "init_from", None) is not None and args.resume is not None:
        raise ValueError("--init-from and --resume cannot be used together.")
    if args.resume is None:
        if args.archive_first:
            res = archive_training_data(
                checkpoint_dir=args.checkpoint_dir,
                replays_dir=args.replays_dir,
            )
            if res["archived"]:
                print(f"Archived previous training data ({res['files_count']} files) to {res['archive_dir']}")
                if res["archive_tar"]:
                    print(f"Compressed bundle: {res['archive_tar']}")
            else:
                print("No previous training data found to archive.")
        elif args.reset_checkpoints:
            res = clean_training_data(
                checkpoint_dir=args.checkpoint_dir,
                replays_dir=args.replays_dir,
            )
            if res["cleaned"]:
                print(f"Reset: removed previous training data ({res['files_count']} files).")
        else:
            ckpt_files = _list_existing_training_files(args.checkpoint_dir)
            replay_files = _list_existing_training_files(args.replays_dir)
            total = len(ckpt_files) + len(replay_files)
            if total > 0:
                raise FileExistsError(
                    f"Refusing to start a fresh run without --resume because existing training data was found "
                    f"({total} file(s) total: {len(ckpt_files)} in '{args.checkpoint_dir}', "
                    f"{len(replay_files)} in '{args.replays_dir}'). "
                    f"Nothing was deleted. Pass --archive-first to archive existing files, "
                    f"--reset-checkpoints to delete them explicitly, or --resume to continue training."
                )
    else:
        if args.reset_checkpoints:
            args.resume = None
            res = clean_training_data(
                checkpoint_dir=args.checkpoint_dir,
                replays_dir=args.replays_dir,
            )
            if res["cleaned"]:
                print(f"Reset: removed previous training data ({res['files_count']} files).")
        elif args.archive_first:
            res = archive_training_data(
                checkpoint_dir=args.checkpoint_dir,
                replays_dir=args.replays_dir,
                move=False,
            )
            if res["archived"]:
                print(f"Archived snapshot of training data ({res['files_count']} files) to {res['archive_dir']}")
                if res["archive_tar"]:
                    print(f"Compressed bundle: {res['archive_tar']}")


def main() -> int:
    args = parse_args()
    if args.init_from is not None and args.resume is not None:
        raise ValueError("--init-from and --resume cannot be used together.")
    init_from_info = validate_init_from_dir(args.init_from) if args.init_from is not None else None
    prepare_training_dirs(args)
    save_run_settings(args, init_from_info=init_from_info)
    seed_everything(args.seed)

    trainer = PPOTrainer(
        num_envs=args.num_envs,
        num_workers=args.num_workers,
        rollout_steps=args.rollout_steps,
        total_generations=args.total_generations,
        learning_rate=args.lr,
        gae_lambda=args.gae_lambda,
        num_epochs=args.num_epochs,
        minibatch_size=args.minibatch_size,
        checkpoint_dir=args.checkpoint_dir,
        replays_dir=args.replays_dir,
        showcase_interval=args.showcase_interval,
        device=args.device,
        use_async=not args.sync,
        seed=args.seed,
        critic_warmup_generations=args.critic_warmup_generations,
        critic_calibration_generations=args.critic_calibration_generations,
        critic_epochs=args.critic_epochs,
        show_telemetry=args.show_telemetry,
        sudden_death_start=None if args.sudden_death_start < 0 else args.sudden_death_start,
        double_ko_tiebreak=(args.double_ko_tiebreak == "on"),
        stat_reward=args.stat_reward,
        opponent_mix=args.opponent_mix,
        ladder_every=args.ladder_every,
        ladder_opponents=args.ladder_opponents,
        ladder_seeds=args.ladder_seeds,
        ladder_seed=args.ladder_seed,
        escape_guidance=(args.escape_guidance == "on"),
        fixed_opponents=args.fixed_opponents,
        final_learning_rate=args.lr_final,
    )

    if args.init_from is not None:
        trainer.init_from_dir(args.init_from)
        print(f"Initialized fresh run from '{args.init_from}'. Starting at Generation 0000.")
    elif args.resume is not None:
        start_gen = trainer.load_checkpoint(args.resume)
        print(f"Resumed model checkpoint '{args.resume}'. Starting at Generation {start_gen:04d}.")

    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\nTraining interrupted by user. Closing vector environments...")
    finally:
        trainer.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
