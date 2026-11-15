"""HEAD golden-master generator for ``evaluate_policy`` without a player-0 boost.

Runs a random-initialised ``ActorCriticNetwork`` (``torch.manual_seed(0)``) against the heuristic opponent for
4 matches (seed 7, sudden death from tick 2400, double-KO tie-break on) and records the full result dict.

Usage: ``.venv/bin/python tests/fixtures/generate_evaluate_no_boost_golden.py``
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from bomberman_rl.training.evaluation import evaluate_policy
from bomberman_rl.training.network import ActorCriticNetwork

FIXTURE_PATH = Path(__file__).with_name("evaluate_no_boost_head.json")


def run_reference_evaluation() -> dict[str, float]:
    torch.manual_seed(0)
    return evaluate_policy(
        ActorCriticNetwork(),
        "heuristic",
        num_matches=4,
        seed=7,
        sudden_death_start=2400,
        double_ko_tiebreak=True,
    )


def main() -> None:
    result = run_reference_evaluation()
    FIXTURE_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"wrote {FIXTURE_PATH}: {len(result)} keys")


if __name__ == "__main__":
    main()
