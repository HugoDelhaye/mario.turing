"""Estimate human-identification accuracy and Wilson intervals by AI agent.

Run from the repository root with:
    python analyses/objective_1_turing_accuracy.py

The resulting summary is written to output_data/objective_1_turing_accuracy.csv.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DATA = ROOT / "source_data"
OUTPUT_FILE = ROOT / "output_data" / "objective_1_turing_accuracy.csv"
AGENT_LABELS = {"ppo", "im-sub-02", "im-sub-03", "im-sub-05", "im-sub-06"}
Z_95 = 1.959963984540054


def selected_player(response: str) -> str:
    """Normalize the human-likeness choice to Player 1 or Player 2."""
    value = response.strip().casefold()
    if value.startswith("player 1") or value in {"1", "1.0"}:
        return "player_1"
    if value.startswith("player 2") or value in {"2", "2.0"}:
        return "player_2"
    raise ValueError(f"Unrecognized turing_human_like response: {response!r}")


def wilson_interval(successes: int, total: int, z: float = Z_95) -> tuple[float, float]:
    """Return a two-sided Wilson score interval for a binomial proportion."""
    if total <= 0:
        raise ValueError("Wilson interval requires at least one observation")
    proportion = successes / total
    z_squared = z * z
    denominator = 1 + z_squared / total
    center = (proportion + z_squared / (2 * total)) / denominator
    half_width = (
        z
        * math.sqrt(
            proportion * (1 - proportion) / total
            + z_squared / (4 * total * total)
        )
        / denominator
    )
    return center - half_width, center + half_width


def read_observations() -> dict[str, list[bool]]:
    outcomes: dict[str, list[bool]] = defaultdict(list)
    files = sorted(SOURCE_DATA.glob("sub-*/beh/sub-*_task-turing_beh.tsv"))
    if not files:
        raise FileNotFoundError(f"No turing behavior TSVs found under {SOURCE_DATA}")

    for path in files:
        with path.open(encoding="utf-8-sig", newline="") as tsv:
            for row in csv.DictReader(tsv, delimiter="\t"):
                player_1 = row["player_1"].strip()
                player_2 = row["player_2"].strip()
                agents = AGENT_LABELS.intersection({player_1, player_2})
                # The source set also contains human-vs-human comparison trials.
                # They do not contribute to identifying the target AI agent.
                if not agents:
                    print(f"Warning: {path} doesn't have IA: player_1={player_1!r}, player_2={player_2!r}")
                    continue
                if len(agents) != 1:
                    raise ValueError(
                        f"Expected exactly one known AI agent in {path}: "
                        f"player_1={player_1!r}, player_2={player_2!r}"
                    )

                agent = agents.pop()
                human_player = "player_2" if player_1 == agent else "player_1"
                chosen_player = selected_player(row["turing_human_like"])
                outcomes[agent].append(chosen_player == human_player)

    return outcomes


def main() -> None:
    outcomes = read_observations()
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        
        "agent",
        "n_trials",
        "n_correct_human_identifications",
        "accuracy",
        "wilson_95_ci_lower",
        "wilson_95_ci_upper",
        "chance_level",
        "passes_turing_test",
    ]

    with OUTPUT_FILE.open("w", encoding="utf-8", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fields)
        writer.writeheader()
        for agent, correct in sorted(outcomes.items()):
            n_trials = len(correct)
            n_correct = sum(correct)
            accuracy = n_correct / n_trials
            lower, upper = wilson_interval(n_correct, n_trials)
            writer.writerow(
                {
                    "agent": agent,
                    "n_trials": n_trials,
                    "n_correct_human_identifications": n_correct,
                    "accuracy": f"{accuracy:.6f}",
                    "wilson_95_ci_lower": f"{lower:.6f}",
                    "wilson_95_ci_upper": f"{upper:.6f}",
                    "chance_level": "0.500000",
                    "passes_turing_test": str(lower <= 0.5 <= upper).lower(),
                }
            )
            print(
                f"{agent}: {n_correct}/{n_trials} correct "
                f"({accuracy:.1%}), Wilson 95% CI [{lower:.1%}, {upper:.1%}], "
                f"passes={lower <= 0.5 <= upper}"
            )

    print(f"Saved {OUTPUT_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(
        description="Run PPO or imitation models on .state replays and save outputs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="")
    
    parser.add_argument("-o", "--outputdata", default="output_data/",
                        help="Output directory for results.")
    
    parser.add_argument("-s", "--sourcedata", default="source_data/",
                        help=" Input directory for analyses.")
    
    args = parser.parse_args()

    main(args)