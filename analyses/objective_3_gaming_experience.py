"""Describe human-identification accuracy by gaming experience.

Run from the repository root with ``python analyses/objective_3_gaming_experience.py``.
Writes trial-level and grouped CSV files to ``output_data/``. Accuracy means
choosing the human in a human-versus-agent comparison, as in objective 1.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AGENT_LABELS = {"ppo", "im-sub-02", "im-sub-03", "im-sub-05", "im-sub-06"}
Z_95 = 1.959963984540054


def chosen_player(response: str) -> str:
    value = response.strip().casefold()
    if value.startswith("player 1") or value in {"1", "1.0"}:
        return "player_1"
    if value.startswith("player 2") or value in {"2", "2.0"}:
        return "player_2"
    raise ValueError(f"Unrecognized human-likeness response: {response!r}")


def wilson(successes: int, total: int) -> tuple[float, float]:
    p = successes / total
    z2 = Z_95**2
    denom = 1 + z2 / total
    center = (p + z2 / (2 * total)) / denom
    half = Z_95 * math.sqrt(p * (1 - p) / total + z2 / (4 * total**2)) / denom
    return center - half, center + half


def read_trials(source: Path) -> list[dict[str, str | int]]:
    files = sorted(source.glob("sub-*/beh/sub-*_task-turing_beh.tsv"))
    if not files:
        raise FileNotFoundError(f"No turing behavior TSVs found under {source}")
    trials = []
    for path in files:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for line, row in enumerate(csv.DictReader(stream, delimiter="\t"), start=2):
                p1, p2 = row["player_1"].strip(), row["player_2"].strip()
                agents = AGENT_LABELS.intersection({p1, p2})
                if not agents:
                    continue  # Human-versus-human trials do not test agent recognition.
                if len(agents) != 1:
                    raise ValueError(f"Expected one agent at {path}:{line}, got {p1!r}, {p2!r}")
                agent = agents.pop()
                human_player = "player_2" if p1 == agent else "player_1"
                choice = chosen_player(row["turing_human_like"])
                trials.append({
                    "participant": path.parent.parent.name,
                    "source_file": path.name,
                    "row": line,
                    "scene": row.get("scene", ""),
                    "agent": agent,
                    "player_1": p1,
                    "player_2": p2,
                    "chosen_player": choice,
                    "accuracy": int(choice == human_player),
                    "expertise_mario": row["expertise_mario"].strip(),
                    "expertise_platformer": row["expertise_platformer"].strip(),
                })
    return trials


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-s", "--sourcedata", type=Path, default=ROOT / "source_data")
    parser.add_argument("-o", "--outputdata", type=Path, default=ROOT / "output_data")
    args = parser.parse_args()
    trials = read_trials(args.sourcedata)
    args.outputdata.mkdir(parents=True, exist_ok=True)
    detail_path = args.outputdata / "objective_3_gaming_experience_trials.csv"
    with detail_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(trials[0]))
        writer.writeheader()
        writer.writerows(trials)

    grouped: dict[tuple[str, str], list[dict[str, str | int]]] = defaultdict(list)
    for trial in trials:
        for measure in ("expertise_mario", "expertise_platformer"):
            grouped[(measure, str(trial[measure]))].append(trial)
    fields = ["experience_measure", "experience_level", "n_trials", "n_participants",
              "n_correct", "accuracy", "wilson_95_ci_lower", "wilson_95_ci_upper"]
    summary_path = args.outputdata / "objective_3_gaming_experience.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for (measure, level), rows in sorted(grouped.items()):
            correct = sum(int(r["accuracy"]) for r in rows)
            lower, upper = wilson(correct, len(rows))
            writer.writerow({"experience_measure": measure, "experience_level": level,
                             "n_trials": len(rows), "n_participants": len({r["participant"] for r in rows}),
                             "n_correct": correct, "accuracy": f"{correct / len(rows):.6f}",
                             "wilson_95_ci_lower": f"{lower:.6f}", "wilson_95_ci_upper": f"{upper:.6f}"})
    print(f"Saved {summary_path} and {detail_path} ({len(trials)} agent-human trials)")


if __name__ == "__main__":
    main()
