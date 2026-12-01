"""Analyze the association between confidence and correct human identification.

Writes a trial-level CSV and confidence-group summary. The reported trend test
uses a participant-clustered bootstrap so repeated trials from one rater are
not treated as independent observations.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from collections import defaultdict
from pathlib import Path

from objective_3_gaming_experience import AGENT_LABELS, chosen_player, wilson

ROOT = Path(__file__).resolve().parents[1]
CONFIDENCE_ORDER = ["Not at all certain", "Not very certain", "Somewhat certain",
                    "Neither certain nor uncretain", "Neither certain nor uncertain",
                    "Very certain", "Completely certain"]


def spearman(xs: list[float], ys: list[float]) -> float:
    def ranks(values: list[float]) -> list[float]:
        order = sorted(range(len(values)), key=values.__getitem__)
        result = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i + 1
            while j < len(order) and values[order[j]] == values[order[i]]:
                j += 1
            rank = (i + 1 + j) / 2
            for k in order[i:j]:
                result[k] = rank
            i = j
        return result
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return cov / den if den else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-s", "--sourcedata", type=Path, default=ROOT / "source_data")
    parser.add_argument("-o", "--outputdata", type=Path, default=ROOT / "output_data")
    parser.add_argument("--bootstrap", type=int, default=5000, help="Participant bootstrap draws (default: 5000).")
    args = parser.parse_args()
    files = sorted(args.sourcedata.glob("sub-*/beh/sub-*_task-turing_beh.tsv"))
    raw = []
    for path in files:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for line, row in enumerate(csv.DictReader(stream, delimiter="\t"), start=2):
                p1, p2 = row["player_1"].strip(), row["player_2"].strip()
                agents = AGENT_LABELS.intersection({p1, p2})
                if len(agents) != 1:
                    continue
                choice = chosen_player(row["turing_human_like"])
                raw.append({"participant": path.parent.parent.name, "source_file": path.name,
                            "row": line, "scene": row.get("scene", ""), "agent": agents.pop(),
                            "player_1": p1, "player_2": p2, "chosen_player": choice,
                            "accuracy": int(choice == ("player_2" if p1 in AGENT_LABELS else "player_1")),
                            "turing_confidence": row["turing_confidence"].strip()})
    if not raw:
        raise ValueError("No agent-versus-human trials with confidence responses found")
    args.outputdata.mkdir(parents=True, exist_ok=True)
    detail_path = args.outputdata / "objective_4_confidence_accuracy_trials.csv"
    with detail_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(raw[0]))
        writer.writeheader()
        writer.writerows(raw)

    observed = sorted({str(row["turing_confidence"]) for row in raw})
    normalized_order = {label.casefold(): i for i, label in enumerate(CONFIDENCE_ORDER)}
    observed.sort(key=lambda x: (normalized_order.get(x.casefold(), len(CONFIDENCE_ORDER)), x.casefold()))
    level_score = {level: i + 1 for i, level in enumerate(observed)}
    grouped: dict[str, list[dict[str, str | int]]] = defaultdict(list)
    participants: dict[str, list[dict[str, str | int]]] = defaultdict(list)
    for row in raw:
        grouped[str(row["turing_confidence"])].append(row)
        participants[str(row["participant"])].append(row)
    # Participant-level bootstrap: resample raters, carrying all their trials.
    participant_ids = sorted(participants)
    def correlation(sample: list[str]) -> float:
        entries = [r for pid in sample for r in participants[pid]]
        return spearman([float(level_score[str(r["turing_confidence"])]) for r in entries],
                        [float(r["accuracy"]) for r in entries])
    rho = correlation(participant_ids)
    rng = random.Random(20261124)
    draws = []
    for _ in range(max(args.bootstrap, 0)):
        value = correlation([rng.choice(participant_ids) for _ in participant_ids])
        if math.isfinite(value):
            draws.append(value)
    low = sorted(draws)[int(0.025 * (len(draws) - 1))] if draws else float("nan")
    high = sorted(draws)[int(0.975 * (len(draws) - 1))] if draws else float("nan")
    fields = ["confidence", "confidence_rank", "n_trials", "n_participants", "n_correct",
              "accuracy", "wilson_95_ci_lower", "wilson_95_ci_upper", "spearman_rho",
              "participant_bootstrap_95_ci_lower", "participant_bootstrap_95_ci_upper"]
    summary_path = args.outputdata / "objective_4_confidence_accuracy.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for level in observed:
            rows = grouped[level]
            correct = sum(int(r["accuracy"]) for r in rows)
            ci_low, ci_high = wilson(correct, len(rows))
            writer.writerow({"confidence": level, "confidence_rank": level_score[level],
                             "n_trials": len(rows), "n_participants": len({r["participant"] for r in rows}),
                             "n_correct": correct, "accuracy": f"{correct / len(rows):.6f}",
                             "wilson_95_ci_lower": f"{ci_low:.6f}", "wilson_95_ci_upper": f"{ci_high:.6f}",
                             "spearman_rho": f"{rho:.6f}", "participant_bootstrap_95_ci_lower": f"{low:.6f}",
                             "participant_bootstrap_95_ci_upper": f"{high:.6f}"})
    print(f"Spearman rho={rho:.3f}, participant-bootstrap 95% CI [{low:.3f}, {high:.3f}] ")
    print(f"Saved {summary_path} and {detail_path} ({len(raw)} trials, {len(participant_ids)} raters)")


if __name__ == "__main__":
    main()
