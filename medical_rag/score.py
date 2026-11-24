"""Score predictions using the number-extraction rule from the study."""

import argparse
import csv
import json
import re
from pathlib import Path


def first_number(answer: str | None) -> int | None:
    match = re.search(r"\d+", answer or "")
    return int(match.group()) if match else None


def score_csv(path: Path) -> dict:
    total = scorable = correct = 0
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file, strict=True)
        if not {"gt_answer", "pred_answer"}.issubset(rows.fieldnames or []):
            raise ValueError("The CSV must have gt_answer and pred_answer columns.")
        for row in rows:
            total += 1
            expected = first_number(row["gt_answer"])
            predicted = first_number(row["pred_answer"])
            if expected is not None and predicted is not None:
                scorable += 1
                correct += expected == predicted
    return {
        "total": total,
        "scorable": scorable,
        "unscorable": total - scorable,
        "correct": correct,
        "accuracy_pct": round(100 * correct / scorable, 2) if scorable else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Prediction CSV path")
    args = parser.parse_args()
    try:
        metrics = score_csv(args.input)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
