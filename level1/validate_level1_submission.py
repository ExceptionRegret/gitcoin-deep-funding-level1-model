import argparse
import csv
import math
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def resolve_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return BASE_DIR / path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate a Level I submission against the official repo list."
    )
    parser.add_argument("--repos", default="repos_to_predict.csv")
    parser.add_argument("--submission", required=True)
    parser.add_argument("--tolerance", type=float, default=1e-9)
    args = parser.parse_args()

    with resolve_path(args.repos).open(newline="", encoding="utf-8") as handle:
        official_rows = list(csv.DictReader(handle))
    with resolve_path(args.submission).open(newline="", encoding="utf-8") as handle:
        submission_rows = list(csv.DictReader(handle))

    expected_submission_columns = ["repo", "parent", "weight"]
    if list(submission_rows[0].keys()) != expected_submission_columns:
        raise ValueError(
            f"Unexpected submission columns: {list(submission_rows[0].keys())}"
        )

    official_pairs = [(row["repo"], row["parent"]) for row in official_rows]
    submission_pairs = [(row["repo"], row["parent"]) for row in submission_rows]
    if official_pairs != submission_pairs:
        raise ValueError(
            "Submission rows must match repos_to_predict.csv exactly in repo/parent order."
        )

    weights = []
    for row in submission_rows:
        try:
            weight = float(row["weight"])
        except ValueError as exc:
            raise ValueError(f"Non-numeric weight found: {row['weight']}") from exc
        if not math.isfinite(weight):
            raise ValueError("Submission contains non-finite weights.")
        if weight < 0:
            raise ValueError("Submission contains negative weights.")
        weights.append(weight)

    total = sum(weights)
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=args.tolerance):
        raise ValueError(f"Weight sum must equal 1. Observed {total}.")

    print("Validation passed")
    print(f"Rows: {len(submission_rows)}")
    print(f"Weight sum: {total:.15f}")
    print(f"Min weight: {min(weights):.15f}")
    print(f"Max weight: {max(weights):.15f}")


if __name__ == "__main__":
    main()
