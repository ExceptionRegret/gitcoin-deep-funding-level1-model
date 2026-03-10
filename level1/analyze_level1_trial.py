import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

BASE_DIR = Path(__file__).resolve().parent


def normalize_repo(value: str) -> str:
    return (
        value.removeprefix("https://github.com/")
        .strip()
        .rstrip("/")
        .rstrip("\t")
        .lower()
    )


def load_repo_values(path: Path) -> dict[str, float]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    value_column = [k for k in rows[0].keys() if k not in ("repo", "parent")][0]
    return {normalize_repo(row["repo"]): float(row[value_column]) for row in rows}


def resolve_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return BASE_DIR / path


def reconstruct_trial_weights(train_path: Path, delta: float = 1.0) -> dict[str, float]:
    with train_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    repos = sorted(
        {normalize_repo(row["repo_a"]) for row in rows}
        | {normalize_repo(row["repo_b"]) for row in rows}
    )
    repo_index = {repo: i for i, repo in enumerate(repos)}

    constraints: list[tuple[int, int, float]] = []
    for row in rows:
        a = repo_index[normalize_repo(row["repo_a"])]
        b = repo_index[normalize_repo(row["repo_b"])]
        ratio = math.log(float(row["multiplier"]))
        target = ratio if row["choice"] == "1" else -ratio
        constraints.append((a, b, target))

    count = len(repos)

    def unpack(z: np.ndarray) -> np.ndarray:
        x = np.zeros(count, dtype=float)
        x[1:] = z
        return x

    def huber(errors: np.ndarray) -> np.ndarray:
        absolute = np.abs(errors)
        return np.where(
            absolute <= delta,
            0.5 * errors * errors,
            delta * (absolute - 0.5 * delta),
        )

    def objective(z: np.ndarray) -> float:
        x = unpack(z)
        errors = np.array([x[a] - x[b] - d for a, b, d in constraints], dtype=float)
        return float(huber(errors).sum())

    result = minimize(objective, np.zeros(count - 1, dtype=float), method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(f"Trial reconstruction failed: {result.message}")

    x = unpack(result.x)
    weights = np.exp(x - np.max(x))
    weights = weights / weights.sum()
    return {repo: float(weights[repo_index[repo]]) for repo in repos}


def build_level3_features(
    pairs_path: Path, seed_json_path: Path
) -> tuple[Counter, Counter, Counter]:
    with pairs_path.open(newline="", encoding="utf-8") as handle:
        pairs = list(csv.DictReader(handle))

    out_degree: Counter[str] = Counter()
    in_degree: Counter[str] = Counter()
    for row in pairs:
        repo = normalize_repo(row["repo"])
        dependency = normalize_repo(row["dependency"])
        out_degree[repo] += 1
        in_degree[dependency] += 1

    seed_data = json.loads(seed_json_path.read_text(encoding="utf-8"))
    in_weight: Counter[str] = Counter()
    for _, dependencies in seed_data.items():
        for dependency_url, weight in dependencies.items():
            in_weight[normalize_repo(dependency_url)] += float(weight)

    return out_degree, in_degree, in_weight


def write_reconstructed_weights(path: Path, trial_weights: dict[str, float]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["repo", "parent", "weight"])
        writer.writeheader()
        for repo, weight in sorted(
            trial_weights.items(), key=lambda item: (-item[1], item[0])
        ):
            writer.writerow(
                {
                    "repo": f"https://github.com/{repo}",
                    "parent": "ethereum",
                    "weight": f"{weight:.12f}",
                }
            )


def sum_abs_error(
    target: np.ndarray, repos: list[str], score_map: dict[str, float], epsilon: float = 1e-12
) -> float:
    prediction = np.array([max(float(score_map.get(repo, epsilon)), epsilon) for repo in repos])
    prediction = prediction / prediction.sum()
    return float(np.abs(prediction - target).sum())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reconstruct the historical Level I target and compare current priors."
    )
    parser.add_argument("--train", default="train.csv")
    parser.add_argument("--repos", default="repos_to_predict.csv")
    parser.add_argument("--l1-predictions", default="l1-predictions.csv")
    parser.add_argument("--l1-weights", default="l1-weights.csv")
    parser.add_argument("--orig-predictions", default="../originality-predictions.csv")
    parser.add_argument("--orig-weights", default="../originality-weights.csv")
    parser.add_argument("--pairs", default="../pairs_to_predict.csv")
    parser.add_argument("--seed-json", default="../seedReposWithDependenciesAndWeights.json")
    parser.add_argument(
        "--reconstructed-output", default="trial_l1_reconstructed_weights.csv"
    )
    args = parser.parse_args()

    trial_weights = reconstruct_trial_weights(resolve_path(args.train))
    write_reconstructed_weights(resolve_path(args.reconstructed_output), trial_weights)

    with resolve_path(args.repos).open(newline="", encoding="utf-8") as handle:
        current_rows = list(csv.DictReader(handle))
    current_repos = [normalize_repo(row["repo"]) for row in current_rows]
    overlap = sorted(set(current_repos) & set(trial_weights))

    overlap_target = np.array([trial_weights[repo] for repo in overlap], dtype=float)
    overlap_target = overlap_target / overlap_target.sum()

    l1_predictions = load_repo_values(resolve_path(args.l1_predictions))
    l1_weights_raw = load_repo_values(resolve_path(args.l1_weights))
    l1_weight_total = sum(
        value for repo, value in l1_weights_raw.items() if repo in set(current_repos)
    )
    l1_weights = {
        repo: value / l1_weight_total for repo, value in l1_weights_raw.items()
    }
    originality_predictions = load_repo_values(resolve_path(args.orig_predictions))
    originality_weights = load_repo_values(resolve_path(args.orig_weights))
    out_degree, in_degree, in_weight = build_level3_features(
        resolve_path(args.pairs), resolve_path(args.seed_json)
    )

    baselines = {
        "l1_weight": l1_weights,
        "l1_prediction": l1_predictions,
        "originality_weight": originality_weights,
        "originality_prediction": originality_predictions,
        "level3_in_degree": {repo: float(value) for repo, value in in_degree.items()},
        "level3_in_weight": {repo: float(value) for repo, value in in_weight.items()},
        "level3_out_degree": {repo: float(value) for repo, value in out_degree.items()},
    }

    rows = []
    for name, score_map in baselines.items():
        rows.append(
            {
                "model": name,
                "overlap_repos": len(overlap),
                "sum_abs_error": f"{sum_abs_error(overlap_target, overlap, score_map):.12f}",
            }
        )

    print("Reconstructed trial weights written to", args.reconstructed_output)
    print("Overlap repos:", len(overlap))
    print("Baseline comparison on overlap:")
    for row in sorted(rows, key=lambda item: float(item["sum_abs_error"])):
        print(f"{row['model']:24s} {row['sum_abs_error']}")


if __name__ == "__main__":
    main()
