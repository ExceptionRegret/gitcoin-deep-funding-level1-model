import argparse
import csv
import json
import math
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


def resolve_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return BASE_DIR / path


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_repo_values(path: Path) -> dict[str, float]:
    rows = load_csv_rows(path)
    value_column = [k for k in rows[0].keys() if k not in ("repo", "parent")][0]
    return {normalize_repo(row["repo"]): float(row[value_column]) for row in rows}


def normalize_scores(scores: dict[str, float]) -> dict[str, float]:
    total = sum(scores.values())
    if total <= 0:
        raise ValueError("Score total must be positive before normalization.")
    return {repo: score / total for repo, score in scores.items()}


def safe_log(value: float, epsilon: float = 1e-15) -> float:
    return math.log(max(value, epsilon))


def safe_logit(value: float, epsilon: float = 1e-6) -> float:
    clipped = min(max(value, epsilon), 1.0 - epsilon)
    return math.log(clipped / (1.0 - clipped))


def build_level3_support(
    pairs_path: Path, seed_json_path: Path
) -> tuple[dict[str, int], dict[str, float]]:
    out_degree: dict[str, int] = {}
    for row in load_csv_rows(pairs_path):
        repo = normalize_repo(row["repo"])
        out_degree[repo] = out_degree.get(repo, 0) + 1

    seed_data = json.loads(seed_json_path.read_text(encoding="utf-8"))
    incoming_weight: dict[str, float] = {}
    for _, dependencies in seed_data.items():
        for dependency_url, weight in dependencies.items():
            dependency = normalize_repo(dependency_url)
            incoming_weight[dependency] = incoming_weight.get(dependency, 0.0) + float(
                weight
            )
    return out_degree, incoming_weight


def build_pairwise_rows(
    train_path: Path, allowed_repos: set[str]
) -> list[tuple[str, str, float]]:
    rows = load_csv_rows(train_path)
    pairwise_rows: list[tuple[str, str, float]] = []
    for row in rows:
        repo_a = normalize_repo(row["repo_a"])
        repo_b = normalize_repo(row["repo_b"])
        if repo_a in allowed_repos and repo_b in allowed_repos:
            direction = 1.0 if row["choice"] == "1" else -1.0
            pairwise_rows.append(
                (repo_a, repo_b, direction * math.log(float(row["multiplier"])))
            )
    return pairwise_rows


def build_feature_map(
    repo_keys: list[str],
    l1_predictions: dict[str, float],
    l1_weights: dict[str, float],
    orig_predictions: dict[str, float],
    orig_weights: dict[str, float],
    out_degree: dict[str, int],
    incoming_weight: dict[str, float],
) -> tuple[dict[str, np.ndarray], list[str]]:
    feature_names = [
        "bias",
        "log_l1w",
        "log_l1p",
        "orig_w",
        "orig_p",
        "log_in_w",
        "log_out_deg",
    ]

    epsilon = 1e-15
    raw_rows = []
    for repo in repo_keys:
        raw_rows.append(
            np.array(
                [
                    1.0,
                    math.log(max(l1_weights.get(repo, epsilon), epsilon)),
                    math.log(max(l1_predictions.get(repo, epsilon), epsilon)),
                    orig_weights.get(repo, 0.5),
                    orig_predictions.get(repo, 0.5),
                    math.log1p(incoming_weight.get(repo, 0.0)),
                    math.log1p(out_degree.get(repo, 0)),
                ],
                dtype=float,
            )
        )

    matrix = np.vstack(raw_rows)
    means = matrix.mean(axis=0)
    stds = matrix.std(axis=0)
    stds[0] = 1.0
    stds[stds < 1e-12] = 1.0

    features: dict[str, np.ndarray] = {}
    for repo, row in zip(repo_keys, raw_rows):
        normalized = (row - means) / stds
        normalized[0] = 1.0
        features[repo] = normalized
    return features, feature_names


def fit_pairwise_linear_model(
    features: dict[str, np.ndarray],
    pairwise_rows: list[tuple[str, str, float]],
    feature_names: list[str],
    alpha: float = 1.0,
) -> np.ndarray:
    selected = ["bias", "log_l1w", "log_l1p", "orig_w", "orig_p", "log_in_w", "log_out_deg"]
    indices = [feature_names.index(name) for name in selected]

    def huber(error: float, delta: float = 1.0) -> float:
        absolute = abs(error)
        if absolute <= delta:
            return 0.5 * error * error
        return delta * (absolute - 0.5 * delta)

    def objective(beta: np.ndarray) -> float:
        total = 0.5 * alpha * float(np.dot(beta[1:], beta[1:]))
        for repo_a, repo_b, target in pairwise_rows:
            prediction = float(
                np.dot(beta, features[repo_a][indices])
                - np.dot(beta, features[repo_b][indices])
            )
            total += huber(prediction - target)
        return total

    x0 = np.zeros(len(selected), dtype=float)
    x0[selected.index("log_l1w")] = 1.0
    x0[selected.index("log_l1p")] = 0.3
    result = minimize(objective, x0, method="L-BFGS-B", options={"maxiter": 300})
    if not result.success:
        raise RuntimeError(f"Pairwise linear fit failed: {result.message}")
    return result.x


def build_pairwise_simple_features(
    repo_keys: list[str],
    l1_predictions: dict[str, float],
    orig_weights: dict[str, float],
    out_degree: dict[str, int],
) -> dict[str, np.ndarray]:
    raw_rows = []
    for repo in repo_keys:
        raw_rows.append(
            np.array(
                [
                    1.0,
                    safe_log(l1_predictions.get(repo, 1e-15)),
                    safe_logit(orig_weights.get(repo, 0.5)),
                    math.log1p(out_degree.get(repo, 0)),
                ],
                dtype=float,
            )
        )

    matrix = np.vstack(raw_rows)
    means = matrix.mean(axis=0)
    stds = matrix.std(axis=0)
    stds[0] = 1.0
    stds[stds < 1e-12] = 1.0

    features: dict[str, np.ndarray] = {}
    for repo, row in zip(repo_keys, raw_rows):
        normalized = (row - means) / stds
        normalized[0] = 1.0
        features[repo] = normalized
    return features


def fit_pairwise_simple_model(
    features: dict[str, np.ndarray],
    pairwise_rows: list[tuple[str, str, float]],
    alpha: float,
) -> np.ndarray:
    def huber(error: float, delta: float = 1.0) -> float:
        absolute = abs(error)
        if absolute <= delta:
            return 0.5 * error * error
        return delta * (absolute - 0.5 * delta)

    def objective(beta: np.ndarray) -> float:
        total = 0.5 * alpha * float(np.dot(beta[1:], beta[1:]))
        for repo_a, repo_b, target in pairwise_rows:
            prediction = float(np.dot(beta, features[repo_a]) - np.dot(beta, features[repo_b]))
            total += huber(prediction - target)
        return total

    x0 = np.zeros(4, dtype=float)
    x0[1] = 1.0
    result = minimize(objective, x0, method="L-BFGS-B", options={"maxiter": 300})
    if not result.success:
        raise RuntimeError(f"Pairwise simple fit failed: {result.message}")
    return result.x


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a Level I submission from contest-source priors."
    )
    parser.add_argument("--repos", default="repos_to_predict.csv")
    parser.add_argument("--l1-predictions", default="l1-predictions.csv")
    parser.add_argument("--l1-weights", default="l1-weights.csv")
    parser.add_argument("--train", default="train.csv")
    parser.add_argument("--orig-predictions", default="../originality-predictions.csv")
    parser.add_argument("--orig-weights", default="../originality-weights.csv")
    parser.add_argument("--pairs", default="../pairs_to_predict.csv")
    parser.add_argument("--seed-json", default="../seedReposWithDependenciesAndWeights.json")
    parser.add_argument("--output", default="submission_level1_final.csv")
    parser.add_argument("--pairwise-alpha", type=float, default=1.0)
    parser.add_argument(
        "--method",
        choices=[
            "normalized_l1_weights",
            "normalized_l1_predictions",
            "trial_tuned_geomean",
            "pairwise_static_blend",
            "pairwise_linear_model",
            "pairwise_simple_model",
        ],
        default="normalized_l1_weights",
    )
    args = parser.parse_args()

    repo_rows = load_csv_rows(resolve_path(args.repos))
    repo_keys = [normalize_repo(row["repo"]) for row in repo_rows]
    repo_set = set(repo_keys)

    l1_predictions = normalize_scores(
        {
            repo: value
            for repo, value in load_repo_values(resolve_path(args.l1_predictions)).items()
            if repo in repo_set
        }
    )
    l1_weights = normalize_scores(
        {
            repo: value
            for repo, value in load_repo_values(resolve_path(args.l1_weights)).items()
            if repo in repo_set
        }
    )
    orig_predictions = load_repo_values(resolve_path(args.orig_predictions))
    orig_weights = load_repo_values(resolve_path(args.orig_weights))
    out_degree, incoming_weight = build_level3_support(
        resolve_path(args.pairs), resolve_path(args.seed_json)
    )

    epsilon = 1e-15
    scores: dict[str, float] = {}

    if args.method == "pairwise_linear_model":
        features, feature_names = build_feature_map(
            repo_keys,
            l1_predictions,
            l1_weights,
            orig_predictions,
            orig_weights,
            out_degree,
            incoming_weight,
        )
        pairwise_rows = build_pairwise_rows(resolve_path(args.train), repo_set)
        beta = fit_pairwise_linear_model(
            features,
            pairwise_rows,
            feature_names,
            alpha=args.pairwise_alpha,
        )
        selected = ["bias", "log_l1w", "log_l1p", "orig_w", "orig_p", "log_in_w", "log_out_deg"]
        indices = [feature_names.index(name) for name in selected]
        log_scores = np.array(
            [float(np.dot(beta, features[repo][indices])) for repo in repo_keys], dtype=float
        )
        log_scores = log_scores - np.max(log_scores)
        exp_scores = np.exp(log_scores)
        normalized = exp_scores / exp_scores.sum()
        scores = {repo: float(normalized[i]) for i, repo in enumerate(repo_keys)}
    elif args.method == "pairwise_simple_model":
        features = build_pairwise_simple_features(
            repo_keys,
            l1_predictions,
            orig_weights,
            out_degree,
        )
        pairwise_rows = build_pairwise_rows(resolve_path(args.train), repo_set)
        beta = fit_pairwise_simple_model(features, pairwise_rows, alpha=args.pairwise_alpha)
        log_scores = np.array(
            [float(np.dot(beta, features[repo])) for repo in repo_keys],
            dtype=float,
        )
        log_scores = log_scores - np.max(log_scores)
        exp_scores = np.exp(log_scores)
        normalized = exp_scores / exp_scores.sum()
        scores = {repo: float(normalized[i]) for i, repo in enumerate(repo_keys)}
    else:
        for row in repo_rows:
            repo = normalize_repo(row["repo"])
            if args.method == "normalized_l1_weights":
                scores[repo] = max(
                    l1_weights.get(repo, l1_predictions.get(repo, epsilon)), epsilon
                )
            elif args.method == "normalized_l1_predictions":
                scores[repo] = max(l1_predictions.get(repo, epsilon), epsilon)
            elif args.method == "trial_tuned_geomean":
                scores[repo] = max(
                    (max(l1_weights.get(repo, epsilon), epsilon) ** 1.1)
                    * (max(l1_predictions.get(repo, epsilon), epsilon) ** 0.6),
                    epsilon,
                )
            else:
                scores[repo] = max(
                    (max(l1_predictions.get(repo, epsilon), epsilon) ** 1.0)
                    * (max(orig_weights.get(repo, 0.5), epsilon) ** 0.8)
                    * ((1.0 + out_degree.get(repo, 0)) ** 0.2),
                    epsilon,
                )
        scores = normalize_scores(scores)

    with resolve_path(args.output).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["repo", "parent", "weight"])
        writer.writeheader()
        for row in repo_rows:
            repo = normalize_repo(row["repo"])
            writer.writerow(
                {
                    "repo": row["repo"],
                    "parent": row["parent"],
                    "weight": f"{scores[repo]:.15f}",
                }
            )

    print(f"Wrote {len(repo_rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
