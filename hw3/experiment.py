"""Run all experiments from the project root with python -m hw3.experiment."""

import csv
import os
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from threadpoolctl import threadpool_limits

from .datasets import ROOT, Dataset, controls, news
from .packing import pack, unpack
from .quantizers import Additive, Product, Quantizer, Tree

OUT = ROOT / "results"
SEEDS = (11, 23, 37)
METHODS = (Product, Additive, Tree)


def cluster_metrics(data: Dataset) -> dict:
    k = 4 if data.labels is None else len(np.unique(data.labels))
    groups = (
        KMeans(n_clusters=k, n_init=10, random_state=42)
        .fit(data.train)
        .predict(data.test)
    )
    return dict(
        dataset=data.name,
        k=k,
        silhouette=silhouette_score(data.test, groups),
        ari=adjusted_rand_score(data.labels, groups) if data.labels is not None else "",
    )


def evaluate(model: Quantizer, data: Dataset) -> dict:
    model.fit(data.train)
    codes = model.encode(data.test)
    payload = pack(codes)
    restored = model.decode(unpack(payload, len(codes), model.levels))
    errors = ((data.test - restored) ** 2).mean(axis=1)
    train_restored = model.decode(model.encode(data.train))
    return dict(
        dataset=data.name,
        bits=2 * model.levels,
        method=type(model).__name__,
        seed=model.seed,
        mse=errors.mean(),
        train_mse=np.mean((data.train - train_restored) ** 2),
        rmse=np.sqrt(errors.mean()),
        nmse=errors.mean() / np.mean(data.test**2),
        p95_mse=np.quantile(errors, 0.95),
        parameters=model.parameters,
        code_bytes=len(payload),
        used_codes=len(np.unique(codes, axis=0)),
    )


def summarize(rows: list[dict]) -> list[dict]:
    summary = []
    groups: dict[tuple, list[dict]] = {}
    for run in rows:
        key = run["dataset"], run["bits"], run["method"]
        groups.setdefault(key, []).append(run)
    for group in groups.values():
        row = {key: group[0][key] for key in ("dataset", "bits", "method")}
        for key in (
            "mse",
            "train_mse",
            "rmse",
            "nmse",
            "p95_mse",
            "parameters",
            "used_codes",
            "code_bytes",
        ):
            row[key] = np.mean([r[key] for r in group])
        row["mse_std"] = np.std([r["mse"] for r in group], ddof=1)
        summary.append(row)
    return summary


def save(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: round(float(v), 8) if isinstance(v, float) else v
                    for k, v in row.items()
                }
            )


def main() -> None:
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
    OUT.mkdir(exist_ok=True)
    metrics, rows = [], []
    with threadpool_limits(limits=1):
        random, clusters = controls()
        for data in (random, news(), clusters):
            metrics.append(cluster_metrics(data))
            for levels in (3, 4):
                for method in METHODS:
                    for seed in SEEDS:
                        rows.append(evaluate(method(levels, seed), data))
            print(f"{data.name}: done", flush=True)
    save(OUT / "clusters.csv", metrics)
    save(OUT / "runs.csv", rows)
    summary = summarize(rows)
    save(OUT / "summary.csv", summary)
    for row in summary:
        print(
            f"{row['dataset']:9} {row['bits']} bits {row['method']:9} "
            f"MSE {row['mse']:.5f} +/- {row['mse_std']:.5f}"
        )


if __name__ == "__main__":
    main()
