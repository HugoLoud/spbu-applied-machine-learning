"""Reproduce the full comparison with python -m hw2.experiment."""

import json
from itertools import combinations

import numpy as np
import pandas as pd

from .aggregation import Votes, dawid_skene, majority_vote, worker_weights
from .dataset import ROOT, load

OUT = ROOT / "results"
METHODS = ("MV", "WMV", "DS")


def describe(v: Votes, gold: pd.Series) -> dict:
    n = np.bincount(v.task)
    yes = np.bincount(v.task, weights=v.label)
    load_counts = np.bincount(v.worker)
    valid = n >= 2
    pairs = n * (n - 1) / 2
    match = 1 - yes * (n - yes) / np.maximum(pairs, 1)
    p = v.label.mean()
    agreement = np.average(match[valid], weights=pairs[valid])
    chance = p**2 + (1 - p) ** 2
    # Compare agreement at fixed redundancy to avoid a sample-size artifact.
    five = n == 5
    gold_mask = v.ids.isin(gold.index)
    return {
        "votes": len(v.label),
        "tasks": len(n),
        "workers": len(load_counts),
        "gold": len(gold),
        "gold_positive": gold.mean(),
        "vote_positive": p,
        "redundancy": np.bincount(n)[1:].tolist(),
        "mean_redundancy": n.mean(),
        "load_quantiles": np.quantile(
            load_counts, [0, 0.25, 0.5, 0.75, 0.9, 1]
        ).tolist(),
        "load_mean": load_counts.mean(),
        "top_10_share": np.sort(load_counts)[
            -int(np.ceil(len(load_counts) * 0.1)) :
        ].sum()
        / len(v.label),
        "pair_agreement": agreement,
        "chance_adjusted": (agreement - chance) / (1 - chance),
        "unanimous_multiple": (match[valid] == 1).mean(),
        "five_gold_unanimous": (match[five & gold_mask] == 1).mean(),
        "five_other_unanimous": (match[five & ~gold_mask] == 1).mean(),
        "five_split": np.bincount(
            np.minimum(yes[five], 5 - yes[five]).astype(int)
        ).tolist(),
        "ties": int((2 * yes == n).sum()),
    }


def metrics(truth: np.ndarray, pred: np.ndarray) -> dict:
    cm = np.bincount(2 * truth + pred, minlength=4).reshape(2, 2)
    tn, fp, fn, tp = cm.ravel().tolist()
    f1 = 2 * cm.diagonal() / np.maximum(cm.sum(0) + cm.sum(1), 1)
    return dict(
        accuracy=(truth == pred).mean(),
        macro_f1=f1.mean(),
        precision=tp / max(tp + fp, 1),
        recall=tp / max(tp + fn, 1),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
    )


def compare(truth: np.ndarray, predictions: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(42)
    for a, b in combinations(METHODS, 2):
        delta = (predictions[b] == truth).astype(int) - (
            predictions[a] == truth
        ).astype(int)
        # Sampling counts of {-1, 0, 1} is equivalent to resampling paired tasks.
        freq = np.bincount(delta + 1, minlength=3) / len(delta)
        sample = rng.multinomial(len(delta), freq, size=10000)
        low, high = np.quantile(
            (sample[:, 2] - sample[:, 0]) / len(delta), [0.025, 0.975]
        )
        rows.append(
            dict(
                method=b,
                baseline=a,
                wins=(delta > 0).sum(),
                losses=(delta < 0).sum(),
                difference=delta.mean(),
                low=low,
                high=high,
            )
        )
    return pd.DataFrame(rows)


def main() -> None:
    frame, gold = load()
    v = Votes.encode(frame)
    weights = worker_weights(v)
    posterior, changes = dawid_skene(v)
    predictions = {
        "MV": majority_vote(v),
        "WMV": majority_vote(v, weights),
        "DS": (posterior >= 0.5).astype(int),
    }
    # Gold labels first enter the pipeline here, after all predictions are fixed.
    idx = v.ids.get_indexer(gold.index)
    if (idx < 0).any():
        raise ValueError("Gold tasks without votes.")
    truth = gold.to_numpy(dtype=int)
    test = {k: p[idx] for k, p in predictions.items()}
    report = describe(v, gold)
    report.update(
        iterations=len(changes),
        max_change=changes[-1],
        zero_weights=int((weights == 0).sum()),
    )
    result = pd.DataFrame({k: metrics(truth, p) for k, p in test.items()}).T
    result = result.astype({k: int for k in ("tn", "fp", "fn", "tp")})
    pairs = compare(truth, test)
    n = np.bincount(v.task)[idx]
    yes = np.bincount(v.task, weights=v.label)[idx]
    groups = []
    for minority in range(3):
        mask = (n == 5) & (np.minimum(yes, n - yes) == minority)
        groups.append(
            dict(
                split=f"{5 - minority}:{minority}",
                tasks=mask.sum(),
                **{k: (p[mask] == truth[mask]).mean() for k, p in test.items()},
            )
        )
    OUT.mkdir(exist_ok=True)
    (OUT / "statistics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    result.to_csv(OUT / "metrics.csv", index_label="method", float_format="%.8f")
    pairs.to_csv(OUT / "paired.csv", index=False, float_format="%.8f")
    pd.DataFrame(groups).to_csv(OUT / "agreement.csv", index=False, float_format="%.8f")
    pd.DataFrame({"task": gold.index, "gold": truth, **test}).to_csv(
        ROOT / "data" / "predictions.csv", index=False
    )
    print(result.round(4))
    print(pairs.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
