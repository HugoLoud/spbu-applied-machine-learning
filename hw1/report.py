"""Generate matching tables and figures for all completed runs."""

import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from .data import NAMES


def curves(rows: list[dict], folder: Path) -> None:
    fig = Figure(figsize=(12, 7), layout="constrained")
    fig.suptitle(folder.name, fontsize=16)
    axes = fig.subplots(2, 2)
    epochs = [r["epoch"] for r in rows]
    for ax, metric in zip(axes[0], ("loss", "accuracy"), strict=True):
        for split, color in (("train", "#087e83"), ("val", "#d05b32")):
            ax.plot(
                epochs,
                [r[f"{split}_{metric}"] for r in rows],
                marker="o",
                label=split,
                color=color,
            )
        ax.set_title(metric.capitalize())
        ax.legend()
    axes[0, 1].yaxis.set_major_formatter(PercentFormatter(1))
    for j in range(4):
        rates = [r[f"lr_{j}"] or np.nan for r in rows]
        axes[1, 0].plot(epochs, rates, marker=".", label=f"Group {j}")
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_title("Learning rate")
    axes[1, 0].legend(ncol=2)
    axes[1, 1].bar(epochs, [r["pseudo"] for r in rows], color="#087e83")
    axes[1, 1].set_title("Accepted pseudo-labels")
    for ax in axes.flat:
        ax.set_xlabel("Epoch")
        ax.set_xticks(epochs)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(folder / "training.png", dpi=140)


def confusion(matrix: list[list[int]], folder: Path) -> None:
    fig = Figure(figsize=(8, 7), layout="constrained")
    ax = fig.subplots()
    ax.imshow(matrix, cmap="Blues", vmin=0)
    ax.set_xticks(range(10), NAMES, rotation=40, ha="right")
    ax.set_yticks(range(10), NAMES)
    ax.set(
        xlabel="Predicted",
        ylabel="True",
        title=f"{folder.name} · test · best validation",
    )
    for (i, j), n in np.ndenumerate(matrix):
        ax.text(
            j,
            i,
            str(n),
            ha="center",
            va="center",
            color="white" if n > np.max(matrix) * 0.55 else "#183443",
        )
    fig.savefig(folder / "confusion.png", dpi=140)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def render(root: Path) -> None:
    summary = []
    for path in sorted(root.glob("*/results.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        folder = path.parent
        write_csv(folder / "history.csv", data["history"])
        curves(data["history"], folder)
        confusion(data["test"]["best"]["matrix"], folder)
        for tag, values in data["test"].items():
            summary.append(
                dict(
                    model=folder.name,
                    checkpoint=tag,
                    **{k: v for k, v in values.items() if k != "matrix"},
                )
            )
    if summary:
        write_csv(root / "comparison.csv", summary)
