"""Binary aggregation from anonymous votes, without access to gold labels."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Votes:
    task: np.ndarray
    worker: np.ndarray
    label: np.ndarray
    ids: pd.Index
    workers: pd.Index

    @classmethod
    def encode(cls, frame: pd.DataFrame) -> "Votes":
        task, ids = pd.factorize(frame.task, sort=True)
        worker, workers = pd.factorize(frame.worker, sort=True)
        return cls(task, worker, frame.label.to_numpy(dtype=int), ids, workers)


def majority_vote(votes: Votes, weights: np.ndarray | None = None) -> np.ndarray:
    """Break ties by raw majority, then by the global vote frequency."""
    signs = 2 * votes.label - 1
    margin = np.bincount(votes.task, weights=signs)
    if weights is not None:
        weighted = np.bincount(votes.task, weights=signs * weights[votes.worker])
        margin = np.where(np.abs(weighted) < 1e-12, margin, weighted)
    return np.where(margin == 0, signs.sum() > 0, margin > 0).astype(int)


def worker_weights(votes: Votes, strength: float = 10.0) -> np.ndarray:
    """Shrink leave-one-out agreement toward the pooled agreement rate."""
    signs = 2 * votes.label - 1
    others = np.bincount(votes.task, weights=signs)[votes.task] - signs
    counts = np.bincount(votes.worker, weights=others != 0)
    hits = np.bincount(votes.worker, weights=others * signs > 0)
    if counts.sum() == 0:
        return np.ones(len(votes.workers))
    prior = hits.sum() / counts.sum()
    rates = (hits + strength * prior) / (counts + strength)
    rates = np.clip(rates, 0.5, 0.99)
    return np.log(rates / (1 - rates))


def dawid_skene(
    votes: Votes, max_iter: int = 300, tol: float = 1e-6
) -> tuple[np.ndarray, list[float]]:
    """Smoothed binary EM. Return P(true class = 1) and convergence history."""
    t, w, y = votes.task, votes.worker, votes.label
    counts = np.bincount(t)
    posterior = (np.bincount(t, weights=y) + 1) / (counts + 2)
    changes = []
    # Each worker has two columns: observed label 0 and observed label 1.
    cell = 2 * w + y
    for _ in range(max_iter):
        scores = []
        for prob in (1 - posterior, posterior):
            # M step: expected counts for a fixed latent class, plus one per cell.
            expected = (
                np.bincount(
                    cell, weights=prob[t], minlength=2 * len(votes.workers)
                ).reshape(-1, 2)
                + 1
            )
            confusion = expected / expected.sum(axis=1, keepdims=True)
            prior = (prob.sum() + 1) / (len(counts) + 2)
            # E step: sum log-likelihoods over the workers assigned to each task.
            scores.append(
                np.log(prior) + np.bincount(t, weights=np.log(confusion[w, y]))
            )
        updated = np.exp(scores[1] - np.logaddexp(*scores))
        changes.append(float(np.max(np.abs(updated - posterior))))
        posterior = updated
        if changes[-1] < tol:
            break
    return posterior, changes
