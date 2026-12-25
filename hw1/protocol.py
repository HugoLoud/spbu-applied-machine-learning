"""Dataset views, pseudo-label rounds and evaluation protocol."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .data import Samples, images, labels, split_indices
from .engine import predict, select


@dataclass
class PseudoLabels:
    positions: torch.Tensor
    targets: torch.Tensor

    @classmethod
    def empty(cls) -> "PseudoLabels":
        return cls(torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long))


class ExperimentData:
    def __init__(self, cfg: dict, smoke: bool) -> None:
        self.cfg = cfg
        self.smoke = smoke
        self.rng = np.random.default_rng(cfg["seed"])
        if smoke:
            self.x, self.y = self._fake(1100), np.arange(1100) % 10
            self.pool = self._fake(32)
        else:
            self.x, self.y = images("train"), labels("train")
            self.pool = images("unlabeled")
        self.train, val = split_indices(self.y, cfg["seed"])
        if smoke:
            self.train, val = self.train[::3], val[::40]
        self.ids = np.sort(
            self.rng.choice(len(self.pool), cfg["unlabeled"], replace=False)
        )
        self.validation = self.batches(Samples(self.x, val, self.y[val]))

    def _fake(self, n: int) -> np.ndarray:
        return self.rng.integers(0, 256, (n, 96, 96, 3), dtype=np.uint8)

    def batches(self, ds: Dataset, shuffle: bool = False) -> DataLoader:
        return DataLoader(
            ds, batch_size=self.cfg["batch_size"], shuffle=shuffle, num_workers=0
        )

    def training(self, level: int, pseudo: PseudoLabels) -> DataLoader:
        ds: Dataset = Samples(self.x, self.train, self.y[self.train], level)
        if len(pseudo.positions):
            ds = ds + Samples(
                self.pool,
                self.ids[pseudo.positions.numpy()],
                pseudo.targets.numpy(),
                level,
                self.cfg["pseudo_weight"],
            )
        return self.batches(ds, True)

    def relabel(self, net: nn.Module, path: Path) -> PseudoLabels:
        candidates = Samples(self.pool, self.ids, np.full(len(self.ids), -1))
        prob = predict(net, self.batches(candidates), self.cfg["device"])
        chosen, targets = select(prob, self.cfg["threshold"], self.cfg["class_cap"])
        # Record original STL-10 indices, not offsets in the candidate subset.
        np.savez(
            path,
            ids=self.ids[chosen.numpy()],
            labels=targets.numpy(),
            confidence=prob[chosen, targets].numpy(),
        )
        return PseudoLabels(chosen, targets)

    def test(self) -> DataLoader:
        if self.smoke:
            x, y = self._fake(20), np.arange(20) % 10
        else:
            x, y = images("test"), labels("test")
        return self.batches(Samples(x, np.arange(len(y)), y))
