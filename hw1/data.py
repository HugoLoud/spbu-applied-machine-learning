"""STL-10 binary reader and reproducible training views."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.datasets import STL10
from torchvision.datasets.utils import download_and_extract_archive

ROOT = Path("data/stl10_binary")
NAMES = "airplane bird car cat deer dog horse monkey ship truck".split()


def prepare() -> None:
    sizes = {
        "train_X": 5000 * 27648,
        "train_y": 5000,
        "test_X": 8000 * 27648,
        "test_y": 8000,
        "unlabeled_X": 100000 * 27648,
    }
    for name, size in sizes.items():
        path = ROOT / f"{name}.bin"
        if not path.exists() or path.stat().st_size != size:
            download_and_extract_archive(
                "https://ai.stanford.edu/~acoates/stl10/stl10_binary.tar.gz",
                str(ROOT.parent),
                md5=STL10.tgz_md5,
            )
            break


def images(split: str) -> np.ndarray:
    raw = np.memmap(ROOT / f"{split}_X.bin", dtype=np.uint8, mode="r")
    # Stanford stores each channel in column-major order.
    return raw.reshape(-1, 3, 96, 96).transpose(0, 3, 2, 1)


def labels(split: str) -> np.ndarray:
    return np.fromfile(ROOT / f"{split}_y.bin", dtype=np.uint8).astype(int) - 1


def split_indices(y: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    groups = np.stack([rng.permutation(np.flatnonzero(y == k)) for k in range(10)])
    return groups[:, 100:].flatten(), groups[:, :100].flatten()


def pipeline(level: int) -> T.Compose:
    ops = [Image.fromarray]
    if level:
        ops.append(T.RandomHorizontalFlip())
    if level >= 2:
        ops.append(T.RandomCrop(96, padding=6, padding_mode="reflect"))
    if level >= 3:
        ops.append(T.ColorJitter(0.18, 0.18, 0.15))
    ops.extend(
        [T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]
    )
    if level >= 4:
        ops.append(T.RandomErasing(p=0.15, scale=(0.02, 0.12)))
    return T.Compose(ops)


class Samples(Dataset):
    def __init__(
        self,
        x: np.ndarray,
        ids: np.ndarray,
        targets: np.ndarray,
        level: int = 0,
        weight: float = 1.0,
    ) -> None:
        self.x, self.ids, self.targets = x, ids, targets
        self.transform = pipeline(level)
        self.weight = weight

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int, float]:
        return self.transform(self.x[self.ids[i]]), int(self.targets[i]), self.weight
