"""Generate two controls and build topical LSA embeddings from AG News."""

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent
DIM = 48
TRAIN = 2048
TEST = 512
SEED = 42
GROUP = 8
URL = (
    "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/"
)
HASHES = {
    "train": "76a0a2d2f92b286371fe4d4044640910a04a803fdd2538e0f3f29a5c6f6b672e",
    "test": "521465c2428ed7f02f8d6db6ffdd4b5447c1c701962353eb2c40d548c3c85699",
}


@dataclass
class Dataset:
    name: str
    train: np.ndarray
    test: np.ndarray
    labels: np.ndarray | None = None

    def scaled(self) -> "Dataset":
        mean = self.train.mean(axis=0)
        scale = np.sqrt(np.mean((self.train - mean) ** 2))
        return Dataset(
            self.name,
            (self.train - mean) / scale,
            (self.test - mean) / scale,
            self.labels,
        )


def download(split: str) -> Path:
    path = ROOT / "data" / f"{split}.csv"
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        content = path.read_bytes()
    else:
        with urlopen(URL + path.name, timeout=120) as response:
            content = response.read()
    if hashlib.sha256(content).hexdigest() != HASHES[split]:
        raise ValueError(f"Unexpected file contents: {path}")
    if not path.exists():
        path.write_bytes(content)
    return path


def digests(split: str, size: int, seen: set[str]) -> tuple[list[str], np.ndarray]:
    rng = np.random.default_rng(SEED)
    by_topic: list[list[str]] = [[] for _ in range(4)]
    with download(split).open(encoding="utf-8", newline="") as file:
        for category, title, body in csv.reader(file):
            text = " ".join((title + " " + body).lower().split())
            if text not in seen:
                by_topic[int(category) - 1].append(text)
                seen.add(text)
    docs = []
    for articles in by_topic:
        indices = rng.choice(len(articles), size=(size // 4, GROUP), replace=False)
        docs.extend(" ".join(articles[i] for i in row) for row in indices)
    return docs, np.repeat(np.arange(4), size // 4)


def news() -> Dataset:
    seen: set[str] = set()
    train, _ = digests("train", TRAIN, seen)
    test, labels = digests("test", TEST, seen)
    tfidf = TfidfVectorizer(
        stop_words="english",
        min_df=4,
        max_df=0.8,
        max_features=18000,
        sublinear_tf=True,
    )
    svd = TruncatedSVD(n_components=DIM, random_state=SEED, n_iter=8)
    x = normalize(svd.fit_transform(tfidf.fit_transform(train)))
    y = normalize(svd.transform(tfidf.transform(test)))
    return Dataset("news", x, y, labels).scaled()


def controls() -> tuple[Dataset, Dataset]:
    rng = np.random.default_rng(SEED)
    x = rng.standard_normal((TRAIN + TEST, DIM))
    centers = rng.standard_normal((16, DIM))
    ids = np.tile(np.arange(16), (TRAIN + TEST) // 16)
    rng.shuffle(ids[:TRAIN])
    rng.shuffle(ids[TRAIN:])
    blobs = centers[ids] + 0.2 * rng.standard_normal(x.shape)
    return (
        Dataset("random", x[:TRAIN], x[TRAIN:]).scaled(),
        Dataset("clusters", blobs[:TRAIN], blobs[TRAIN:], ids[TRAIN:]).scaled(),
    )
