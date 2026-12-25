"""Fixed-rate product, additive and tree-structured vector quantization."""

from abc import ABC, abstractmethod

import numpy as np
from sklearn.cluster import KMeans

K = 4


def distances(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    return (
        (x * x).sum(axis=-1, keepdims=True)
        + (centers * centers).sum(axis=1)
        - 2 * (x @ centers.T)
    )


def kmeans(x: np.ndarray, seed: int) -> np.ndarray:
    k = min(K, len(x))
    if k < K or len(np.unique(x[:K], axis=0)) < K:
        distinct = np.unique(x, axis=0)
        if len(distinct) <= K:
            return distinct
    return KMeans(n_clusters=K, n_init=3, random_state=seed).fit(x).cluster_centers_


class Quantizer(ABC):
    def __init__(self, levels: int, seed: int) -> None:
        self.levels = levels
        self.seed = seed

    @abstractmethod
    def fit(self, x: np.ndarray) -> None: ...

    @abstractmethod
    def encode(self, x: np.ndarray) -> np.ndarray: ...

    @abstractmethod
    def decode(self, codes: np.ndarray) -> np.ndarray: ...

    @property
    @abstractmethod
    def parameters(self) -> int: ...


class Product(Quantizer):
    def fit(self, x: np.ndarray) -> None:
        blocks = np.split(x, self.levels, axis=1)
        self.books = [kmeans(block, self.seed + i) for i, block in enumerate(blocks)]

    def encode(self, x: np.ndarray) -> np.ndarray:
        blocks = np.split(x, self.levels, axis=1)
        return np.column_stack(
            [
                distances(xi, book).argmin(1)
                for xi, book in zip(blocks, self.books, strict=True)
            ]
        )

    def decode(self, codes: np.ndarray) -> np.ndarray:
        return np.hstack([book[codes[:, i]] for i, book in enumerate(self.books)])

    @property
    def parameters(self) -> int:
        return sum(book.size for book in self.books)


class Additive(Quantizer):
    """Residual initialization followed by joint least squares and beam search."""

    def fit(self, x: np.ndarray) -> None:
        residual = x.copy()
        books = []
        for i in range(self.levels):
            book = kmeans(residual, self.seed + i)
            # Preserve a rectangular codebook even for degenerate inputs.
            book = book[np.arange(K) % len(book)]
            residual -= book[distances(residual, book).argmin(1)]
            books.append(book)
        self.books = np.stack(books)
        codes = self.encode(x)
        for _ in range(8):
            # Each row selects one full-dimensional word from each book.
            design = np.zeros((len(x), self.levels * K))
            design[np.arange(len(x))[:, None], codes + K * np.arange(self.levels)] = 1
            words = np.linalg.lstsq(design, x, rcond=None)[0]
            self.books = words.reshape(self.levels, K, -1)
            candidates = self.encode(x)
            improved = ((x - self.decode(candidates)) ** 2).sum(1) < (
                (x - self.decode(codes)) ** 2
            ).sum(1)
            if not improved.any():
                break
            codes[improved] = candidates[improved]

    def encode(self, x: np.ndarray) -> np.ndarray:
        rows = np.arange(len(x))[:, None]
        sums = np.zeros((len(x), 1, x.shape[1]))
        paths = np.zeros((len(x), 1), dtype=int)
        for book in self.books:
            costs = distances(x[:, None, :] - sums, book).reshape(len(x), -1)
            keep = costs.argsort(axis=1, kind="stable")[:, :8]
            parent, index = np.divmod(keep, K)
            sums = sums[rows, parent] + book[index]
            paths = paths[rows, parent] * K + index
        powers = K ** np.arange(self.levels - 1, -1, -1)
        return (paths[:, 0, None] // powers) % K

    def decode(self, codes: np.ndarray) -> np.ndarray:
        return self.books[np.arange(self.levels), codes].sum(axis=1)

    @property
    def parameters(self) -> int:
        return self.books.size


class Tree(Quantizer):
    """Route by the nearest child at each node, reconstruct by leaf centroid."""

    def fit(self, x: np.ndarray) -> None:
        self.nodes: dict[tuple[int, ...], np.ndarray] = {}
        self._split(x, ())

    def _split(self, x: np.ndarray, path: tuple[int, ...]) -> None:
        centers = kmeans(x, self.seed + len(self.nodes))
        self.nodes[path] = centers
        if len(path) + 1 < self.levels:
            labels = distances(x, centers).argmin(1)
            for i in range(len(centers)):
                self._split(x[labels == i], (*path, i))

    def encode(self, x: np.ndarray) -> np.ndarray:
        codes = np.empty((len(x), self.levels), dtype=int)
        for row, point in enumerate(x):
            path: tuple[int, ...] = ()
            for depth in range(self.levels):
                child = int(distances(point, self.nodes[path]).argmin())
                codes[row, depth] = child
                path = (*path, child)
        return codes

    def decode(self, codes: np.ndarray) -> np.ndarray:
        return np.stack([self.nodes[tuple(row[:-1])][row[-1]] for row in codes])

    @property
    def parameters(self) -> int:
        return sum(centers.size for centers in self.nodes.values())
