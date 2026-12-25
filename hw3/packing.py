"""Pack quaternary indices into a continuous two-bit stream."""

import numpy as np


def pack(codes: np.ndarray) -> bytes:
    if codes.dtype.kind not in "ui" or np.any((codes < 0) | (codes > 3)):
        raise ValueError("Expected integer codes in [0, 3].")
    values = codes.ravel().astype(np.uint8)
    bits = (values[:, None] >> np.array([1, 0], dtype=np.uint8)) & 1
    return np.packbits(bits).tobytes()


def unpack(payload: bytes, count: int, levels: int) -> np.ndarray:
    length = 2 * count * levels
    if len(payload) != (length + 7) // 8:
        raise ValueError("Unexpected payload length.")
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8), count=length)
    return (2 * bits[::2] + bits[1::2]).reshape(count, levels).astype(int)
