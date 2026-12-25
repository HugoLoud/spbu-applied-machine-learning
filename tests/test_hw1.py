"""Small offline regression tests for the experiment protocol."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from hw1.data import images, pipeline, split_indices
from hw1.engine import metrics, select
from hw1.models import MODELS, build, optimizer_for, unfreeze
from hw1.train import load, save


class ProtocolTests(unittest.TestCase):
    def test_stratified_split(self) -> None:
        y = np.arange(5000) % 10
        train, val = split_indices(y, 42)
        self.assertEqual(len(set(train) & set(val)), 0)
        np.testing.assert_array_equal(np.bincount(y[train]), [400] * 10)
        np.testing.assert_array_equal(np.bincount(y[val]), [100] * 10)
        np.testing.assert_array_equal(train, split_indices(y, 42)[0])

    def test_image_orientation(self) -> None:
        with TemporaryDirectory() as tmp, patch("hw1.data.ROOT", Path(tmp)):
            raw = np.zeros((3, 96, 96), np.uint8)
            raw[1, 21, 14] = 123
            raw.tofile(Path(tmp, "train_X.bin"))
            pixel = images("train")[0, 14, 21, 1]
            self.assertEqual(pixel, 123)

    def test_pseudo_threshold_and_per_class_cap(self) -> None:
        probs = torch.tensor([[0.93, 0.07], [0.98, 0.02], [0.45, 0.55], [0.1, 0.9]])
        ids, labels = select(probs, 0.9, 1)
        self.assertEqual(ids.tolist(), [1, 3])
        self.assertEqual(labels.tolist(), [0, 1])
        self.assertEqual(len(select(probs, 0.99, 2)[0]), 0)

    def test_metrics_with_missing_prediction(self) -> None:
        result = metrics(np.array([[2, 0], [1, 0]]))
        self.assertAlmostEqual(result["accuracy"], 2 / 3)
        self.assertAlmostEqual(result["macro_f1"], 0.4)

    def test_groups_and_learning_rates(self) -> None:
        for name in MODELS:
            model, blocks = build(name, False)
            opt = optimizer_for(blocks, 1e-3)
            params = [id(p) for g in opt.param_groups for p in g["params"]]
            self.assertCountEqual(params, [id(p) for p in model.parameters()])
            rates = [g["lr"] for g in opt.param_groups]
            self.assertEqual(rates, sorted(rates, reverse=True))
            for stage in range(4):
                unfreeze(blocks, stage)
                for i, block in enumerate(blocks):
                    self.assertEqual(block.training, i <= stage)
                    for param in block.parameters():
                        self.assertEqual(param.requires_grad, i <= stage)

    def test_validation_is_deterministic(self) -> None:
        sample = np.zeros((96, 96, 3), dtype=np.uint8)
        transform = pipeline(0)
        torch.testing.assert_close(transform(sample), transform(sample))

    def test_checkpoint_roundtrip(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "last.pt")
            save({"epoch": 3}, path)
            save({"epoch": 4}, path)
            self.assertEqual(load(path)["epoch"], 4)
