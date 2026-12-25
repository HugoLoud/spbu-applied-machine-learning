"""Small deterministic tests with no network access."""

import os
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from hw3.datasets import Dataset, controls
from hw3.experiment import METHODS, evaluate
from hw3.packing import pack, unpack
from hw3.quantizers import Additive, Product, Tree, distances


class QuantizationTests(unittest.TestCase):
    def setUp(self) -> None:
        os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
        self.enterContext(threadpool_limits(1))
        self.x = np.random.default_rng(42).standard_normal((80, 12))

    def test_distance_formula(self) -> None:
        actual = distances(self.x, self.x[:4])
        expected = ((self.x[:, None] - self.x[:4]) ** 2).sum(axis=2)
        np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_roundtrip_with_padding(self) -> None:
        for levels in (3, 4):
            codes = np.arange(7 * levels).reshape(7, levels) % 4
            payload = pack(codes)
            self.assertEqual(len(payload), (codes.size * 2 + 7) // 8)
            np.testing.assert_array_equal(unpack(payload, 7, levels), codes)

    def test_invalid_payload(self) -> None:
        with self.assertRaises(ValueError):
            pack(np.array([[4]]))
        with self.assertRaises(ValueError):
            unpack(b"", 2, 4)

    def test_product_concatenates_blocks(self) -> None:
        model = Product(2, 42)
        model.books = [np.array([[2, 3], [5, 7]]), np.array([[11, 13], [17, 19]])]
        np.testing.assert_array_equal(
            model.decode(np.array([[1, 0]])), [[5, 7, 11, 13]]
        )

    def test_additive_sums_words(self) -> None:
        model = Additive(2, 42)
        model.books = np.array(
            [[[1, 0], [4, 0], [7, 0], [8, 0]], [[0, 2], [0, 3], [0, 5], [0, 7]]]
        )
        x = np.array([[3.9, 5.1]])
        np.testing.assert_array_equal(model.decode(model.encode(x)), [[4, 5]])

    def test_tree_uses_selected_child(self) -> None:
        model = Tree(2, 42)
        model.nodes = {
            (): np.array([[0.0], [10.0]]),
            (0,): np.array([[-1.0], [1.0]]),
            (1,): np.array([[9.0], [11.0]]),
        }
        codes = model.encode(np.array([[8.0], [1.5]]))
        np.testing.assert_array_equal(codes, [[1, 0], [0, 1]])
        np.testing.assert_array_equal(model.decode(codes), [[9.0], [1.0]])

    def test_constant_data(self) -> None:
        for method in METHODS:
            model = method(3, 42)
            x = np.ones((10, 12))
            model.fit(x)
            np.testing.assert_allclose(model.decode(model.encode(x)), x, atol=1e-10)

    def test_scaling_uses_training_set(self) -> None:
        data = Dataset(
            "tiny", np.array([[0.0, 2.0], [2.0, 4.0]]), np.array([[5.0, 8.0]])
        ).scaled()
        np.testing.assert_allclose(data.test, [[4.0, 5.0]])

    def test_all_methods_on_holdout(self) -> None:
        data = Dataset("small", self.x[:64], self.x[64:])
        for method in METHODS:
            model = method(3, 42)
            result = evaluate(model, data)
            self.assertEqual(result["code_bytes"], 12)
            codes = model.encode(data.test)
            self.assertEqual(codes.shape, (16, 3))
            self.assertTrue(((0 <= codes) & (codes < 4)).all())
            self.assertAlmostEqual(
                result["mse"], np.mean((data.test - model.decode(codes)) ** 2)
            )

    def test_reproducible_controls(self) -> None:
        for a, b in zip(controls(), controls(), strict=True):
            np.testing.assert_array_equal(a.train, b.train)
            self.assertAlmostEqual(np.mean(a.train**2), 1)
