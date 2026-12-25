"""Small hand-checkable examples. No network or original data required."""

import unittest

import numpy as np
import pandas as pd

from hw2.aggregation import Votes, dawid_skene, majority_vote, worker_weights
from hw2.experiment import compare, metrics


def encode(rows: list[tuple[int, int, int]]) -> Votes:
    return Votes.encode(pd.DataFrame(rows, columns=["task", "worker", "label"]))


class AggregationTests(unittest.TestCase):
    def test_tie_uses_global_frequency(self) -> None:
        votes = encode([(1, 1, 1), (1, 2, 0), (2, 1, 1)])
        np.testing.assert_array_equal(majority_vote(votes), [1, 1])

    def test_weighted_minority_can_win(self) -> None:
        votes = encode([(0, 3, 1), (0, 1, 0), (0, 2, 0)])
        self.assertEqual(majority_vote(votes)[0], 0)
        self.assertEqual(majority_vote(votes, np.array([1.0, 1.0, 3.0]))[0], 1)

    def test_zero_weights_recover_majority(self) -> None:
        votes = encode([(0, 1, 1), (1, 1, 0)])
        np.testing.assert_array_equal(majority_vote(votes, np.zeros(1)), [1, 0])

    def test_single_vote_is_not_self_confirmation(self) -> None:
        votes = encode([(0, 1, 1), (1, 2, 0)])
        np.testing.assert_array_equal(worker_weights(votes), [1.0, 1.0])

    def test_leave_one_out_skips_tied_peers(self) -> None:
        votes = encode([(0, 1, 0), (0, 2, 0), (0, 3, 1), (1, 1, 1), (1, 2, 1)])
        # Only worker 3 has a non-tied reference for task 0, and disagrees.
        weights = worker_weights(votes, strength=1)
        np.testing.assert_allclose(weights, [np.log(5), np.log(5), 0])

    def test_em_preserves_order_and_orientation(self) -> None:
        rows = [(task, w, task % 2) for task in range(20) for w in range(4)]
        rows.extend((task, 4, 1 - task % 2) for task in range(20))
        prob, history = dawid_skene(encode(rows))
        self.assertLess(history[-1], 1e-6)
        np.testing.assert_array_equal(prob >= 0.5, np.arange(20) % 2)
        np.testing.assert_allclose(prob, dawid_skene(encode(rows[::-1]))[0])

    def test_metrics_and_confusion(self) -> None:
        result = metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]))
        self.assertEqual(result["accuracy"], 0.75)
        self.assertEqual(result["fp"], 1)
        self.assertAlmostEqual(result["macro_f1"], (2 / 3 + 0.8) / 2)

    def test_identical_predictions_have_zero_difference(self) -> None:
        truth = np.arange(20) % 2
        report = compare(truth, dict.fromkeys(("MV", "WMV", "DS"), truth))
        self.assertTrue((report[["difference", "low", "high"]] == 0).all().all())
