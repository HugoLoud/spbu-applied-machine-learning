"""Simulate an interruption between pseudo-label rounds."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from hw1.models import MODELS
from hw1.train import fit, load, save


class ResumeTests(unittest.TestCase):
    def test_resume_matches_uninterrupted_run(self) -> None:
        cfg = json.loads(Path("hw1/config.json").read_text(encoding="utf-8"))
        cfg.update(device="cpu", unlabeled=32, threshold=0, epochs_per_stage=[1] * 6)
        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            target = Path(tmp)
            full, resumed = target / "full", target / "resumed"

            def interrupt(state: dict, path: Path) -> None:
                save(state, path)
                if path.name == "last.pt" and len(state["log"]) == 5:
                    raise InterruptedError

            fit(MODELS[1], cfg, full, True, "cpu")
            with patch("hw1.train.save", side_effect=interrupt):
                with self.assertRaises(InterruptedError):
                    fit(MODELS[1], cfg, resumed, True, "cpu")
            fit(MODELS[1], cfg, resumed, True, "cpu")
            expected = load(full / "last.pt")
            actual = load(resumed / "last.pt")
            self.assertEqual(len(actual["log"]), 6)
            self.assertEqual(len(actual["chosen"]), 32)
            for key in ("model", "chosen", "targets"):
                torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
