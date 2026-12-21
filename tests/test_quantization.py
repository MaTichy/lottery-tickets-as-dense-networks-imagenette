"""Verify CPU quantization without training data or external checkpoints."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.ao.nn import quantized as nnq

from benchmarks import cpu


@unittest.skipUnless(
    "x86" in torch.backends.quantized.supported_engines, "Requires the x86 backend"
)
class QuantizationTests(unittest.TestCase):
    def setUp(self):
        old = torch.backends.quantized.engine
        self.addCleanup(setattr, torch.backends.quantized, "engine", old)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.backends.quantized.engine = "x86"
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            self.model = cpu.SimpleViT(
                dim=16, width=8, depth=1, heads=2, attention_width=4, scale_width=8
            ).eval()
            self.x = torch.randn(2, 3, 16, 16)
            self.y = torch.tensor([3, 5])

    def test_roundtrip(self):
        with torch.inference_mode():
            original = self.model(self.x).clone()
        q = cpu.calibrate(self.model, [self.x])
        linear = [m for m in q.modules() if isinstance(m, nnq.Linear)]
        self.assertEqual(len(linear), 6)
        for m in linear:
            self.assertEqual(m.weight().dtype, torch.qint8)
            self.assertEqual(m.weight().q_per_channel_axis(), 0)
        with tempfile.TemporaryDirectory() as tmp:
            for model, int8 in ((self.model, False), (q, True)):
                file = Path(tmp) / "weights.pt"
                cpu.save_export(model, file)
                with patch.object(
                    cpu,
                    "architecture",
                    side_effect=lambda: cpu.SimpleViT(
                        dim=16, width=8, depth=1, heads=2, attention_width=4, scale_width=8
                    ),
                ):
                    loaded = cpu.load_export(file, int8=int8)
                with torch.inference_mode():
                    torch.testing.assert_close(loaded(self.x), model(self.x), rtol=0, atol=0)
                    self.assertTrue(torch.isfinite(loaded(self.x)).all())

        torch.testing.assert_close(self.model(self.x), original, rtol=0, atol=0)
        scores = cpu.validate((self.model, q), [(self.x, self.y)])
        self.assertEqual(scores["total"], 2)
        self.assertLessEqual(scores["changes"], scores["total"])

    def test_missing_calibration_and_training_mode(self):
        with self.assertRaises(ValueError):
            cpu.calibrate(self.model, [])
        with self.assertRaises(ValueError):
            cpu.calibrate(self.model.train(), [self.x])
        self.assertFalse(any(m._forward_hooks for m in self.model.modules()))

    def test_wrong_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "test.pt"
            file.write_bytes(b"unexpected checkpoint")
            with self.assertRaisesRegex(ValueError, "archived"):
                cpu.run(file, Path(tmp), Path(tmp) / "out")


class RecordedBenchmarkTests(unittest.TestCase):
    def test_measurement_consistency(self):
        results = Path(__file__).resolve().parents[1] / "results"
        report = json.loads((results / "cpu.json").read_text())
        self.assertEqual(report["checkpoint_sha256"], cpu.CHECKSUM)
        self.assertEqual(report["parameters"], 28046826)
        self.assertEqual(report["int8_linear"], 50)
        cpu.check_reference(report["validation"])
        counts = report["validation"]["correct"]
        self.assertLessEqual(abs(counts[0] - counts[1]), report["validation"]["changes"])
        runtime = json.loads((results / "runtime.json").read_text())
        self.assertEqual(set(runtime), {"eager_1", "frozen_1", "eager_4", "frozen_4"})
        for by_batch in runtime.values():
            self.assertEqual(set(by_batch), {"1", "8"})
            for batch in by_batch.values():
                self.assertEqual(len(batch["median_ms"]), 2)
                for median, tail in zip(batch["median_ms"], batch["p90_ms"], strict=True):
                    self.assertGreater(median, 0)
                    self.assertLessEqual(median, tail)
        memory = json.loads((results / "memory.json").read_text())
        for fmt in ("fp32", "int8"):
            self.assertEqual(len(memory[fmt]), 3)
            for before, after, peak in memory[fmt]:
                self.assertGreater(min(before, after), 0)
                self.assertGreaterEqual(peak, max(before, after))
