"""Precision checks that need neither a GPU nor the trained states."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import torch

import demo
from benchmarks import cpu, precision


class TestPrecision(unittest.TestCase):
    def test_packed_codes_use_low_bits_first(self):
        for bits, pattern, byte in [(2, [0, 1, 2, 3], 228), (4, [0, 15], 240)]:
            x = torch.tensor([pattern], dtype=torch.float32)
            parts = precision.pack_rows(x, bits)
            self.assertEqual(parts["packed"][0, 0, 0].item(), byte)
            self.assertEqual(parts["packed"].numel(), bits * 4)
            self.assertTrue(torch.equal(precision.unpack_rows(parts, bits, x.shape), x))

    def test_constants_and_partial_groups(self):
        for bits in (2, 4):
            for width in (1, 32, 82, 168):
                x = torch.stack(
                    [
                        torch.zeros(width),
                        torch.ones(width),
                        torch.full((width,), -2.0),
                        torch.linspace(-1, 1, width),
                    ]
                )
                parts = precision.pack_rows(x, bits)
                y = precision.unpack_rows(parts, bits, x.shape)
                self.assertEqual(y.shape, x.shape)
                self.assertTrue(torch.equal(x[0], y[0]))
                tol = parts["scale"].float().repeat_interleave(precision.GROUP, dim=1)[:, :width]
                self.assertTrue(((x - y).abs() <= tol * 0.51).all())

    def test_invalid_inputs(self):
        for x, b in (
            (torch.ones(1, 1), 3),
            (torch.ones(1), 4),
            (torch.zeros(0, 1), 2),
            (torch.tensor([[torch.nan]]), 2),
        ):
            with self.assertRaises(ValueError):
                precision.pack_rows(x, b)
        for key in ("zero", "packed", "scale"):
            parts = precision.pack_rows(torch.ones(1, 33), 4)
            parts[key] = parts[key][:, :1]
            with self.assertRaises(ValueError):
                precision.unpack_rows(parts, 4, (1, 33))

    def test_results_share_source_and_targets(self):
        root = Path(__file__).resolve().parents[1] / "results"
        p = json.loads((root / "precision.json").read_text())
        c = json.loads((root / "cpu.json").read_text())
        self.assertEqual(c["checkpoint_sha256"], cpu.CHECKSUM)
        self.assertEqual(p["source_sha256"], cpu.CHECKSUM)
        self.assertEqual(p["group"], precision.GROUP)
        self.assertEqual(p["targets"], c["validation"]["total"])
        self.assertEqual(p["quality"]["fp32"]["correct"], c["validation"]["correct"][0])
        self.assertAlmostEqual(
            p["quality"]["fp32"][precision.METRIC], c["validation"][precision.METRIC][0], places=6
        )
        for row in p["quality"].values():
            self.assertLessEqual(
                abs(row["correct"] - p["quality"]["fp32"]["correct"]), row["changes"]
            )
            self.assertLessEqual(row["changes"], p["targets"])
        notes = (root.parent / "benchmarks/README.md").read_text()
        self.assertIn(demo.INT8_SHA256, notes)
        self.assertIn(demo.INT4_SHA256, notes)

    def test_release_uses_int4_loader(self):
        from unittest.mock import patch

        self.assertEqual(demo.WEIGHTS.name, "int4.pt")
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "renamed.pt"
            p.write_bytes(b"fixture")
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            with patch.object(demo, "INT4_SHA256", digest), patch.object(precision, "load") as load:
                model, mode = demo.load_model(p)
                load.assert_called_once_with(p, "int4")
                self.assertIs(model, load.return_value)
                self.assertIn("FP32", mode)

    def test_wrong_demo_file_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "int8.pt"
            p.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                demo.load_model(p)

    def test_imagenette_class_order(self):
        self.assertEqual(len(demo.LABELS), 10)
        self.assertEqual(len(set(demo.LABELS)), 10)
        self.assertEqual(
            dict(zip(cpu.CLASSES, demo.LABELS, strict=True)),
            {
                "n01440764": "tench",
                "n02102040": "English springer",
                "n02979186": "cassette player",
                "n03000684": "chain saw",
                "n03028079": "church",
                "n03394916": "French horn",
                "n03417042": "garbage truck",
                "n03425413": "gas pump",
                "n03445777": "golf ball",
                "n03888257": "parachute",
            },
        )
