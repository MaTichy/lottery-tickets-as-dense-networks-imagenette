"""Test packing, rewinding and results from the independent Imagenette study."""

import csv
import json
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from revisit.pruning import cut, initialization, pack
from src.model import SimpleViT

ROOT = Path(__file__).resolve().parents[1]


class VisionChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_three_rounds_and_packing(self):
        x = torch.randn(3, 3, 16, 16, dtype=torch.float64)
        for act in ("rational", "gelu"):
            net = SimpleViT(act).double().eval()
            initial = initialization(net)
            previous = None
            for width, dim in ((48, 6), (26, 4), (12, 2)):
                # Perturb every parameter so the rewind cannot be a no-op.
                with torch.no_grad():
                    for p in net.parameters():
                        p.add_(0.01 * torch.randn_like(p))
                ids = cut(net, initial, width, dim, previous)
                net(x)
                for name, p in net.named_parameters():
                    self.assertTrue(
                        torch.equal(p, initial[name.removesuffix("_orig")]), name
                    )
                for layer in net.modules():
                    for key in ("weight", "bias"):
                        if hasattr(layer, key + "_orig"):
                            target = getattr(layer, key + "_orig") * getattr(
                                layer, key + "_mask"
                            )
                            self.assertTrue(torch.equal(getattr(layer, key), target))
                if previous:
                    for old, new in zip(previous, ids, strict=True):
                        self.assertTrue(torch.isin(new.ff, old.ff).all())
                        for a, b in [(old.qk, new.qk), (old.vo, new.vo)]:
                            for prev, now in zip(a, b, strict=True):
                                self.assertTrue(torch.isin(now, prev).all())
                previous = ids
                net(x).square().mean().backward()
                self.assertTrue(
                    all(torch.isfinite(p.grad).all() for p in net.parameters())
                )
            with torch.no_grad():
                for p in net.parameters():
                    p.add_(0.001 * torch.randn_like(p))
                masked = net(x)
                packed = pack(net, ids)
                torch.testing.assert_close(packed(x), masked, rtol=1e-9, atol=1e-9)
                self.assertFalse(any("mask" in k for k in packed.state_dict()))
                small = (
                    SimpleViT(act, width=12, attention_width=2, scale_width=8)
                    .double()
                    .eval()
                )
                small.load_state_dict(packed.state_dict())
                torch.testing.assert_close(small(x), masked, rtol=1e-9, atol=1e-9)

    def test_invalid_cut(self):
        net = SimpleViT()
        initial = initialization(net)
        ids = cut(net, initial, 32, 4)
        with self.assertRaises(ValueError):
            cut(net, initial, 16, 2)
        with self.assertRaises(ValueError):
            cut(net, initial, 48, 3, ids)

    def test_duplicates_fail_before_any_layer_changes(self):
        net = SimpleViT().eval()
        original = initialization(net)
        ids = cut(net, original, 32, 4)
        x = torch.randn(2, 3, 8, 8)
        expected = net(x).detach()
        last = ids[-1]
        for field in ("ff", "qk", "vo"):
            with self.subTest(field=field):
                row = getattr(last, field)
                duplicate = torch.cat((row, row[..., :1]), dim=-1)
                bad = [*ids[:-1], replace(last, **{field: duplicate})]
                with self.assertRaises(ValueError):
                    pack(net, bad)
                with self.assertRaises(ValueError):
                    cut(net, original, 16, 2, bad)
                torch.testing.assert_close(net(x), expected)
        torch.testing.assert_close(pack(net, ids)(x), expected)

    def test_invalid_packing_coordinates(self):
        net = SimpleViT()
        ids = cut(net, initialization(net), 32, 4)
        first = ids[0]
        for invalid in (
            replace(first, ff=first.ff[None, :]),
            replace(first, qk=first.qk[:-1]),
            replace(first, vo=first.vo.float()),
            replace(first, ff=first.ff - 1000),
            replace(first, ff=first.ff + 1000),
        ):
            with self.assertRaises(ValueError):
                pack(net, [invalid, *ids[1:]])

    def test_pilot_sizes(self):
        # Meta tensors give the exact parameter count without allocating a large model.
        with torch.device("meta"):
            for ff, d, count in ((2048, 64, 101552658), (82, 32, 28046826)):
                net = SimpleViT(
                    "rational",
                    width=ff,
                    attention_width=d,
                    scale_width=64,
                    patch_size=16,
                    dim=1024,
                    depth=12,
                    heads=16,
                )
                self.assertEqual(sum(p.numel() for p in net.parameters()), count)

    def test_study_records(self):
        with (ROOT / "results/imagenette.csv").open(newline="") as stream:
            stages = {r["stage"]: r for r in csv.DictReader(stream)}
        for name, row in stages.items():
            self.assertAlmostEqual(
                100 * int(row["correct"]) / int(row["total"]),
                float(row["accuracy_pct"]),
                places=5,
            )
            self.assertEqual(
                int(row["parameters"]),
                28046826 if name.startswith("compressed") else 101552658,
            )
        self.assertEqual(int(stages["dense"]["correct"]), 3046)
        self.assertEqual(int(stages["compressed_trained"]["correct"]), 3073)
        self.assertEqual(int(stages["round_3"]["correct"]), 2720)
        self.assertEqual(int(stages["compressed_before_training"]["correct"]), 2720)
        self.assertEqual(int(stages["compressed_reloaded"]["correct"]), 3073)
        self.assertTrue(all(int(s["total"]) == 3925 for s in stages.values()))
        check = json.loads((ROOT / "results/packing.json").read_text())
        self.assertEqual(check["prediction_changes"], 0)
        self.assertLess(check["max_logit_delta"], 7e-6)
