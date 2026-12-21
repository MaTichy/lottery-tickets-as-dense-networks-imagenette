"""Calibrate static INT8 projections and benchmark the two reloaded CPU models."""

import argparse
import copy
import hashlib
import itertools
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.ao.nn import quantized as nnq
from torch.ao.quantization import MinMaxObserver
from torch.nn import functional as F

from src.model import SimpleViT

CHECKSUM = "125872db5d819872f211b35afcc37460fc95a7754f22c76c9b9548acd20c111f"
CONFIG = dict(activation="rational", width=82, attention_width=32, scale_width=64)
CLASSES = "n01440764 n02102040 n02979186 n03000684 n03028079 n03394916 n03417042 n03425413 n03445777 n03888257".split()


def architecture():
    return SimpleViT(**CONFIG, dim=1024, depth=12, heads=16, patch_size=16)


def from_checkpoint(saved):
    if saved["config"] != CONFIG or saved["classes"] != CLASSES:
        raise ValueError("Expected the joint FFN and attention checkpoint")
    model = architecture()
    model.load_state_dict(saved["state"], strict=True)
    return model.eval()


def batches(items):
    from PIL import Image

    mean = torch.tensor([0.4600, 0.4549, 0.4274])[:, None, None]
    std = torch.tensor([0.2287, 0.2226, 0.2309])[:, None, None]
    for i in range(0, len(items), 8):
        batch = items[i : i + 8]
        images = []
        for path, _ in batch:
            with Image.open(path) as src:
                image = src.convert("RGB").resize((160, 160), Image.Resampling.BILINEAR)
                raw = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
                x = raw.view(160, 160, 3).permute(2, 0, 1).float() / 255
                images.append((x - mean) / std)
        yield torch.stack(images), torch.tensor([y for _, y in batch])


def dataset(path):
    def records(split):
        for i, name in enumerate(CLASSES):
            images = sorted(
                p
                for p in (path / split / name).iterdir()
                if p.suffix.lower() in {".jpeg", ".jpg"} and not p.name.startswith(".")
            )
            if len(images) < 16:
                raise ValueError("Incomplete Imagenette class")
            yield [(p, i) for p in images]

    # Calibrate on 16 training images per class. Validation uses every image.
    train = [pair for group in records("train") for pair in group[:16]]
    val = [pair for group in records("val") for pair in group]
    if len(val) != 3925:
        raise ValueError("Expected 3,925 Imagenette validation images")
    return (x for x, _ in batches(train)), batches(val)


def check_reference(scores):
    if (
        scores["total"] != 3925
        or scores["correct"][0] != 3073
        or abs(scores["cross_entropy"][0] - 0.829482112) > 1e-4
    ):
        raise ValueError("Validation differs from the original joint checkpoint")


def linear_block(layer, bounds=None):
    """Insert explicit float boundaries around one INT8 linear operator."""
    q = nnq.Linear(layer.in_features, layer.out_features, bias_=layer.bias is not None)
    scale, zero = 1.0, 0
    if bounds is not None:
        inp, out = bounds
        scale, zero = inp.calculate_qparams()
        y_scale, y_zero = out.calculate_qparams()
        q.scale, q.zero_point = float(y_scale), int(y_zero)
        w = layer.weight.detach()
        scales = (w.abs().amax(dim=1) / 127).clamp_min(torch.finfo(w.dtype).eps)
        packed = torch.quantize_per_channel(
            w, scales, torch.zeros_like(scales, dtype=torch.long), 0, torch.qint8
        )
        q.set_weight_bias(packed, None if layer.bias is None else layer.bias.detach())
    return nn.Sequential(nnq.Quantize(float(scale), int(zero), torch.quint8), q, nnq.DeQuantize())


def replace_projections(model, stats=None):
    for name, layer in list(model.named_modules()):
        if isinstance(layer, nn.Linear):
            parent, _, key = name.rpartition(".")
            setattr(
                model.get_submodule(parent),
                key,
                linear_block(layer, None if stats is None else stats[name]),
            )
    return model.eval()


@torch.no_grad()
def calibrate(model, batches):
    """Observe FP32 activations on training inputs only. Never change the reference."""
    if model.training:
        raise ValueError("Calibration requires an evaluation model")
    stats = {}
    hooks = []

    def observer(name):
        def observe(layer, inputs, output):
            stats[name][0](inputs[0])
            stats[name][1](output)

        return observe

    for name, layer in model.named_modules():
        if isinstance(layer, nn.Linear):
            # Leave headroom for x86 kernels that sum pairs of integer products.
            stats[name] = (
                MinMaxObserver(dtype=torch.quint8, quant_min=0, quant_max=127),
                MinMaxObserver(dtype=torch.quint8, quant_min=0, quant_max=255),
            )
            hooks.append(layer.register_forward_hook(observer(name)))
    try:
        for x in batches:
            model(x)
    finally:
        for hook in hooks:
            hook.remove()
    if not stats or any(
        not torch.isfinite(o.min_val) or not torch.isfinite(o.max_val)
        for pair in stats.values()
        for o in pair
    ):
        raise ValueError("Missing or non-finite calibration data")
    return replace_projections(copy.deepcopy(model), stats)


def save_export(model, path):
    """Keep weights_only loading compatible with older PyTorch INT8 readers."""
    state = model.state_dict()
    for key, value in state.items():
        if value is torch.qint8:
            state[key] = "qint8"
        elif isinstance(value, tuple):
            w, bias = value
            if w.q_per_channel_axis() != 0 or w.dtype != torch.qint8:
                raise ValueError("Expected signed per-output-channel weights")
            state[key] = dict(
                codes=w.int_repr(),
                scales=w.q_per_channel_scales(),
                zeros=w.q_per_channel_zero_points(),
                bias=bias,
            )
    torch.save(state, path)


def load_export(path, *, int8):
    model = architecture()
    state = torch.load(path, map_location="cpu", weights_only=True)
    if int8:
        replace_projections(model)
        for key, value in state.items():
            if isinstance(value, str) and value == "qint8":
                state[key] = torch.qint8
            elif isinstance(value, dict):
                codes, scales, zeros = value["codes"], value["scales"], value["zeros"]
                weights = (codes.float() - zeros.float()[:, None]) * scales.float()[:, None]
                q = torch.quantize_per_channel(weights, scales, zeros, 0, torch.qint8)
                if not torch.equal(q.int_repr(), codes):
                    raise ValueError("INT8 codes changed on reload")
                state[key] = (q, value["bias"])
    model.load_state_dict(state, strict=True)
    return model.eval()


@torch.inference_mode()
def validate(models, batches):
    correct = [0, 0]
    loss = [0.0, 0.0]
    count = changes = 0
    for idx, (x, y) in enumerate(batches):
        if idx and idx % 100 == 0:
            print("Validated", count, "targets", flush=True)
        y = y.flatten()
        valid = y != -100
        count += int(valid.sum())
        pred = []
        for i, net in enumerate(models):
            logits = net(x).reshape(y.numel(), -1)
            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite output")
            pred.append(logits.argmax(-1))
            correct[i] += int((pred[i] == y).sum())
            loss[i] += float(F.cross_entropy(logits, y, reduction="sum"))
        changes += int(((pred[0] != pred[1]) & valid).sum())
    if not count:
        raise ValueError("No validation targets")
    return dict(
        total=count,
        correct=correct,
        changes=changes,
        cross_entropy=[round(s / count / 1, 8) for s in loss],
    )


@torch.inference_mode()
def timings(models, sample):
    """Alternate FP32/INT8 order. Inputs are ready in memory before timing."""
    series = {}
    for batch in (1, 8):
        x = sample[:batch].contiguous()
        if len(x) != batch:
            raise ValueError("Need at least eight inputs")
        runs = [[], []]
        for j in range(50):
            for i in (0, 1) if j % 2 == 0 else (1, 0):
                start = time.perf_counter_ns()
                models[i](x)
                elapsed = time.perf_counter_ns() - start
                if j >= 10:
                    runs[i].append(elapsed / 1e6)
        series[str(batch)] = dict(
            median_ms=[round(statistics.median(r), 4) for r in runs],
            p90_ms=[round(sorted(r)[35], 4) for r in runs],
        )
    return series


def cpu_name():
    cpu = Path("/proc/cpuinfo")
    if cpu.exists():
        for line in cpu.read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


@torch.inference_mode()
def resident_kib(path):
    """Linux RSS of a fresh process with one model after batch-eight warmup."""
    model = load_export(path, int8=path.name == "int8.pt")
    sample = torch.zeros(8, 3, 160, 160)
    for _ in range(10):
        model(sample)
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    raise RuntimeError("RSS unavailable")


def run(checkpoint, data, out):
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != CHECKSUM:
        raise ValueError("Expected the archived final compressed checkpoint")
    fp = from_checkpoint(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    inputs, validation = dataset(data)
    quant = calibrate(fp, inputs)
    out.mkdir(parents=True, exist_ok=True)
    files = [out / "fp32.pt", out / "int8.pt"]
    if any(p.exists() for p in [*files, out / "cpu.json"]):
        raise FileExistsError("Choose a fresh output directory")
    for model, path in zip((fp, quant), files, strict=True):
        save_export(model, path)
    models = [load_export(files[0], int8=False), load_export(files[1], int8=True)]
    validation = iter(validation)
    first = next(validation)
    sample = first[0][:8]
    with torch.inference_mode():
        for before, after in zip((fp, quant), models, strict=True):
            torch.testing.assert_close(before(sample), after(sample), rtol=0, atol=0)

    results = dict(
        cpu=cpu_name(),
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
        engine=torch.backends.quantized.engine,
        checkpoint_sha256=digest,
        parameters=sum(p.numel() for p in fp.parameters()),
        int8_linear=sum(isinstance(m, nnq.Linear) for m in quant.modules()),
        state_bytes=[p.stat().st_size for p in files],
    )
    if sys.platform == "linux":
        results["rss_kib"] = [
            int(
                subprocess.check_output(
                    [
                        sys.executable,
                        "-m",
                        "benchmarks.cpu",
                        "--rss",
                        str(p),
                        "--threads",
                        str(torch.get_num_threads()),
                    ],
                    text=True,
                ).strip()
            )
            for p in files
        ]
    results["timing"] = timings(models, sample)
    print("Timing complete. Validating both models.", flush=True)
    results["validation"] = validate(models, itertools.chain([first], validation))
    check_reference(results["validation"])
    (out / "cpu.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--rss", type=Path, help=argparse.SUPPRESS)
    for arg in ("checkpoint", "data", "out"):
        parser.add_argument("--" + arg, type=Path)
    args = parser.parse_args()
    if args.threads < 1 or "x86" not in torch.backends.quantized.supported_engines:
        parser.error("Use positive threads and a build with the x86 quantized backend")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.backends.quantized.engine = "x86"
    if args.rss:
        print(resident_kib(args.rss))
    elif args.checkpoint and args.data and args.out:
        run(args.checkpoint, args.data, args.out)
    else:
        parser.error("--checkpoint, --data and --out are required")


if __name__ == "__main__":
    main()
