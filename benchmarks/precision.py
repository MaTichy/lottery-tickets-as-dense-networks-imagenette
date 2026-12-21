"""Evaluate the effect of storing the final trained model at lower precision."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from benchmarks import cpu

GROUP = 32
FORMATS = ("fp16", "int4", "int2")
METRIC = "cross_entropy"


def pack_rows(weight, bits):
    """Affine groups along each linear input axis. Low-order codes come first."""
    if bits not in (2, 4) or weight.ndim != 2 or not weight.numel():
        raise ValueError("Expected a non-empty weight matrix and 2 or 4 bits")
    if not torch.isfinite(weight).all():
        raise ValueError("Non-finite weights")
    rows, cols = weight.shape
    x = F.pad(weight.detach().cpu().float(), (0, -cols % GROUP)).reshape(rows, -1, GROUP)
    lo = x.amin(-1).clamp_max(0)
    hi = x.amax(-1).clamp_min(0)
    top = (1 << bits) - 1
    scale = ((hi - lo) / top).clamp_min(2**-24).half()
    if not torch.isfinite(scale).all():
        raise ValueError("Group scale outside FP16 range")
    zero = (-lo / scale.float()).round().clamp(0, top).byte()
    code = (x / scale.float().unsqueeze(-1)).round().add(zero.unsqueeze(-1)).clamp(0, top).byte()
    lanes = 8 // bits
    shifts = torch.arange(lanes, dtype=torch.uint8) * bits
    packed = (code.view(rows, -1, GROUP // lanes, lanes) << shifts).sum(-1).byte()
    return dict(packed=packed, scale=scale, zero=zero)


def unpack_rows(record, bits, shape):
    """Reconstruct FP32 values for the portable reference forward pass."""
    if bits not in (2, 4):
        raise ValueError("Unsupported bit width")
    rows, cols = shape
    groups = (cols + GROUP - 1) // GROUP
    packed, scale, zero = (record[name] for name in ("packed", "scale", "zero"))
    if (
        packed.shape != (rows, groups, GROUP * bits // 8)
        or packed.dtype != torch.uint8
        or scale.shape != (rows, groups)
        or scale.dtype != torch.float16
        or zero.shape != scale.shape
        or zero.dtype != torch.uint8
        or (zero >= (1 << bits)).any()
        or not torch.isfinite(scale).all()
        or (scale <= 0).any()
    ):
        raise ValueError("Invalid group metadata or payload length")
    shifts = torch.arange(8 // bits, dtype=torch.uint8) * bits
    codes = ((packed.unsqueeze(-1) >> shifts) & ((1 << bits) - 1)).flatten(-2)
    x = (codes.float() - zero.unsqueeze(-1)) * scale.float().unsqueeze(-1)
    return x.flatten(1)[:, :cols].contiguous()


def linear_names(model):
    return {f"{name}.weight" for name, m in model.named_modules() if isinstance(m, nn.Linear)}


def encode(model, fmt):
    if fmt not in FORMATS:
        raise ValueError("Unknown format")
    state = model.state_dict()
    if fmt == "fp16":
        for key, val in state.items():
            if val.is_floating_point():
                state[key] = val.half()
    else:
        for key in sorted(linear_names(model)):
            state[key] = pack_rows(state[key], int(fmt[-1]))
    return {"format": fmt, "group": GROUP, "weights": state}


def load(path, fmt):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if fmt not in FORMATS or payload["format"] != fmt or payload["group"] != GROUP:
        raise ValueError("Unexpected precision or group size")
    model = cpu.architecture()
    state = payload["weights"]
    if fmt != "fp16":
        ref = model.state_dict()
        for key in sorted(linear_names(model)):
            state[key] = unpack_rows(state[key], int(fmt[-1]), ref[key].shape)
    else:
        for t in state.values():
            if t.is_floating_point() and t.dtype != torch.float16:
                raise ValueError("Expected FP16 state")
    model.load_state_dict(state, strict=True)
    return model.eval()


@torch.inference_mode()
def evaluate(models, batches, device):
    totals = {k: dict(correct=0, loss=0.0, changes=0) for k in models}
    n = 0
    for step, (x, y) in enumerate(batches):
        x = x.to(device)
        y = y.to(device).flatten()
        valid = y != -100
        n += int(valid.sum())
        for key, net in models.items():
            inputs = x.half() if key == "fp16_native" and x.is_floating_point() else x
            logits = net(inputs).float().reshape(y.numel(), -1)
            if not torch.isfinite(logits).all():
                raise ValueError(f"{key} produced non-finite logits")
            pred = logits.argmax(-1)
            if key == "fp32":
                reference = pred
            row = totals[key]
            row["correct"] += int((pred == y).sum())
            row["loss"] += float(F.cross_entropy(logits, y, reduction="sum"))
            row["changes"] += int(((pred != reference) & valid).sum())
        if (step + 1) % 100 == 0:
            print("Validated", n, flush=True)
    for row in totals.values():
        loss = row.pop("loss") / n
        row[METRIC] = round(loss / math.log(2) if METRIC == "bpc" else loss, 8)
    cpu.check_reference(
        {"total": n, "correct": [totals["fp32"]["correct"]], METRIC: [totals["fp32"][METRIC]]}
    )
    return {"targets": n, "quality": totals}


def run(checkpoint, data, out, device):
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != cpu.CHECKSUM:
        raise ValueError("Unexpected source checkpoint")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    out.mkdir(parents=True, exist_ok=False)
    ref = cpu.from_checkpoint(torch.load(checkpoint, map_location="cpu", weights_only=True))
    models = {"fp32": ref}
    cpu.save_export(ref, out / "fp32.pt")
    sizes = {"fp32": (out / "fp32.pt").stat().st_size}
    for fmt in FORMATS:
        path = out / (fmt + ".pt")
        torch.save(encode(ref, fmt), path)
        sizes[fmt] = path.stat().st_size
        models[fmt] = load(path, fmt)
    if device == "cuda":
        models["fp16_native"] = load(out / "fp16.pt", "fp16").half()
    for model in models.values():
        model.to(device)
    _, batches = cpu.dataset(data)
    scores = evaluate(models, batches, device)
    results = dict(
        device=torch.cuda.get_device_name(0) if device == "cuda" else cpu.cpu_name(),
        torch=str(torch.__version__),
        group=GROUP,
        source_sha256=cpu.CHECKSUM,
        bytes=sizes,
        **scores,
    )
    report = out / "precision.json"
    report.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results), hashlib.sha256(report.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "data", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run(**vars(parser.parse_args()))
