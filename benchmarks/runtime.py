"""Measure dispatch and threading effects with the previously exported CPU states."""

import argparse
import json
from pathlib import Path

import torch

from benchmarks import cpu


@torch.no_grad()
def freeze(model, example):
    """Trace one fixed input geometry. Only batch size may change."""
    traced = torch.jit.trace(model, example, check_trace=False)
    return torch.jit.freeze(traced.eval(), optimize_numerics=False)


@torch.no_grad()
def compare(folder, data):
    if "x86" not in torch.backends.quantized.supported_engines:
        raise RuntimeError("The study uses PyTorch's x86 backend")
    torch.backends.quantized.engine = "x86"
    torch.set_num_interop_threads(1)
    torch.set_num_threads(4)
    previous = json.loads((folder / "cpu.json").read_text())
    if previous["checkpoint_sha256"] != cpu.CHECKSUM or previous["cpu"] != cpu.cpu_name():
        raise ValueError("Use the original exports on the original CPU")
    files = [folder / "fp32.pt", folder / "int8.pt"]
    if [p.stat().st_size for p in files] != previous["state_bytes"]:
        raise ValueError("Unexpected export size")
    eager = [cpu.load_export(p, int8=i == 1) for i, p in enumerate(files)]
    _, validation = cpu.dataset(data)
    sample = next(iter(validation))[0][:8]
    frozen = [freeze(m, sample[:1]) for m in eager]
    for b in (1, 8):
        for ref, model in zip(eager, frozen, strict=True):
            torch.testing.assert_close(ref(sample[:b]), model(sample[:b]), rtol=0, atol=0)

    results = {}
    for threads in (1, 4):
        torch.set_num_threads(threads)
        for tag, pair in (("eager", eager), ("frozen", frozen)):
            results[f"{tag}_{threads}"] = cpu.timings(pair, sample)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    output = args.folder / "runtime.json"
    if output.exists():
        raise FileExistsError(output)
    result = compare(args.folder, args.data)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
