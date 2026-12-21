"""Measure Linux process memory for each export in independent CPU workers."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

from benchmarks import cpu


def sample_kib():
    fields = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        key, _, rest = line.partition(":")
        if key in ("VmRSS", "VmHWM"):
            fields[key] = int(rest.split()[0])
    return fields["VmRSS"], fields["VmHWM"]


@torch.inference_mode()
def worker(path):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.backends.quantized.engine = "x86"
    before, _ = sample_kib()
    model = cpu.load_export(path, int8=path.name == "int8.pt")
    sample = torch.zeros(8, 3, 160, 160)
    for _ in range(10):
        model(sample)
    after, peak = sample_kib()
    return [before, after, peak]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--worker", choices=["fp32", "int8"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        parser.error("Linux procfs is required")
    if args.worker:
        print(json.dumps(worker(args.folder / (args.worker + ".pt"))))
        return
    out = args.folder / "memory.json"
    if out.exists():
        raise FileExistsError(out)
    info = json.loads((args.folder / "cpu.json").read_text())
    if info["checkpoint_sha256"] != cpu.CHECKSUM or info["cpu"] != cpu.cpu_name():
        raise ValueError("Use the original exports on the original CPU")
    result = {"columns_kib": ["baseline_rss", "warm_rss", "peak_rss"], "fp32": [], "int8": []}
    for i in range(3):
        for key in ("fp32", "int8") if i % 2 == 0 else ("int8", "fp32"):
            command = [
                sys.executable,
                "-m",
                "benchmarks.memory",
                "--folder",
                str(args.folder),
                "--worker",
                key,
            ]
            result[key].append(json.loads(subprocess.check_output(command, text=True)))
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
