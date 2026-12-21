"""Run the packed INT4 release or the static INT8 export on CPU."""

import argparse
import hashlib
import statistics
import time
from pathlib import Path

import torch

from benchmarks import cpu, precision

INT4_SHA256 = "d00466538aa5669650a7fea638f4d0a5c283f1210c5d4fb9a81e7508c7ab30da"
INT8_SHA256 = "b697565a15293f05dd85515c75e11144fd7c8f83587252c74675f2c34254574a"
WEIGHTS = Path(__file__).with_name("int4.pt")


def load_model(path):
    if not path.is_file():
        raise ValueError("Extract the INT4 release or pass --weights PATH to the exported state.")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest == INT4_SHA256:
        return precision.load(path, "int4"), "INT4 weights · FP32 inference"
    if digest != INT8_SHA256:
        raise ValueError("Unexpected weights. Check the SHA-256 against the documented exports.")
    if "x86" not in torch.backends.quantized.supported_engines:
        raise ValueError("The static INT8 export requires the x86 quantized engine.")
    torch.backends.quantized.engine = "x86"
    return cpu.load_export(path, int8=True), "Static INT8 · x86"


@torch.inference_mode()
def benchmark(model, sample):
    for _ in range(10):
        model(sample)
    elapsed = []
    for _ in range(40):
        start = time.perf_counter_ns()
        model(sample)
        elapsed.append((time.perf_counter_ns() - start) / 1e6)
    print(
        f"Eager CPU · one image · {torch.get_num_threads()} threads · "
        f"{statistics.median(elapsed):.2f} ms median over 40 forwards"
    )


# Ordered by the Imagenette synsets in cpu.CLASSES.
LABELS = (
    "tench",
    "English springer",
    "cassette player",
    "chain saw",
    "church",
    "French horn",
    "garbage truck",
    "gas pump",
    "golf ball",
    "parachute",
)


@torch.inference_mode()
def run(args):
    if args.image is None:
        sample = torch.zeros(1, 3, 160, 160)
    else:
        sample, _ = next(cpu.batches([(args.image, 0)]))
    model, mode = load_model(args.weights)
    print(mode)
    logits = model(sample)
    if logits.shape != (1, len(LABELS)) or not torch.isfinite(logits).all():
        raise ValueError("Expected ten finite class scores")
    if args.image is None:
        print("Smoke test passed on a synthetic input. Pass an image path to classify a photo.")
    else:
        scores, indices = logits[0].softmax(-1).topk(3)
        print("Top three Imagenette classes · softmax scores")
        for score, idx in zip(scores, indices, strict=True):
            print(f"{LABELS[int(idx)]:18} {float(score):7.2%}")
    if args.benchmark:
        benchmark(model, sample)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights",
        type=Path,
        default=WEIGHTS,
        help="INT4 release state (default) or static INT8 export",
    )
    parser.add_argument(
        "--benchmark", action="store_true", help="Time 40 eager forwards after 10 warmups"
    )
    parser.add_argument("image", type=Path, nargs="?", help="Local photo to classify")
    args = parser.parse_args()
    torch.set_num_threads(4)
    try:
        run(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
