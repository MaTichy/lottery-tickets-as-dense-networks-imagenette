# SimpleViT L · Imagenette · Post-training precision and CPU inference

[Research overview](../README.md) · [Calibration and validation](cpu.py) · [Latency](runtime.py) · [Process memory](memory.py)

## Checkpoint and calibration

I calibrated the final seed 42 compact SimpleViT L using the first 16 sorted training JPEGs per class, for 160 images, with validation preprocessing. I evaluated all 3,925 validation images at 160 by 160 pixels, recording top-1 predictions and cross-entropy. Validation preprocessing used bilinear resizing and the original normalization. The reloaded FP32 model reproduced 3,073 correct predictions.

I statically quantized all 50 linear layers, using signed weights per output channel and activation code ranges determined from observed calibration minima and maxima. Calibrated activation inputs map to codes 0–127 and outputs to 0–255. Projection outputs are dequantized, and layer normalization, attention products and nonlinearities remain in FP32.

**FP32 · INT8** · Within each format, the first eight inputs produced identical logits before and after saving.

## Forward latency

I used PyTorch 2.1.1+cu121 with the x86 backend on a shared Paperspace Xeon Gold 5315Y CPU running Linux, with one or four threads. I alternated formats on the same preprocessed inputs, with 10 warmups and 40 measured forward passes per format. Median and nearest-rank p90 exclude disk access and compilation. I applied `torch.jit.trace` followed by `torch.jit.freeze` with `optimize_numerics=False`. I checked eager and frozen logit equality only on the first batch of one image and the first batch of eight images.

**Milliseconds per batch · Speedup = median FP32 time / median INT8 time**

| Threads | Execution | Batch | FP32 | INT8 | Speedup | FP32 p90 | INT8 p90 |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Eager | 1 | 59.91 | 32.63 | 1.84× | 62.04 | 35.40 |
| 1 | Eager | 8 | 391.00 | 251.95 | 1.55× | 397.51 | 256.80 |
| 1 | Frozen | 1 | 56.00 | 25.17 | 2.22× | 58.70 | 26.53 |
| 1 | Frozen | 8 | 391.57 | 238.98 | 1.64× | 398.16 | 245.95 |
| 4 | Eager | 1 | 24.75 | 17.20 | 1.44× | 28.94 | 19.14 |
| 4 | Eager | 8 | 125.91 | 97.99 | 1.28× | 147.52 | 108.84 |
| 4 | Frozen | 1 | 23.09 | 12.68 | 1.82× | 35.24 | 16.25 |
| 4 | Frozen | 8 | 119.15 | 88.35 | 1.35× | 191.08 | 124.48 |

The [latency figure](../assets/cpu-latency.svg) uses the follow-up [paired measurements](../results/runtime.json), distinct from the [initial four-thread run](../results/cpu.json). Paired arrays list FP32 first and INT8 second.

## Process memory

For each format, three fresh Linux processes recorded `VmRSS` after imports and after ten eager forwards of eight zero inputs (3 × 160 × 160 each) on four threads. `VmHWM` includes loading. Measurements include runtime and allocator memory.

**Median and range in MiB · [Three independent processes per format](../results/memory.json)**

| Format | Before load | After warmup | Peak including load |
| :--- | ---: | ---: | ---: |
| FP32 | 337.0 (336.9–337.0) | 544.6 (512.3–555.0) | 558.5 (558.5–558.6) |
| INT8 | 337.0 (337.0–337.0) | 527.0 (501.0–527.2) | 527.4 (527.0–528.5) |

## Precision comparison

INT4 and INT2 use unsigned affine min-max ranges including zero, grouped over 32 input weights per output row with zero-padded tails, FP16 scales and uint8 zero points. Other tensors remain unchanged. Packed weights are decoded to FP32 for inference. Sizes are decimal MB and include metadata.

**3,925 validation images · Seed 42 · Changed predictions relative to FP32 on the same device**

| State and execution | MB | Correct | Accuracy | Cross-entropy | Changed |
| :--- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 112.230 | 3,073 | 78.293% | 0.829482 | 0 |
| FP16 · CUDA | 56.141 | 3,074 | 78.318% | 0.829456 | 1 |
| FP16 · restored to FP32 | 56.141 | 3,073 | 78.293% | 0.829428 | 0 |
| INT8 · x86 | 29.114 | 3,070 | 78.217% | 0.828307 | 66 |
| INT4 | 17.054 | 3,083 | 78.548% | 0.821927 | 121 |
| INT2 | 10.017 | 2,813 | 71.669% | 0.977251 | 805 |

The two FP16 rows use the same file. One restores its weights to FP32 before inference, while the other runs native FP16 on the A4000. INT8 runs on the Xeon and also quantizes activations.

[Precision comparison](../assets/precision.svg) · [GPU measurements](../results/precision.json) · [CPU measurements](../results/cpu.json) · [Conversion and evaluation](precision.py) · [Plot script](../figures/precision.py)

## Reproduction

The original FP32 checkpoint is not distributed. Rebuilding the benchmark requires the checkpoint matching the SHA-256 listed below. Only the INT4 demo is available separately. CPU tests work without the checkpoint. Use x86 PyTorch for INT8 and Linux for process memory tests.

```sh
python -m pip install -r requirements.txt
python -m pip install 'Pillow>=9.1'
python -m benchmarks.cpu --checkpoint checkpoints/compressed_final.pt --data data/imagenette2-160 --out checkpoints/cpu
python -m benchmarks.runtime --folder checkpoints/cpu --data data/imagenette2-160
python -m benchmarks.memory --folder checkpoints/cpu
```

| Artifact | SHA-256 |
| :--- | :--- |
| Source checkpoint | `125872db5d819872f211b35afcc37460fc95a7754f22c76c9b9548acd20c111f` |
| INT4 release state | `d00466538aa5669650a7fea638f4d0a5c283f1210c5d4fb9a81e7508c7ab30da` |
| INT8 export | `b697565a15293f05dd85515c75e11144fd7c8f83587252c74675f2c34254574a` |

[Rebuild the figure](../figures/cpu.py) with `python -m figures.cpu` using the plotting dependencies in [figures/plot.py](../figures/plot.py).

### Rebuild the precision comparison

The precision CLI defaults to `--device cpu`. Use `--device cuda` for the A4000 and a new output directory. Both devices run FP32 forward passes with decoded FP16, INT4 and INT2 weights, while CUDA also measures native FP16. INT8 has a separate benchmark. State sizes can vary with the PyTorch version.

```sh
python -m benchmarks.precision --checkpoint checkpoints/compressed_final.pt --data data/imagenette2-160 --device cuda --out checkpoints/precision
python -m figures.precision
```

### Run the INT4 demo

[INT4 release](https://github.com/MaTichy/lottery-tickets-as-dense-networks-imagenette/releases/tag/int4-v1) · `simplevit-int4-cpu.zip` · [CPU instructions](../README.md#try-the-image-classifier)

The [demo](../demo.py) checks the SHA-256 before loading. For the archived INT8 export, pass `--weights checkpoints/cpu/int8.pt`. **INT4 demo** · `--benchmark` reports median latency for one preprocessed image over 40 FP32 CPU forwards on four threads after ten warmups.
