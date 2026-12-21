# Lottery Tickets as Dense Networks

**02 / 03** · [Independent experiments](results/README.md) · [Implementation notes](revisit/README.md) · [CPU tests](#quick-check) · [INT4 demo](#try-the-image-classifier)

In my [bachelor’s thesis](https://github.com/MaTichy/harnessing-the-power-of-pruning-and-learnable-activations-in-transformer-networks), I pruned the feed-forward networks (FFNs) of SimpleViT L on Imagenette, leaving much of the model’s parameter count in attention.

After my thesis, I worked as a student research assistant studying model compression at TU Darmstadt’s [Artificial Intelligence and Machine Learning (AIML) Lab](https://www.aiml.informatik.tu-darmstadt.de/). In 2026, I independently returned to the question of compressing attention.

## Did compression preserve the masked model’s predictions?

Masking disables selected weights or units while retaining the original model structure. Physical compression, or packing, removes them and builds a smaller dense model. I compare predictions before any additional training to isolate compression from relearning.

Separately, the [lottery ticket hypothesis](https://arxiv.org/abs/1803.03635) asks whether an identified subnetwork trains well from its original initialization. I explore this by comparing partial and full weight resets.

### Could trained components carry information through a rewind?

I trained a new SimpleViT L for 35 epochs on Imagenette with seed 42. For the first two trials, I pruned only the FFNs. I kept each incoming row, hidden bias and outgoing column together. Three cuts reduced the hidden width from 2,048 to 41. After each cut I kept the masks, rewound the weights and trained for ten epochs.

1. **Partial reset.** I restored both FFN weight matrices and the hidden biases to their initial values. Attention, the classifier and other parameters kept their learned values.
2. **Full reset.** I restored every trainable parameter to its original seed-42 value.

![In round three, accuracy was 67.54% after a partial reset and 6.83% after a full reset. After ten epochs, the scores were 74.47% and 69.89%, respectively.](assets/rewind.svg)

[View the plotting script](figures/plot.py)

Immediately after the third rewind, the partial reset still scored **67.54%**, compared with **6.83%** for the full reset. Trained components could carry information through a rewind. The first masks matched exactly. At the last cut the two runs [shared 357 of 492 surviving units](results/ffn-overlap.csv), so I could no longer isolate the effect of the reset.

After ten recovery epochs, validation accuracy reached 74.47% with the partial reset and 69.89% with the full reset. Packing left both scores unchanged. After 80 more epochs, the compact models reached 77.71% and 78.09%, respectively.

[Validation scores for both trials](results/ffn-rewinds.csv) · [Rewind and recovery protocol](results/README.md)

### Could I pack attention without changing predictions?

In the third trial, I targeted 96% FFN pruning and removed half of the attention coordinates, with a full parameter rewind after each cut. I kept all 16 heads and narrowed each from 64 to 32 coordinates. The FFN now retained 82 units per block. Changing both widths prevents isolating the effect of attention pruning.

Within each head, I paired each query coordinate with its corresponding key coordinate and each value coordinate with its output column. I ranked each pair by the product of its two L1 norms and kept the original attention scale of `1/8`.

![Pair the incoming row with the outgoing column, select Q with K and V with output, then pack the surviving paths at the original attention scale.](assets/architecture.svg)

**SimpleViT L · Imagenette · Validation accuracy on the same 3,925 images**

| Stage | Parameters | Correct / 3,925 | Accuracy |
| :--- | ---: | ---: | ---: |
| Dense · 35 epochs | 101,552,658 | 3,046 | 77.61% |
| Masked · third recovery | 101,552,658 | 2,720 | 69.30% |
| Packed · before further training | 28,046,826 | 2,720 | 69.30% |
| Packed · 80 more epochs | 28,046,826 | 3,073 | 78.29% |

Packing removed **72.38% of the parameters**. Both models classified 2,720 images correctly, but matching totals could hide individual disagreements. I compared the predictions image by image. **All 3,925 top predictions stayed the same.** The largest absolute difference in logits, the scores before softmax, was `6.79e-6`.

After 80 additional epochs, the compact model reached 78.29% accuracy. Its cross-entropy loss was slightly higher than the dense model’s, 0.8295 versus 0.8066. This single-seed result leaves open whether the original initialization gave the subnetwork an advantage.

[How the pairing works](revisit/README.md) · [Implementation](revisit/pruning.py) · [All three trials and reload checks](results/README.md)

## Did INT8 speed up the compressed model on CPU?

I measured static INT8 quantization of all 50 linear layers on CPU. I used the joint FFN and attention model after 80 more Imagenette epochs, with no further training during conversion.

**28,046,826 parameters · Xeon Gold 5315Y · Four CPU threads · Median times per batch**

| Measure | Compressed FP32 | Compressed INT8 |
| :--- | ---: | ---: |
| Saved model state (MB) | 112.23 | 29.11 |
| Top-1 accuracy | 78.29% | 78.22% |
| Cross-entropy | 0.8295 | 0.8283 |
| Eager · one image (ms) | 24.75 | 17.20 |
| Frozen · one image (ms) | 23.09 | 12.68 |
| Frozen · batch of eight (ms) | 119.15 | 88.35 |
| Median peak process memory · eager (MiB) | 558.5 | 527.4 |

The reloaded eager INT8 model changed 66 top-1 decisions compared with reloaded FP32 across all 3,925 validation images, with three fewer correct predictions. In separate four-thread timing tests, frozen INT8 was **1.82×** faster than frozen FP32 for one image and **1.35×** faster for a batch of eight.

![SimpleViT CPU latency on a Xeon. Frozen INT8 is faster than frozen FP32 for both one image and eight images, with a larger speedup for one image.](assets/cpu-latency.svg)

Saved state fell from 112.23 to 29.11 MB, but the process memory ranges were much closer. A 337 MiB runtime baseline and temporary FP32 copies during INT8 loading limit the reduction in peak memory.

For larger models or higher image resolutions, the cost of attention products left in FP32 remains an open question. It needs direct measurement.

[Read the methods](benchmarks/README.md) · [View benchmark code](benchmarks/cpu.py) · [View plot script](figures/cpu.py)

## How does lower precision affect image classification?

I measured independent conversions from one checkpoint without further training. INT8 ran on the Xeon, FP16 ran natively on the A4000, and INT4 and INT2 were decoded to FP32 before inference on the A4000.

![Saved model size and Imagenette accuracy. FP32 uses 112.23 MB at 78.29%, FP16 56.14 MB at 78.32%, INT8 29.11 MB at 78.22%, INT4 17.05 MB at 78.55% and INT2 10.02 MB at 71.67%.](assets/precision.svg)

INT4 fit in **17.05 MB** and classified 3,083 images correctly, ten more than FP32. It changed 121 predictions in total. A single checkpoint cannot establish a general accuracy gain. At **10.02 MB**, INT2 lost 260 correct predictions relative to FP32.

[Precision methods](benchmarks/README.md#precision-comparison) · [Measurements](results/precision.json) · [INT8 measurements](results/cpu.json) · [Plot script](figures/precision.py)

## What made the subnetwork trainable?

Did the chosen connections matter, or did they need their particular starting weights? I took that question to [smaller language transformers on Tiny Shakespeare](https://github.com/MaTichy/pruning-in-language-transformers).

## Quick check

On synthetic data, [CPU tests](tests/test_vision.py) verify that rewound values survive a forward pass and compare masked, packed and reloaded logits after three cuts in double precision, using absolute and relative tolerances of 1e-9.

Python 3.10+ · CPU · [PyTorch](requirements.txt)

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Try the image classifier

[Download the INT4 demo](https://github.com/MaTichy/lottery-tickets-as-dense-networks-imagenette/releases/tag/int4-v1) · `simplevit-int4-cpu.zip` · [Python source](demo.py)

Inside the extracted ZIP, run the demo with Python 3.10+ on a CPU to classify a local photo among ten [Imagenette](https://github.com/fastai/imagenette) classes.

```sh
python -m pip install -r requirements.txt
python demo.py photo.jpg
python demo.py --benchmark
```

`--benchmark` times CPU inference on a preprocessed image once the INT4 weights have been decoded to FP32.

---

[01 · Bachelor’s thesis](https://github.com/MaTichy/harnessing-the-power-of-pruning-and-learnable-activations-in-transformer-networks)  ·  **02 · Lottery Tickets as Dense Networks**  ·  [03 · Language pruning](https://github.com/MaTichy/pruning-in-language-transformers)
