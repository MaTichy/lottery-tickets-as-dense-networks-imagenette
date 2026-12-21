# Independent Imagenette experiments · December 2026

[Research overview](../README.md) · [Rewind and packing review](../revisit/README.md)

## What stayed the same across all three trials?

I trained a new SimpleViT L on [Imagenette](https://github.com/fastai/imagenette) for 35 epochs. All three trials reused that model and the same 3,925 validation images.

**12 blocks · Model width 1,024 · 16 heads · Shared rational activation · Seed 42 · Adam · Batch size 32**

I ranked the remaining units, updated the masks, rewound the parameters and trained for ten epochs. I repeated this for three rounds. After the third recovery I packed the model without another reset and evaluated it immediately. I then trained the compact model for 80 epochs, saved it and reloaded it.

| Stage | FFN width in trials 1 and 2 | Head width in trials 1 and 2 | FFN width in trial 3 | Head width in trial 3 |
| :--- | ---: | ---: | ---: | ---: |
| Dense | 2,048 | 64 | 2,048 | 64 |
| First cut | 556 | 64 | 700 | 51 |
| Second cut | 151 | 64 | 239 | 40 |
| Third cut and packing | 41 | 64 | 82 | 32 |

Widths describe active coordinates. The full tensors remain in memory until packing. Parameter counts include each shared parameter once.

## Trials 1 and 2 · What survived a rewind?

**Partial reset.** I restored both feed-forward weight matrices and the hidden bias at each cut. The output bias, attention, layer norms, embedding, classifier and shared rational coefficients retained their learned values.

**Full reset.** I restored all trainable parameters after each cut. The first run had saved only the initial FFN subset separately. I reconstructed the initialization using seed 42, checked it against that subset and reused it for trial 3.

[Validation records](ffn-rewinds.csv) · Top-1 accuracy and cross-entropy loss · Both compact models have 52,204,542 parameters.

| Stage | Partial | Full | Partial loss | Full loss |
| :--- | ---: | ---: | ---: | ---: |
| Dense · 35 epochs | 77.61% | 77.61% | 0.8066 | 0.8066 |
| Rewind 1 | 51.77% | 9.30% | 1.6386 | 2.6145 |
| Recovery 1 · 10 epochs | 72.69% | 70.24% | 0.8660 | 0.8974 |
| Rewind 2 | 63.46% | 7.87% | 1.2277 | 2.5801 |
| Recovery 2 · 10 epochs | 73.63% | 71.49% | 0.8506 | 0.8668 |
| Rewind 3 | 67.54% | 6.83% | 1.0576 | 2.5585 |
| Recovery 3 · 10 epochs | 74.47% | 69.89% | 0.8576 | 0.9385 |
| Packed · before further training | 74.47% | 69.89% | 0.8576 | 0.9385 |
| Packed · 10 epochs | 74.19% | 70.60% | 0.9100 | 0.9304 |
| Packed · 80 epochs | 77.71% | 78.09% | 0.9595 | 0.8645 |
| Reloaded | 77.71% | 78.09% | 0.9595 | 0.8645 |

### Did both runs keep the same neurons?

I counted a neuron as shared when the same original index survived in the same block in both runs. The first cut was identical. Later cuts ranked each recovered model independently.

| Cut | Units per block | Shared across 12 blocks | Overlap |
| :--- | ---: | ---: | ---: |
| 1 | 556 | 6,672 / 6,672 | 100.00% |
| 2 | 151 | 1,465 / 1,812 | 80.85% |
| 3 | 41 | 357 / 492 | 72.56% |

[Overlap by block](ffn-overlap.csv) · The immediate gap after each rewind is consistent with trained components carrying task information. Once the masks diverged, the trials also differed in which units remained.

## Trial 3 · Could the compact model retain every prediction?

I used a full reset after every cut, targeting 96% FFN pruning and halving per-head width from 64 to 32. The FFN now retained 82 units per block, twice the 41 in trials 1 and 2. Changing both widths prevents isolating the effect of attention pruning.

[Validation records](imagenette.csv) · [Paired selection](../revisit/pruning.py) · Top-1 accuracy and cross-entropy loss

| Stage | Parameters | Correct | Accuracy | Loss |
| :--- | ---: | ---: | ---: | ---: |
| Dense · 35 epochs | 101,552,658 | 3,046 | 77.61% | 0.8066 |
| Rewind 1 | 101,552,658 | 348 | 8.87% | 2.5574 |
| Recovery 1 · 10 epochs | 101,552,658 | 2,801 | 71.36% | 0.8994 |
| Rewind 2 | 101,552,658 | 352 | 8.97% | 2.5420 |
| Recovery 2 · 10 epochs | 101,552,658 | 2,835 | 72.23% | 0.8736 |
| Rewind 3 | 101,552,658 | 363 | 9.25% | 2.5514 |
| Recovery 3 · 10 epochs | 101,552,658 | 2,720 | 69.30% | 0.9476 |
| Packed · before further training | 28,046,826 | 2,720 | 69.30% | 0.9476 |
| Packed · 10 epochs | 28,046,826 | 2,797 | 71.26% | 0.9036 |
| Packed · 80 epochs | 28,046,826 | 3,073 | 78.29% | 0.8295 |
| Reloaded | 28,046,826 | 3,073 | 78.29% | 0.8295 |

## Packing and reload checks

| Trial | Maximum absolute logit difference at packing | Changed top-1 predictions |
| :--- | ---: | ---: |
| FFN · Partial reset | `5.78e-6` | Not recorded |
| FFN · Full reset | `3.81e-6` | Not recorded |
| FFN and attention · Full reset | `6.79e-6` | **0 / 3,925** |

The joint run counted changes in the top prediction across all 3,925 images. The FFN runs recorded only the largest logit difference and aggregate scores. Equal totals alone cannot establish that the models agreed on every image. All three models reproduced their final validation metrics after reloading.

After 80 additional epochs, the joint model reached 78.29% validation accuracy against 77.61% for the parent. Cross-entropy rose from 0.8066 to 0.8295. Training budgets differed and these trials used one seed.

### Sources and scope

- [Joint packing and reload metrics](packing.json) · The comparison uses `round_3` and `compressed_before_training`. The two trained snapshots are `compressed_trained` and `compressed_reloaded`.
- [SimpleViT](../src/model.py) · [Thesis implementation](https://github.com/MaTichy/harnessing-the-power-of-pruning-and-learnable-activations-in-transformer-networks/blob/main/src/model.py) · Phil Wang, [vit-pytorch](https://github.com/lucidrains/vit-pytorch) · [MIT notice](../ACKNOWLEDGMENTS.md)

The [CPU tests](../tests/test_vision.py) check packing and rewinding with synthetic inputs and a [small model](../src/model.py), while full training is outside their scope.
