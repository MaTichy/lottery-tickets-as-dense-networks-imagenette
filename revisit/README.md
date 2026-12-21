# Independent review of rewinding and packing

**2026** · [Thesis](https://github.com/MaTichy/harnessing-the-power-of-pruning-and-learnable-activations-in-transformer-networks) · [Independent Imagenette trials](../results/README.md)

These technical notes use synthetic tests to distinguish keeping a hidden unit’s identity during packing from rewinding it to its original initialization.

## Following a hidden unit through two matrices

A hidden unit connects one row of the first linear layer to the corresponding column of the next. Faithful packing must keep those matching coordinates together. Selecting the same number of rows and columns is insufficient if their indices differ, because the packed network can then contain different connections.

[Original three-frame animation](https://github.com/MaTichy/harnessing-the-power-of-pruning-and-learnable-activations-in-transformer-networks/blob/main/assets/matrix_animation10.gif) · Schematic example with 90% pruning

The middle frame keeps rows `[1, 7, 23, 26, 37]` from the first feed-forward matrix and columns `[7, 9, 18, 28, 29]` from the second. With the masks in place, row 7 computes hidden unit 7 and column 7 sends its activation downstream.

After independent packing in sorted order, row 7 is second, but column 7 is first. Column 7 then receives **unit 1’s activation**.

## Why indices matter in a dot product

In a small example with ReLU and no biases, the masked hidden activation is `[2, 5, 0]` and one output row is `[0, 3, 4]`.

| Representation | Dot product | Output |
| :--- | :--- | ---: |
| Original masked coordinates | `2 × 0 + 5 × 3 + 0 × 4` | 15 |
| Zeros removed independently | `2 × 3 + 5 × 4` | 26 |
| Same coordinates on both sides | `5 × 3 + 0 × 4` | 15 |

The [paired implementation](pruning.py) selects matching rows, biases and columns. Biases or nonlinearities with nonzero `f(0)` can also produce constants.

## How the new implementation keeps pairs together

![One shared FFN selection and two distinct selections per attention head.](../assets/architecture.svg)

The [paired implementation](pruning.py) ranks the survivors of each round by the product of the two L1 norms. A large score needs weight on both sides of the connection.

| Selection | Keep together |
| :--- | :--- |
| FFN hidden unit | Incoming row, hidden bias and outgoing column |
| Query and key | Matching rows for each coordinate of a head’s dot product |
| Value and output | Each value row and its corresponding output column in the same head |

The two attention selections can differ. The scale stays at `1/√64 = 1/8` when packing 32 coordinates per head. Changing it to `1/√32` would also change the attention scores.

## Checking the rewind

PyTorch’s pruning hook recomputes `weight` from `weight_orig` and `weight_mask` at each forward pass. After each cut, my full reset restores all trainable parameters, including `weight_orig`, while keeping the masks. I check the result after a forward pass and start a fresh optimizer.

[Paired selection and reset](pruning.py) · [Tests after a forward pass](../tests/test_vision.py)

[Next · The three independent Imagenette trials](../results/README.md)
