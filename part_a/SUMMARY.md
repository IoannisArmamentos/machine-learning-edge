# Part A — Pruning: results and answers to A1–A5

All numbers below were measured with the code in `part_a/` (PyTorch 2.15.0+rocm7.14,
Python 3.14.4, AMD Radeon RX 9070 XT). Raw outputs are in `results/part_a/`. The tables
can be regenerated from them, without training, with `python -m part_a.make_figures`
(`tables.md`, figures) and `python -m part_a.aggregate_results` (`seed_aggregate.csv`,
`selection_vs_last_epoch.csv`, `model_sizes.csv`).

**Main vs supplementary results.** The seed-0 runs are the main, reproducible assignment
results: the A1 and A3 tables. The runs with seeds 1 and 2, and the statistics aggregated
over all three seeds, are supplementary evidence of run-to-run variation only.

## Experimental setup

Two protocols are kept strictly separate. Both use the instructor's network, data
transformation (`ToTensor`, `Normalize(0.1307, 0.3081)`) and hyperparameters:

- dense training: 5 epochs, Adadelta (lr 1.0), StepLR (gamma 0.7), batch 256, NLL loss;
- fine-tuning: 2 epochs, SGD (lr 0.1, momentum 0.9, weight decay 1e-4), cosine schedule,
  masks re-applied after every optimizer step;
- every sparsity starts from the selected dense checkpoint, with the same seed.

| | Original protocol | Corrected protocol |
|---|---|---|
| Training images | 60,000 (all) | 54,000 |
| Selection set | test set (10,000) | validation: 6,000 held-out training images (fixed split, seed 0) |
| Test set used for | selection **and** reporting | reporting the selected checkpoints only |
| Results | `results/part_a/original/` | `results/part_a/validation/` |

The main runs use training seed 0. Seeds 1 and 2 were also run for both protocols
(`results/part_a/seeds/`) to measure run-to-run variation. Runs are deterministic: repeating
seed 0 reproduced the per-epoch log, the results table and the dense checkpoint byte-for-byte.

Model size is reported as three different quantities, which must not be confused.
MB = 10^6 bytes and MiB = 2^20 bytes throughout.

1. **Theoretical non-zero size** (an estimate, not a file): number of non-zero parameters ×
   32 bit, as computed by the instructor's `get_model_size(..., count_nonzero_only=True)`.
   It assumes that zeros, and the positions of the non-zero weights, cost nothing to store.
   This is the "Size" column requested by the assignment.
2. **Dense serialized size** (measured): bytes of the full `state_dict` written by `torch.save`.
   Zeros are stored like any other value, so pruning does not change it. This is measured
   in memory and also as the size of the checkpoint files on disk.
3. **Sparse serialized size** (measured): bytes written by `torch.save` when every pruned
   weight matrix is stored in PyTorch's sparse CSR format (non-zero values plus int64 column
   indices and row pointers). Convolution kernels are reshaped to (out_channels, −1).

## A1. Dense model

| Protocol | Selected epoch | Test accuracy | Validation accuracy | Theoretical size |
|---|---|---|---|---|
| Original | 5 (by test accuracy) | **99.01%** | – | 4.800 MB / 4.577 MiB |
| Corrected | 4 (by validation accuracy) | **98.97%** | 98.92% | 4.800 MB / 4.577 MiB |

The network has 1,199,882 parameters; 1,179,776 of them (98.3%) belong to `fc1`.
At 32 bit each, the theoretical size is 4.80 MB = 4.58 MiB (the original code prints MiB).
For the dense model the measured sizes agree: the serialized `state_dict` is 4.803 MB, and the
checkpoint file on disk is 4.803 MB (4,802,673 bytes). The small excess is file-format
overhead.
Across three seeds the dense test accuracy is 99.06 ± 0.07% (original) and
98.95 ± 0.08% (corrected).

The instructor's notebook shows 98.99% as the best epoch but 94.94% after reloading that
checkpoint. Those saved outputs contradict each other, most likely because cells were run out
of order, so they were not used as reference values.

## A2. Is selecting the epoch on the test set correct?

No. The test set is supposed to be an independent estimate of performance on unseen data.
When it is also used to choose which epoch to keep (and, in fine-tuning, which fine-tuning
epoch to keep for each sparsity), it becomes part of model selection: the reported number
is the maximum of several noisy test measurements and is therefore optimistically biased.
This is a form of test-set leakage. The bias grows with the number of choices made on the test
set; here that is 5 epochs for the dense model and 2 for each of 7 sparsities.
The correct procedure is to hold out a validation set from the training data
(or use cross-validation), select on it, and evaluate the test set once on the final choice.
That is the corrected protocol.

The procedure is invalid regardless of how large the effect turns out to be. A test score
is an unbiased estimate only if the test set had no influence on the model that produced it.
Once the test set has chosen the checkpoint, the reported test accuracy is no longer an
independent measurement. A small observed effect in one experiment does not make the procedure
acceptable: the bias depends on the noise between epochs, the number of candidates and
the dataset, and cannot be known in advance.

**Selected vs fixed last-epoch checkpoints** (`results/part_a/selection_vs_last_epoch.csv`,
computed from the existing per-epoch logs; 8 selections per run: dense + 7 fine-tunings):

- *Original protocol.* The log contains the test accuracy of every epoch, so the selected
  checkpoint can be compared directly with the last epoch. Test-based selection picked the
  last epoch in 23 of 24 selections (3 seeds). The exception, seed 2 at sparsity 0.60, was a
  tie: both fine-tuning epochs scored 99.01%, and the training loop keeps the earlier epoch
  on a tie. In all 24 cases the selected test accuracy equals the last-epoch test accuracy, so
  in this experiment test-based selection reported exactly the same numbers as a fixed
  "last epoch" rule (difference 0.00 pp). The reason is that, with these schedules, test
  accuracy never decreased in the final epoch.
- *Corrected protocol.* Validation-based selection picked the last epoch in 20 of 24
  selections. All 4 exceptions were ties in validation accuracy: the dense model with seeds 0
  and 1, and 0.99 fine-tuning with seeds 0 and 1, where the network predicts one class.
  For these 4 cases the last-epoch test accuracy was deliberately not measured, because
  the test set is evaluated only for the selected checkpoint, so it cannot be compared.

**What the difference between the protocols does and does not show.** For the dense model
the protocols differ by about 0.1 pp (99.01% vs 98.97%; seed means 99.06% vs 98.95%), close
to the seed-to-seed standard deviation (0.07–0.08 pp). This difference does **not** measure
the effect of leakage. The two protocols train on different data (60,000 vs 54,000 images),
can select different epochs, and therefore produce different models. The cleaner evidence is
the within-protocol comparison above, which shows that leakage had no measurable effect
on the original numbers in this particular experiment. Those numbers are still not
methodologically valid test estimates.

## A3. Accuracy and size for each sparsity

Main results: seed 0, test accuracy (%) and theoretical non-zero size (definition 1 above).
Size is identical before and after fine-tuning, because the masks keep every pruned weight at
exactly zero. This was checked after every fine-tuning epoch, for every run.

**Original protocol (selection on the test set)**

| Sparsity | Pruned: accuracy | Pruned: theoretical size (MB / MiB) | Pruned + fine-tuned: accuracy | Pruned + fine-tuned: theoretical size (MB / MiB) |
|---|---|---|---|---|
| 0.50 | 98.42 | 2.400 / 2.289 | 99.13 | 2.400 / 2.289 |
| 0.60 | 97.73 | 1.920 / 1.831 | 99.11 | 1.920 / 1.831 |
| 0.70 | 91.04 | 1.441 / 1.374 | 99.07 | 1.441 / 1.374 |
| 0.80 | 44.04 | 0.961 / 0.916 | 98.93 | 0.961 / 0.916 |
| 0.90 | 15.90 | 0.481 / 0.459 | 98.50 | 0.481 / 0.459 |
| 0.95 | 13.83 | 0.241 / 0.230 | 96.79 | 0.241 / 0.230 |
| 0.99 | 10.32 | 0.049 / 0.047 | 54.19 | 0.049 / 0.047 |

**Corrected protocol (selection on the validation set)**

| Sparsity | Pruned: accuracy | Pruned: theoretical size (MB / MiB) | Pruned + fine-tuned: accuracy | Pruned + fine-tuned: theoretical size (MB / MiB) |
|---|---|---|---|---|
| 0.50 | 98.71 | 2.400 / 2.289 | 98.99 | 2.400 / 2.289 |
| 0.60 | 98.27 | 1.920 / 1.831 | 99.03 | 1.920 / 1.831 |
| 0.70 | 93.93 | 1.441 / 1.374 | 98.94 | 1.441 / 1.374 |
| 0.80 | 41.59 | 0.961 / 0.916 | 98.81 | 0.961 / 0.916 |
| 0.90 | 22.33 | 0.481 / 0.459 | 98.59 | 0.481 / 0.459 |
| 0.95 | 8.96 | 0.241 / 0.230 | 96.12 | 0.241 / 0.230 |
| 0.99 | 10.32 | 0.049 / 0.047 | 11.35 | 0.049 / 0.047 |

The actual sparsity of the pruned layers equals the target in every case: 0.5000 … 0.9900, with
4-digit agreement. Biases are never pruned, so the sparsity of *all* parameters is slightly
lower (0.9898 at 0.99).

**Supplementary: variation over three seeds.** Mean ± sample standard deviation (n − 1) of
test accuracy, pruned + fine-tuned. All stages, including dense and pruned-only, are in
`results/part_a/seed_aggregate.csv`, with per-seed values in `tables.md`:

| Sparsity | Original | Corrected |
|---|---|---|
| 0.50 | 99.11 ± 0.02 | 98.99 ± 0.01 |
| 0.60 | 99.09 ± 0.07 | 98.98 ± 0.07 |
| 0.70 | 99.04 ± 0.08 | 98.98 ± 0.06 |
| 0.80 | 98.88 ± 0.13 | 98.81 ± 0.10 |
| 0.90 | 98.34 ± 0.23 | 98.34 ± 0.32 |
| 0.95 | 95.82 ± 0.97 | 96.17 ± 0.05 |
| 0.99 | 41.10 ± 14.01 | 22.88 ± 19.98 |

**Theoretical vs measured file sizes** (identical in both protocols; `results/part_a/model_sizes.csv`):

| Sparsity | Non-zero parameters | (1) Theoretical non-zero (MB) | Theoretical ratio | (2) Dense serialized (MB) | (2) Checkpoint file on disk (MB) | (3) Sparse CSR serialized (MB) |
|---|---|---|---|---|---|---|
| 0 (dense) | 1,199,882 | 4.800 | 1.0x | 4.803 | 4.803 | – |
| 0.50 | 600,058 | 2.400 | 2.0x | 4.803 | 4.803 | 12.004 |
| 0.60 | 480,093 | 1.920 | 2.5x | 4.803 | 4.803 | 9.605 |
| 0.70 | 360,128 | 1.441 | 3.3x | 4.803 | 4.803 | 7.206 |
| 0.80 | 240,164 | 0.961 | 5.0x | 4.803 | 4.803 | 4.807 |
| 0.90 | 120,199 | 0.481 | 10.0x | 4.803 | 4.803 | 2.407 |
| 0.95 | 60,216 | 0.241 | 19.9x | 4.803 | 4.803 | 1.208 |
| 0.99 | 12,230 | 0.049 | 98.1x | 4.803 | 4.803 | 0.248 |

Only column (1) shrinks in proportion to sparsity. It is an estimate of the minimum storage for
the non-zero values. The files actually written by PyTorch are either unchanged (2) or
include index overhead (3).

Figures: `results/part_a/figures/accuracy_vs_sparsity.png`,
`finetuned_accuracy_zoom.png`, `model_size_vs_sparsity.png`.

## A4. Discussion

**Pruning without fine-tuning** degrades quickly. At 0.50 accuracy drops by 0.3–0.6 pp
(seed mean: −0.6 pp original, −0.8 pp corrected). At 0.60 the drop is already 1.4–2.5 pp
on average, and 0.70 loses about 11 pp. From 0.80 upwards the network is close to
unusable: 34–70% at 0.80 depending on the seed, and 8–22% at 0.90–0.99. Removing
weights by magnitude alone, without letting the remaining weights adapt, is therefore
"safe" only at about 0.5 for this network.

**Fine-tuning recovers almost all the accuracy** up to high sparsity. Two epochs restore
accuracy to within about 0.1–0.2 pp of the dense model up to 0.80, a 5x reduction of the
theoretical size. At 0.90 (10x) accuracy is 98.3% (about 0.6–0.7 pp below dense). At 0.95 (20x)
it is 95.8–96.2%, a loss of about 3 pp. At 0.99 (98x) results are unstable: between
11.35% and 54.19% depending on the seed. Some runs never leave the state in which the
network predicts a single class for all 10,000 test images
(`results/part_a/predictions_sparsity_0.99.json`).

**Up to which sparsity is accuracy comparable to the dense model?** Taking "comparable" as
within about 0.2 pp, which is roughly two seed standard deviations: up to **0.80** with fine-tuning
in both protocols, and only up to about **0.50** without it. At 0.50–0.60 the fine-tuned model
is even marginally above the dense one in the original protocol. This is partly because fine-tuning
adds two extra training epochs with a different optimizer, so not all of the gain can be
credited to pruning.

**How useful is pruning for size?** It depends on how the model is stored:

- The theoretical non-zero size falls from 2x smaller at 0.50 to 98x smaller at 0.99. It
  assumes zeros and indices cost nothing to store, and is not the size of any file.
- The dense serialized size (`torch.save` of the `state_dict`, and the checkpoint files on disk)
  stays at 4.80 MB at every sparsity, because the zeros are stored.
- A sparse format must also store indices. With PyTorch CSR (int64 indices) the file is
  *larger* than the dense one up to 0.70 and only breaks even at 0.80; it reaches 2x at 0.90
  and 19x at 0.99.

Real savings therefore need high sparsity and a compact sparse format: smaller indices,
bitmasks, or compression of the zero runs. Speed-ups also need hardware or kernels that skip
zeros, because unstructured sparsity does not by itself reduce computation on ordinary dense
hardware.

## A5. How magnitude-based pruning is implemented

**Criterion.** A weight's importance is its absolute value |w|. The weights closest to zero
contribute least to the layer outputs and are removed first. Pruning is unstructured
(individual weights, not whole channels) and local: each layer is pruned separately to the
same sparsity.

**`fine_grained_prune(tensor, sparsity)`** prunes one weight tensor in place:

1. clamps `sparsity` to [0, 1]. For 1.0 it zeroes the whole tensor and returns an all-zero mask;
   for 0.0 it returns an all-ones mask;
2. computes the number of weights to remove, `num_zeros = round(numel * sparsity)`;
3. computes `importance = |tensor|` and finds the threshold, the `num_zeros`-th smallest
   importance, with `kthvalue`;
4. builds the mask `importance > threshold`: True for weights kept, False for pruned;
5. multiplies the tensor by the mask (`mul_`), setting the pruned weights to zero, and returns
   the mask.

Weights equal to the threshold are also removed. If many weights tie with the threshold, for example
weights that are already zero, the real sparsity can exceed the target. With trained float weights
this did not happen: the actual sparsity matched the target in all runs.

**`FineGrainedPruner.prune(model, sparsity_dict)`** walks `model.named_parameters()` and
prunes only tensors with more than one dimension: the weights of `conv1`, `conv2`, `fc1` and
`fc2`. Biases are skipped. `sparsity_dict` is either one value for every layer, as used here,
or a dictionary with a value per layer. It returns a dictionary of masks keyed by parameter
name, which the constructor stores in `self.masks`.

**`FineGrainedPruner.apply(model)`** multiplies every parameter by its stored mask. During
fine-tuning it runs as a callback after each `optimizer.step()`. This is necessary because
gradients, momentum and weight decay would otherwise give pruned weights non-zero values again.
The unit test `test_without_callback_zeros_regrow` demonstrates this.

**Effect of uniform per-layer sparsity.** Every layer loses the same fraction of weights, so
small layers are hit hardest. At 0.99 `conv1` keeps only 3 of its 288 weights and `fc2`
13 of 1,280, while `fc1` (98% of all weights) still keeps 11,796. With 3 weights left for
32 filters, at most 3 first-layer filters are non-zero, which explains the collapse at 0.99. A global
threshold, or a lower sparsity for the small layers, would most likely do better at the same
overall size; this was not tested here.

## Observations and limitations

- **One seed per table.** The A3 tables use seed 0; seeds 1–2 show that differences below
  about 0.1–0.2 pp, and every result at 0.99, are within run-to-run variation. Three seeds are
  enough to show variation, not to estimate it precisely.
- **Protocol comparison is confounded** by the training-set size: 60,000 vs 54,000 images.
- **Fine-tuning hyperparameters were not tuned** (2 epochs, lr 0.1 as in the original). At
  0.99, more epochs or a lower learning rate might avoid the collapse; this was not explored,
  to stay with the original setup.
- **Only storage size was assessed.** The theoretical size is an estimate; the serialized
  sizes are measured files. Neither inference latency nor runtime memory was measured for
  Part A; Part B covers latency.
- **Leakage effect measured only within the original protocol.** In the corrected protocol the
  last-epoch test accuracy was not recorded when an earlier, tied epoch was selected (4 of 24
  cases); experiments were not re-run to obtain it.
- **Changes to the original code** were limited to an explicit `device` argument, logging,
  no progress bars, and seeding and deterministic kernels. The pruning logic, model and
  hyperparameters are unchanged. Unlike the original notebook, the RNG is re-seeded before
  each sparsity, so all sparsities see the same data order.
