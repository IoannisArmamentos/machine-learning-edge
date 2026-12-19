# Part B — PTQ with ONNX Runtime: results and answers to B1–B5

All numbers come from one execution of `part_b/mobilenetv2_ptq.ipynb` (committed with its outputs).
Raw results are in `results/part_b/`. The checkpoint and the ONNX models are in `models/part_b/`,
which is not tracked by Git. The last two code cells of the notebook (the three-way comparison
table and the model-file hashes) were executed afterwards, separately: they only read the saved
`results.json` and model files, and measure or retrain nothing.

**Environment.** Python 3.14.4, PyTorch 2.15.0+rocm7.14, torchvision 0.29.2, ONNX 1.23.2,
ONNX Runtime 1.32.0 (CPUExecutionProvider). Hardware: AMD Radeon RX 9070 XT for training and GPU
latency, AMD Ryzen 9 7900X for CPU latency (`powersave` governor, not changed).

## Protocol

| Step | Setting |
|---|---|
| Model | torchvision MobileNetV2, ImageNet weights `IMAGENET1K_V1`; `classifier[1]` replaced by a 10-class layer; **all layers fine-tuned** |
| Preprocessing | `Resize(224×224)` → `ToTensor` → ImageNet `Normalize`; no augmentation (as in the Assignment 2 MobileNetV2 code) |
| Training | GPU, **10 epochs, Adam lr 0.001, batch 64, cross-entropy**; seed 0, deterministic kernels requested, seeded loader workers |
| Model selection | none: the model after epoch 10 is used; the test set was not evaluated during training |
| ONNX export | TorchScript exporter, **opset 13**, fixed input 1×3×224×224, single self-contained file |
| Quantization | ONNX Runtime static PTQ: `quant_pre_process` → `quantize_static`, QDQ, per-channel int8 weights, MinMax calibration; **main: U8S8** (uint8 activations), supplementary: S8S8 (int8 activations) |
| Calibration | **1,000 test images**, chosen with `numpy.random.default_rng(0).choice(10000, 1000, replace=False)`; indices in `results/part_b/calibration_indices.json` |
| Accuracy | all 10,000 test images, and separately the 9,000 images not used for calibration |
| CPU latency | ONNX Runtime, identical settings for every model: `ORT_ENABLE_ALL`, sequential, batch 1, same preprocessed inputs, preprocessing not timed, 100 warm-up runs, every one of the 10,000 images timed; **main: 1 thread pinned to CPU 2**, run twice in the order float32, U8S8, float32, U8S8, then S8S8 once; supplementary: 12 threads pinned to CPUs 0–11 (float32 and U8S8) |

## B1. Fine-tuning

The model has 2,236,682 parameters, all trainable. Training took 29.9 min (about 175 s per epoch).

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Training loss | 0.512 | 0.338 | 0.275 | 0.231 | 0.214 | 0.181 | 0.164 | 0.148 | 0.137 | 0.130 |
| Training accuracy (%) | 82.52 | 88.53 | 90.52 | 92.16 | 92.55 | 93.79 | 94.31 | 94.86 | 95.13 | 95.45 |

Figure: `results/part_b/figures/training_curves.png`. Log: `results/part_b/training_log.csv`.

## B2. Float32 model: accuracy and latency

**Test accuracy: 90.37%** on all 10,000 test images, and 90.36% on the 9,000 non-calibration images.

Mean latency per image, with batch 1 and preprocessing excluded:

| Runtime | Images | Mean (ms) | Median (ms) | p95 (ms) |
|---|---|---|---|---|
| PyTorch, GPU (RX 9070 XT) | 10,000 | **4.877** | 4.795 | 5.508 |
| PyTorch, CPU, 1 thread | 1,000 | 10.632 | 10.511 | 11.888 |
| ONNX Runtime, CPU, 1 thread (used in B5) | 10,000 | **4.949** | 4.886 | 5.445 |

On the GPU a single 224×224 image is too little work to keep the device busy. The time is dominated
by launching many small kernels (roughly one per layer), so the GPU is no faster than one CPU core running ONNX Runtime.

## B3. Float32 ONNX model

| | Value |
|---|---|
| File | `models/part_b/mobilenetv2_cifar10_fp32_opset13.onnx`, one file with no external data |
| **Size on disk** | **8,919,496 bytes = 8.92 MB = 8.51 MiB** |
| Opset / IR version | 13 / 7 (checked in the saved file) |
| Operators | 52 Conv (batch norm folded into the convolutions), 35 Clip (ReLU6), 10 Add, GlobalAveragePool, Flatten, Gemm |
| For reference | PyTorch `state_dict` 9.20 MB; 2,236,682 parameters × 4 bytes = 8.95 MB |
| Parity with PyTorch | largest logit difference 2.3·10⁻⁵ over 500 images; identical predicted class for **10,000/10,000** test images |

## B4. Static int8 post-training quantization

The quantization took 23 s with the 1,000 calibration images. The main int8 model uses **uint8
activations and int8 weights (U8S8)**.

| | Value |
|---|---|
| File | `models/part_b/mobilenetv2_cifar10_int8_qdq_opset13.onnx` |
| **Size on disk** | **2,611,543 bytes = 2.61 MB = 2.49 MiB** (3.42× smaller) |
| Stored weights | 2,219,626 bytes of int8 weights; biases as int32 (136,528 bytes); float32 scales (136,788 bytes) |
| Graph | 66 QuantizeLinear, 172 DequantizeLinear around the original 52 Conv, 10 Add and Gemm (QDQ format) |
| **Executed by ONNX Runtime** | **52/52 convolutions as `QLinearConv`, 10/10 residual additions as `QLinearAdd`, the classifier as `QGemm`**; one quantization at the input and one dequantization at the output |

The quantization was checked in the graph ONNX Runtime actually executes, not only in the file:
- **Integer arithmetic throughout:** after ONNX Runtime fuses the QDQ patterns, every convolution,
  addition, pooling and the classifier run as integer kernels.
- **Weights stored as int8:** the file holds 2.2 MB of int8 weights and no float32 weight tensors.
- **The model runs:** it produced predictions for all 10,000 test images, identical in both
  1-thread rounds.

### U8S8 vs S8S8: what differs and why U8S8 is the main model

Two int8 models were made from the same preprocessed float32 model, with the same 1,000
calibration images and the same MinMax ranges. **They differ only in the data type of the
activations**, i.e. the tensors passed between layers:

| | U8S8 — main | S8S8 — supplementary |
|---|---|---|
| Activations | **uint8** (0…255) with scale and zero point | **int8** (−128…127) with scale and zero point |
| Weights | int8, per output channel, symmetric (zero point 0) | identical |
| Biases | int32 | identical |
| `quantize_static` | `activation_type=QuantType.QUInt8` | `activation_type=QuantType.QInt8` (the ONNX Runtime 1.32 default) |
| File | `mobilenetv2_cifar10_int8_qdq_opset13.onnx` | `mobilenetv2_cifar10_int8_qdq_s8s8_opset13.onnx` |

Both give 256 levels over the same calibrated range, so they were expected to be about equally
accurate, and they are (B5). What differs is **which operators ONNX Runtime can execute with
integer kernels on this CPU.** It fuses each `DequantizeLinear → op → QuantizeLinear` pattern
into an integer operator only when it has a kernel for that type combination. Otherwise the
operator runs in float32 between a dequantization and a re-quantization. (x86 VNNI's 8-bit
dot-product instruction multiplies unsigned 8-bit by signed 8-bit values, which matches U8S8.)

Measured operator coverage in the graph ONNX Runtime 1.32 executes (`ORT_ENABLE_ALL`, this CPU):

| Executed by ONNX Runtime | U8S8 | S8S8 |
|---|---|---|
| Convolutions as integer `QLinearConv` | **52 / 52** | 37 / 52 (the first 3×3, all 17 depthwise, 19 of 34 pointwise) |
| Convolutions left in float32 (`Conv` between DQ/Q) | 0 | 15 (pointwise) |
| Residual additions as integer `QLinearAdd` | **10 / 10** | 0 / 10 (float32 `Add`) |
| Classifier / pooling | `QGemm` / `QLinearGlobalAveragePool` | `QGemm` / `QLinearGlobalAveragePool` |
| Remaining Quantize / Dequantize nodes | 1 / 1 (input / output) | 36 / 76 |

With S8S8, a large part of the network still computes in float32 and adds conversions around it.
It is therefore only 1.24× faster than float32, against 2.10× for U8S8, with practically the same
accuracy and size. U8S8 is the model whose execution is actually integer from input to output, so
it is the int8 model reported in B4–B5. S8S8 is reported as a supplementary result.

**Calibration/test overlap.** As the assignment requires, the 1,000 calibration images come from
the test set:
- **What they are used for:** only to set the activation ranges; their labels are never used.
- **Consequence:** the int8 model is not entirely independent of 10% of the test set.
- **How it is handled:** B5 therefore also reports accuracy on the 9,000 non-calibration images.

## B5. Float32 vs int8

Main comparison: ONNX Runtime, CPU, 1 thread, identical settings, all 10,000 test images.
Accuracy is given separately for:
- **the full test set** (10,000 images), which the assignment asks for;
- **the non-calibration subset** (9,000 images), which the quantization never saw, so it is the
  cleaner estimate;
- **the calibration subset** (1,000 images).

| | Float32 (ONNX) | Int8 (ONNX, U8S8) | Change |
|---|---|---|---|
| Test accuracy, all 10,000 images | **90.37%** | **89.70%** | −0.67 pp |
| Test accuracy, 9,000 non-calibration images | 90.36% | 89.61% | −0.74 pp |
| Test accuracy, 1,000 calibration images | 90.50% | 90.50% | 0.00 pp |
| Mean latency, round 1 / round 2 | **4.949 / 4.925 ms** | **2.358 / 2.282 ms** | **2.10× / 2.16× faster** |
| Median latency, round 1 | 4.886 ms | 2.282 ms | 2.14× faster |
| p95 latency, round 1 | 5.445 ms | 2.912 ms | 1.87× faster |
| ONNX file size | **8.92 MB** | **2.61 MB** | **3.42× smaller** |

- **Same predictions:** the two models predict the same class for 9,635/10,000 images (96.4%).
  Per-class differences range from −4.9 pp (horse) to +4.6 pp (cat), and largely cancel out.
- **Latency is stable across rounds:** round-to-round differences are under 0.1 ms. The histograms
  of the two models do not overlap (`results/part_b/figures/latency_histogram.png`).
- **Supplementary, 12 threads:**
  - float32: mean 1.811 ms, median 1.598 ms;
  - int8: mean 2.398 ms, median 1.195 ms.
  - The int8 median is 1.34× faster, but this setting has a heavy tail: 1,304 int8 images above 5 ms.
    Its mean is therefore not reliable. For batch-1 inference of a small model, splitting work
    across 12 threads mostly adds synchronization overhead.
  - Predictions are identical to the 1-thread runs.

### Float32 vs U8S8 vs S8S8 (all three ONNX models)

| | Float32 | Int8 U8S8 (main) | Int8 S8S8 (supplementary) |
|---|---|---|---|
| Accuracy, **full test set**, 10,000 images | 90.37% | 89.70% (−0.67 pp) | 89.54% (−0.83 pp) |
| Accuracy, **non-calibration**, 9,000 images | 90.36% | 89.61% (−0.74 pp) | 89.44% (−0.91 pp) |
| Accuracy, calibration, 1,000 images | 90.50% | 90.50% (0.00 pp) | 90.40% (−0.10 pp) |
| Same prediction as float32 (of 10,000) | — | 9,635 | 9,624 |
| Mean latency, 1 thread, round 1 / round 2 | 4.949 / 4.925 ms | 2.358 / 2.282 ms | 3.982 ms / not run |
| Median / p95 latency, round 1 | 4.886 / 5.445 ms | 2.282 / 2.912 ms | 3.927 / 4.456 ms |
| Speed-up vs float32 (mean, round 1) | — | **2.10×** | 1.24× |
| ONNX file size | 8,919,496 B = 8.92 MB = 8.51 MiB | 2,611,543 B = 2.61 MB = 2.49 MiB | 2,611,968 B = 2.61 MB = 2.49 MiB |
| Size reduction vs float32 | — | 3.42× | 3.41× |
| Convolutions / additions executed as integer kernels | — | 52/52 / 10/10 | 37/52 / 0/10 |

S8S8 was timed in one round only, after the two float32/U8S8 rounds, with the same settings. The
whole table is also produced by the last-but-one cell of the notebook.

**Why the reduction is 3.4× and not 4×.** Weights shrink from 4 bytes to 1 byte, but the int8 file
also stores int32 biases, float32 scales and zero points, and 238 extra Quantize/Dequantize nodes.

**Does the calibration overlap matter?** On the calibration images int8 loses nothing (90.50% vs
90.50%), but on the other 9,000 it loses 0.74 pp. That is consistent with a small benefit from
calibrating on those very images. The evidence is weak, though: on 1,000 images 1 pp is only
10 images. The 9,000-image result is the cleaner estimate of the int8 accuracy loss.

## Model files kept for Part C

Kept locally in `models/part_b/` (not tracked by Git). The same list, with inputs/outputs and opsets,
is in `results/part_b/model_files.json`.

| File | Role | Bytes | SHA-256 |
|---|---|---|---|
| `mobilenetv2_cifar10_epoch10.pt` | PyTorch state_dict after epoch 10 (torchvision mobilenet_v2, classifier[1] = Linear(1280, 10)) | 9,197,835 | `a48bb74e40bbd43da2bb8045a7221d4f5657f51a50ac662493c589d9c41ea031` |
| `mobilenetv2_cifar10_fp32_opset13.onnx` | float32 ONNX model (B3) | 8,919,496 | `94bf739bc176400ef7d016a25d9bf9f7fdce62a9ad088c20e8a8b468f48c7edc` |
| `mobilenetv2_cifar10_fp32_opset13_preprocessed.onnx` | intermediate: quant_pre_process output, the input of quantize_static | 8,923,572 | `35502698d3fd5c3c133d4d848f29d3d1a5caa7fb5e9775f6d027855316e6a248` |
| `mobilenetv2_cifar10_int8_qdq_opset13.onnx` | int8 QDQ model, uint8 activations / int8 weights (main, B4-B5) | 2,611,543 | `cd0e637471e4cb1d521fd4e2d87dbd0b655bed4de9f4c9b6cffd0a53081e7986` |
| `mobilenetv2_cifar10_int8_qdq_s8s8_opset13.onnx` | int8 QDQ model, int8 activations / int8 weights (supplementary) | 2,611,968 | `2c8aeb9fc41853e5fce9d24ed9d0039341b7dc2e159af30cb1d3b58de69d2e6a` |

**Required preprocessing.** Every ONNX model above, float32 and both int8, has the same interface.
The int8 models quantize internally, so their input is also float32.

- **Input:** `input`, float32, shape `[1, 3, 224, 224]`, NCHW, RGB.
- **Steps:**
  1. Take the 32×32 RGB image.
  2. Resize it to 224×224 (bilinear, torchvision `Resize` on a PIL image).
  3. Scale to [0, 1] by dividing by 255.
  4. Normalize per channel, `(x − mean) / std`, with mean = [0.485, 0.456, 0.406] and
     std = [0.229, 0.224, 0.225].
- **Output:** `logits`, float32, `[1, 10]`. These are raw logits (no softmax); the prediction is the
  argmax, in the class order airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.

## Limitations

- **One training run (seed 0).** Accuracy differences of a few tenths of a point between float32 and
  int8 are within what another seed or calibration sample could change.
- **No augmentation and no validation set**, as in the protocol. Training accuracy 95.45% vs test
  90.37% shows some overfitting; augmentation would likely improve the float32 accuracy, but was not
  part of the assignment's settings.
- **Latency on a desktop CPU** (Zen 4 with AVX-512 VNNI). The relative speed-up of int8 depends
  strongly on the hardware and the ONNX Runtime kernels available, as the S8S8 result shows. Absolute
  times on an edge device will be very different. The CPU governor was `powersave` (not changed).
- **One calibration method:** MinMax, with 1,000 test images.
- **Edge Impulse compatibility not yet tested (C10):**
  - The int8 file declares extra operator-set domains added by `quant_pre_process` (`com.microsoft`
    and others, unused by the graph).
  - All models use opset 13; Edge Impulse documents no supported opset range.
  - These are handled in Part C.
- **Notebook output:** the inspection cell prints three ONNX Runtime warnings about saving optimized
  graphs. They concern only the temporary inspection files, which are deleted.
- **Execution environment:** the notebook ran in a shared Python environment (the Assignment 2
  virtual environment). The pinned versions are listed in `requirements.txt`.
