# Part C — Edge Impulse: results and answers to C1–C10

**Where the numbers come from.** Every Edge Impulse value below was read from Edge Impulse Studio
by the student and transcribed into `results/part_c/edge_impulse_results.json`. Nothing here was
measured or re-computed locally, and no Studio screenshot is stored in the repository yet (see
[Evidence still needed](#evidence-still-needed)). Locally, `python -m part_c.edge_impulse_results`
only checks that the recorded numbers agree with each other and with the dataset manifest, and
computes the C7 memory utilisation. Latency, RAM and flash figures are **Edge Impulse estimates**,
not measurements on hardware.

| | Status |
|---|---|
| C1–C7 | done |
| C8 | done; the precision actually run on the phone was not independently verified |
| C9 | optional, **not done** |
| C10 | **attempted, not completed**: no Part B model ran on the phone |

## C1. Classes and data

Classes: **airplane** (CIFAR-10 label 0) and **automobile** (label 1). The images were exported
from the original CIFAR-10 files with `python -m part_c.prepare_dataset`, as lossless 32×32 RGB
PNGs named `<label>.<split>_<CIFAR-10 index>.png`. Local verification
(`results/part_c/dataset_summary.json`): every PNG has the original pixels and label, and there
are no exact duplicates, including between training and test.

| | airplane | automobile | total |
|---|---:|---:|---:|
| Training | 5,000 | 5,000 | 10,000 |
| Test | 1,000 | 1,000 | 2,000 |

## C2. Upload

The training and test folders were uploaded separately with their categories (no automatic
split): 10,000 training and 2,000 test images, as recorded in Studio.

## C3. Features and network (not pretrained)

| | Setting |
|---|---|
| Input | 32×32 RGB (Image processing block) |
| Learning block | Classification (Keras), trained from scratch |
| Architecture | 2D conv/pool, 16 filters → 2D conv/pool, 32 filters → Flatten → Dropout 0.25 → Dense, 2 classes |

The filter counts are those recorded in Studio (16, then 32).

## C4. Training

5 training cycles, learning rate 0.001, batch size 64, 10% validation split, int8 profiling
(post-training quantization) enabled.

| Validation set (10% of training) | Float32 | Int8 |
|---|---:|---:|
| Accuracy | 89.1% | 89.0% |
| Loss | 0.25 | 0.25 |
| Peak RAM (estimate) | 81.6 KB | 22.1 KB |
| Model flash (estimate) | 57.4 KB | 38.3 KB |

## C5. Test set, confidence threshold 0.7

The requested threshold was 0.7. There is no stored screenshot of the threshold setting, so it is
not independently verified. The six int8 example scores below are consistent with it: every
uncertain example has a top score ≤ 0.59 and every confident one ≥ 0.80.

| Test set (2,000 images) | Float32 | Int8 |
|---|---:|---:|
| Accuracy (correct / 2,000) | **83.85%** | **83.90%** |
| Correct | 1,677 | 1,678 |
| Incorrect | 83 | 82 |
| Uncertain (top score below the threshold) | 240 | 240 |
| Accuracy of the 1,760 confident predictions (derived) | 95.28% | 95.34% |

The reported accuracies equal correct / 2,000, so Studio counts uncertain samples as not correct.

Confusion matrices (rows: true class; columns: prediction):

| Float32 | airplane | automobile | uncertain |
|---|---:|---:|---:|
| airplane | 886 | 25 | 89 |
| automobile | 58 | 791 | 151 |

| Int8 | airplane | automobile | uncertain |
|---|---:|---:|---:|
| airplane | 887 | 25 | 88 |
| automobile | 57 | 791 | 152 |

Representative int8 classifications (the number in the name is the CIFAR-10 test index; each
sample was checked against the dataset manifest):

| Sample | airplane | automobile | Outcome |
|---|---:|---:|---|
| airplane.test_09987 | 0.96 | 0.04 | correct |
| airplane.test_09983 | 0.20 | 0.80 | incorrect |
| airplane.test_09957 | 0.52 | 0.48 | uncertain |
| automobile.test_09998 | 0.13 | 0.87 | correct |
| automobile.test_09866 | 0.92 | 0.08 | incorrect |
| automobile.test_09894 | 0.41 | 0.59 | uncertain |

Float32 examples were not recorded.

**Observations.** Automobiles are more often uncertain (151–152 vs 88–89) and more often
mistaken for airplanes (57–58 vs 25). 12% of the test images fall below the 0.7 threshold for both
models; when the model is confident, it is right about 95% of the time.

## C6. Float32 vs int8

| | Float32 | Int8 | Int8 / float32 |
|---|---:|---:|---:|
| Test accuracy, threshold 0.7 | 83.85% | 83.90% | +0.05 points |
| Validation accuracy | 89.1% | 89.0% | −0.1 points |
| Peak RAM | 81.6 KB | 22.1 KB | 0.27× |
| Model flash | 57.4 KB | 38.3 KB | 0.67× |
| Latency, Arduino Nano 33 BLE Sense | 1,645 ms | 120 ms | 13.7× faster |
| Latency, Arduino Portenta H7 | 28 ms | 11 ms | 2.5× faster |

Int8 quantization costs no meaningful accuracy here (one more correct test image, 0.1 points less
on validation), needs about a quarter of the RAM and two thirds of the flash, and is much faster
on microcontrollers, most of all on the Cortex-M4F of the Nano 33 BLE Sense. On the Linux boards
(UNO Q, Raspberry Pi 4/5) both versions take 2–3 ms, so int8 brings no latency benefit there
(on the UNO Q the estimate is even 1 ms slower).

## C7. Targets with a 20–30% memory margin

**Rule.** For each resource, utilisation = model need / device memory: **≤ 70%** fits with the
30% margin, **70–80%** fits only with the 20% margin, **> 80%** does not fit. RAM and flash must
both pass. The model needs are the Edge Impulse estimates from C4 (float32: 81.6 KB RAM,
57.4 KB flash; int8: 22.1 KB RAM, 38.3 KB flash). They were recorded for one target and are
applied to every device here, as an approximation. Device memory comes from the manufacturers'
official pages, read on 2026-12-19:
[Nano 33 BLE Sense datasheet](https://docs.arduino.cc/resources/datasheets/ABX00031-datasheet.pdf),
[Portenta H7 datasheet](https://docs.arduino.cc/resources/datasheets/ABX00042-ABX00045-ABX00046-datasheet.pdf),
[UNO Q datasheet](https://docs.arduino.cc/resources/datasheets/ABX00162-ABX00173-datasheet.pdf),
[VENTUNO Q product page](https://arduino.cc/product-ventuno-q),
[Raspberry Pi 4](https://www.raspberrypi.com/products/raspberry-pi-4-model-b/),
[Raspberry Pi 5](https://www.raspberrypi.com/products/raspberry-pi-5/),
[Pico series](https://www.raspberrypi.com/documentation/microcontrollers/pico-series.html).
KB is taken as 1,024 bytes on both sides. Reading either side as 1,000 bytes changes the
percentages by under 3% and no verdict. Table produced by `python -m part_c.edge_impulse_results`.

| Device (memory used for the check) | Model | RAM use | Flash use | Verdict | Est. latency (ms) |
|---|---|---:|---:|---|---:|
| Arduino Nano 33 BLE Sense (256 KB RAM, 1 MB flash) | float32 | 31.87% | 5.61% | fits (30% margin) | 1,645 |
| | int8 | 8.63% | 3.74% | fits (30% margin) | 120 |
| Arduino Portenta H7 (internal 1 MB RAM, 2 MB flash) | float32 | 7.97% | 2.80% | fits (30% margin) | 28 |
| | int8 | 2.16% | 1.87% | fits (30% margin) | 11 |
| Arduino Nicla Vision, M7 core | float32 | — | — | memory not verified | 28 |
| | int8 | — | — | memory not verified | 12 |
| Arduino Nicla Vision, M4 core | float32 | — | — | memory not verified | 172 |
| | int8 | — | — | memory not verified | 34 |
| Arduino UNO Q, Linux side (2 GB RAM, 16 GB eMMC, smallest variant) | float32 | <0.01% | <0.01% | fits (30% margin) | 2 |
| | int8 | <0.01% | <0.01% | fits (30% margin) | 3 |
| Arduino VENTUNO Q (16 GB RAM shared with GPU/NPU, 64 GB eMMC) | float32 | <0.01% | <0.01% | fits (30% margin) | no classifier result |
| | int8 | <0.01% | <0.01% | fits (30% margin) | no classifier result |
| Raspberry Pi 4 (1 GB RAM, smallest variant; microSD) | float32 | <0.01% | — | fits (30% margin) | 3 |
| | int8 | <0.01% | — | fits (30% margin) | 2 |
| Raspberry Pi 5 (1 GB RAM, smallest variant; microSD) | float32 | <0.01% | — | fits (30% margin) | 2 |
| | int8 | <0.01% | — | fits (30% margin) | 2 |
| Raspberry Pi RP2040 / Pico (264 kB SRAM, 2 MB flash) | float32 | 30.91% | 2.80% | fits (30% margin) | not profiled |
| | int8 | 8.37% | 1.87% | fits (30% margin) | not profiled |
| Raspberry Pi RP2350 / Pico 2 (520 kB SRAM, 4 MB flash) | float32 | 15.69% | 1.40% | fits (30% margin) | not profiled |
| | int8 | 4.25% | 0.94% | fits (30% margin) | not profiled |

**Answer.**
- **Memory:** every device whose memory could be verified fits **both** models with the full
  30% margin. The tightest case is float32 on the Nano 33 BLE Sense and the RP2040, at about 32%
  and 31% of RAM.
- **Latency is what separates the models.** On the Nano 33 BLE Sense, float32 needs an estimated
  1,645 ms per image and int8 120 ms. On the Nicla Vision M4 core, the figures are 172 ms and
  34 ms. On the M7-class boards (Portenta H7, Nicla Vision M7), int8 takes 11–12 ms and float32
  28 ms. On the Linux boards both take 2–3 ms.
- **Nicla Vision:** listed with latency only. The official sources fetched do not state its
  internal SRAM and flash, or how they are split between the M7 and M4 cores. Its chip family
  (STM32H747) is documented with 1 MB RAM and 2 MB flash on the Portenta H7, which would give the
  same "fits" verdict. That is an inference, not a verified specification.
- **VENTUNO Q:** fits by memory, but Edge Impulse gave no classifier latency. Its displayed 1 ms
  is image processing only.
- **RP2040 / RP2350:** fit by memory on paper, but they were not profiled, so they have no latency
  estimate.
- **Estimates only.** This is estimated memory compatibility, not execution on hardware. No model
  was run on any of these boards (C9 not done). The margin is what has to cover what the estimates
  leave out: firmware, the camera frame buffer, stack and the OS on the Linux boards. For
  Linux boards the GB-scale RAM is system memory shared with the OS, not free memory for the model.

## C8. Int8 model on the phone

The int8 model was selected in the Deployment UI and run in the phone browser through the Edge
Impulse phone client (WebAssembly); live camera inference worked. Limitations:
- The precision actually executed on the phone was not independently verified: the selection in
  the UI is the only evidence that int8 was used.
- Camera examples were tried manually; their scores are not recorded here.

## C9. Optional microcontroller deployment

Not done (optional).

## C10. Part B ONNX models on the phone — attempted, not completed

| # | File (from `models/part_b/`, unchanged) | Result |
|---|---|---|
| 1 | `mobilenetv2_cifar10_fp32_opset13.onnx` (float32) | Import succeeded and the model was converted to TFLite. The C++ library deployment succeeded. The WebAssembly build, needed for the phone, failed with "Failed to build binary", so it did not run on the phone. |
| 2 | `mobilenetv2_cifar10_int8_qdq_opset13.onnx` (int8 U8S8, main) | Import failed during the TFLite conversion: `ERROR_NEEDS_CUSTOM_OPS`, `ClipByValue`, "Unable to open file as blob". |
| 3 | `mobilenetv2_cifar10_int8_qdq_s8s8_opset13.onnx` (int8 S8S8, supplementary) | Import also failed; the exact cause was not recorded. |

**Conclusion.** C10 was attempted but not completed: neither Part B model ran on the phone. The
float32 model is usable by Edge Impulse (it converts and builds as a C++ library), but its
WebAssembly build failed. Neither already-quantized QDQ ONNX model could be imported.

What the local files show, and possible explanations (not tested):
- Both int8 graphs contain no `Clip` op: ONNX Runtime folded the ReLU6 activations into the
  quantization ranges. They consist of 66 QuantizeLinear, 172 DequantizeLinear, 52 Conv, 10 Add,
  GlobalAveragePool, Flatten and Gemm (`results/part_c/part_b_model_check.json`). So the
  `ClipByValue` that needed a custom op was created by the ONNX → TensorFlow conversion itself.
  One possible source is the translation of QuantizeLinear, which saturates values to the int8
  range. The float32 graph, which does contain 35 `Clip` ops, converted without this error.
- The WebAssembly failure may be a size or resource limit of the build (the float32 model is
  8.9 MB as an ONNX file, against 57.4 KB of estimated flash for the Part C CNN), but the recorded
  error message gives no cause.

Not tried: the opset-12/11 re-exports of the float32 model and the "Edge Impulse quantizes the
float32 model with representative data" fallback (`part_c/byom_alternatives.py`). The first
would not obviously help, because the float32 import itself succeeded. The second would replace
the Part B int8 model with Edge Impulse's own quantization, so it would be a deviation.

The original Part B models were not modified; `python -m part_c.check_models` confirms their
hashes and predictions.

## Evidence still needed

No screenshot is stored in `results/part_c/screenshots/` yet. The final report needs, from the
student's own Studio sessions (crop e-mail, user name, project IDs and API keys):

| Part | Evidence |
|---|---|
| C2 | Data acquisition: training and test totals per label |
| C3 | Impulse design, feature generation, network architecture (16 and 32 filters) |
| C4 | Training settings; float32 and int8 training output with on-device estimates |
| C5 | **Threshold set to 0.7** (the only evidence for the setting); float32 and int8 test results with confusion matrices; the 6 int8 examples; float32 examples if the report shows them (no float32 scores are recorded) |
| C7 | Per-target estimates (one per device, both versions); the VENTUNO Q page showing no classifier result |
| C8 | Deployment page with int8 selected; phone screenshots with scores (camera results are not recorded yet) |
| C10 | Float32 import settings and success; C++ deployment success; the "Failed to build binary" error; U8S8 error with `ERROR_NEEDS_CUSTOM_OPS` / `ClipByValue`; S8S8 error text if still available |

Values still unrecorded: the Studio target used for the validation RAM/flash estimates, the
float32 example scores, the C8 camera scores and phone model, and the S8S8 error text.
