# Part C — Edge Impulse results (recorded from Studio)

How to read this file:
- **Source of the values:** every value was read from Edge Impulse Studio by the student. Cells
  marked "not recorded" were not captured; nothing has been estimated to fill them.
- **Machine-readable copy:** `results/part_c/edge_impulse_results.json`. To check it, run
  `python -m part_c.edge_impulse_results`.
- **Answers:** `part_c/SUMMARY.md`.
- **Screenshots:** they go in `results/part_c/screenshots/`. **None is stored yet.**

| | |
|---|---|
| Edge Impulse plan | Developer (free) |
| Project names | not recorded |

## C1–C2. Data

| | Training | Test |
|---|---|---|
| airplane: prepared locally | 5,000 | 1,000 |
| automobile: prepared locally | 5,000 | 1,000 |
| Total in Studio | 10,000 | 2,000 |
| Per-label counts in Studio | not recorded separately | not recorded separately |

Screenshots (missing): `C2_training_data.png`, `C2_test_data.png`

## C3. Impulse and network

| Item | Value |
|---|---|
| Image data | 32 × 32, RGB |
| Learning block | Classification, trained from scratch (not pretrained) |
| Layer 1 | 2D conv / pool, 16 filters |
| Layer 2 | 2D conv / pool, 32 filters |
| Layer 3 | Flatten |
| Layer 4 | Dropout 0.25 |
| Output | Dense, 2 classes |
| Kernel size, resize mode, number of parameters | not recorded |

Screenshots (missing): `C3_impulse.png`, `C3_features.png`, `C3_architecture.png`

## C4. Training

| Setting | Value used |
|---|---|
| Training cycles | 5 |
| Learning rate | 0.001 |
| Batch size | 64 |
| Validation set size | 10% |
| Int8 model (post-training quantization) | produced |
| Data augmentation, auto-weight classes | not recorded |
| Target device used for the RAM/flash estimates | not recorded |

| Validation (10% held out) | Float32 | Int8 |
|---|---|---|
| Accuracy (%) | 89.1 | 89.0 |
| Loss | 0.25 | 0.25 |
| Peak RAM (estimate) | 81.6 KB | 22.1 KB |
| Model flash (estimate) | 57.4 KB | 38.3 KB |
| Validation confusion matrix | not recorded | not recorded |

Screenshots (missing): `C4_settings.png`, `C4_float32_training_output.png`, `C4_int8_training_output.png`

## C5. Test set, confidence threshold 0.7

The requested threshold was 0.7. The setting is **not independently verified**, because no
screenshot of it is stored (`C5_threshold_0.7.png`, missing). The recorded int8 example scores
are consistent with it.

| Test set (2,000 images) | Float32 | Int8 |
|---|---|---|
| Accuracy reported by Studio (%) | 83.85 | 83.90 |
| Correct | 1,677 | 1,678 |
| Incorrect | 83 | 82 |
| Uncertain | 240 | 240 |
| Accuracy = correct / 2,000 (%), recomputed | 83.85 | 83.90 |

The reported accuracy equals correct / 2,000, so uncertain samples count as not correct.

| Float32 | airplane | automobile | uncertain | total |
|---|---|---|---|---|
| airplane | 886 | 25 | 89 | 1,000 |
| automobile | 58 | 791 | 151 | 1,000 |

| Int8 | airplane | automobile | uncertain | total |
|---|---|---|---|---|
| airplane | 887 | 25 | 88 | 1,000 |
| automobile | 57 | 791 | 152 | 1,000 |

Example images. Each sample name was checked against the dataset manifest:

| Model | Class | Result | Sample name | airplane score | automobile score | Screenshot |
|---|---|---|---|---|---|---|
| int8 | airplane | correct | airplane.test_09987 | 0.96 | 0.04 | missing |
| int8 | airplane | incorrect | airplane.test_09983 | 0.20 | 0.80 | missing |
| int8 | airplane | uncertain | airplane.test_09957 | 0.52 | 0.48 | missing |
| int8 | automobile | correct | automobile.test_09998 | 0.13 | 0.87 | missing |
| int8 | automobile | incorrect | automobile.test_09866 | 0.92 | 0.08 | missing |
| int8 | automobile | uncertain | automobile.test_09894 | 0.41 | 0.59 | missing |
| float32 | both | all three | not recorded | | | |

## C6. Float32 vs int8

Compiler / engine: EON Compiler (device latencies). Target of the RAM/flash estimates: not
recorded.

| | Float32 | Int8 | Int8 / float32 |
|---|---|---|---|
| Test accuracy, threshold 0.7 (%) | 83.85 | 83.90 | +0.05 points |
| Peak RAM | 81.6 KB | 22.1 KB | 0.27× |
| Flash | 57.4 KB | 38.3 KB | 0.67× |
| Latency, Nano 33 BLE Sense (ms) | 1,645 | 120 | 13.7× faster |

## C7. Device latency estimates (EON, total including image processing)

| Device | Float32 (ms) | Int8 (ms) |
|---|---|---|
| Arduino Nano 33 BLE Sense | 1,645 | 120 |
| Arduino Nicla Vision M7 | 28 | 12 |
| Arduino Nicla Vision M4 | 172 | 34 |
| Arduino Portenta H7 | 28 | 11 |
| Arduino UNO Q | 2 | 3 |
| Arduino VENTUNO Q | no classifier result (1 ms shown = image processing only) | same |
| Raspberry Pi 4 | 3 | 2 |
| Raspberry Pi 5 | 2 | 2 |
| RP2040, RP2350 | not profiled | not profiled |

Memory utilisation and the 30% margin verdicts: `part_c/SUMMARY.md`, C7. Screenshots (missing):
`C7_<target>_estimates.png`.

## C8. Int8 model on the phone

| | |
|---|---|
| Result | live inference worked in the phone browser (Edge Impulse phone client) |
| Model version | int8 selected in the Deployment UI; precision run on the phone **not independently verified** |
| Phone model / browser | not recorded |
| Camera examples and scores | collected manually, **not recorded** |

Screenshots (missing): deployment page with int8 selected, `C8_phone_<object>.png`.

## C9. Optional microcontroller deployment

Not done (optional).

## C10. Part B ONNX models on the phone — attempted, not completed

| # | File uploaded | Accepted? | Outcome / error text |
|---|---|---|---|
| 1 | `mobilenetv2_cifar10_fp32_opset13.onnx` | yes, converted to TFLite | C++ deployment succeeded; WebAssembly build and phone execution failed: "Failed to build binary" |
| 2 | `mobilenetv2_cifar10_int8_qdq_opset13.onnx` (U8S8) | no | failed in TFLite conversion: `ERROR_NEEDS_CUSTOM_OPS`, `ClipByValue`, "Unable to open file as blob" |
| 3 | `mobilenetv2_cifar10_int8_qdq_s8s8_opset13.onnx` (S8S8) | no | failed; exact cause not recorded |

| | |
|---|---|
| Model settings used (input scaling, resize, labels, softmax) | not recorded |
| Check-model-behavior results, estimates, phone results | none (no model reached the phone) |
| Opset-12/11 re-export, representative-data fallback | not tried |

Screenshots (missing): float32 import, C++ deployment, "Failed to build binary", U8S8 error, S8S8
error if available.
