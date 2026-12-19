# Part C — Edge Impulse: manual checklist (C1–C10)

> **Status.** The Edge Impulse work is done: C1–C8 completed, C9 (optional) not done, C10
> attempted but not completed. The recorded values are in `part_c/RESULTS_TEMPLATE.md`,
> `results/part_c/edge_impulse_results.json` and `part_c/SUMMARY.md`. This checklist is kept as the
> record of the procedure. The screenshots it names are still to be added (see SUMMARY.md,
> "Evidence still needed").

Steps to follow in Edge Impulse Studio, in order. Record every number in `part_c/RESULTS_TEMPLATE.md`.
Write down only what Studio actually shows. If something cannot be done, record what happened and
the error text.

- **Documentation:** Edge Impulse documentation read on 2026-12-19. Studio may differ in details.
  Where the documentation is silent or unclear, the step is marked **(verify)**: write down what
  Studio actually shows.
- **Plan:** free Developer plan. Its documented limits are 3 private projects and 60 minutes of
  compute per job.
- **C9 (optional) is not done.** Say so in the report.

**Screenshots.** Save every screenshot in `results/part_c/screenshots/` with the file name given
in the step (for example `C2_training_data.png`). Before saving, **crop out your e-mail, user name,
API keys and project IDs**. Phone screenshots: crop out notifications.

---

## Before you start: files prepared locally

| What | Where | Used in |
|---|---|---|
| Training images: 5,000 airplane + 5,000 automobile PNGs + `info.labels` | `data/part_c/edge_impulse/training/` | C2 |
| Test images: 1,000 airplane + 1,000 automobile PNGs + `info.labels` | `data/part_c/edge_impulse/testing/` | C2 |
| Image list: original CIFAR-10 index and hashes of every image | `results/part_c/dataset_manifest.csv` | C1, C5 |
| Part B float32 ONNX model (opset 13) | `models/part_b/mobilenetv2_cifar10_fp32_opset13.onnx` | C10 |
| Part B int8 ONNX model, U8S8 (main) | `models/part_b/mobilenetv2_cifar10_int8_qdq_opset13.onnx` | C10 |
| Part B int8 ONNX model, S8S8 (supplementary) | `models/part_b/mobilenetv2_cifar10_int8_qdq_s8s8_opset13.onnx` | C10 (optional) |
| 30 CIFAR-10 test images (3 per class, none used for calibration) | `models/part_c/byom/sample_images/` | C10 checks |
| Input preprocessing of the Part B models | `results/part_b/model_files.json` → `preprocessing` | C10 |

About the images:
- **File names:** `<label>.<split>_<CIFAR-10 index>.png`, e.g. `airplane.train_00029.png`. Edge
  Impulse takes the label from the start of the name (regex `^[a-zA-Z0-9\s-_]+`), so the label is
  `airplane`. The number is the image's position in the original CIFAR-10 split.
- **Source:** the images come from the original CIFAR-10 files, saved losslessly as 32×32 PNGs.
  They are not the JPG copies in the GitHub repository from footnote 5. They are the same images,
  without JPEG compression.
- **Regenerating and checking:** `python -m part_c.prepare_dataset` rebuilds the folders;
  `python -m part_c.prepare_dataset --verify` re-checks them against CIFAR-10.

## Project setup (once)

1. **Create the project:** log in to Edge Impulse Studio yourself and create a new project for
   C1–C8, e.g. "cifar10-airplane-automobile". Choose "Images" / "Classify a single object" if
   Studio asks.
2. **Check the target device (verify):** open **Dashboard → Target** (or **Change target device**
   in the top bar). Leave the default, "Cortex-M4F 80MHz", for C3–C6, and write down which target
   is selected. The on-device estimates in C4/C6 are computed for this target. C7 changes it.

---

## C1. Choose 2 classes and download their data

- **Choose the classes:** airplane and automobile. Already done.
- **Download the data:** already done locally with `python -m part_c.prepare_dataset`.
- **Record:** the counts from `results/part_c/dataset_summary.json`:
  - training: 5,000 + 5,000;
  - test: 1,000 + 1,000.
  - The verification also found 0 exact duplicate images, and 0 between training and test.
- **Screenshots:** none needed. Optionally show a few of the images.

## C2. Upload the training and test data

Do two uploads: training first, then test. **Do not use the automatic split.**

1. **Open the uploader:** **Data acquisition → Add data → Upload data** (the button name may vary).
2. **Upload the training data:**
   1. Upload mode: **Select a folder**, then choose `data/part_c/edge_impulse/training/`.
   2. Upload into category: **Training**.
   3. Label: **Infer from filename**. The folder also contains `info.labels`, which the uploader
      detects automatically. It gives the same labels and the category "training".
   4. Click **Upload data** and wait until all 10,000 files are reported as uploaded.
3. **Upload the test data:** repeat step 2 with `data/part_c/edge_impulse/testing/` and category
   **Test**.
4. **Check the counts:**
   - Training: 10,000 items, 5,000 airplane and 5,000 automobile.
   - Test: 2,000 items, 1,000 of each.
   - The train/test split should be 83% / 17%.
   - If any count differs, stop and record it (duplicates or failed files).
5. **Screenshots:** `C2_training_data.png` and `C2_test_data.png`: the Data acquisition page
   showing the totals, the per-label counts and the train/test split.
6. **Record:** the counts shown by Studio.

## C3. Features and the default CNN (not pretrained)

1. **Create the impulse (Create impulse page):**
   - **Image data:** width 32, height 32. The images are already 32×32, so the resize mode does not
     matter; keep the default and record it.
   - **Processing block:** **Image**.
   - **Learning block:** **Classification**, the Keras neural network block. **Not** "Transfer
     Learning (Images)", which uses a pretrained model.
   - Click **Save Impulse**.
2. **Generate the features (Image page):**
   - Colour depth: **RGB**. Click **Save parameters**, then **Generate features**.
   - The image block converts each pixel's channel to a value between 0 and 1.
3. **Check the network (Classifier page, Neural network architecture):**
   - It should be the preset Studio proposes: conv/pool → conv/pool → flatten → dropout → output.
   - Before the work, a public project suggested 32 then 16 filters. **Studio actually proposed,
     and the project used:** 2D conv/pool with **16** filters → 2D conv/pool with **32** filters →
     Flatten → Dropout 0.25 → 2-class output. Do not add or remove layers.
4. **Screenshots:**
   - `C3_impulse.png`: the impulse design.
   - `C3_features.png`: the feature generation output and the feature explorer.
   - `C3_architecture.png`: the network layers.
5. **Record:**
   - the layer list with filters, kernel sizes and dropout rate;
   - the resize mode;
   - the colour depth;
   - the number of parameters, if Studio shows it.

## C4. Training: 5 epochs, lr 0.001, batch 64, 10% validation, int8 PTQ

On the Classifier page, under Neural network settings / Training settings:

| Setting | Value |
|---|---|
| Number of training cycles | **5** |
| Learning rate | **0.001** |
| Batch size | **64**. If the field is not shown, use **Switch to Expert mode** and set `BATCH_SIZE = 64`. Record which way you used. |
| Validation set size | **10%** (the default is 20%) |
| Profile int8 model | **enabled**: this produces the quantized int8 model by post-training quantization |
| Data augmentation | off (the assignment does not ask for it); record the setting |
| Auto-weight classes | off (the classes are balanced); record the setting |

1. **Train:** click **Save & train**. The job should finish well within the 60-minute limit.
2. **Read the training output** for each model version. Use the **Model version** dropdown:
   "Unoptimized (float32)" and "Quantized (int8)". For each, record:
   - validation accuracy and loss;
   - the validation confusion matrix;
   - the on-device performance estimates: inferencing time (ms), peak RAM usage, flash usage.
   These estimates are for the selected target.
3. **Screenshots:**
   - `C4_settings.png`: all training settings visible.
   - `C4_float32_training_output.png` and `C4_int8_training_output.png`: accuracy, confusion
     matrix and on-device performance for each version.
4. **If you change a setting and retrain:** record it.

## C5. Test set evaluation, confidence threshold 0.7

1. **Set the threshold to 0.7 (verify the button):** go to **Model testing → Set confidence
   thresholds** (or the settings / three-dots menu next to **Classify all / Test all**). Set the
   classifier threshold to **0.7**.
   - Changing the threshold does not need retraining; Studio recalculates the results.
   - Results with the highest score below 0.7 are shown as **uncertain**.
2. **Enable int8 testing:** in the same settings menu next to **Classify all**, enable testing of
   the **Quantized (int8)** model. It is not enabled by default.
3. **Test both models:** choose **Unoptimized (float32)** in the model-version dropdown and run
   **Classify all / Test all**. Then choose **Quantized (int8)** and run it again. Results are kept
   per version, so you can switch between them.
4. **For each model, record:**
   - **Overall accuracy** as Studio reports it. Also record:
     - the number of **uncertain** samples;
     - your own accuracy = correct / 2,000, counting uncertain as not correct.
     - It is not documented whether Studio's accuracy counts uncertain samples as errors, so
       record both.
   - **Confusion matrix**, including the uncertain column. Copy the numbers into the template.
   - **Per-class accuracy**, if shown.
5. **Example images:** for each class (airplane, automobile) and each model, find three test
   images:
   - one classified **correctly**;
   - one classified **incorrectly**;
   - one **uncertain** (highest score below 0.7).
   - **How to find them:** use the result list, or the three dots on a sample → **Show
     classification**.
   - **What to record:** the sample name, which contains the CIFAR-10 index, and both scores.
   - **If none exists:** if a class has no incorrect or no uncertain image for a model, write
     "none", which is itself a result.
   - **Screenshots:** take one of each.
6. **Screenshots:**
   - `C5_threshold_0.7.png`;
   - `C5_float32_test_results.png` and `C5_int8_test_results.png`: accuracy and confusion matrix;
   - `C5_<model>_<class>_<correct|incorrect|uncertain>.png`, 12 files.

## C6. Compare float32 and int8

There are no new actions in Studio. Fill in the comparison table in the template from C4/C5:
- **Accuracy** from C5 (threshold 0.7);
- **RAM, flash and latency** from the on-device performance estimates, for the same target.

The Deployment page can also show estimates per optimization: choose the **model version**
(int8 / float32) and the **compiler** (TFLite / EON Compiler). If you use those, record which
compiler. Use the same compiler for both models.

- **Screenshot:** `C6_deployment_estimates.png`, if you use the Deployment page.

## C7. Which Arduino / Raspberry Pi targets can run each model (20–30% margin)

1. **Read the estimates for each target:** for every Arduino and Raspberry Pi target that Studio's
   target selector offers, do the following:
   1. Select the target (**Dashboard → Change target device**).
   2. Read the int8 and float32 estimates: latency, RAM, flash. They appear on the Classifier page
      under On-device performance, or on the Deployment page.
   3. Write down the target name exactly as Studio shows it, its clock if shown, and its RAM and
      flash. Take RAM and flash from Studio if it shows them. Otherwise take them from the
      manufacturer's datasheet, and record the source.
   - **Example targets** from the Edge Impulse hardware list **(verify which appear in the selector)**:
     - Arduino Nano 33 BLE Sense (nRF52840, Cortex-M4F 64 MHz);
     - Arduino Nicla Vision (STM32H747, Cortex-M7 480 MHz);
     - Arduino Portenta H7 (STM32H747, Cortex-M7 480 MHz);
     - Raspberry Pi Pico (RP2040) / Pico 2 (RP2350);
     - Raspberry Pi 4;
     - Raspberry Pi 5.
2. **Apply the 20–30% margin.** The margin leaves room for the rest of the application: camera
   buffer, firmware, stack and the libraries outside the model. Apply it separately to **RAM**
   and to **Flash**:

   | Result | Condition (for both RAM and Flash) | Meaning |
   |---|---|---|
   | **Fits, 30% margin** | model need ≤ **70%** of the device's memory | fits comfortably |
   | **Fits only with 20% margin** | between 70% and 80% | borderline: fits only at the lower margin |
   | **Does not fit** | above **80%** | not usable |

   - **Formula:** utilisation = model need / device memory.
   - **Example:** a model needing 180 KB RAM on a device with 256 KB uses 70.3%. That fits only
     with the 20% margin.
   - **Both resources must pass.** A model that fits in RAM but not in flash does not fit.
   - **Use the same units** throughout. Studio usually reports KB; check whether it means 1,000 or
     1,024 bytes, and use the same convention for the device memory.
   - **Raspberry Pi 4/5** have gigabytes of RAM and storage on an SD card. Memory is not the
     limit there, but still record the estimated latency.
3. **Record the latency of what fits:** for every target where a model fits, record the
   estimated latency.
4. **Screenshots:** `C7_<target>_estimates.png` for each target checked (both model versions
   visible, or two screenshots).

## C8. Deploy the int8 model to your phone

1. **Open the phone deployment:** go to **Deployment**. If the page offers a **model version**
   choice, choose **Quantized (int8)** and record it.
   - Then scan the **QR code** with the phone (or **Devices → Connect a new device → Use your
     mobile phone**).
   - On the phone, allow camera access and tap **Switch to classification mode**.
   - The impulse runs locally in the phone browser (WebAssembly).
   - **Which version runs (verify):** it is not documented whether the phone runs the int8 or the
     float32 model. Write down what Studio or the phone page shows. If it cannot be confirmed,
     say so in the report.
2. **Classify objects with the camera:**
   - a real car or toy car, or a car picture;
   - an airplane (real, toy or picture);
   - at least two objects from neither class, e.g. a cup or a cat.
   - Optionally point the camera at CIFAR-10 test images on your screen.
3. **Screenshots (phone):** `C8_phone_<object>.png`, each showing the predicted scores.
4. **Record:** for each object, the scores shown and whether the result is above 0.7.
   - The model was trained on 32×32 CIFAR-10 images, so camera images can behave quite
     differently. Report that honestly.

## C9. Optional microcontroller deployment — not done

Write in the report that C9 is optional and was not done.

---

## C10. Deploy the Part B ONNX models (float32 and int8) to the phone

**Project:** use a **separate** project for the Part B models, e.g. "cifar10-mobilenetv2-byom".
That makes two projects in total (free plan limit: 3). Upload the float32 model first. When
float32 is done, upload the int8 model in the same project, replacing it. Record everything
before replacing.

### C10a. Float32 model

1. **Start the upload:** **Dashboard → Getting started → Upload your model** (Bring Your Own
   Model).
2. **Upload** `models/part_b/mobilenetv2_cifar10_fp32_opset13.onnx`.
   - **Model performance:** "No" (shows a range of devices). **Representative features:** none.
3. **Model settings** (field names **(verify)**):

   | Field | Value |
   |---|---|
   | Model input | **Image**, RGB, **224 × 224** |
   | Input scaling | **PyTorch / "torch"** (pixels 0..1, then ImageNet mean/std) |
   | Resize mode | **Squash** |
   | Model output | **Classification**, 10 labels in this order: `airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck` |
   | Softmax | the model outputs **raw logits**. If Studio offers "add softmax" (or similar), enable it, so that scores are probabilities and the 0.7 threshold is meaningful. Record what you chose. |

   - **Input scaling:** this matches the Part B preprocessing in `results/part_b/model_files.json`:
     resize to 224×224, scale to [0, 1], normalize with mean [0.485, 0.456, 0.406] and std
     [0.229, 0.224, 0.225]. It is not documented whether Edge Impulse's "torch" constants are
     exactly these; Edge Impulse describes them as "same as torchvision.transforms.Normalize()".
   - **Resize mode:** the Part B images were resized with `Resize((224, 224))`, which does not keep
     the aspect ratio. CIFAR images are square anyway.
4. **Check model behavior:** upload 2–3 images from `models/part_c/byom/sample_images/`. Their
   true class is in the file name. Record the predicted class and scores, and compare with the
   true label.
5. **Deploy to the phone:**
   - Go to **Deployment** and scan the QR code (or use **Launch in browser** on a computer first).
   - Classify a few objects and on-screen CIFAR images.
6. **Screenshots:**
   - `C10_fp32_upload_settings.png`;
   - `C10_fp32_check_behavior.png`;
   - `C10_fp32_estimates.png` (RAM, flash, latency if shown);
   - `C10_fp32_phone_<object>.png`.
7. **If the upload or conversion fails:**
   1. Save the full error text and a screenshot.
   2. Re-export the same float32 model at a lower opset, from the unchanged Part B checkpoint
      (no retraining):

      ```bash
      python -m part_c.byom_alternatives --opset 12     # then, if needed, --opset 11
      ```

      This writes `models/part_c/byom/mobilenetv2_cifar10_fp32_opset12.onnx` and checks that it
      predicts exactly like the opset-13 model. The `onnx.version_converter` route suggested in
      the assignment fails for this model (no Clip 13→12 adapter), so re-exporting is the
      practical equivalent.
   3. Retry and record which file worked.
   - **Note:** the Edge Impulse documentation gives no supported opset range. A 2023 forum reply
     even suggested higher opsets. So try opset 13 first.

### C10b. Int8 model (Part B ONNX Runtime U8S8)

1. **Upload:** in the same project, upload
   `models/part_b/mobilenetv2_cifar10_int8_qdq_opset13.onnx`, with the same settings as C10a.
   - **Representative features:** none, because the model is already quantized.
2. **Then:** steps 4–6 of C10a, with screenshots named `C10_int8_...`.
3. **Expect possible rejection:**
   - It is **not documented** whether Edge Impulse accepts an already-quantized ONNX model in
     QDQ format. ONNX models are converted internally to TFLite.
   - Its opset also cannot be lowered below 13, because per-channel quantization needs opset 13.
   - If it fails, save the error text and a screenshot.
   - Optionally try the S8S8 file too, and record its result.
4. **Approved fallback, only if the int8 ONNX import fails:**
   1. Create the representative dataset:

      ```bash
      python -m part_c.byom_alternatives --representative 100
      ```

      It contains 100 of the Part B calibration images, preprocessed exactly as the model input:
      float32, shape [100, 3, 224, 224], about 60 MB. If the upload is too large, use 50.
   2. Upload the **float32** model again, with
      `models/part_c/byom/representative_features_100.npy` as **Upload representative features**.
      Edge Impulse then quantizes the model itself to int8.
   3. Deploy that int8 model to the phone.
   4. **Document the deviation** in the report: the phone then runs Edge Impulse's int8
      quantization of the Part B float32 model, not the ONNX Runtime int8 model from Part B.
5. **Record:**
   - each attempt (file, accepted or rejected, error);
   - the settings used;
   - the estimates;
   - the check-model-behavior results;
   - the phone results.

---

## After Edge Impulse

- **Done:** the recorded values are in `part_c/RESULTS_TEMPLATE.md` and
  `results/part_c/edge_impulse_results.json`.
- **Check them:** `python -m part_c.edge_impulse_results` verifies that the counts and
  accuracies follow from the confusion matrices, that the example images exist with the stated
  labels, and prints the C7 memory table.
- **Still to do:** copy the screenshots into `results/part_c/screenshots/`, cropped as described
  at the top.
