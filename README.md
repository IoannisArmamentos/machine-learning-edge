# Machine Learning on the Edge — Assignment 3

[English](#english) · [Ελληνικά](#ελληνικά)

## English

MSc Machine Learning, Assignment 3: compressing deep learning models for edge devices.

- **Part A — Pruning:** magnitude-based pruning and fine-tuning of a CNN on MNIST.
- **Part B — PTQ with ONNX Runtime:** MobileNetV2 fine-tuned on CIFAR-10, exported to ONNX and quantized from float32 to int8.
- **Part C — Edge Impulse:** a CNN trained from scratch on two CIFAR-10 classes (airplane, automobile), quantized to int8 and deployed to edge devices.

### Repository layout

- `docs/` — assignment specification (unchanged).
- `original/` — the instructor's original pruning demo, kept byte-for-byte unchanged.
- `part_a/` — Part A code and answers:
  - `pruning_lib.py` — model, training, pruning and size utilities;
  - `run_experiments.py` — runs one protocol (and seed) end to end;
  - `make_figures.py` — figures, `tables.md` and `comparison.csv`;
  - `aggregate_results.py` — seed statistics, selected vs last-epoch checkpoints, model sizes;
  - `inspect_predictions.py` — prediction histograms at sparsity 0.99;
  - `SUMMARY.md` — answers to A1–A5.
- `results/part_a/` — measured results: per-epoch logs, pruning tables (CSV), per-layer sparsity, configuration, figures. The seed-0 runs (`original/`, `validation/`) are the main results; `seeds/` and `seed_aggregate.csv` are supplementary.
- `part_b/` — Part B code and answers:
  - `ptq_lib.py` — model, CIFAR-10 data, training, ONNX export, int8 quantization, latency helpers;
  - `build_notebook.py` — generates the notebook;
  - `mobilenetv2_ptq.ipynb` — the executed notebook with all Part B outputs (B1–B5);
  - `SUMMARY.md` — answers to B1–B5.
- `results/part_b/` — Part B results: training log, accuracy, latency, model sizes, predictions, calibration indices, figures, and `model_files.json` (SHA-256 hashes of the local model files and the required input preprocessing).
- `part_c/` — Part C code, Edge Impulse procedure and answers:
  - `prepare_dataset.py` — exports the CIFAR-10 airplane and automobile images (5,000 + 5,000 training, 1,000 + 1,000 test) as lossless PNGs with Edge Impulse labels, and verifies them against CIFAR-10;
  - `check_models.py` — checks that the Part B models are unchanged (hashes, predictions);
  - `byom_alternatives.py` — optional compatibility files for importing the Part B models (C10), only if Edge Impulse rejects the originals;
  - `CHECKLIST.md` — step-by-step manual instructions for C1–C10;
  - `RESULTS_TEMPLATE.md` — the values recorded in Edge Impulse Studio;
  - `edge_impulse_results.py` — checks the recorded values for consistency and computes the C7 memory margins;
  - `SUMMARY.md` — answers to C1–C10.
- `results/part_c/` — dataset manifest (original CIFAR-10 index and hashes of every image), dataset summary, Part B model check, and `edge_impulse_results.json` (the values recorded in Edge Impulse Studio).
- `tests/` — unit tests (CPU only, no downloads).
- `.github/workflows/tests.yml` — runs the unit tests on every pull request and on pushes to `master`.

Datasets (`data/`) and model files (`models/`: checkpoints and ONNX models) are generated locally and are not tracked.

### Installation

Verified environment: Python 3.14.4, PyTorch 2.15.0+rocm7.14, torchvision 0.29.2+rocm7.14, NumPy 2.5.4, Matplotlib 3.11.2, ONNX 1.23.2, ONNX Runtime 1.32.0, ONNX Script 0.7.2, Jupyter 1.1.1, ipykernel 7.4.0, on Kubuntu with an AMD Ryzen 9 7900X and an AMD Radeon RX 9070 XT. The versions are pinned in `requirements.txt`; torch and torchvision come from the PyTorch index that matches the hardware:

```bash
python3.14 -m venv .venv && source .venv/bin/activate

# AMD GPU (ROCm 7.14), as used for the results
pip install --index-url https://download.pytorch.org/whl/rocm7.14 --extra-index-url https://pypi.org/simple -r requirements.txt

# or CPU only (enough for the unit tests; this is what CI installs)
pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple -r requirements.txt
```

On a machine with an integrated AMD GPU as well, the scripts select the dedicated GPU with `HIP_VISIBLE_DEVICES=0`.

### Part A: how to reproduce

Run from the repository root:

```bash
python -m unittest discover -s tests -t . -v
python -m part_a.run_experiments --protocol original     # selection on the test set, as in the original code
python -m part_a.run_experiments --protocol validation   # selection on a 6,000-image validation split
for s in 1 2; do for p in original validation; do python -m part_a.run_experiments --protocol $p --seed $s; done; done
python -m part_a.make_figures                            # figures, tables.md, comparison.csv
python -m part_a.aggregate_results                       # seed_aggregate.csv, selection_vs_last_epoch.csv, model_sizes.csv
python -m part_a.inspect_predictions                     # prediction histograms at sparsity 0.99
```

`--seed` sets the training seed (default 0; results for other seeds go to `results/part_a/seeds/`). `--smoke` runs a short check (1,000 images, 1 epoch, 2 sparsities). MNIST is downloaded to `data/` on the first run.

### Part B: how to reproduce

```bash
python -m part_b.build_notebook          # writes part_b/mobilenetv2_ptq.ipynb
cd part_b && jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 mobilenetv2_ptq.ipynb
```

The notebook downloads CIFAR-10 (~170 MB) to `data/`, fine-tunes MobileNetV2 on the GPU (10 epochs), exports and quantizes the ONNX models into `models/part_b/`, and writes the results to `results/part_b/`. If the checkpoint and training log already exist, training is skipped and the checkpoint is loaded. `PART_B_SMOKE=1` runs a short check on small subsets in a separate folder.

Two static int8 models are produced with the same calibration: **U8S8** (uint8 activations, int8 weights) is the main one, because ONNX Runtime runs all its convolutions and additions as integer kernels on the test CPU; **S8S8** (int8 activations, int8 weights) is a supplementary comparison. Main results (CPU, 1 thread, 10,000 test images; full test set / 9,000 non-calibration images):

| | Float32 | Int8 U8S8 | Int8 S8S8 |
|---|---|---|---|
| Accuracy (%) | 90.37 / 90.36 | 89.70 / 89.61 | 89.54 / 89.44 |
| Mean latency (ms) | 4.949 | 2.358 | 3.982 |
| ONNX file size (MB) | 8.92 | 2.61 | 2.61 |

See `part_b/SUMMARY.md` for the answers to B1–B5.

### Part C: Edge Impulse

The Edge Impulse values were read from Studio and recorded by hand. Latency, RAM and flash are Edge Impulse estimates, not measurements on hardware.

| Test set, threshold 0.7 | Float32 | Int8 |
|---|---|---|
| Accuracy (%) | 83.85 | 83.90 |
| Uncertain (of 2,000) | 240 | 240 |
| Peak RAM / flash (KB) | 81.6 / 57.4 | 22.1 / 38.3 |
| Latency, Arduino Nano 33 BLE Sense (ms) | 1,645 | 120 |

C1–C8 are done. C9 (optional) is not done. C10 was attempted but not completed: the Part B float32 ONNX model imported and built as a C++ library, but its WebAssembly build failed, and both Part B int8 ONNX models failed to import. See `part_c/SUMMARY.md` for the answers to C1–C10.

```bash
python -m part_c.prepare_dataset           # writes data/part_c/edge_impulse/{training,testing}/
python -m part_c.prepare_dataset --verify  # re-checks every image against CIFAR-10
python -m part_c.check_models              # checks the Part B models before C10
python -m part_c.edge_impulse_results      # checks the recorded results, prints the C7 table
```

The Edge Impulse steps were manual and followed `part_c/CHECKLIST.md`.

## Ελληνικά

ΠΜΣ Μηχανική Μάθηση, Εργασία 3: συμπίεση μοντέλων βαθιάς μάθησης για συσκευές edge.

- **Μέρος Α — Pruning:** κλάδεμα βαρών βάσει μεγέθους (magnitude-based pruning) και fine-tuning ενός CNN στο MNIST.
- **Μέρος Β — PTQ με ONNX Runtime:** fine-tuning του MobileNetV2 στο CIFAR-10, εξαγωγή σε ONNX και κβαντοποίηση από float32 σε int8.
- **Μέρος Γ — Edge Impulse:** CNN εκπαιδευμένο από την αρχή σε δύο κατηγορίες του CIFAR-10 (αεροπλάνο, αυτοκίνητο), κβαντοποίηση σε int8 και ανάπτυξη σε συσκευές edge.

### Δομή αποθετηρίου

- `docs/` — εκφώνηση της εργασίας (αμετάβλητη).
- `original/` — ο αρχικός κώδικας pruning του διδάσκοντα, αμετάβλητος byte προς byte.
- `part_a/` — κώδικας και απαντήσεις του Μέρους Α:
  - `pruning_lib.py` — μοντέλο, εκπαίδευση, pruning και υπολογισμός μεγέθους·
  - `run_experiments.py` — πλήρης εκτέλεση ενός πρωτοκόλλου (και seed)·
  - `make_figures.py` — γραφήματα, `tables.md` και `comparison.csv`·
  - `aggregate_results.py` — στατιστικά ανά seed, επιλεγμένο checkpoint έναντι τελευταίας εποχής, μεγέθη μοντέλων·
  - `inspect_predictions.py` — ιστογράμματα προβλέψεων για sparsity 0.99·
  - `SUMMARY.md` — απαντήσεις στα Α1–Α5.
- `results/part_a/` — μετρημένα αποτελέσματα: logs ανά εποχή, πίνακες pruning (CSV), sparsity ανά επίπεδο, ρυθμίσεις, γραφήματα. Οι εκτελέσεις με seed 0 (`original/`, `validation/`) είναι τα κύρια αποτελέσματα· τα `seeds/` και `seed_aggregate.csv` είναι συμπληρωματικά.
- `part_b/` — κώδικας και απαντήσεις του Μέρους Β:
  - `ptq_lib.py` — μοντέλο, δεδομένα CIFAR-10, εκπαίδευση, εξαγωγή ONNX, κβαντοποίηση int8, μέτρηση χρόνου απόκρισης·
  - `build_notebook.py` — δημιουργεί το notebook·
  - `mobilenetv2_ptq.ipynb` — το εκτελεσμένο notebook με όλα τα αποτελέσματα του Μέρους Β (Β1–Β5)·
  - `SUMMARY.md` — απαντήσεις στα Β1–Β5.
- `results/part_b/` — αποτελέσματα του Μέρους Β: log εκπαίδευσης, ακρίβεια, χρόνοι απόκρισης, μεγέθη μοντέλων, προβλέψεις, δείκτες calibration, γραφήματα, και `model_files.json` (SHA-256 hashes των τοπικών αρχείων μοντέλων και η απαιτούμενη προεπεξεργασία εισόδου).
- `part_c/` — κώδικας, διαδικασία Edge Impulse και απαντήσεις του Μέρους Γ:
  - `prepare_dataset.py` — εξάγει τις εικόνες airplane και automobile του CIFAR-10 (5.000 + 5.000 εκπαίδευσης, 1.000 + 1.000 ελέγχου) ως PNG χωρίς απώλειες, με ετικέτες για το Edge Impulse, και τις επαληθεύει έναντι του CIFAR-10·
  - `check_models.py` — ελέγχει ότι τα μοντέλα του Μέρους Β δεν έχουν αλλάξει (hashes, προβλέψεις)·
  - `byom_alternatives.py` — προαιρετικά αρχεία συμβατότητας για την εισαγωγή των μοντέλων του Μέρους Β (Γ10), μόνο αν το Edge Impulse απορρίψει τα αρχικά·
  - `CHECKLIST.md` — αναλυτικές χειροκίνητες οδηγίες για τα Γ1–Γ10·
  - `RESULTS_TEMPLATE.md` — οι τιμές που καταγράφηκαν στο Edge Impulse Studio·
  - `edge_impulse_results.py` — ελέγχει τη συνέπεια των καταγεγραμμένων τιμών και υπολογίζει τα περιθώρια μνήμης του Γ7·
  - `SUMMARY.md` — απαντήσεις στα Γ1–Γ10.
- `results/part_c/` — κατάλογος δεδομένων (αρχικός δείκτης CIFAR-10 και hashes κάθε εικόνας), σύνοψη δεδομένων, έλεγχος μοντέλων του Μέρους Β, και `edge_impulse_results.json` (οι τιμές που καταγράφηκαν στο Edge Impulse Studio).
- `tests/` — unit tests (μόνο CPU, χωρίς λήψεις δεδομένων).
- `.github/workflows/tests.yml` — εκτελεί τα unit tests σε κάθε pull request και σε κάθε push στο `master`.

Τα δεδομένα (`data/`) και τα αρχεία μοντέλων (`models/`: checkpoints και μοντέλα ONNX) δημιουργούνται τοπικά και δεν αποθηκεύονται στο αποθετήριο.

### Εγκατάσταση

Επαληθευμένο περιβάλλον: Python 3.14.4, PyTorch 2.15.0+rocm7.14, torchvision 0.29.2+rocm7.14, NumPy 2.5.4, Matplotlib 3.11.2, ONNX 1.23.2, ONNX Runtime 1.32.0, ONNX Script 0.7.2, Jupyter 1.1.1, ipykernel 7.4.0, σε Kubuntu με AMD Ryzen 9 7900X και AMD Radeon RX 9070 XT. Οι εκδόσεις ορίζονται στο `requirements.txt`· τα torch και torchvision εγκαθίστανται από το PyTorch index που αντιστοιχεί στο υλικό:

```bash
python3.14 -m venv .venv && source .venv/bin/activate

# AMD GPU (ROCm 7.14), όπως χρησιμοποιήθηκε για τα αποτελέσματα
pip install --index-url https://download.pytorch.org/whl/rocm7.14 --extra-index-url https://pypi.org/simple -r requirements.txt

# ή μόνο CPU (αρκεί για τα unit tests· αυτό εγκαθιστά και το CI)
pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple -r requirements.txt
```

Σε υπολογιστή που διαθέτει και ενσωματωμένη κάρτα γραφικών AMD, τα scripts επιλέγουν την ξεχωριστή κάρτα με `HIP_VISIBLE_DEVICES=0`.

### Μέρος Α: αναπαραγωγή

Εκτέλεση από τον αρχικό φάκελο του αποθετηρίου:

```bash
python -m unittest discover -s tests -t . -v
python -m part_a.run_experiments --protocol original     # επιλογή checkpoint στο test set, όπως στον αρχικό κώδικα
python -m part_a.run_experiments --protocol validation   # επιλογή checkpoint σε validation set 6.000 εικόνων
for s in 1 2; do for p in original validation; do python -m part_a.run_experiments --protocol $p --seed $s; done; done
python -m part_a.make_figures                            # γραφήματα, tables.md, comparison.csv
python -m part_a.aggregate_results                       # seed_aggregate.csv, selection_vs_last_epoch.csv, model_sizes.csv
python -m part_a.inspect_predictions                     # ιστογράμματα προβλέψεων για sparsity 0.99
```

Η επιλογή `--seed` ορίζει το seed της εκπαίδευσης (προεπιλογή 0· τα αποτελέσματα των άλλων seeds αποθηκεύονται στο `results/part_a/seeds/`). Η επιλογή `--smoke` κάνει σύντομο έλεγχο (1.000 εικόνες, 1 εποχή, 2 τιμές sparsity). Το MNIST κατεβαίνει στον φάκελο `data/` στην πρώτη εκτέλεση.

### Μέρος Β: αναπαραγωγή

```bash
python -m part_b.build_notebook          # δημιουργεί το part_b/mobilenetv2_ptq.ipynb
cd part_b && jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 mobilenetv2_ptq.ipynb
```

Το notebook κατεβάζει το CIFAR-10 (~170 MB) στον φάκελο `data/`, κάνει fine-tuning του MobileNetV2 στην GPU (10 εποχές), εξάγει και κβαντοποιεί τα μοντέλα ONNX στον φάκελο `models/part_b/` και γράφει τα αποτελέσματα στον φάκελο `results/part_b/`. Αν υπάρχουν ήδη το checkpoint και το log εκπαίδευσης, η εκπαίδευση παραλείπεται και φορτώνεται το checkpoint. Η μεταβλητή `PART_B_SMOKE=1` εκτελεί σύντομο έλεγχο σε μικρά υποσύνολα, σε ξεχωριστό φάκελο.

Παράγονται δύο στατικά κβαντοποιημένα μοντέλα int8 με την ίδια βαθμονόμηση (calibration): το **U8S8** (ενεργοποιήσεις uint8, βάρη int8) είναι το κύριο, επειδή το ONNX Runtime εκτελεί όλες τις συνελίξεις και τις προσθέσεις του με ακέραιους πυρήνες στον επεξεργαστή των μετρήσεων· το **S8S8** (ενεργοποιήσεις int8, βάρη int8) είναι συμπληρωματική σύγκριση. Κύρια αποτελέσματα (CPU, 1 νήμα, 10.000 εικόνες ελέγχου· πλήρες σύνολο ελέγχου / 9.000 εικόνες εκτός βαθμονόμησης):

| | Float32 | Int8 U8S8 | Int8 S8S8 |
|---|---|---|---|
| Ακρίβεια (%) | 90,37 / 90,36 | 89,70 / 89,61 | 89,54 / 89,44 |
| Μέσος χρόνος απόκρισης (ms) | 4,949 | 2,358 | 3,982 |
| Μέγεθος αρχείου ONNX (MB) | 8,92 | 2,61 | 2,61 |

Οι απαντήσεις στα Β1–Β5 βρίσκονται στο `part_b/SUMMARY.md`.

### Μέρος Γ: Edge Impulse

Οι τιμές του Edge Impulse διαβάστηκαν από το Studio και καταγράφηκαν χειροκίνητα. Ο χρόνος απόκρισης, η RAM και η flash είναι εκτιμήσεις του Edge Impulse, όχι μετρήσεις σε υλικό.

| Σύνολο ελέγχου, κατώφλι 0,7 | Float32 | Int8 |
|---|---|---|
| Ακρίβεια (%) | 83,85 | 83,90 |
| Αβέβαιες (από 2.000) | 240 | 240 |
| Μέγιστη RAM / flash (KB) | 81,6 / 57,4 | 22,1 / 38,3 |
| Χρόνος απόκρισης, Arduino Nano 33 BLE Sense (ms) | 1.645 | 120 |

Τα Γ1–Γ8 ολοκληρώθηκαν. Το Γ9 (προαιρετικό) δεν εκτελέστηκε. Το Γ10 επιχειρήθηκε αλλά δεν ολοκληρώθηκε: το μοντέλο ONNX float32 του Μέρους Β εισήχθη και δημιουργήθηκε ως βιβλιοθήκη C++, αλλά η δημιουργία WebAssembly απέτυχε, και η εισαγωγή και των δύο μοντέλων ONNX int8 του Μέρους Β απέτυχε. Οι απαντήσεις στα Γ1–Γ10 βρίσκονται στο `part_c/SUMMARY.md`.

```bash
python -m part_c.prepare_dataset           # δημιουργεί το data/part_c/edge_impulse/{training,testing}/
python -m part_c.prepare_dataset --verify  # επανελέγχει κάθε εικόνα έναντι του CIFAR-10
python -m part_c.check_models              # ελέγχει τα μοντέλα του Μέρους Β πριν από το Γ10
python -m part_c.edge_impulse_results      # ελέγχει τα καταγεγραμμένα αποτελέσματα, τυπώνει τον πίνακα του Γ7
```

Τα βήματα στο Edge Impulse έγιναν χειροκίνητα, σύμφωνα με το `part_c/CHECKLIST.md`.
