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
- `tests/` — unit tests (CPU only, no downloads).
- `.github/workflows/tests.yml` — runs the unit tests on every pull request and on pushes to `master`.

Datasets (`data/`) and model checkpoints (`models/`) are generated locally and are not tracked.

### Installation

Verified environment: Python 3.14.4, PyTorch 2.15.0+rocm7.14, torchvision 0.29.2+rocm7.14, NumPy 2.5.4, Matplotlib 3.11.2, on Kubuntu with an AMD Radeon RX 9070 XT. The versions are pinned in `requirements.txt`; torch and torchvision come from the PyTorch index that matches the hardware:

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

Code for Parts B and C will be added in separate branches.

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
- `tests/` — unit tests (μόνο CPU, χωρίς λήψεις δεδομένων).
- `.github/workflows/tests.yml` — εκτελεί τα unit tests σε κάθε pull request και σε κάθε push στο `master`.

Τα δεδομένα (`data/`) και τα checkpoints των μοντέλων (`models/`) δημιουργούνται τοπικά και δεν αποθηκεύονται στο αποθετήριο.

### Εγκατάσταση

Επαληθευμένο περιβάλλον: Python 3.14.4, PyTorch 2.15.0+rocm7.14, torchvision 0.29.2+rocm7.14, NumPy 2.5.4, Matplotlib 3.11.2, σε Kubuntu με AMD Radeon RX 9070 XT. Οι εκδόσεις ορίζονται στο `requirements.txt`· τα torch και torchvision εγκαθίστανται από το PyTorch index που αντιστοιχεί στο υλικό:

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

Ο κώδικας των Μερών Β και Γ θα προστεθεί σε ξεχωριστά branches.
