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

Code and results for each part will be added in separate branches.

## Ελληνικά

ΠΜΣ Μηχανική Μάθηση, Εργασία 3: συμπίεση μοντέλων βαθιάς μάθησης για συσκευές edge.

- **Μέρος Α — Pruning:** κλάδεμα βαρών βάσει μεγέθους (magnitude-based pruning) και fine-tuning ενός CNN στο MNIST.
- **Μέρος Β — PTQ με ONNX Runtime:** fine-tuning του MobileNetV2 στο CIFAR-10, εξαγωγή σε ONNX και κβαντοποίηση από float32 σε int8.
- **Μέρος Γ — Edge Impulse:** CNN εκπαιδευμένο από την αρχή σε δύο κατηγορίες του CIFAR-10 (αεροπλάνο, αυτοκίνητο), κβαντοποίηση σε int8 και ανάπτυξη σε συσκευές edge.

### Δομή αποθετηρίου

- `docs/` — εκφώνηση της εργασίας (αμετάβλητη).
- `original/` — ο αρχικός κώδικας pruning του διδάσκοντα, αμετάβλητος byte προς byte.

Ο κώδικας και τα αποτελέσματα κάθε μέρους θα προστεθούν σε ξεχωριστά branches.
