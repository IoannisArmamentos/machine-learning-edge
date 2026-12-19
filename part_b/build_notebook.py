"""Generate part_b/mobilenetv2_ptq.ipynb (unexecuted).

The notebook is then executed in place, so the committed copy holds real outputs:

    python -m part_b.build_notebook
    jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=-1 part_b/mobilenetv2_ptq.ipynb
"""

from pathlib import Path

import nbformat as nbf

CELLS = []


def md(text):
    CELLS.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    CELLS.append(nbf.v4.new_code_cell(text.strip()))


md("""
# Part B — MobileNetV2 on CIFAR-10: float32 vs int8 (ONNX Runtime PTQ)

Assignment 3, questions B1–B5. Every number below is produced by this notebook run.

- **B1** fine-tune the ImageNet-pretrained MobileNetV2 on CIFAR-10 (GPU, 10 epochs, lr 0.001, batch 64, cross-entropy, Adam);
- **B2** float32 test accuracy and mean latency per image;
- **B3** export to ONNX and report the file size;
- **B4** static post-training quantization float32 → int8 with ONNX Runtime, calibrated on 1,000 random test images;
- **B5** int8 accuracy, latency and size compared with float32.

The model after the 10th epoch is used; the test set plays no part in training or model selection.
Helper functions live in `part_b/ptq_lib.py`.
""")

code("""
import os
os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")   # RX 9070 XT, not the integrated GPU

import csv, json, platform, sys, time
from pathlib import Path

if Path.cwd().name == "part_b":                     # run from the repository root
    os.chdir("..")
sys.path.insert(0, str(Path.cwd()))

import numpy as np
import torch
import onnx, onnxruntime as ort
import matplotlib
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from torch.utils.data import Subset

from part_b import ptq_lib as pb

SMOKE = os.environ.get("PART_B_SMOKE") == "1"       # tiny run for checking the notebook
CONFIG = {
    "seed": 0,
    "epochs": 10, "learning_rate": 0.001, "batch_size": 64,
    "loss": "CrossEntropyLoss", "optimizer": "Adam",
    "weights": "torchvision MobileNet_V2_Weights.IMAGENET1K_V1, all layers fine-tuned",
    "preprocessing": "Resize((224, 224)) -> ToTensor -> Normalize(ImageNet mean/std); no augmentation",
    "model_selection": "none: model after the last epoch",
    "calibration": "1,000 test images, numpy default_rng(seed=0).choice without replacement",
    "quantization": "ONNX Runtime static PTQ, QDQ, per-channel int8 weights, MinMax; main: uint8 "
                    "activations (U8S8); supplementary: int8 activations (S8S8)",
    "onnx_opset": pb.OPSET,
    "latency": "batch 1, preprocessing not timed, 100 warm-up runs; ORT CPUExecutionProvider, "
               "ORT_ENABLE_ALL, sequential; 1 thread pinned to CPU 2 (main), "
               "12 threads pinned to CPUs 0-11 (one per physical core, supplementary)",
}
if SMOKE:
    CONFIG.update(epochs=1, smoke=True)

SMOKE_DIR = Path(os.environ.get("PART_B_SMOKE_DIR", "smoke_part_b"))
RESULTS = SMOKE_DIR / "results" if SMOKE else Path("results/part_b")
MODELS = SMOKE_DIR / "models" if SMOKE else Path("models/part_b")
FIGURES = RESULTS / "figures"
for folder in (RESULTS, MODELS, FIGURES):
    folder.mkdir(parents=True, exist_ok=True)

CHECKPOINT = MODELS / "mobilenetv2_cifar10_epoch10.pt"
FP32_ONNX = MODELS / "mobilenetv2_cifar10_fp32_opset13.onnx"
PRE_ONNX = MODELS / "mobilenetv2_cifar10_fp32_opset13_preprocessed.onnx"
INT8_ONNX = MODELS / "mobilenetv2_cifar10_int8_qdq_opset13.onnx"               # main: U8S8
INT8_S8S8_ONNX = MODELS / "mobilenetv2_cifar10_int8_qdq_s8s8_opset13.onnx"    # supplementary

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CONFIG["determinism"] = pb.make_deterministic()
ENV = {
    "python": sys.version.split()[0], "platform": platform.platform(),
    "torch": torch.__version__, "torchvision": __import__("torchvision").__version__,
    "numpy": np.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__,
    "matplotlib": matplotlib.__version__,
    "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
    "cpu": next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), None),
    "logical_cpus": os.cpu_count(),
    "cpu_governor": Path("/sys/devices/system/cpu/cpu2/cpufreq/scaling_governor").read_text().strip()
                    if Path("/sys/devices/system/cpu/cpu2/cpufreq/scaling_governor").exists() else None,
    "HIP_VISIBLE_DEVICES": os.environ.get("HIP_VISIBLE_DEVICES"),
}
print(json.dumps(ENV, indent=2))
assert SMOKE or (ENV["gpu"] and "9070" in ENV["gpu"]), "expected the RX 9070 XT"
""")

md("""
## Data

CIFAR-10: 50,000 training and 10,000 test images (32×32), upsampled to 224×224 and normalized
with the ImageNet statistics, as in the Assignment 2 MobileNetV2 code. The 1,000 calibration
images for B4 are drawn now, with a fixed seed, so that every later step uses the same indices.
""")

code("""
train_set, test_set = pb.load_cifar10("data")
test_labels = pb.labels_of(test_set)
calib_idx, rest_idx = pb.calibration_split(len(test_set), 1000, seed=CONFIG["seed"])
if SMOKE:
    train_set = Subset(train_set, range(512))
    test_set = Subset(test_set, range(300))
    test_labels = test_labels[:300]
    calib_idx, rest_idx = pb.calibration_split(300, 50, seed=CONFIG["seed"])

with open(RESULTS / "calibration_indices.json", "w") as f:
    json.dump({"seed": CONFIG["seed"], "num_test_images": len(test_set),
               "calibration_indices": calib_idx}, f)
print(f"train={len(train_set)}  test={len(test_set)}  calibration={len(calib_idx)}  "
      f"non-calibration={len(rest_idx)}  overlap={len(set(calib_idx) & set(rest_idx))}")
print("first calibration indices:", calib_idx[:10])
""")

md("""
## B1. Fine-tuning MobileNetV2 on the GPU

Exact assignment hyperparameters; every layer of the pretrained network is trained.
Per-epoch training loss and accuracy are logged; the test set is not evaluated during training.
If the checkpoint of a completed run exists, it is loaded together with its log instead of retraining.
""")

code("""
model = pb.build_model().to(device)
num_params = sum(p.numel() for p in model.parameters())
print(f"parameters: {num_params:,} (all trainable)")

if CHECKPOINT.exists() and (RESULTS / "training_log.csv").exists():
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    with open(RESULTS / "training_log.csv") as f:
        train_log = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    print(f"loaded {CHECKPOINT} (trained in an earlier run of this notebook)")
else:
    pb.seed_everything(CONFIG["seed"])
    model = pb.build_model().to(device)          # rebuilt after seeding: identical classifier init
    loader = pb.make_train_loader(train_set, CONFIG["batch_size"], CONFIG["seed"])
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
    criterion = torch.nn.CrossEntropyLoss()
    train_log, start = [], time.time()
    for epoch in range(1, CONFIG["epochs"] + 1):
        t0 = time.time()
        loss, acc = pb.train_one_epoch(model, loader, criterion, optimizer, device)
        train_log.append({"epoch": epoch, "train_loss": loss, "train_acc": acc,
                          "seconds": time.time() - t0})
        print(f"epoch {epoch:2d}: loss={loss:.4f}  train_acc={acc:.2f}%  ({time.time() - t0:.0f} s)")
    print(f"training time: {(time.time() - start) / 60:.1f} min")
    torch.save(model.state_dict(), CHECKPOINT)
    with open(RESULTS / "training_log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(train_log[0]))
        writer.writeheader(); writer.writerows(train_log)
print(f"checkpoint: {CHECKPOINT} ({CHECKPOINT.stat().st_size / 1e6:.2f} MB)")
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
epochs = [r["epoch"] for r in train_log]
axes[0].plot(epochs, [r["train_loss"] for r in train_log], "-o", color="#257de0", lw=2)
axes[0].set(xlabel="epoch", ylabel="training loss", title="Training loss")
axes[1].plot(epochs, [r["train_acc"] for r in train_log], "-o", color="#257de0", lw=2)
axes[1].set(xlabel="epoch", ylabel="training accuracy (%)", title="Training accuracy")
for ax in axes:
    ax.grid(color="#e6e6e6"); ax.spines[["top", "right"]].set_visible(False)
    ax.set_xticks(epochs)
fig.tight_layout(); fig.savefig(FIGURES / "training_curves.png", dpi=150); plt.show()
""")

md("""
## B2. Float32 model: accuracy and latency

Accuracy on all 10,000 test images and on the 9,000 that are not used for calibration.
Latency is measured per image (batch 1) with the preprocessing excluded: on the GPU over all
test images, and on the CPU with PyTorch (1 thread, pinned to CPU 2) over 1,000 images.
The ONNX Runtime CPU latency used for the float32 vs int8 comparison follows in B5.
""")

code("""
eval_loader = pb.make_eval_loader(test_set)
torch_preds = pb.predict_torch(model, eval_loader, device)
acc_torch = {"all": pb.accuracy(torch_preds, test_labels),
             "non_calibration": pb.accuracy(torch_preds, test_labels, rest_idx)}
print(f"PyTorch float32 test accuracy: {acc_torch['all']:.2f}% (all {len(test_set)}), "
      f"{acc_torch['non_calibration']:.2f}% (non-calibration {len(rest_idx)})")

gpu_times = pb.torch_latency(model, test_set, device)
lat_torch_gpu = pb.latency_stats(gpu_times)

pb.pin_to_cpus([2]); torch.set_num_threads(1)
cpu_model = pb.build_model(weights=None); cpu_model.load_state_dict(model.state_dict())
cpu_times = pb.torch_latency(cpu_model, Subset(test_set, range(min(1000, len(test_set)))),
                             torch.device("cpu"))
lat_torch_cpu = pb.latency_stats(cpu_times)
pb.pin_to_cpus(range(os.cpu_count()))
# PyTorch keeps 1 CPU thread from here on: re-growing its thread pool after the pinning above
# oversubscribes a single core and makes later CPU inference (parity check) very slow.

display(Markdown(
    "| Float32 PyTorch | Images | Mean (ms) | Median (ms) | p95 (ms) |\\n|---|---|---|---|---|\\n"
    f"| GPU ({ENV['gpu']}) | {lat_torch_gpu['n']} | {lat_torch_gpu['mean_ms']:.3f} | {lat_torch_gpu['median_ms']:.3f} | {lat_torch_gpu['p95_ms']:.3f} |\\n"
    f"| CPU, 1 thread | {lat_torch_cpu['n']} | {lat_torch_cpu['mean_ms']:.3f} | {lat_torch_cpu['median_ms']:.3f} | {lat_torch_cpu['p95_ms']:.3f} |"))
""")

md("""
## B3. Export to ONNX (float32)

TorchScript-based exporter at opset 13 with a fixed 1×3×224×224 input, written as a single
self-contained file (no external weight file). Opset 13 is the lowest opset that supports
per-channel int8 quantization and is close to the opset 11/12 that Edge Impulse may require (C10).
""")

code("""
pb.export_onnx(model, FP32_ONNX)
fp32_info = pb.onnx_summary(FP32_ONNX)
print(f"file: {FP32_ONNX}  size: {fp32_info['file_bytes']:,} bytes = "
      f"{fp32_info['file_bytes'] / 1e6:.3f} MB = {fp32_info['file_bytes'] / 2**20:.3f} MiB")
print("opsets:", fp32_info["opsets"], " IR version:", fp32_info["ir_version"],
      " external data:", fp32_info["uses_external_data"])
print("operators:", fp32_info["op_types"])
print("initializers:", fp32_info["initializer_elements_by_dtype"])
print(f"other files next to the model: {[p.name for p in MODELS.glob('*.data')]}")

# Numerical parity: PyTorch (CPU) vs ONNX Runtime on 500 test images
cpu_model.eval()
parity_session = pb.ort_session(FP32_ONNX, threads=1)
max_abs, agree = 0.0, 0
n_parity = min(500, len(test_set))
with torch.inference_mode():
    for i in range(n_parity):
        x = test_set[i][0].unsqueeze(0)
        ref = cpu_model(x).numpy()
        got = parity_session.run([pb.OUTPUT_NAME], {pb.INPUT_NAME: x.numpy()})[0]
        max_abs = max(max_abs, float(np.abs(ref - got).max()))
        agree += int(ref.argmax() == got.argmax())
parity = {"images": n_parity, "max_abs_logit_difference": max_abs, "argmax_agreement": agree}
print(f"parity on {n_parity} images: max |logit difference| = {max_abs:.2e}, "
      f"same predicted class for {agree}/{n_parity}")
""")

md("""
## B4. Static post-training quantization to int8 (ONNX Runtime)

1. `quant_pre_process`: shape inference and graph optimization of the float32 model;
2. `quantize_static`: QDQ format, 8-bit activations and int8 weights (per-channel), MinMax
   calibration on the 1,000 seeded test images (one image per calibration step).

Two int8 models are produced from the same preprocessed float32 model, with the same 1,000
calibration images and the same MinMax ranges. **They differ only in the data type of the
activations** (the tensors passed between layers):

| | U8S8 — main | S8S8 — supplementary |
|---|---|---|
| Activations | **uint8**, 0…255, scale + zero point (asymmetric) | **int8**, −128…127, scale + zero point |
| Weights | int8, per output channel, symmetric (zero point 0) | identical |
| Biases | int32 | identical |
| `quantize_static` argument | `activation_type=QuantType.QUInt8` | `activation_type=QuantType.QInt8` (the ONNX Runtime 1.32 default) |

Both use 256 levels over the same calibrated range, so their accuracy should be close. What can
differ is which integer kernels ONNX Runtime has for each type combination on this CPU (x86 VNNI's
8-bit dot-product instruction multiplies *unsigned* 8-bit by *signed* 8-bit values). Which nodes
actually run in integer arithmetic is therefore **measured** in the next cell, not assumed; the
measured coverage is the reason U8S8 is the main model.

**Calibration/test overlap.** The assignment requires calibration images from the test set.
They only provide activation ranges (their labels are never used), but the int8 model has
therefore "seen" 10% of the test inputs. B5 reports accuracy on all 10,000 images and,
separately, on the 9,000 images not used for calibration.
""")

code("""
t0 = time.time()
quant_config = pb.quantize_int8(FP32_ONNX, PRE_ONNX, INT8_ONNX,
                                pb.ImageCalibrationReader(test_set, calib_idx), activation_type="QUInt8")
print(f"U8S8 quantization with {len(calib_idx)} calibration images: {time.time() - t0:.0f} s")
quant_config_s8s8 = pb.quantize_int8(FP32_ONNX, PRE_ONNX, INT8_S8S8_ONNX,
                                     pb.ImageCalibrationReader(test_set, calib_idx), activation_type="QInt8",
                                     reuse_preprocessed=True)
print("main configuration:", quant_config)
int8_info = pb.onnx_summary(INT8_ONNX)
int8_s8s8_info = pb.onnx_summary(INT8_S8S8_ONNX)
pre_info = pb.onnx_summary(PRE_ONNX)
print(f"int8 file: {int8_info['file_bytes']:,} bytes = {int8_info['file_bytes'] / 1e6:.3f} MB")
print("opsets:", int8_info["opsets"])
print("operators:", int8_info["op_types"])
print("initializer bytes by type:", int8_info["initializer_bytes_by_dtype"])
print(f"S8S8 file: {int8_s8s8_info['file_bytes']:,} bytes; initializer bytes: {int8_s8s8_info['initializer_bytes_by_dtype']}")
""")

md("""
**Is the model really quantized?** The QDQ file stores the weights as int8 tensors next to
`QuantizeLinear`/`DequantizeLinear` nodes. When ONNX Runtime loads it on the CPU, it fuses those
patterns into integer kernels. The graph that ORT actually executes is written to a temporary
file and its operators are counted: `QLinearConv`, `QLinearAdd`, `QGemm` run in integer
arithmetic, while a plain `Conv`/`Add` between Dequantize/Quantize nodes still runs in float32.
""")

code("""
executed_ops = {name: dict(sorted(pb.executed_op_counts(path).items()))
                for name, path in (("float32", FP32_ONNX), ("int8_u8s8", INT8_ONNX), ("int8_s8s8", INT8_S8S8_ONNX))}
for name, ops in executed_ops.items():
    print(f"{name:10s}: {ops}")
def integer_share(ops):
    q = ops.get("QLinearConv", 0); f = ops.get("Conv", 0)
    return f"{q}/{q + f} convolutions and {ops.get('QLinearAdd', 0)}/{ops.get('QLinearAdd', 0) + ops.get('Add', 0)} residual additions in integer kernels"
print("U8S8:", integer_share(executed_ops["int8_u8s8"]))
print("S8S8:", integer_share(executed_ops["int8_s8s8"]))
""")

md("""
## B5. Float32 vs int8 on the CPU (ONNX Runtime)

Both ONNX models are run with **identical** settings: `CPUExecutionProvider`, `ORT_ENABLE_ALL`,
sequential execution, batch 1, the same preprocessed inputs, 100 warm-up runs, and every
inference timed over all test images. Main setting: 1 thread, process pinned to CPU 2.
The order float32, int8, float32, int8 (two rounds) exposes drift between runs.
Supplementary: 12 threads pinned to CPUs 0–11 (one per physical core), one round.
""")

code("""
runs, preds = [], {}
pb.pin_to_cpus([2])
for round_ in (1, 2):
    for name, path in (("float32", FP32_ONNX), ("int8", INT8_ONNX)):
        p, t = pb.ort_predict_timed(pb.ort_session(path, threads=1), test_set)
        preds.setdefault(name, p)
        assert np.array_equal(preds[name], p), "predictions must not change between rounds"
        runs.append({"model": name, "threads": 1, "round": round_, "times": t})
        print(f"round {round_} {name:7s} 1 thread : mean {np.mean(t):.3f} ms, median {np.median(t):.3f} ms")
# With 12 threads the floating-point summation order changes, which can flip the predicted
# class of near-tie images; agreement with the 1-thread predictions is recorded, not assumed.
pb.pin_to_cpus(range(12))
thread_agreement = {}
for name, path in (("float32", FP32_ONNX), ("int8", INT8_ONNX)):
    p, t = pb.ort_predict_timed(pb.ort_session(path, threads=12), test_set)
    thread_agreement[name] = int((preds[name] == p).sum())
    runs.append({"model": name, "threads": 12, "round": 1, "times": t})
    print(f"round 1 {name:7s} 12 threads: mean {np.mean(t):.3f} ms, median {np.median(t):.3f} ms; "
          f"same prediction as 1 thread for {thread_agreement[name]}/{len(test_set)} images")
# supplementary: the S8S8 model, 1 thread, same settings, one round
pb.pin_to_cpus([2])
p, t = pb.ort_predict_timed(pb.ort_session(INT8_S8S8_ONNX, threads=1), test_set)
preds["int8_s8s8"] = p
runs.append({"model": "int8_s8s8", "threads": 1, "round": 1, "times": t})
print(f"round 1 int8_s8s8 1 thread : mean {np.mean(t):.3f} ms, median {np.median(t):.3f} ms")
pb.pin_to_cpus(range(os.cpu_count()))
""")

code("""
acc = {}
for name, p in (("pytorch_float32", torch_preds), ("onnx_float32", preds["float32"]), ("onnx_int8", preds["int8"]),
                ("onnx_int8_s8s8", preds["int8_s8s8"])):
    acc[name] = {"all": pb.accuracy(p, test_labels), "non_calibration": pb.accuracy(p, test_labels, rest_idx),
                 "calibration": pb.accuracy(p, test_labels, calib_idx)}
agreement = {
    "pytorch_vs_onnx_float32": int((torch_preds == preds["float32"]).sum()),
    "onnx_float32_vs_int8": int((preds["float32"] == preds["int8"]).sum()),
    "onnx_float32_vs_int8_s8s8": int((preds["float32"] == preds["int8_s8s8"]).sum()),
    "onnx_1_thread_vs_12_threads": thread_agreement,
    "images": len(test_set),
}
latency = [{"model": r["model"], "threads": r["threads"], "round": r["round"], **pb.latency_stats(r["times"])}
           for r in runs]
main = {r["model"]: r for r in latency if r["threads"] == 1 and r["round"] == 1}
multi = {r["model"]: r for r in latency if r["threads"] == 12}

def mb(n): return f"{n / 1e6:.3f}"
table = (
    "| | Float32 (ONNX) | Int8 (ONNX, QDQ) | Int8 / float32 |\\n|---|---|---|---|\\n"
    f"| Test accuracy, all {len(test_set)} images (%) | {acc['onnx_float32']['all']:.2f} | {acc['onnx_int8']['all']:.2f} | {acc['onnx_int8']['all'] - acc['onnx_float32']['all']:+.2f} pp |\\n"
    f"| Test accuracy, {len(rest_idx)} non-calibration images (%) | {acc['onnx_float32']['non_calibration']:.2f} | {acc['onnx_int8']['non_calibration']:.2f} | {acc['onnx_int8']['non_calibration'] - acc['onnx_float32']['non_calibration']:+.2f} pp |\\n"
    f"| Mean latency, 1 thread (ms) | {main['float32']['mean_ms']:.3f} | {main['int8']['mean_ms']:.3f} | {main['float32']['mean_ms'] / main['int8']['mean_ms']:.2f}x faster |\\n"
    f"| Median latency, 1 thread (ms) | {main['float32']['median_ms']:.3f} | {main['int8']['median_ms']:.3f} | {main['float32']['median_ms'] / main['int8']['median_ms']:.2f}x faster |\\n"
    f"| Mean latency, 12 threads (ms) | {multi['float32']['mean_ms']:.3f} | {multi['int8']['mean_ms']:.3f} | {multi['float32']['mean_ms'] / multi['int8']['mean_ms']:.2f}x faster |\\n"
    f"| ONNX file size (MB) | {mb(fp32_info['file_bytes'])} | {mb(int8_info['file_bytes'])} | {fp32_info['file_bytes'] / int8_info['file_bytes']:.2f}x smaller |\\n"
)
s8 = next(r for r in latency if r["model"] == "int8_s8s8")
table_s8s8 = (
    "| Supplementary: S8S8 int8 model | Value |\\n|---|---|\\n"
    f"| Test accuracy, all / non-calibration (%) | {acc['onnx_int8_s8s8']['all']:.2f} / {acc['onnx_int8_s8s8']['non_calibration']:.2f} |\\n"
    f"| Mean / median latency, 1 thread (ms) | {s8['mean_ms']:.3f} / {s8['median_ms']:.3f} |\\n"
    f"| Speed-up vs float32 (mean) | {main['float32']['mean_ms'] / s8['mean_ms']:.2f}x |\\n"
    f"| ONNX file size (MB) | {mb(int8_s8s8_info['file_bytes'])} |\\n"
    f"| Executed in integer kernels | {integer_share(executed_ops['int8_s8s8'])} |\\n"
)
display(Markdown(table))
display(Markdown(table_s8s8))
print(f"PyTorch float32 accuracy: {acc['pytorch_float32']['all']:.2f}%; same predictions as ONNX float32 "
      f"for {agreement['pytorch_vs_onnx_float32']}/{len(test_set)} images")
print(f"float32 and int8 ONNX predict the same class for {agreement['onnx_float32_vs_int8']}/{len(test_set)} images")
display(Markdown("| Model | Threads | Round | Mean (ms) | Median (ms) | p95 (ms) | Std (ms) |\\n|---|---|---|---|---|---|---|\\n" +
                 "\\n".join(f"| {r['model']} | {r['threads']} | {r['round']} | {r['mean_ms']:.3f} | {r['median_ms']:.3f} | {r['p95_ms']:.3f} | {r['std_ms']:.3f} |" for r in latency)))
""")

code("""
per_class = []
for c, name in enumerate(pb.CLASSES):
    mask = test_labels == c
    per_class.append({"class": name, "images": int(mask.sum()),
                      "float32_acc": float((preds["float32"][mask] == c).mean() * 100),
                      "int8_acc": float((preds["int8"][mask] == c).mean() * 100)})
display(Markdown("| Class | Float32 (%) | Int8 (%) | Difference (pp) |\\n|---|---|---|---|\\n" +
                 "\\n".join(f"| {r['class']} | {r['float32_acc']:.1f} | {r['int8_acc']:.1f} | {r['int8_acc'] - r['float32_acc']:+.1f} |" for r in per_class)))

fig, ax = plt.subplots(figsize=(8, 3.8))
t32 = next(r["times"] for r in runs if r["model"] == "float32" and r["threads"] == 1 and r["round"] == 1)
t8 = next(r["times"] for r in runs if r["model"] == "int8" and r["threads"] == 1 and r["round"] == 1)
hi = np.percentile(np.concatenate([t32, t8]), 99.5)
bins = np.linspace(0, hi, 120)
ax.hist(t32, bins=bins, color="#257de0", alpha=0.85, label=f"float32 (median {np.median(t32):.2f} ms)")
ax.hist(t8, bins=bins, color="#f47230", alpha=0.85, label=f"int8 (median {np.median(t8):.2f} ms)")
ax.set(xlabel="latency per image (ms), ONNX Runtime CPU, 1 thread", ylabel="images",
       title=f"Per-image latency on {len(t32):,} test images (values above the 99.5th percentile not shown)")
ax.legend(frameon=False); ax.grid(color="#e6e6e6"); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIGURES / "latency_histogram.png", dpi=150); plt.show()
""")

md("""
## Saved results

Everything shown above is written to `results/part_b/` (JSON/CSV, figures). The checkpoint and
the ONNX models stay in `models/part_b/` (not tracked by Git) for Part C.
""")

code("""
sizes = {
    "pytorch_state_dict_bytes": CHECKPOINT.stat().st_size,
    "parameters": num_params, "parameters_x_4_bytes": num_params * 4,
    "onnx_float32_bytes": fp32_info["file_bytes"],
    "onnx_float32_preprocessed_bytes": pre_info["file_bytes"],
    "onnx_int8_bytes": int8_info["file_bytes"],
    "onnx_int8_s8s8_bytes": int8_s8s8_info["file_bytes"],
}
summary = {"config": CONFIG, "environment": ENV, "accuracy": acc, "agreement": agreement,
           "parity_pytorch_vs_onnx_float32": parity, "sizes": sizes,
           "latency_pytorch": {"gpu": lat_torch_gpu, "cpu_1_thread": lat_torch_cpu},
           "latency_onnxruntime": latency,
           "quantization": {"main_u8s8": quant_config, "supplementary_s8s8": quant_config_s8s8},
           "onnx_float32": fp32_info, "onnx_int8": int8_info, "onnx_int8_s8s8": int8_s8s8_info,
           "onnxruntime_executed_ops": executed_ops,
           "per_class_accuracy": per_class}
with open(RESULTS / "results.json", "w") as f:
    json.dump(summary, f, indent=2)
with open(RESULTS / "latency_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(latency[0])); w.writeheader(); w.writerows(latency)
with open(RESULTS / "predictions.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["index", "label", "is_calibration", "pytorch_float32", "onnx_float32", "onnx_int8", "onnx_int8_s8s8"])
    calib = set(calib_idx)
    for i in range(len(test_set)):
        w.writerow([i, int(test_labels[i]), int(i in calib), int(torch_preds[i]),
                    int(preds["float32"][i]), int(preds["int8"][i]), int(preds["int8_s8s8"][i])])
np.savez_compressed(RESULTS / "latency_per_image_ms.npz",
                    **{f"{r['model']}_threads{r['threads']}_round{r['round']}": np.asarray(r["times"]) for r in runs})
print(sorted(p.name for p in RESULTS.iterdir()))
print({k: f"{v:,}" for k, v in sizes.items()})
""")


md("""
## Float32 vs int8 U8S8 vs int8 S8S8

One table for the three ONNX models, built from `results/part_b/results.json` written above.
**Full test set** = all 10,000 test images; **non-calibration** = the 9,000 test images not used
for calibration (the cleaner estimate); **calibration** = the 1,000 calibration images.
All latencies: ONNX Runtime CPU, 1 thread pinned to CPU 2, batch 1. S8S8 was timed in one round.
""")

code("""
res = json.loads((RESULTS / "results.json").read_text())
n_all = res["agreement"]["images"]
n_cal = len(json.loads((RESULTS / "calibration_indices.json").read_text())["calibration_indices"])
lat = {(r["model"], r["round"]): r for r in res["latency_onnxruntime"] if r["threads"] == 1}
cols = [  # label, accuracy key, latency key, size key, executed-ops key, agreement key
    ("Float32", "onnx_float32", "float32", "onnx_float32_bytes", "float32", None),
    ("Int8 U8S8 (main)", "onnx_int8", "int8", "onnx_int8_bytes", "int8_u8s8", "onnx_float32_vs_int8"),
    ("Int8 S8S8 (suppl.)", "onnx_int8_s8s8", "int8_s8s8", "onnx_int8_s8s8_bytes", "int8_s8s8", "onnx_float32_vs_int8_s8s8"),
]
fp = res["accuracy"]["onnx_float32"]; fp_lat = lat[("float32", 1)]["mean_ms"]; fp_size = res["sizes"]["onnx_float32_bytes"]
def cell(fn): return " | ".join(fn(*c) for c in cols)
def acc_cell(subset):
    return lambda label, a, *_: (f"{res['accuracy'][a][subset]:.2f}" if a == "onnx_float32" else
                                 f"{res['accuracy'][a][subset]:.2f} ({res['accuracy'][a][subset] - fp[subset]:+.2f} pp)")
def ops_cell(kind, q):
    def f(label, a, l, s, ops, g):
        if ops == "float32":
            return "— (float32 model)"
        e = res["onnxruntime_executed_ops"][ops]
        return f"{e.get(q, 0)}/{e.get(q, 0) + e.get(kind, 0)}"
    return f
rows = [
    (f"Accuracy, full test set, {n_all:,} images (%)", acc_cell("all")),
    (f"Accuracy, non-calibration, {n_all - n_cal:,} images (%)", acc_cell("non_calibration")),
    (f"Accuracy, calibration, {n_cal:,} images (%)", acc_cell("calibration")),
    (f"Same prediction as float32 (of {n_all:,})", lambda label, a, l, s, o, g: "—" if g is None else f"{res['agreement'][g]:,}"),
    ("Mean latency, round 1 (ms)", lambda label, a, l, *_: f"{lat[(l, 1)]['mean_ms']:.3f}"),
    ("Mean latency, round 2 (ms)", lambda label, a, l, *_: f"{lat[(l, 2)]['mean_ms']:.3f}" if (l, 2) in lat else "not run"),
    ("Median / p95 latency, round 1 (ms)", lambda label, a, l, *_: f"{lat[(l, 1)]['median_ms']:.3f} / {lat[(l, 1)]['p95_ms']:.3f}"),
    ("Speed-up vs float32 (mean, round 1)", lambda label, a, l, *_: "—" if l == "float32" else f"{fp_lat / lat[(l, 1)]['mean_ms']:.2f}x"),
    ("ONNX file size (bytes)", lambda label, a, l, s, *_: f"{res['sizes'][s]:,}"),
    ("ONNX file size (MB / MiB)", lambda label, a, l, s, *_: f"{res['sizes'][s] / 1e6:.3f} / {res['sizes'][s] / 2**20:.3f}"),
    ("Size reduction vs float32", lambda label, a, l, s, *_: "—" if l == "float32" else f"{fp_size / res['sizes'][s]:.2f}x"),
    ("Convolutions run as QLinearConv (integer)", ops_cell("Conv", "QLinearConv")),
    ("Residual additions run as QLinearAdd (integer)", ops_cell("Add", "QLinearAdd")),
]
table3 = "| | " + " | ".join(c[0] for c in cols) + " |\\n|---|---|---|---|\\n"
table3 += "".join(f"| {name} | {cell(fn)} |\\n" for name, fn in rows)
display(Markdown(table3))
""")

md("""
## Model files for Part C: hashes and required preprocessing

The trained checkpoint and the ONNX models are kept in `models/part_b/` (not tracked by Git).
Their sizes, SHA-256 hashes, inputs/outputs and the preprocessing any runtime must apply are
written to `results/part_b/model_files.json`, so the exact files can be checked before Part C.
""")

code("""
roles = [
    ("checkpoint", CHECKPOINT, "PyTorch state_dict after epoch 10 (torchvision mobilenet_v2, classifier[1] = Linear(1280, 10))"),
    ("onnx_float32", FP32_ONNX, "float32 ONNX model (B3)"),
    ("onnx_float32_preprocessed", PRE_ONNX, "intermediate: quant_pre_process output, the input of quantize_static"),
    ("onnx_int8_u8s8", INT8_ONNX, "int8 QDQ model, uint8 activations / int8 weights (main, B4-B5)"),
    ("onnx_int8_s8s8", INT8_S8S8_ONNX, "int8 QDQ model, int8 activations / int8 weights (supplementary)"),
]
files = []
for key, path, role in roles:
    entry = {"key": key, "file": str(path), "role": role, "bytes": path.stat().st_size, "sha256": pb.sha256_file(path)}
    if path.suffix == ".onnx":
        info = pb.onnx_summary(path)
        entry.update(opset=info["opsets"]["ai.onnx"], ir_version=info["ir_version"],
                     external_data=info["uses_external_data"], **pb.onnx_io(path))
    files.append(entry)
manifest = {"preprocessing": pb.PREPROCESSING, "files": files}
with open(RESULTS / "model_files.json", "w") as f:
    json.dump(manifest, f, indent=2)
display(Markdown("| File | Bytes | SHA-256 |\\n|---|---|---|\\n" +
                 "".join(f"| `{Path(e['file']).name}` | {e['bytes']:,} | `{e['sha256']}` |\\n" for e in files)))
onnx_files = [e for e in files if "inputs" in e]
assert all(e["inputs"] == onnx_files[0]["inputs"] and e["outputs"] == onnx_files[0]["outputs"] for e in onnx_files)
print("every ONNX model: input", onnx_files[0]["inputs"], "-> output", onnx_files[0]["outputs"])
print(json.dumps(pb.PREPROCESSING, indent=2))
""")


def main():
    notebook = nbf.v4.new_notebook()
    notebook.cells = CELLS
    notebook.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    path = Path(__file__).with_name("mobilenetv2_ptq.ipynb")
    nbf.write(notebook, path)
    print(f"wrote {path} ({len(CELLS)} cells)")


if __name__ == "__main__":
    main()
