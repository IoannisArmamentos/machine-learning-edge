"""Model, data, ONNX export, int8 quantization and measurement helpers for Part B.

The notebook ``part_b/mobilenetv2_ptq.ipynb`` calls these functions; the unit tests
in ``tests/test_part_b.py`` exercise them on the CPU without downloads.
"""

import os
import random
import statistics
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
INPUT_SIZE = 224
OPSET = 13            # lowest opset with per-channel QDQ; see SUMMARY.md
INPUT_NAME, OUTPUT_NAME = "input", "logits"

# Same preprocessing as the Assignment 2 MobileNetV2 code (without the grayscale step).
TRANSFORM = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

# What any runtime (e.g. Edge Impulse in Part C) must do before calling the ONNX models.
PREPROCESSING = {
    "input_name": INPUT_NAME, "input_dtype": "float32", "input_shape": [1, 3, INPUT_SIZE, INPUT_SIZE],
    "layout": "NCHW, RGB channel order",
    "steps": [
        "CIFAR-10 RGB image, 32x32, uint8",
        f"resize to {INPUT_SIZE}x{INPUT_SIZE}, bilinear (torchvision Resize on a PIL image)",
        "scale to [0, 1] (divide by 255)",
        f"normalize per channel: (x - mean) / std, mean={IMAGENET_MEAN}, std={IMAGENET_STD}",
    ],
    "output_name": OUTPUT_NAME, "output_shape": [1, len(CLASSES)],
    "output": "raw logits (no softmax inside the model); predicted class = argmax",
    "class_order": CLASSES,
    "int8_models": "also take float32 input and return float32 logits; quantization happens inside the graph",
}


# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_deterministic() -> dict:
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    return {"cudnn.benchmark": False, "cudnn.deterministic": True,
            "use_deterministic_algorithms": "True (warn_only)"}


def _seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# --------------------------------------------------------------------------
# Model and data
# --------------------------------------------------------------------------
def build_model(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1) -> nn.Module:
    """ImageNet MobileNetV2 with a new 10-class classifier; every layer trainable.

    ``weights=None`` builds the same architecture without pretrained weights (tests).
    """
    model = models.mobilenet_v2(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
    for param in model.parameters():
        param.requires_grad = True
    return model


def load_cifar10(root="data"):
    train = datasets.CIFAR10(root, train=True, download=True, transform=TRANSFORM)
    test = datasets.CIFAR10(root, train=False, download=True, transform=TRANSFORM)
    return train, test


def make_train_loader(dataset, batch_size, seed, num_workers=8):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                      pin_memory=True, worker_init_fn=_seed_worker, generator=generator,
                      persistent_workers=num_workers > 0)


def make_eval_loader(dataset, batch_size=256, num_workers=8):
    return DataLoader(dataset, batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, pin_memory=True)


def calibration_split(num_test: int, num_calibration: int, seed: int):
    """Seeded random choice of calibration indices from the test set.

    Returns (calibration indices, remaining indices), both sorted and disjoint.
    """
    rng = np.random.default_rng(seed)
    calibration = np.sort(rng.choice(num_test, size=num_calibration, replace=False))
    remaining = np.setdiff1d(np.arange(num_test), calibration)
    return calibration.tolist(), remaining.tolist()


# --------------------------------------------------------------------------
# Training and PyTorch evaluation
# --------------------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, seen = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        seen += labels.size(0)
    return total_loss / seen, 100.0 * correct / seen


@torch.inference_mode()
def predict_torch(model, loader, device):
    """Predicted class for every image in ``loader`` (in order)."""
    model.eval()
    predictions = []
    for images, _ in loader:
        predictions.append(model(images.to(device)).argmax(1).cpu())
    return torch.cat(predictions).numpy()


def labels_of(dataset) -> np.ndarray:
    return np.asarray(dataset.targets)


def accuracy(predictions, labels, indices=None) -> float:
    predictions, labels = np.asarray(predictions), np.asarray(labels)
    if indices is not None:
        predictions, labels = predictions[indices], labels[indices]
    return float((predictions == labels).mean() * 100.0)


@torch.inference_mode()
def torch_latency(model, dataset, device, num_images=None, warmup=100):
    """Per-image latency (batch 1) in milliseconds; preprocessing is not timed."""
    model.eval()
    count = len(dataset) if num_images is None else num_images
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    for i in range(warmup):
        model(dataset[i % count][0].unsqueeze(0).to(device))
    sync()
    times = []
    for i in range(count):
        x = dataset[i][0].unsqueeze(0).to(device)
        sync()
        start = time.perf_counter()
        model(x)
        sync()
        times.append((time.perf_counter() - start) * 1000.0)
    return times


def latency_stats(times_ms) -> dict:
    ordered = sorted(times_ms)
    return {"n": len(ordered),
            "mean_ms": statistics.fmean(ordered),
            "median_ms": statistics.median(ordered),
            "p95_ms": ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))],
            "std_ms": statistics.stdev(ordered) if len(ordered) > 1 else 0.0,
            "min_ms": ordered[0], "max_ms": ordered[-1]}


# --------------------------------------------------------------------------
# ONNX export and inspection
# --------------------------------------------------------------------------
def export_onnx(model, path, opset=OPSET):
    """Export a float32 model with a fixed 1x3x224x224 input to a single .onnx file.

    The TorchScript exporter (dynamo=False) is used because it writes the requested
    opset natively; the torch 2.15 default exporter only produces opset >= 18.
    """
    import warnings
    model = model.cpu().eval()
    dummy = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(model, (dummy,), str(path), dynamo=False, opset_version=opset,
                          input_names=[INPUT_NAME], output_names=[OUTPUT_NAME])
    return Path(path)


def onnx_summary(path) -> dict:
    """Opset, operator histogram, initializer dtypes and file size of an ONNX model."""
    import onnx
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    opsets = {imp.domain or "ai.onnx": imp.version for imp in model.opset_import}
    ops = Counter(node.op_type for node in model.graph.node)
    dtypes = Counter()
    dtype_bytes = Counter()
    for init in model.graph.initializer:
        name = onnx.TensorProto.DataType.Name(init.data_type)
        numel = int(np.prod(init.dims)) if init.dims else 1
        dtypes[name] += numel
        dtype_bytes[name] += numel * onnx.helper.tensor_dtype_to_np_dtype(init.data_type).itemsize
    external = any(init.HasField("data_location") and init.data_location == onnx.TensorProto.EXTERNAL
                   for init in model.graph.initializer)
    return {"file": str(path), "file_bytes": os.path.getsize(path), "ir_version": model.ir_version,
            "opsets": opsets, "num_nodes": len(model.graph.node), "op_types": dict(sorted(ops.items())),
            "initializer_elements_by_dtype": dict(dtypes),
            "initializer_bytes_by_dtype": dict(dtype_bytes), "uses_external_data": external}


def sha256_file(path) -> str:
    """SHA-256 of a file, read in chunks."""
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def onnx_io(path) -> dict:
    """Names, element types and shapes of the graph inputs and outputs of an ONNX model."""
    import onnx

    def describe(values):
        return [{"name": v.name,
                 "dtype": onnx.TensorProto.DataType.Name(v.type.tensor_type.elem_type).lower(),
                 "shape": [d.dim_value if d.HasField("dim_value") else d.dim_param
                           for d in v.type.tensor_type.shape.dim]} for v in values]
    graph = onnx.load(str(path)).graph
    return {"inputs": describe(graph.input), "outputs": describe(graph.output)}


# --------------------------------------------------------------------------
# ONNX Runtime
# --------------------------------------------------------------------------
def ort_session(path, threads=1, optimized_model_path=None):
    """CPU session with fixed, identical settings for every model."""
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    if optimized_model_path is not None:
        options.optimized_model_filepath = str(optimized_model_path)
    return ort.InferenceSession(str(path), sess_options=options,
                                providers=["CPUExecutionProvider"])


def ort_predict_timed(session, dataset, warmup=100):
    """Batch-1 inference over the whole dataset: predictions and per-image times (ms).

    Only ``session.run`` is timed; image preprocessing happens before the timer starts.
    """
    for i in range(warmup):
        x = dataset[i % len(dataset)][0].unsqueeze(0).numpy()
        session.run([OUTPUT_NAME], {INPUT_NAME: x})
    predictions, times = np.empty(len(dataset), dtype=np.int64), []
    for i in range(len(dataset)):
        x = dataset[i][0].unsqueeze(0).numpy()
        start = time.perf_counter()
        logits = session.run([OUTPUT_NAME], {INPUT_NAME: x})[0]
        times.append((time.perf_counter() - start) * 1000.0)
        predictions[i] = int(logits.argmax(1)[0])
    return predictions, times


# --------------------------------------------------------------------------
# Static int8 post-training quantization
# --------------------------------------------------------------------------
class ImageCalibrationReader:
    """Feeds the calibration images to ONNX Runtime one at a time (batch 1)."""

    def __init__(self, dataset, indices):
        self.dataset, self.indices = dataset, list(indices)
        self._position = 0

    def get_next(self):
        if self._position >= len(self.indices):
            return None
        x = self.dataset[self.indices[self._position]][0].unsqueeze(0).numpy()
        self._position += 1
        return {INPUT_NAME: x}

    def rewind(self):
        self._position = 0


def quantize_int8(fp32_path, preprocessed_path, int8_path, reader, activation_type="QUInt8",
                  reuse_preprocessed=False):
    """Static PTQ: ORT pre-processing, then QDQ int8 (per-channel int8 weights, MinMax).

    ``activation_type="QUInt8"`` (uint8 activations, int8 weights, "U8S8") is the main
    setting: on x86 CPUs ONNX Runtime then fuses every Conv and residual Add into integer
    kernels. ``"QInt8"`` (S8S8) is kept as a supplementary comparison.
    """
    from onnxruntime.quantization import (CalibrationMethod, QuantFormat, QuantType,
                                          quant_pre_process, quantize_static)
    if not (reuse_preprocessed and Path(preprocessed_path).exists()):
        quant_pre_process(str(fp32_path), str(preprocessed_path))
    config = {"quant_format": "QDQ", "activation_type": activation_type, "weight_type": "QInt8",
              "per_channel": True, "calibrate_method": "MinMax", "reduce_range": False}
    quantize_static(str(preprocessed_path), str(int8_path), calibration_data_reader=reader,
                    quant_format=QuantFormat.QDQ, activation_type=getattr(QuantType, activation_type),
                    weight_type=QuantType.QInt8, per_channel=True, reduce_range=False,
                    calibrate_method=CalibrationMethod.MinMax)
    return config


def executed_op_counts(path) -> Counter:
    """Operators of the graph that ONNX Runtime actually executes on this CPU.

    The optimized graph is written to a temporary file only for inspection.
    """
    import tempfile
    import onnx
    with tempfile.TemporaryDirectory() as tmp:
        optimized = Path(tmp) / "optimized.onnx"
        ort_session(path, threads=1, optimized_model_path=optimized)
        return Counter(node.op_type for node in onnx.load(str(optimized)).graph.node)


def pin_to_cpus(cpus) -> None:
    """Pin this process to the given logical CPUs (Linux only)."""
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, set(cpus))
