"""Optional compatibility files for importing the Part B models into Edge Impulse (C10).

The original Part B models in models/part_b/ are the files to try first; they are never
modified. Use this script ONLY if Edge Impulse rejects them, and record the rejection
(error text + screenshot). Every output goes to a separate folder, models/part_c/byom/.

    # float32 model re-exported at a lower opset, from the same epoch-10 checkpoint (no training).
    # Needed only if the opset-13 file is rejected (the assignment suggests opset 11 or 12;
    # onnx.version_converter cannot convert this model: no Clip 13->12 adapter).
    python -m part_c.byom_alternatives --opset 12

    # representative features for letting Edge Impulse quantize the float32 model itself.
    # Needed only if the int8 QDQ files (U8S8/S8S8) cannot be imported.
    python -m part_c.byom_alternatives --representative 100

    # a few CIFAR-10 test images of all ten classes for "Check model behavior" and the phone test
    python -m part_c.byom_alternatives --samples 3

Every re-exported model is checked against the original opset-13 model on test images (largest
logit difference and identical predictions). Writes models/part_c/byom/alternatives.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from part_b import ptq_lib as pb

PART_B = Path("models/part_b")
CHECKPOINT = PART_B / "mobilenetv2_cifar10_epoch10.pt"
FP32_OPSET13 = PART_B / "mobilenetv2_cifar10_fp32_opset13.onnx"


def load_record(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def check_part_b_hashes():
    manifest = json.loads(Path("results/part_b/model_files.json").read_text())
    for entry in manifest["files"]:
        assert pb.sha256_file(entry["file"]) == entry["sha256"], f"changed: {entry['file']}"


def reexport(opset: int, out: Path, test_set, num_images: int) -> dict:
    """float32 ONNX at another opset from the unchanged Part B checkpoint."""
    model = pb.build_model(weights=None)
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu"))
    path = out / f"mobilenetv2_cifar10_fp32_opset{opset}.onnx"
    pb.export_onnx(model, path, opset=opset)
    summary = pb.onnx_summary(path)
    assert summary["opsets"]["ai.onnx"] == opset and not summary["uses_external_data"]
    reference, candidate = pb.ort_session(FP32_OPSET13), pb.ort_session(path)
    max_diff, same = 0.0, 0
    for i in range(num_images):
        x = test_set[i][0].unsqueeze(0).numpy()
        a = reference.run(None, {pb.INPUT_NAME: x})[0]
        b = candidate.run(None, {pb.INPUT_NAME: x})[0]
        max_diff = max(max_diff, float(np.abs(a - b).max()))
        same += int(a.argmax() == b.argmax())
    return {"file": str(path), "bytes": path.stat().st_size, "sha256": pb.sha256_file(path),
            "opsets": summary["opsets"], "ir_version": summary["ir_version"], **pb.onnx_io(path),
            "source": str(CHECKPOINT), "compared_with": str(FP32_OPSET13),
            "test_images": num_images, "max_abs_logit_difference": max_diff,
            "same_prediction": f"{same}/{num_images}"}


def representative(num: int, out: Path, test_set) -> dict:
    """First ``num`` Part B calibration images, preprocessed exactly as the model input."""
    indices = json.loads(Path("results/part_b/calibration_indices.json").read_text())["calibration_indices"][:num]
    features = np.stack([test_set[i][0].numpy() for i in indices]).astype(np.float32)
    path = out / f"representative_features_{num}.npy"
    np.save(path, features)
    return {"file": str(path), "bytes": path.stat().st_size, "sha256": pb.sha256_file(path),
            "shape": list(features.shape), "dtype": str(features.dtype),
            "content": "Part B calibration images (CIFAR-10 test indices below), resized to 224x224, "
                       "scaled to [0, 1] and ImageNet-normalized: the exact model input, NCHW",
            "cifar10_test_indices": indices}


def samples(per_class: int, out: Path) -> dict:
    """Original 32x32 test images of each class, taken from the non-calibration images."""
    from torchvision import datasets
    raw = datasets.CIFAR10("data", train=False, download=False)
    calibration = set(json.loads(Path("results/part_b/calibration_indices.json").read_text())["calibration_indices"])
    folder = out / "sample_images"
    folder.mkdir(parents=True, exist_ok=True)
    chosen = []
    for label, name in enumerate(pb.CLASSES):
        indices = [i for i, t in enumerate(raw.targets) if t == label and i not in calibration][:per_class]
        for i in indices:
            Image.fromarray(raw.data[i]).save(folder / f"{name}.test_{i:05d}.png")
            chosen.append({"file": f"{name}.test_{i:05d}.png", "label": name, "cifar10_test_index": i})
    return {"folder": str(folder), "images": chosen}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--opset", type=int, choices=[11, 12], action="append", default=[])
    parser.add_argument("--representative", type=int, metavar="N")
    parser.add_argument("--samples", type=int, metavar="PER_CLASS")
    parser.add_argument("--check-images", type=int, default=500)
    parser.add_argument("--out", type=Path, default=Path("models/part_c/byom"))
    args = parser.parse_args()
    out = args.out
    assert PART_B.resolve() not in (out.resolve(), *out.resolve().parents), "never write into models/part_b"
    out.mkdir(parents=True, exist_ok=True)

    check_part_b_hashes()
    _, test_set = pb.load_cifar10("data")
    record_path = out / "alternatives.json"
    record = load_record(record_path)
    for opset in args.opset:
        record[f"onnx_float32_opset{opset}"] = r = reexport(opset, out, test_set, args.check_images)
        print(f"opset {opset}: {r['file']} ({r['bytes']:,} bytes), max |logit diff| vs opset 13 "
              f"{r['max_abs_logit_difference']:.2e}, same prediction {r['same_prediction']}")
    if args.representative:
        record["representative_features"] = r = representative(args.representative, out, test_set)
        print(f"representative features: {r['file']} shape {r['shape']} ({r['bytes'] / 1e6:.1f} MB)")
    if args.samples:
        record["sample_images"] = r = samples(args.samples, out)
        print(f"sample images: {len(r['images'])} files in {r['folder']}")
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    check_part_b_hashes()
    print(f"Part B models unchanged; wrote {record_path}")


if __name__ == "__main__":
    main()
