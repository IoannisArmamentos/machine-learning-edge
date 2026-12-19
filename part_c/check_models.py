"""Check the Part B ONNX models before using them in Edge Impulse (Part C, C10).

    python -m part_c.check_models

Read-only: nothing in models/part_b/ is modified. For every file listed in
results/part_b/model_files.json the script checks that it exists and that its size and SHA-256
match the recorded values. For the three ONNX models (float32, int8 U8S8, int8 S8S8) it also
reports opsets, operator types and the input/output interface, and runs each model with ONNX
Runtime on CIFAR-10 test images, comparing the predictions with those recorded in Part B
(results/part_b/predictions.csv).

Writes results/part_c/part_b_model_check.json.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from part_b import ptq_lib as pb

ONNX_KEYS = {"onnx_float32": "onnx_float32", "onnx_int8_u8s8": "onnx_int8",
             "onnx_int8_s8s8": "onnx_int8_s8s8"}   # model_files.json key -> predictions.csv column


def check_files(manifest):
    results = []
    for entry in manifest["files"]:
        path = Path(entry["file"])
        exists = path.exists()
        result = {"key": entry["key"], "file": str(path), "exists": exists}
        if exists:
            result.update(bytes=path.stat().st_size, bytes_match=path.stat().st_size == entry["bytes"],
                          sha256_match=pb.sha256_file(path) == entry["sha256"])
        results.append(result)
    return results


def check_predictions(path, column, test_set, recorded, num_images):
    """Same predicted class as recorded in Part B, for the first ``num_images`` test images."""
    session = pb.ort_session(path, threads=1)   # Part B predictions were recorded with 1 thread
    same = 0
    for i in range(num_images):
        x, _ = test_set[i]
        logits = session.run(None, {pb.INPUT_NAME: x.unsqueeze(0).numpy()})[0]
        same += int(np.argmax(logits)) == recorded[i][column]
    return same


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--images", type=int, default=1000, help="test images to re-run per model")
    parser.add_argument("--out", type=Path, default=Path("results/part_c/part_b_model_check.json"))
    args = parser.parse_args()

    manifest = json.loads(Path("results/part_b/model_files.json").read_text())
    files = check_files(manifest)
    for f in files:
        status = "OK" if f["exists"] and f["bytes_match"] and f["sha256_match"] else "MISMATCH"
        print(f"{status:8s} {f['file']}")
    assert all(f["exists"] and f["bytes_match"] and f["sha256_match"] for f in files), "model files changed"

    with open("results/part_b/predictions.csv", newline="") as f:
        recorded = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(f)]
    _, test_set = pb.load_cifar10("data")

    models = {}
    for entry in manifest["files"]:
        if entry["key"] not in ONNX_KEYS:
            continue
        summary = pb.onnx_summary(entry["file"])
        same = check_predictions(entry["file"], ONNX_KEYS[entry["key"]], test_set, recorded, args.images)
        models[entry["key"]] = {
            "file": entry["file"], "opsets": summary["opsets"], "ir_version": summary["ir_version"],
            "op_types": summary["op_types"], "external_data": summary["uses_external_data"],
            **pb.onnx_io(entry["file"]),
            "same_prediction_as_part_b": f"{same}/{args.images}",
        }
        print(f"{entry['key']:15s} opset {summary['opsets']['ai.onnx']}, IR {summary['ir_version']}, "
              f"same prediction as Part B for {same}/{args.images} test images")
        assert same == args.images

    report = {"files": files, "onnx_models": models, "preprocessing": manifest["preprocessing"]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
