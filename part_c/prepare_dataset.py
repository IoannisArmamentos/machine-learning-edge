r"""Export the CIFAR-10 airplane and automobile images for Edge Impulse (Part C, C1-C2).

    python -m part_c.prepare_dataset            # export, verify, write manifest
    python -m part_c.prepare_dataset --verify   # only re-verify an existing export

Source: the original CIFAR-10 python batches in data/cifar-10-batches-py (the same files used
in Part B; their MD5 checksums are checked by torchvision). Every selected image is written
unchanged as a lossless 32x32 RGB PNG; nothing is resized, cropped or re-encoded lossily.

Output (not tracked by Git, under data/), one folder per Edge Impulse upload:
    data/part_c/edge_impulse/training/   5,000 airplane + 5,000 automobile PNGs + info.labels
    data/part_c/edge_impulse/testing/    1,000 airplane + 1,000 automobile PNGs + info.labels

File names are  <label>.<cifar10 split>_<original index>.png, e.g. airplane.train_00029.png.
Edge Impulse infers a label from the file name with the regex ^[a-zA-Z0-9\s-_]+ (the text
before the first dot here), so the label is correct even without info.labels, and the original
CIFAR-10 index stays visible in every sample name. Each folder also holds an info.labels file
(Edge Impulse dataset annotation format) that states the label and the category
(training/testing) of every file; the Studio uploader detects it automatically.

Tracked records (results/part_c/):
    dataset_manifest.csv   one row per image: file, split, label, original CIFAR-10 index,
                           SHA-256 of the raw pixels and of the PNG file
    dataset_summary.json   counts, class balance, source checksums, verification results
"""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision import datasets

CLASSES = ["airplane", "automobile"]          # CIFAR-10 labels 0 and 1
EXPECTED = {"training": 5000, "testing": 1000}  # images per class
SPLITS = {"training": ("train", True), "testing": ("test", False)}   # EI category -> CIFAR split


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_name(label: str, cifar_split: str, index: int) -> str:
    return f"{label}.{cifar_split}_{index:05d}.png"


def png_bytes(pixels: np.ndarray) -> bytes:
    """Lossless PNG of a 32x32x3 uint8 array (deterministic for a given Pillow version)."""
    buffer = io.BytesIO()
    Image.fromarray(pixels, mode="RGB").save(buffer, format="PNG", optimize=False, compress_level=9)
    return buffer.getvalue()


def load_split(root: Path, train: bool):
    """Original CIFAR-10 arrays; torchvision verifies the MD5 of every batch file."""
    dataset = datasets.CIFAR10(str(root), train=train, download=False)
    assert dataset._check_integrity(), "CIFAR-10 batch files failed the MD5 check"
    assert dataset.classes[:2] == CLASSES
    return dataset.data, np.asarray(dataset.targets)


def select(labels: np.ndarray):
    """Original indices of the two classes, in CIFAR-10 order."""
    return [(int(i), CLASSES[labels[i]]) for i in np.flatnonzero(np.isin(labels, [0, 1]))]


def export(root: Path, out: Path):
    rows = []
    for category, (cifar_split, train) in SPLITS.items():
        images, labels = load_split(root, train)
        folder = out / category
        folder.mkdir(parents=True, exist_ok=True)
        stale = {p.name for p in folder.glob("*.png")}
        for index, label in select(labels):
            name = file_name(label, cifar_split, index)
            data = png_bytes(images[index])
            (folder / name).write_bytes(data)
            stale.discard(name)
            rows.append({"file": f"{category}/{name}", "category": category, "label": label,
                         "label_index": CLASSES.index(label), "cifar10_split": cifar_split,
                         "cifar10_index": index, "width": 32, "height": 32,
                         "pixels_sha256": sha256(images[index].tobytes()), "png_sha256": sha256(data)})
        for name in stale:                      # files from an earlier, different export
            (folder / name).unlink()
    return rows


def write_info_labels(folder: Path, rows):
    """Edge Impulse dataset annotation format (info.labels): label and category per file."""
    files = [{"path": Path(r["file"]).name, "name": Path(r["file"]).stem, "category": r["category"],
              "label": {"type": "label", "label": r["label"]}}
             for r in rows if r["category"] == folder.name]
    with open(folder / "info.labels", "w") as f:
        json.dump({"version": 1, "files": files}, f, indent=2)
        f.write("\n")


def verify(root: Path, out: Path, rows):
    """Re-read every exported file and compare it with the original CIFAR-10 pixels."""
    checks = {}
    for category, (cifar_split, train) in SPLITS.items():
        images, labels = load_split(root, train)
        part = [r for r in rows if r["category"] == category]
        files = sorted(p.name for p in (out / category).glob("*") if p.name != "info.labels")
        counts = Counter(r["label"] for r in part)
        assert counts == {c: EXPECTED[category] for c in CLASSES}, counts
        assert files == sorted(Path(r["file"]).name for r in part), f"{category}: unexpected files"
        expected_indices = sorted(i for i, _ in select(labels))
        assert sorted(r["cifar10_index"] for r in part) == expected_indices
        for r in part:
            path = out / r["file"]
            data = path.read_bytes()
            assert sha256(data) == r["png_sha256"], path
            with Image.open(path) as image:
                assert image.format == "PNG" and image.mode == "RGB" and image.size == (32, 32), path
                pixels = np.asarray(image)
            assert np.array_equal(pixels, images[r["cifar10_index"]]), f"pixels differ: {path}"
            assert CLASSES[labels[r["cifar10_index"]]] == r["label"] == path.name.split(".")[0], path
        info = json.loads((out / category / "info.labels").read_text())
        assert {(e["path"], e["category"], e["label"]["label"]) for e in info["files"]} == \
            {(Path(r["file"]).name, category, r["label"]) for r in part}, f"{category}: info.labels"
        checks[category] = {"files": len(files), "per_class": dict(sorted(counts.items())),
                            "pixels_identical_to_cifar10": True, "labels_match_cifar10": True,
                            "all_png_rgb_32x32": True, "info_labels_consistent": True}
    # Exact pixel duplicates (within and across splits) are reported, not removed.
    by_pixels = Counter(r["pixels_sha256"] for r in rows)
    duplicated = {h for h, n in by_pixels.items() if n > 1}
    groups = [[r["file"] for r in rows if r["pixels_sha256"] == h] for h in sorted(duplicated)]
    checks["exact_pixel_duplicates"] = {
        "groups": groups,
        "train_test_overlap": sum(len({f.split("/")[0] for f in g}) > 1 for g in groups),
    }
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=Path("data"), help="folder with cifar-10-batches-py")
    parser.add_argument("--out", type=Path, default=Path("data/part_c/edge_impulse"))
    parser.add_argument("--records", type=Path, default=Path("results/part_c"))
    parser.add_argument("--verify", action="store_true", help="only verify an existing export")
    args = parser.parse_args()
    args.records.mkdir(parents=True, exist_ok=True)
    manifest = args.records / "dataset_manifest.csv"

    if args.verify:
        with open(manifest, newline="") as f:
            rows = [{**r, "label_index": int(r["label_index"]), "cifar10_index": int(r["cifar10_index"])}
                    for r in csv.DictReader(f)]
    else:
        rows = export(args.root, args.out)
        with open(manifest, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        for category in SPLITS:
            write_info_labels(args.out / category, rows)

    checks = verify(args.root, args.out, rows)
    summary = {
        "source": {
            "dataset": "CIFAR-10, python version (data/cifar-10-batches-py)",
            "archive": "cifar-10-python.tar.gz",
            "archive_md5_expected": datasets.CIFAR10.tgz_md5,
            "batch_md5": dict(datasets.CIFAR10.train_list + datasets.CIFAR10.test_list),
            "batch_md5_verified": True,
        },
        "classes": {label: i for i, label in enumerate(CLASSES)},
        "file_naming": "<label>.<cifar10 split>_<original index>.png; label = text before the first dot",
        "format": "PNG, RGB, 32x32, lossless; pixels identical to the CIFAR-10 arrays",
        "verification": checks,
        "manifest_sha256": sha256(manifest.read_bytes()),
        "info_labels_sha256": {c: sha256((args.out / c / "info.labels").read_bytes()) for c in SPLITS},
    }
    with open(args.records / "dataset_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    for category in SPLITS:
        print(f"{category:8s}: {checks[category]['files']:,} files {checks[category]['per_class']}")
    dup = checks["exact_pixel_duplicates"]
    print(f"exact pixel duplicate groups: {len(dup['groups'])} (across training/testing: {dup['train_test_overlap']})")
    print(f"manifest: {manifest} (sha256 {summary['manifest_sha256'][:16]}...)")
    print("verification passed: every PNG matches the original CIFAR-10 pixels and label")


if __name__ == "__main__":
    main()
