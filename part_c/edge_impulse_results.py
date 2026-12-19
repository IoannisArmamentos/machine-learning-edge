"""Consistency checks and C7 memory margins for the recorded Edge Impulse results.

The values in results/part_c/edge_impulse_results.json were read from Edge Impulse Studio.
This script measures nothing: it only checks that the recorded numbers agree with each other
and with the dataset manifest, and computes the C7 memory utilisation from the recorded model
needs and the manufacturers' memory specifications below.

    python -m part_c.edge_impulse_results            # checks, then prints the C7 table
"""

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "part_c" / "edge_impulse_results.json"
MANIFEST = ROOT / "results" / "part_c" / "dataset_manifest.csv"
THRESHOLD = 0.7
TEST_PER_CLASS = 1000

# Device memory available to the model, in KB, from the manufacturers' pages (URLs in SUMMARY.md).
# None = not verified. Linux boards: system RAM of the smallest variant; storage is an SD card or
# eMMC of gigabytes, so flash is not a constraint there.
GB = 1024 * 1024  # KB per GB; KB = 1,024 bytes throughout (see SUMMARY.md, C7)
DEVICES = {
    # name in the latency table: (ram_kb, flash_kb, memory used)
    "Arduino Nano 33 BLE Sense": (256, 1024, "nRF52840: 256 KB RAM, 1 MB flash"),
    "Arduino Nicla Vision (M7)": (None, None, "STM32H747 internal SRAM/flash not stated in the fetched official sources"),
    "Arduino Nicla Vision (M4)": (None, None, "as M7; split between cores not documented"),
    "Arduino Portenta H7": (1024, 2048, "STM32H747XI internal: 1 MB RAM, 2 MB flash (plus 8 MB SDRAM, 16 MB QSPI)"),
    "Arduino UNO Q": (2 * GB, 16 * GB, "QRB2210 Linux side, smallest variant: 2 GB RAM, 16 GB eMMC"),
    "Arduino VENTUNO Q": (16 * GB, 64 * GB, "IQ8 Linux side: 16 GB LPDDR5 (shared CPU/GPU/NPU), 64 GB eMMC"),
    "Raspberry Pi 4": (1 * GB, None, "smallest variant 1 GB RAM; storage on microSD (size not fixed)"),
    "Raspberry Pi 5": (1 * GB, None, "smallest variant 1 GB RAM; storage on microSD (size not fixed)"),
    "Raspberry Pi RP2040": (264, 2048, "Pico: 264 kB SRAM, 2 MB on-board flash; not profiled"),
    "Raspberry Pi RP2350": (520, 4096, "Pico 2: 520 kB SRAM, 4 MB on-board flash; not profiled"),
}


def margin_verdict(need, capacity):
    """C7 rule, per resource: <=70% of capacity -> 30% margin; <=80% -> only 20%; else no fit."""
    use = need / capacity
    if use <= 0.70:
        return "fits (30% margin)"
    if use <= 0.80:
        return "fits only with 20% margin"
    return "does not fit"


def load(path=RESULTS):
    return json.loads(Path(path).read_text())


def check_test_results(test):
    """Counts and accuracies must follow from the confusion matrix (uncertain = not correct)."""
    for name in ("float32", "int8"):
        r = test[name]
        cm = r["confusion_matrix"]
        assert [sum(row) for row in cm] == [TEST_PER_CLASS] * 2, (name, "row totals")
        correct = cm[0][0] + cm[1][1]
        incorrect = cm[0][1] + cm[1][0]
        uncertain = cm[0][2] + cm[1][2]
        assert (correct, incorrect, uncertain) == (r["correct"], r["incorrect"], r["uncertain"]), name
        assert round(100 * correct / (2 * TEST_PER_CLASS), 2) == r["accuracy_percent"], name


def check_examples(examples, manifest=MANIFEST):
    """Each example is a real test image of the stated class and its outcome fits threshold 0.7."""
    with open(manifest, newline="") as f:
        labels = {Path(row["file"]).stem: row["label"]
                  for row in csv.DictReader(f) if row["category"] == "testing"}
    for e in examples:
        assert labels.get(e["sample"]) == e["true"], e["sample"]
        scores = {"airplane": e["airplane"], "automobile": e["automobile"]}
        assert abs(sum(scores.values()) - 1) < 0.011, e["sample"]
        predicted = max(scores, key=scores.get)
        if scores[predicted] < THRESHOLD:
            expected = "uncertain"
        else:
            expected = "correct" if predicted == e["true"] else "incorrect"
        assert expected == e["outcome"], e["sample"]


def c7_rows(data, devices=DEVICES):
    rows = []
    for device, (ram, flash, _) in devices.items():
        latency = data["device_latency_ms"].get(device)
        latency = latency if isinstance(latency, dict) else {}
        for model in ("float32", "int8"):
            need = data["validation"][model]
            row = {"device": device, "model": model, "latency_ms": latency.get(model)}
            if ram is None:
                row.update(ram_use=None, flash_use=None, verdict="memory not verified")
            else:
                ram_use = need["peak_ram_kb"] / ram
                flash_use = None if flash is None else need["flash_kb"] / flash
                verdicts = [margin_verdict(need["peak_ram_kb"], ram)]
                if flash is not None:
                    verdicts.append(margin_verdict(need["flash_kb"], flash))
                worst = max(verdicts, key=["fits (30% margin)", "fits only with 20% margin",
                                           "does not fit"].index)
                row.update(ram_use=ram_use, flash_use=flash_use, verdict=worst)
            rows.append(row)
    return rows


def pct(x):
    if x is None:
        return "n/a"
    return f"{100 * x:.2f}%" if x >= 0.0001 else "<0.01%"


def main():
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    data = load()
    check_test_results(data["test"])
    check_examples(data["int8_examples"])
    print("Recorded test results and examples are consistent.")
    for name in ("float32", "int8"):
        r = data["test"][name]
        print(f"  {name}: accuracy {r['accuracy_percent']}% of 2,000; "
              f"accuracy of confident predictions {100 * r['correct'] / (r['correct'] + r['incorrect']):.2f}%")
    print("\n| Device | Model | RAM use | Flash use | Verdict | Est. latency (ms) |")
    print("|---|---|---|---|---|---|")
    for r in c7_rows(data):
        lat = "not available" if r["latency_ms"] is None else r["latency_ms"]
        print(f"| {r['device']} | {r['model']} | {pct(r['ram_use'])} | {pct(r['flash_use'])} "
              f"| {r['verdict']} | {lat} |")


if __name__ == "__main__":
    main()
