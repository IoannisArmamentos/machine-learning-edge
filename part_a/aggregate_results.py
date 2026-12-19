"""Supplementary Part A tables, computed from the existing result files only.

Writes three CSV files to results/part_a/ (no training, no GPU):

* seed_aggregate.csv         test accuracy per seed, mean and sample standard
                             deviation (n - 1) for every protocol, stage and sparsity;
* selection_vs_last_epoch.csv the checkpoint chosen by each protocol vs the fixed
                             last-epoch checkpoint, from the per-epoch logs;
* model_sizes.csv            theoretical non-zero size vs measured serialized sizes.

    python -m part_a.aggregate_results
"""

import csv
import json
import statistics
from pathlib import Path

RESULTS = Path("results/part_a")
MODELS = Path("models/part_a")
PROTOCOLS = ["original", "validation"]
SEEDS = [0, 1, 2]
MB, MiB = 1_000_000, 1024 * 1024


def run_dir(protocol, seed):
    return protocol if seed == 0 else f"seeds/{protocol}_seed{seed}"


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def load(protocol, seed):
    folder = RESULTS / run_dir(protocol, seed)
    with open(folder / "dense.json") as f:
        dense = json.load(f)
    return dense, read_csv(folder / "pruning_results.csv"), read_csv(folder / "epochs.csv")


def seed_aggregate():
    rows = []
    for protocol in PROTOCOLS:
        runs = {seed: load(protocol, seed) for seed in SEEDS}
        entries = [("dense", 0.0, [runs[s][0]["test_acc"] for s in SEEDS])]
        for i, result in enumerate(runs[0][1]):
            sparsity = float(result["sparsity_target"])
            for stage in ["pruned", "finetuned"]:
                values = [float(runs[s][1][i][f"{stage}_test_acc"]) for s in SEEDS]
                entries.append((stage, sparsity, values))
        for stage, sparsity, values in entries:
            rows.append({
                "protocol": protocol, "stage": stage, "sparsity_target": sparsity,
                "n_seeds": len(values),
                **{f"test_acc_seed{s}": round(v, 6) for s, v in zip(SEEDS, values)},
                "test_acc_mean": round(statistics.mean(values), 6),
                "test_acc_sample_std": round(statistics.stdev(values), 6),
            })
    write_csv(RESULTS / "seed_aggregate.csv", rows)


def selection_vs_last_epoch():
    """Compare the selected checkpoint with the last-epoch checkpoint.

    original:   the log has the test accuracy of every epoch, so the last-epoch
                test accuracy is known even when another epoch was selected.
    validation: the log has validation accuracy only (the test set is evaluated
                for the selected checkpoint alone), so the last-epoch test
                accuracy is known only when the last epoch was selected.
    """
    rows = []
    for protocol in PROTOCOLS:
        metric = "test_acc" if protocol == "original" else "val_acc"
        for seed in SEEDS:
            dense, results, epochs = load(protocol, seed)
            selected_test = {0.0: dense["test_acc"]}
            selected_test.update({float(r["sparsity_target"]): float(r["finetuned_test_acc"])
                                  for r in results})
            groups = {}
            for e in epochs:
                groups.setdefault((e["stage"], float(e["sparsity"])), []).append(e)
            for (stage, sparsity), log in groups.items():
                accs = [float(e[metric]) for e in log]
                # first epoch reaching the maximum = strict ">" in the training loop
                sel = accs.index(max(accs))
                last = len(accs) - 1
                last_test = accs[last] if protocol == "original" else (
                    selected_test[sparsity] if sel == last else None)
                rows.append({
                    "protocol": protocol, "seed": seed, "stage": stage,
                    "sparsity_target": sparsity, "selection_metric": metric,
                    "selected_epoch": sel + 1, "last_epoch": last + 1,
                    "selected_is_last": sel == last,
                    "selected_epoch_selection_acc": round(accs[sel], 4),
                    "last_epoch_selection_acc": round(accs[last], 4),
                    "selected_test_acc": round(selected_test[sparsity], 4),
                    "last_epoch_test_acc": "" if last_test is None else round(last_test, 4),
                    "selected_minus_last_test_acc": "" if last_test is None
                    else round(selected_test[sparsity] - last_test, 4),
                })
    write_csv(RESULTS / "selection_vs_last_epoch.csv", rows)


def model_sizes():
    """Sizes for the seed-0 corrected-protocol models (identical in every run)."""
    dense, results, _ = load("validation", 0)
    rows = []

    def file_bytes(name):
        path = MODELS / "validation" / name
        return path.stat().st_size if path.exists() else ""

    def row(sparsity, nonzero, theoretical_bits, csr_bytes, checkpoint):
        return {
            "sparsity_target": sparsity,
            "params_total": dense["params_total"],
            "params_nonzero": nonzero,
            "theoretical_nonzero_MB": round(theoretical_bits / 8 / MB, 6),
            "theoretical_nonzero_MiB": round(theoretical_bits / 8 / MiB, 6),
            "serialized_dense_state_dict_MB": round(dense["serialized_dense_bytes"] / MB, 6),
            "serialized_sparse_csr_MB": "" if csr_bytes == "" else round(csr_bytes / MB, 6),
            "checkpoint_file_on_disk_MB": "" if checkpoint == "" else round(checkpoint / MB, 6),
        }

    rows.append(row(0.0, dense["params_nonzero"], dense["params_nonzero"] * 32, "",
                    file_bytes("dense.pt")))
    for r in results:
        sparsity = float(r["sparsity_target"])
        nonzero = int(r["finetuned_nonzero_params"])
        rows.append(row(sparsity, nonzero, nonzero * 32, int(r["serialized_csr_bytes"]),
                        file_bytes(f"sparsity_{sparsity:.2f}.pt")))
    write_csv(RESULTS / "model_sizes.csv", rows)


def main():
    seed_aggregate()
    selection_vs_last_epoch()
    model_sizes()


if __name__ == "__main__":
    main()
