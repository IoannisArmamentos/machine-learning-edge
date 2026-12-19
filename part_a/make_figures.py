"""Build the Part A figures, the combined CSV and Markdown tables from the results.

    python -m part_a.make_figures
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path("results/part_a")
FIGURES = RESULTS / "figures"
PROTOCOLS = {"original": "Original protocol (selection on test)",
             "validation": "Corrected protocol (selection on validation)"}

# Validated default categorical slots 1-2 plus neutral inks (light surface).
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK_2, "axes.labelcolor": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "legend.frameon": False, "figure.dpi": 150,
})


def read_csv(path):
    with open(path) as f:
        return [{k: _num(v) for k, v in row.items()} for row in csv.DictReader(f)]


def _num(value):
    if value in ("", "None"):
        return None
    if value in ("True", "False"):
        return value == "True"
    try:
        return float(value)
    except ValueError:
        return value


SEEDS = [0, 1, 2]


def load_seeds():
    """Fine-tuned/dense test accuracy per seed; seed 0 is the main run."""
    seeds = {}
    for protocol in PROTOCOLS:
        for seed in SEEDS:
            folder = RESULTS / (protocol if seed == 0 else f"seeds/{protocol}_seed{seed}")
            if not (folder / "pruning_results.csv").exists():
                return None
            with open(folder / "dense.json") as f:
                dense = json.load(f)
            seeds[(protocol, seed)] = {"dense": dense,
                                       "rows": read_csv(folder / "pruning_results.csv")}
    return seeds


def load():
    data = {}
    for protocol in PROTOCOLS:
        folder = RESULTS / protocol
        with open(folder / "dense.json") as f:
            dense = json.load(f)
        data[protocol] = {"dense": dense,
                          "rows": read_csv(folder / "pruning_results.csv"),
                          "layers": read_csv(folder / "layer_sparsity.csv")}
    return data


def end_label(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=9, color=INK)
    ax.plot([x], [y], "o", color=color, markersize=6, markeredgecolor="white",
            markeredgewidth=1.5, zorder=4)


def accuracy_figure(data):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (protocol, title) in zip(axes, PROTOCOLS.items()):
        rows = data[protocol]["rows"]
        xs = list(range(len(rows)))
        labels = [f"{r['sparsity_target']:.2f}" for r in rows]
        dense_acc = data[protocol]["dense"]["test_acc"]
        ax.axhline(dense_acc, color=INK_2, linestyle="--", linewidth=1.2)
        ax.text(3.5, dense_acc - 7, f"dense model: {dense_acc:.2f}%", color=INK_2,
                fontsize=9, ha="center")
        ax.plot(xs, [r["pruned_test_acc"] for r in rows], "-o", color=BLUE,
                linewidth=2, markersize=6, label="pruned (no fine-tuning)")
        ax.plot(xs, [r["finetuned_test_acc"] for r in rows], "-o", color=ORANGE,
                linewidth=2, markersize=6, label="pruned + fine-tuned")
        ax.set_xticks(xs, labels)
        ax.set_xlabel("target sparsity (fraction of conv/fc weights set to zero)")
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_ylim(0, 102)
    axes[0].set_ylabel("test accuracy (%)")
    axes[0].legend(loc="lower left")
    fig.suptitle("MNIST CNN: test accuracy vs sparsity", color=INK)
    fig.tight_layout()
    fig.savefig(FIGURES / "accuracy_vs_sparsity.png")
    plt.close(fig)


def finetuned_zoom_figure(data, seeds):
    """Fine-tuned test accuracy for sparsity 0.50-0.95 (0.99 is off this scale)."""
    fig, ax = plt.subplots(figsize=(8, 4.4))
    n = 6  # 0.50 ... 0.95
    labels = [f"{r['sparsity_target']:.2f}" for r in data["original"]["rows"][:n]]
    for offset, (protocol, color, name) in zip([-0.06, 0.06], [("original", BLUE, "original"),
                                                              ("validation", ORANGE, "corrected")]):
        xs = [i + offset for i in range(n)]
        if seeds:
            runs = [[seeds[(protocol, s)]["rows"][i]["finetuned_test_acc"] for s in SEEDS]
                    for i in range(n)]
            means = [sum(r) / len(r) for r in runs]
            lower = [m - min(r) for m, r in zip(means, runs)]
            upper = [max(r) - m for m, r in zip(means, runs)]
            ax.errorbar(xs, means, yerr=[lower, upper], fmt="-o", color=color, linewidth=2,
                        markersize=6, capsize=3, label=f"{name}: fine-tuned, mean (min-max) of 3 seeds")
            dense = sum(seeds[(protocol, s)]["dense"]["test_acc"] for s in SEEDS) / len(SEEDS)
            dense_label = f"{name}: dense, mean of 3 seeds ({dense:.2f}%)"
        else:
            ax.plot(xs, [r["finetuned_test_acc"] for r in data[protocol]["rows"][:n]], "-o",
                    color=color, linewidth=2, markersize=6, label=f"{name}: fine-tuned")
            dense = data[protocol]["dense"]["test_acc"]
            dense_label = f"{name}: dense ({dense:.2f}%)"
        ax.axhline(dense, color=color, linestyle=":", linewidth=1.2, label=dense_label)
    ax.set_xticks(range(n), labels)
    ax.set_xlabel("target sparsity (0.99 omitted: see accuracy_vs_sparsity.png)")
    ax.set_ylabel("test accuracy (%)")
    ax.set_title("Fine-tuned test accuracy, sparsity 0.50-0.95", color=INK, fontsize=10)
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "finetuned_accuracy_zoom.png")
    plt.close(fig)


def size_figure(data):
    rows = data["validation"]["rows"]  # sizes are identical in both protocols
    dense = data["validation"]["dense"]
    xs = list(range(len(rows)))
    fig, ax = plt.subplots(figsize=(8, 4.4))
    theoretical = [r["finetuned_size_MB"] for r in rows]
    csr = [r["serialized_csr_bytes"] / 1e6 for r in rows]
    ax.axhline(dense["theoretical_dense_MB"], color=INK_2, linestyle="--", linewidth=1.2)
    ax.text(len(rows) - 1, dense["theoretical_dense_MB"] * 1.12,
            f"dense: {dense['theoretical_dense_MB']:.2f} MB theoretical, "
            f"{dense['serialized_dense_bytes'] / 1e6:.2f} MB serialized",
            color=INK_2, fontsize=9, ha="right")
    ax.plot(xs, theoretical, "-o", color=BLUE, linewidth=2, markersize=6,
            label="theoretical: non-zero params x 32 bit")
    ax.plot(xs, csr, "-o", color=ORANGE, linewidth=2, markersize=6,
            label="serialized sparse CSR (torch.save, int64 indices)")
    end_label(ax, xs[-1], theoretical[-1], f"{theoretical[-1]:.3f} MB", BLUE)
    end_label(ax, xs[-1], csr[-1], f"{csr[-1]:.3f} MB", ORANGE)
    ax.set_yscale("log")
    ax.set_xticks(xs, [f"{r['sparsity_target']:.2f}" for r in rows])
    ax.set_xlim(-0.3, len(rows) - 0.2)
    ax.set_xlabel("target sparsity")
    ax.set_ylabel("model size (MB = 10^6 bytes, log scale)")
    ax.set_title("Model size vs sparsity", color=INK, fontsize=10)
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "model_size_vs_sparsity.png")
    plt.close(fig)


def fmt(value, digits=2):
    return "-" if value is None else f"{value:.{digits}f}"


def tables(data):
    lines = ["# Part A tables (generated by part_a/make_figures.py)", ""]
    for protocol, title in PROTOCOLS.items():
        d, rows = data[protocol]["dense"], data[protocol]["rows"]
        lines += [f"## {title}", "",
                  f"Dense: selected epoch {d['selected_epoch']}, test accuracy "
                  f"{d['test_acc']:.2f}%"
                  + (f", validation accuracy {d['val_acc']:.2f}%" if "val_acc" in d else "")
                  + f", {d['theoretical_dense_MB']:.3f} MB / {d['theoretical_dense_MiB']:.3f} MiB "
                  f"(serialized state_dict {d['serialized_dense_bytes'] / 1e6:.3f} MB)", "",
                  "| Sparsity | Actual (conv/fc) | Pruned acc. (%) | Pruned size MB / MiB | "
                  "Fine-tuned acc. (%) | Fine-tuned size MB / MiB | FT epoch | Zeros kept |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            lines.append(
                f"| {r['sparsity_target']:.2f} | {r['sparsity_actual_prunable']:.4f} | "
                f"{fmt(r['pruned_test_acc'])} | {fmt(r['pruned_size_MB'], 3)} / {fmt(r['pruned_size_MiB'], 3)} | "
                f"{fmt(r['finetuned_test_acc'])} | {fmt(r['finetuned_size_MB'], 3)} / {fmt(r['finetuned_size_MiB'], 3)} | "
                f"{int(r['finetune_selected_epoch'])} | {r['zeros_kept_during_finetune']} |")
        lines.append("")

    lines += ["## Sizes (identical in both protocols)", "",
              "| Sparsity | Non-zero params | Theoretical MB | Theoretical MiB | Ratio | "
              "Serialized dense MB | Serialized CSR MB |", "|---|---|---|---|---|---|---|"]
    for r in data["validation"]["rows"]:
        lines.append(f"| {r['sparsity_target']:.2f} | {int(r['finetuned_nonzero_params']):,} | "
                     f"{r['finetuned_size_MB']:.3f} | {r['finetuned_size_MiB']:.3f} | "
                     f"{r['compression_ratio']:.1f}x | {r['serialized_dense_bytes'] / 1e6:.3f} | "
                     f"{r['serialized_csr_bytes'] / 1e6:.3f} |")
    lines.append("")

    lines += ["## Non-zero weights kept per layer after pruning (validation protocol)", "",
              "| Sparsity | conv1 (288) | conv2 (18,432) | fc1 (1,179,648) | fc2 (1,280) |",
              "|---|---|---|---|---|"]
    by_sparsity = {}
    for r in data["validation"]["layers"]:
        if r["stage"] == "finetuned" and r["pruned"]:
            by_sparsity.setdefault(r["sparsity_target"], {})[r["layer"]] = int(r["nonzero"])
    for s, layers in by_sparsity.items():
        lines.append(f"| {s:.2f} | {layers['conv1.weight']} | {layers['conv2.weight']:,} | "
                     f"{layers['fc1.weight']:,} | {layers['fc2.weight']} |")
    lines.append("")
    (RESULTS / "tables.md").write_text("\n".join(lines))


def seed_table(seeds):
    lines = ["", "## Seed robustness: test accuracy (%) for training seeds 0, 1, 2", "",
             "Seed 0 is the main run. The validation split is the same for every seed.", "",
             "| Protocol | Model | Seed 0 | Seed 1 | Seed 2 | Mean | Std |", "|---|---|---|---|---|---|---|"]

    def stats(values):
        mean = sum(values) / len(values)
        std = (sum((v - mean) ** 2 for v in values) / (len(values) - 1)) ** 0.5
        return mean, std

    for protocol, name in [("original", "original"), ("validation", "corrected")]:
        values = [seeds[(protocol, s)]["dense"]["test_acc"] for s in SEEDS]
        mean, std = stats(values)
        lines.append(f"| {name} | dense | " + " | ".join(f"{v:.2f}" for v in values)
                     + f" | {mean:.2f} | {std:.2f} |")
        for stage in ["pruned", "finetuned"]:
            for i, row in enumerate(seeds[(protocol, 0)]["rows"]):
                values = [seeds[(protocol, s)]["rows"][i][f"{stage}_test_acc"] for s in SEEDS]
                mean, std = stats(values)
                label = "pruned" if stage == "pruned" else "pruned + fine-tuned"
                lines.append(f"| {name} | {label} {row['sparsity_target']:.2f} | "
                             + " | ".join(f"{v:.2f}" for v in values) + f" | {mean:.2f} | {std:.2f} |")
    with open(RESULTS / "tables.md", "a") as f:
        f.write("\n".join(lines) + "\n")


def comparison_csv(data):
    rows = data["original"]["rows"] + data["validation"]["rows"]
    with open(RESULTS / "comparison.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    data = load()
    seeds = load_seeds()
    accuracy_figure(data)
    finetuned_zoom_figure(data, seeds)
    size_figure(data)
    tables(data)
    if seeds:
        seed_table(seeds)
    comparison_csv(data)
    print(f"wrote figures to {FIGURES}, tables.md and comparison.csv to {RESULTS}")


if __name__ == "__main__":
    main()
