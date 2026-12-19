"""Prediction histograms of the 0.99-sparsity models on the MNIST test set.

Shows whether a model with chance-level accuracy predicts a single class.
Needs the checkpoints written by run_experiments.py.

    python -m part_a.inspect_predictions
"""

import json
import os
from pathlib import Path

os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")

import torch  # noqa: E402
from torchvision import datasets  # noqa: E402

from part_a import pruning_lib as pl  # noqa: E402

MODELS = Path("models/part_a")
RUNS = ["original", "validation", "seeds/original_seed1", "seeds/original_seed2",
        "seeds/validation_seed1", "seeds/validation_seed2"]


@torch.no_grad()
def histogram(model, images):
    model.eval()
    return torch.bincount(model(images).argmax(1), minlength=10)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test = datasets.MNIST("data", train=False, download=True, transform=pl.TRANSFORM)
    images = torch.stack([test[i][0] for i in range(len(test))]).to(device)
    labels = test.targets.to(device)
    out = {"test_class_counts": torch.bincount(labels).tolist(), "runs": {}}
    for run in RUNS:
        model = pl.Net().to(device)
        model.load_state_dict(torch.load(MODELS / run / "dense.pt", map_location=device))
        pl.FineGrainedPruner(model, 0.99)
        pruned = histogram(model, images)
        model.load_state_dict(torch.load(MODELS / run / "sparsity_0.99.pt", map_location=device))
        finetuned = histogram(model, images)
        accuracy = (model(images).argmax(1) == labels).float().mean().item() * 100
        out["runs"][run] = {"pruned_prediction_histogram": pruned.tolist(),
                            "finetuned_prediction_histogram": finetuned.tolist(),
                            "finetuned_test_acc": accuracy}
        print(f"{run:24s} pruned={pruned.tolist()} fine-tuned={finetuned.tolist()} "
              f"acc={accuracy:.2f}%")
    with open("results/part_a/predictions_sparsity_0.99.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
