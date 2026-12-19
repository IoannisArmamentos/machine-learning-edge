"""Run the Part A pruning experiments for one protocol.

    python -m part_a.run_experiments --protocol original
    python -m part_a.run_experiments --protocol validation
    python -m part_a.run_experiments --protocol original --smoke --out /tmp/smoke

Protocols
---------
original    The instructor's protocol: train on all 60,000 training images and
            keep the epoch with the best *test* accuracy (dense training and
            every fine-tuning run).
validation  Corrected protocol: train on 54,000 images, select the epoch with
            the best accuracy on 6,000 held-out training images, and evaluate
            the test set only for the selected checkpoints.

Hyperparameters are those of the original code in both protocols.
"""

import argparse
import copy
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")  # RX 9070 XT, not the iGPU

import torch  # noqa: E402  (must follow the device selection above)
import torch.nn.functional as F  # noqa: E402
from torch.optim import SGD, Adadelta  # noqa: E402
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR  # noqa: E402

from part_a import pruning_lib as pl  # noqa: E402

SPARSITIES = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]
CONFIG = {
    "seed": 0,
    "split_seed": 0,
    "val_size": 6000,
    "dense": {"epochs": 5, "optimizer": "Adadelta", "lr": 1.0,
              "scheduler": "StepLR(step_size=1, gamma=0.7)", "batch_size": 256,
              "loss": "nll_loss"},
    "finetune": {"epochs": 2, "optimizer": "SGD", "lr": 0.1, "momentum": 0.9,
                 "weight_decay": 1e-4, "scheduler": "CosineAnnealingLR(T_max=2)",
                 "batch_size": 256, "loss": "nll_loss"},
    "eval_batch_size": 1000,
    "sparsities": SPARSITIES,
}


def log(msg, handle):
    print(msg, flush=True)
    handle.write(msg + "\n")
    handle.flush()


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def environment_info(device):
    info = {"python": sys.version.split()[0], "torch": torch.__version__,
            "hip": torch.version.hip, "platform": platform.platform(),
            "device": str(device),
            "HIP_VISIBLE_DEVICES": os.environ.get("HIP_VISIBLE_DEVICES")}
    if device.type == "cuda":
        info["gpu_name"] = torch.cuda.get_device_name(device)
        info["gpu_arch"] = torch.cuda.get_device_properties(device).gcnArchName
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", choices=["original", "validation"], required=True)
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default=None, help="results folder")
    parser.add_argument("--models", default="models/part_a", help="checkpoint folder")
    parser.add_argument("--seed", type=int, default=0,
                        help="training seed (the validation split always uses split_seed=0)")
    parser.add_argument("--smoke", action="store_true",
                        help="tiny run: 1,000 images per split, 1 epoch, 2 sparsities")
    args = parser.parse_args()

    cfg = copy.deepcopy(CONFIG)
    cfg["protocol"] = args.protocol
    cfg["seed"] = args.seed
    cfg["smoke"] = args.smoke
    if args.smoke:
        cfg["dense"]["epochs"] = cfg["finetune"]["epochs"] = 1
        cfg["sparsities"] = [0.5, 0.99]
        cfg["subset"] = 1000

    run_name = args.protocol if args.seed == 0 else f"seeds/{args.protocol}_seed{args.seed}"
    out = Path(args.out or f"results/part_a/{run_name}")
    ckpt_dir = Path(args.models) / run_name
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(out / "run.log", "w")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg["determinism"] = pl.make_deterministic()
    cfg["environment"] = environment_info(device)
    log(f"protocol={args.protocol} seed={args.seed} device={cfg['environment'].get('gpu_name', 'cpu')}",
        log_file)
    if device.type != "cuda":
        log("WARNING: no GPU found, running on the CPU", log_file)

    pl.seed_everything(cfg["seed"])
    loaders, indices = pl.build_loaders(args.data, args.protocol, cfg["val_size"],
                                        cfg["split_seed"], cfg.get("subset"))
    select_split = "test" if args.protocol == "original" else "val"
    cfg["split_sizes"] = {k: (len(v) if v is not None else 0) for k, v in indices.items()}
    cfg["selection_split"] = select_split
    if indices["val"] is not None:
        with open(out / "val_indices.json", "w") as f:
            json.dump(indices["val"], f)
    log(f"split sizes: {cfg['split_sizes']}; checkpoint selection on '{select_split}'",
        log_file)

    def measure(model):
        """Accuracy on the selection split and on the test split."""
        accs = {"test": pl.evaluate(model, loaders["test"], device)}
        if "val" in loaders:
            accs["val"] = pl.evaluate(model, loaders["val"], device)
        return accs

    # ---------------------------------------------------------------- dense
    start = time.time()
    model = pl.Net().to(device)
    optimizer = Adadelta(model.parameters(), lr=cfg["dense"]["lr"])
    scheduler = StepLR(optimizer, step_size=1, gamma=0.7)
    epoch_rows, best_acc, best_state, best_epoch = [], 0.0, None, None
    for epoch in range(1, cfg["dense"]["epochs"] + 1):
        lr = optimizer.param_groups[0]["lr"]
        loss = pl.train(model, loaders["train"], F.nll_loss, optimizer, scheduler, device)
        acc = pl.evaluate(model, loaders[select_split], device)
        if acc > best_acc:
            best_acc, best_state, best_epoch = acc, copy.deepcopy(model.state_dict()), epoch
        epoch_rows.append({"stage": "dense", "sparsity": 0.0, "epoch": epoch, "lr": lr,
                           "train_loss": loss, f"{select_split}_acc": acc,
                           "best_so_far": best_acc})
        log(f"dense epoch {epoch}: lr={lr:.4f} loss={loss:.4f} "
            f"{select_split}_acc={acc:.2f}% best={best_acc:.2f}%", log_file)

    model.load_state_dict(best_state)
    dense_acc = measure(model)
    dense = {"selected_epoch": best_epoch, "selection_split": select_split,
             "selection_acc": best_acc, **{f"{k}_acc": v for k, v in dense_acc.items()},
             **pl.size_report(model), "train_seconds": time.time() - start}
    torch.save(best_state, ckpt_dir / "dense.pt")
    dense["checkpoint_file_bytes"] = (ckpt_dir / "dense.pt").stat().st_size
    with open(out / "dense.json", "w") as f:
        json.dump(dense, f, indent=2)
    log(f"dense: selected epoch {best_epoch}, test_acc={dense['test_acc']:.2f}%, "
        f"{dense['theoretical_dense_MB']:.3f} MB / {dense['theoretical_dense_MiB']:.3f} MiB",
        log_file)

    # -------------------------------------------------------------- pruning
    results, layer_rows = [], []
    for sparsity in cfg["sparsities"]:
        pl.seed_everything(cfg["seed"])  # identical data order for every sparsity
        model.load_state_dict(best_state)
        pruner = pl.FineGrainedPruner(model, sparsity)
        pruner.apply(model)

        pruned_acc = measure(model)
        pruned_size = pl.size_report(model, pruner.masks)
        for row in pl.layer_sparsity(model):
            layer_rows.append({"sparsity_target": sparsity, "stage": "pruned", **row})

        optimizer = SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
        scheduler = CosineAnnealingLR(optimizer, cfg["finetune"]["epochs"])
        best_ft, best_ft_state, best_ft_epoch = 0.0, None, None
        zeros_kept_every_epoch = True
        for epoch in range(1, cfg["finetune"]["epochs"] + 1):
            lr = optimizer.param_groups[0]["lr"]
            loss = pl.train(model, loaders["train"], F.nll_loss, optimizer, scheduler,
                            device, callbacks=[lambda: pruner.apply(model)])
            zeros_ok = pl.pruned_weights_are_zero(model, pruner.masks)
            zeros_kept_every_epoch &= zeros_ok
            acc = pl.evaluate(model, loaders[select_split], device)
            if acc > best_ft:
                best_ft, best_ft_state, best_ft_epoch = acc, copy.deepcopy(model.state_dict()), epoch
            epoch_rows.append({"stage": "finetune", "sparsity": sparsity, "epoch": epoch,
                               "lr": lr, "train_loss": loss, f"{select_split}_acc": acc,
                               "best_so_far": best_ft})
            log(f"s={sparsity:.2f} ft epoch {epoch}: loss={loss:.4f} "
                f"{select_split}_acc={acc:.2f}% zeros_kept={zeros_ok}", log_file)

        model.load_state_dict(best_ft_state)
        ft_acc = measure(model)
        ft_size = pl.size_report(model, pruner.masks)
        zeros_final = pl.pruned_weights_are_zero(model, pruner.masks)
        for row in pl.layer_sparsity(model):
            layer_rows.append({"sparsity_target": sparsity, "stage": "finetuned", **row})
        torch.save(best_ft_state, ckpt_dir / f"sparsity_{sparsity:.2f}.pt")

        row = {
            "protocol": args.protocol,
            "sparsity_target": sparsity,
            "sparsity_actual_prunable": pl.model_sparsity(model, prunable_only=True),
            "sparsity_actual_all_params": pl.model_sparsity(model, prunable_only=False),
            "dense_test_acc": dense["test_acc"],
            "pruned_test_acc": pruned_acc["test"],
            "pruned_val_acc": pruned_acc.get("val"),
            "finetuned_test_acc": ft_acc["test"],
            "finetuned_val_acc": ft_acc.get("val"),
            "finetune_selected_epoch": best_ft_epoch,
            "pruned_nonzero_params": pruned_size["params_nonzero"],
            "pruned_size_MB": pruned_size["theoretical_nonzero_MB"],
            "pruned_size_MiB": pruned_size["theoretical_nonzero_MiB"],
            "finetuned_nonzero_params": ft_size["params_nonzero"],
            "finetuned_size_MB": ft_size["theoretical_nonzero_MB"],
            "finetuned_size_MiB": ft_size["theoretical_nonzero_MiB"],
            "compression_ratio": ft_size["compression_ratio"],
            "serialized_dense_bytes": ft_size["serialized_dense_bytes"],
            "serialized_csr_bytes": ft_size["serialized_csr_bytes"],
            "zeros_kept_during_finetune": zeros_kept_every_epoch and zeros_final,
        }
        results.append(row)
        log(f"s={sparsity:.2f}: pruned test={pruned_acc['test']:.2f}% -> "
            f"fine-tuned test={ft_acc['test']:.2f}% (epoch {best_ft_epoch}), "
            f"actual sparsity={row['sparsity_actual_prunable']:.4f}, "
            f"size={row['finetuned_size_MB']:.4f} MB, zeros kept={row['zeros_kept_during_finetune']}",
            log_file)

    write_csv(out / "epochs.csv", epoch_rows)
    write_csv(out / "pruning_results.csv", results)
    write_csv(out / "layer_sparsity.csv", layer_rows)
    cfg["total_seconds"] = time.time() - start
    with open(out / "config.json", "w") as f:
        json.dump(cfg, f, indent=2)
    log(f"done in {cfg['total_seconds']:.0f} s; results in {out}", log_file)
    log_file.close()


if __name__ == "__main__":
    main()
