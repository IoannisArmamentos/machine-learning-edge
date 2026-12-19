"""Model, training, pruning and size utilities for Part A.

The network, ``fine_grained_prune``, ``FineGrainedPruner`` and the size helpers are
copied from the instructor's ``original/demo_pruning.py`` without changing their
logic. The only deliberate changes are:

* ``train``/``evaluate`` take an explicit ``device`` instead of calling ``.cuda()``
  (so the unit tests can run on the CPU), ``train`` returns the mean training
  loss for logging, and the progress bars were removed.
* New helpers were added for the validation split, serialized sizes, per-layer
  sparsity statistics and the check that pruned weights stay zero.
"""

import io
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

MNIST_MEAN, MNIST_STD = 0.1307, 0.3081
BITS_PER_BYTE = 8
MB = 1_000_000          # decimal megabyte (SI), as written in the assignment
MiB = 1024 * 1024       # binary mebibyte, as used by the original code


# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every GPU


def make_deterministic() -> dict:
    """Ask PyTorch for deterministic kernels where they exist (ROCm/MIOpen)."""
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    return {"cudnn.benchmark": False, "cudnn.deterministic": True,
            "use_deterministic_algorithms": "True (warn_only)"}


# --------------------------------------------------------------------------
# Model (unchanged from the original)
# --------------------------------------------------------------------------
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        output = F.log_softmax(x, dim=1)
        return output


# --------------------------------------------------------------------------
# Training and evaluation (original logic, explicit device)
# --------------------------------------------------------------------------
def train(model, dataloader, criterion, optimizer, scheduler, device,
          callbacks=None) -> float:
    model.train()
    total_loss, total_samples = 0.0, 0
    for inputs, targets in dataloader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        if callbacks is not None:
            for callback in callbacks:
                callback()
        total_loss += loss.item() * targets.size(0)
        total_samples += targets.size(0)
    scheduler.step()
    return total_loss / total_samples


@torch.inference_mode()
def evaluate(model, dataloader, device) -> float:
    model.eval()
    num_samples = 0
    num_correct = 0
    for inputs, targets in dataloader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        outputs = model(inputs).argmax(dim=1)
        num_samples += targets.size(0)
        num_correct += (outputs == targets).sum()
    return (num_correct / num_samples * 100).item()


# --------------------------------------------------------------------------
# Pruning (unchanged from the original)
# --------------------------------------------------------------------------
def fine_grained_prune(tensor: torch.Tensor, sparsity: float) -> torch.Tensor:
    sparsity = min(max(0.0, sparsity), 1.0)
    if sparsity == 1.0:
        tensor.zero_()
        return torch.zeros_like(tensor)
    elif sparsity == 0.0:
        return torch.ones_like(tensor)

    num_elements = tensor.numel()

    num_zeros = round(num_elements * sparsity)
    importance = tensor.abs()
    threshold = importance.view(-1).kthvalue(num_zeros).values
    mask = torch.gt(importance, threshold)
    tensor.mul_(mask)

    return mask


class FineGrainedPruner:
    def __init__(self, model, sparsity_dict):
        self.masks = FineGrainedPruner.prune(model, sparsity_dict)

    @torch.no_grad()
    def apply(self, model):
        for name, param in model.named_parameters():
            if name in self.masks:
                param *= self.masks[name]

    @staticmethod
    @torch.no_grad()
    def prune(model, sparsity_dict):
        masks = dict()
        for name, param in model.named_parameters():
            if param.dim() > 1:  # we only prune conv and fc weights
                if isinstance(sparsity_dict, dict):
                    masks[name] = fine_grained_prune(param, sparsity_dict[name])
                else:
                    assert (sparsity_dict < 1 and sparsity_dict >= 0)
                    if sparsity_dict > 0:
                        masks[name] = fine_grained_prune(param, sparsity_dict)
        return masks


@torch.no_grad()
def pruned_weights_are_zero(model, masks) -> bool:
    """True if every weight removed by a mask is still exactly zero."""
    params = dict(model.named_parameters())
    return all(int(params[name][~mask.bool()].count_nonzero()) == 0
               for name, mask in masks.items())


# --------------------------------------------------------------------------
# Size and sparsity statistics
# --------------------------------------------------------------------------
def get_num_parameters(model, count_nonzero_only=False) -> int:
    num_counted_elements = 0
    for param in model.parameters():
        if count_nonzero_only:
            num_counted_elements += int(param.count_nonzero())
        else:
            num_counted_elements += param.numel()
    return num_counted_elements


def get_model_size(model, data_width=32, count_nonzero_only=False) -> int:
    """Model size in bits (original definition: #parameters x bit width)."""
    return get_num_parameters(model, count_nonzero_only) * data_width


def bits_to_mb(bits: int) -> float:
    return bits / BITS_PER_BYTE / MB


def bits_to_mib(bits: int) -> float:
    return bits / BITS_PER_BYTE / MiB


def serialized_size_bytes(obj) -> int:
    """Bytes produced by torch.save, measured in memory."""
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    return buffer.getbuffer().nbytes


@torch.no_grad()
def csr_state_dict(model, masks) -> dict:
    """State dict where every pruned weight is stored as a sparse CSR matrix.

    Convolution kernels are reshaped to (out_channels, -1). PyTorch stores the
    CSR indices as int64, so this is a realistic, not an optimal, sparse format.
    """
    state = {}
    for name, tensor in model.state_dict().items():
        tensor = tensor.detach().cpu()
        if name in masks:
            state[name] = tensor.reshape(tensor.shape[0], -1).to_sparse_csr()
        else:
            state[name] = tensor
    return state


@torch.no_grad()
def model_sparsity(model, prunable_only: bool) -> float:
    zeros, total = 0, 0
    for param in model.parameters():
        if prunable_only and param.dim() <= 1:
            continue
        zeros += param.numel() - int(param.count_nonzero())
        total += param.numel()
    return zeros / total


@torch.no_grad()
def layer_sparsity(model) -> list:
    rows = []
    for name, param in model.named_parameters():
        nonzero = int(param.count_nonzero())
        rows.append({"layer": name, "numel": param.numel(), "nonzero": nonzero,
                     "sparsity": 1 - nonzero / param.numel(),
                     "pruned": param.dim() > 1})
    return rows


def size_report(model, masks=None) -> dict:
    """Theoretical (bit-count) and serialized sizes of the current model."""
    dense_bits = get_model_size(model)
    nonzero_bits = get_model_size(model, count_nonzero_only=True)
    report = {
        "params_total": get_num_parameters(model),
        "params_nonzero": get_num_parameters(model, count_nonzero_only=True),
        "theoretical_dense_MB": bits_to_mb(dense_bits),
        "theoretical_dense_MiB": bits_to_mib(dense_bits),
        "theoretical_nonzero_MB": bits_to_mb(nonzero_bits),
        "theoretical_nonzero_MiB": bits_to_mib(nonzero_bits),
        "compression_ratio": dense_bits / nonzero_bits,
        "serialized_dense_bytes": serialized_size_bytes(model.state_dict()),
    }
    if masks:
        report["serialized_csr_bytes"] = serialized_size_bytes(csr_state_dict(model, masks))
    return report


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
])


def split_train_val(num_samples: int, val_size: int, seed: int):
    """Fixed, seeded split of training indices into (train, validation)."""
    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(num_samples, generator=generator).tolist()
    return sorted(permutation[val_size:]), sorted(permutation[:val_size])


def build_loaders(root, protocol, val_size=6000, split_seed=0, subset=None):
    """Data loaders for one protocol.

    original:   train = all 60,000 training images; selection on the test set.
    validation: train = 54,000 images; selection on 6,000 held-out training
                images; the test set is only used for the selected checkpoints.
    ``subset`` (smoke tests only) limits the number of images in each split.
    """
    train_full = datasets.MNIST(root, train=True, download=True, transform=TRANSFORM)
    test_set = datasets.MNIST(root, train=False, download=True, transform=TRANSFORM)

    if protocol == "original":
        train_idx, val_idx = list(range(len(train_full))), None
    elif protocol == "validation":
        train_idx, val_idx = split_train_val(len(train_full), val_size, split_seed)
    else:
        raise ValueError(f"unknown protocol: {protocol}")

    test_idx = list(range(len(test_set)))
    if subset:
        train_idx, test_idx = train_idx[:subset], test_idx[:subset]
        val_idx = val_idx[:subset] if val_idx is not None else None

    def loader(dataset, indices, train_split):
        return DataLoader(Subset(dataset, indices),
                          batch_size=256 if train_split else 1000,
                          shuffle=train_split, num_workers=0, pin_memory=True)

    loaders = {"train": loader(train_full, train_idx, True),
               "test": loader(test_set, test_idx, False)}
    if val_idx is not None:
        loaders["val"] = loader(train_full, val_idx, False)
    return loaders, {"train": train_idx, "val": val_idx, "test": test_idx}
