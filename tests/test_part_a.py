"""Unit tests for Part A (run on the CPU, no dataset download).

    python -m unittest discover -s tests -v
"""

import unittest
from unittest import mock

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset

from part_a import pruning_lib as pl

CPU = torch.device("cpu")


class MagnitudePruningTest(unittest.TestCase):
    def test_smallest_magnitudes_are_removed(self):
        tensor = torch.tensor([[0.1, -0.5, 0.3], [-0.05, 0.9, -0.2]])
        mask = pl.fine_grained_prune(tensor, 0.5)  # remove 3 of 6
        expected = torch.tensor([[False, True, True], [False, True, False]])
        self.assertTrue(torch.equal(mask, expected))
        self.assertTrue(torch.equal(tensor, torch.tensor([[0.0, -0.5, 0.3], [0.0, 0.9, 0.0]])))

    def test_target_sparsity_is_reached_without_ties(self):
        torch.manual_seed(0)
        for sparsity in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]:
            tensor = torch.randn(64, 32, 3, 3)
            pl.fine_grained_prune(tensor, sparsity)
            expected_zeros = round(tensor.numel() * sparsity)
            self.assertEqual(tensor.numel() - int(tensor.count_nonzero()), expected_zeros)

    def test_ties_at_threshold_are_all_pruned(self):
        # Documents a property of the original code: ties with the threshold are
        # removed too, so the real sparsity can exceed the target.
        tensor = torch.tensor([0.0, 0.0, 0.0, 1.0])
        pl.fine_grained_prune(tensor, 0.25)
        self.assertEqual(int(tensor.count_nonzero()), 1)

    def test_extreme_sparsities(self):
        tensor = torch.randn(10)
        self.assertTrue(pl.fine_grained_prune(tensor.clone(), 0.0).all())
        zeroed = tensor.clone()
        self.assertFalse(pl.fine_grained_prune(zeroed, 1.0).any())
        self.assertEqual(int(zeroed.count_nonzero()), 0)


class MaskTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = pl.Net()
        self.pruner = pl.FineGrainedPruner(self.model, 0.9)

    def test_only_weights_with_more_than_one_dimension_get_masks(self):
        self.assertEqual(set(self.pruner.masks),
                         {"conv1.weight", "conv2.weight", "fc1.weight", "fc2.weight"})
        for name, param in self.model.named_parameters():
            if name.endswith("bias"):
                self.assertEqual(int(param.count_nonzero()), param.numel())

    def test_masks_match_zero_pattern_and_layer_sparsity(self):
        params = dict(self.model.named_parameters())
        for name, mask in self.pruner.masks.items():
            self.assertEqual(mask.shape, params[name].shape)
            self.assertTrue(torch.equal(params[name] != 0, mask))
            self.assertAlmostEqual(1 - mask.float().mean().item(), 0.9, delta=0.005)
        self.assertTrue(pl.pruned_weights_are_zero(self.model, self.pruner.masks))

    def test_zero_check_detects_regrown_weight(self):
        with torch.no_grad():
            name, mask = next(iter(self.pruner.masks.items()))
            param = dict(self.model.named_parameters())[name]
            param.view(-1)[(~mask).view(-1).nonzero()[0]] = 1.0
        self.assertFalse(pl.pruned_weights_are_zero(self.model, self.pruner.masks))


class FinetunePreservesZerosTest(unittest.TestCase):
    def test_zeros_survive_sgd_with_momentum_and_weight_decay(self):
        torch.manual_seed(0)
        model = pl.Net()
        pruner = pl.FineGrainedPruner(model, 0.8)
        data = TensorDataset(torch.randn(64, 1, 28, 28), torch.randint(0, 10, (64,)))
        loader = DataLoader(data, batch_size=16, shuffle=True)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
        scheduler = CosineAnnealingLR(optimizer, 2)
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        for _ in range(2):
            pl.train(model, loader, F.nll_loss, optimizer, scheduler, CPU,
                     callbacks=[lambda: pruner.apply(model)])
        self.assertTrue(pl.pruned_weights_are_zero(model, pruner.masks))
        # the surviving weights must actually have been trained
        changed = any(not torch.equal(before[n], p) for n, p in model.named_parameters())
        self.assertTrue(changed)

    def test_without_callback_zeros_regrow(self):
        # Shows why the mask must be re-applied: momentum/gradients revive weights.
        torch.manual_seed(0)
        model = pl.Net()
        pruner = pl.FineGrainedPruner(model, 0.8)
        data = TensorDataset(torch.randn(32, 1, 28, 28), torch.randint(0, 10, (32,)))
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
        pl.train(model, DataLoader(data, batch_size=16), F.nll_loss, optimizer,
                 CosineAnnealingLR(optimizer, 1), CPU)
        self.assertFalse(pl.pruned_weights_are_zero(model, pruner.masks))


class ModelSizeTest(unittest.TestCase):
    def test_parameter_count_and_dense_size(self):
        model = pl.Net()
        expected = (32 * 9 + 32) + (64 * 32 * 9 + 64) + (9216 * 128 + 128) + (128 * 10 + 10)
        self.assertEqual(expected, 1_199_882)
        self.assertEqual(pl.get_num_parameters(model), expected)
        bits = pl.get_model_size(model)
        self.assertEqual(bits, expected * 32)
        self.assertAlmostEqual(pl.bits_to_mb(bits), expected * 4 / 1e6)
        self.assertAlmostEqual(pl.bits_to_mib(bits), expected * 4 / 2**20)

    def test_nonzero_size_after_pruning(self):
        torch.manual_seed(0)
        model = pl.Net()
        pl.FineGrainedPruner(model, 0.9)
        weights = 288 + 18432 + 1179648 + 1280
        biases = 32 + 64 + 128 + 10
        kept = sum(n - round(n * 0.9) for n in [288, 18432, 1179648, 1280])
        self.assertEqual(pl.get_num_parameters(model, count_nonzero_only=True), kept + biases)
        report = pl.size_report(model, pl.FineGrainedPruner(model, 0.9).masks)
        self.assertAlmostEqual(report["theoretical_nonzero_MB"], (kept + biases) * 4 / 1e6)
        self.assertAlmostEqual(report["compression_ratio"], (weights + biases) / (kept + biases))

    def test_csr_serialization_round_trip(self):
        torch.manual_seed(0)
        model = pl.Net()
        masks = pl.FineGrainedPruner(model, 0.95).masks
        state = pl.csr_state_dict(model, masks)
        for name, tensor in model.state_dict().items():
            restored = state[name].to_dense().reshape(tensor.shape) if name in masks else state[name]
            self.assertTrue(torch.equal(restored, tensor))
        self.assertLess(pl.serialized_size_bytes(state),
                        pl.serialized_size_bytes(model.state_dict()))


class ValidationSplitTest(unittest.TestCase):
    def test_split_is_disjoint_complete_and_sized(self):
        train_idx, val_idx = pl.split_train_val(60000, 6000, seed=0)
        self.assertEqual(len(train_idx), 54000)
        self.assertEqual(len(val_idx), 6000)
        self.assertFalse(set(train_idx) & set(val_idx))
        self.assertEqual(set(train_idx) | set(val_idx), set(range(60000)))

    def test_split_is_reproducible_and_seed_dependent(self):
        self.assertEqual(pl.split_train_val(60000, 6000, 0), pl.split_train_val(60000, 6000, 0))
        self.assertNotEqual(pl.split_train_val(60000, 6000, 0)[1],
                            pl.split_train_val(60000, 6000, 1)[1])

    def test_loaders_draw_validation_from_train_and_keep_test_separate(self):
        class FakeMNIST(torch.utils.data.Dataset):
            def __init__(self, root, train, download, transform):
                self.train = train
                self.n = 60000 if train else 10000

            def __len__(self):
                return self.n

            def __getitem__(self, i):
                return torch.zeros(1, 28, 28), 0

        with mock.patch.object(pl.datasets, "MNIST", FakeMNIST):
            loaders, idx = pl.build_loaders("unused", "validation")
            original_loaders, original_idx = pl.build_loaders("unused", "original")

        self.assertTrue(loaders["train"].dataset.dataset.train)
        self.assertTrue(loaders["val"].dataset.dataset.train)
        self.assertFalse(loaders["test"].dataset.dataset.train)
        self.assertEqual(len(loaders["train"].dataset), 54000)
        self.assertEqual(len(loaders["val"].dataset), 6000)
        self.assertEqual(len(loaders["test"].dataset), 10000)
        self.assertFalse(set(idx["train"]) & set(idx["val"]))
        self.assertEqual(idx["val"], pl.split_train_val(60000, 6000, 0)[1])
        # the original protocol trains on all 60,000 images and has no validation set
        self.assertNotIn("val", original_loaders)
        self.assertEqual(len(original_loaders["train"].dataset), 60000)


if __name__ == "__main__":
    unittest.main()
