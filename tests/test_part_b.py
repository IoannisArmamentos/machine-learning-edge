"""Unit tests for Part B (CPU only, no dataset or pretrained-weight downloads).

    python -m unittest discover -s tests -t . -v
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from part_b import ptq_lib as pb


class FakeImages(torch.utils.data.Dataset):
    """Random normalized 3x224x224 'images' with labels, like the CIFAR-10 test set."""

    def __init__(self, n, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n, 3, pb.INPUT_SIZE, pb.INPUT_SIZE, generator=g)
        self.y = torch.randint(0, 10, (n,), generator=g).tolist()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


class ModelTest(unittest.TestCase):
    def test_classifier_has_ten_outputs_and_everything_is_trainable(self):
        model = pb.build_model(weights=None)
        self.assertEqual(model.classifier[1].out_features, 10)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))
        with torch.no_grad():
            self.assertEqual(tuple(model.eval()(torch.zeros(2, 3, 224, 224)).shape), (2, 10))


class CalibrationSplitTest(unittest.TestCase):
    def test_split_is_seeded_disjoint_and_complete(self):
        calibration, remaining = pb.calibration_split(10000, 1000, seed=0)
        self.assertEqual(len(calibration), 1000)
        self.assertEqual(len(set(calibration)), 1000)
        self.assertEqual(len(remaining), 9000)
        self.assertFalse(set(calibration) & set(remaining))
        self.assertEqual(set(calibration) | set(remaining), set(range(10000)))
        self.assertEqual(calibration, pb.calibration_split(10000, 1000, seed=0)[0])
        self.assertNotEqual(calibration, pb.calibration_split(10000, 1000, seed=1)[0])

    def test_reader_yields_each_calibration_image_once(self):
        data = FakeImages(6)
        reader = pb.ImageCalibrationReader(data, [1, 3, 5])
        batches = []
        while (batch := reader.get_next()) is not None:
            batches.append(batch[pb.INPUT_NAME])
        self.assertEqual(len(batches), 3)
        self.assertEqual(batches[0].shape, (1, 3, 224, 224))
        np.testing.assert_array_equal(batches[1][0], data[3][0].numpy())
        reader.rewind()
        self.assertIsNotNone(reader.get_next())


class MetricsTest(unittest.TestCase):
    def test_accuracy_on_subset(self):
        predictions, labels = [0, 1, 2, 3], [0, 1, 0, 0]
        self.assertEqual(pb.accuracy(predictions, labels), 50.0)
        self.assertEqual(pb.accuracy(predictions, labels, indices=[0, 1]), 100.0)

    def test_latency_stats(self):
        stats = pb.latency_stats([4.0, 1.0, 2.0, 3.0, 10.0])
        self.assertEqual(stats["n"], 5)
        self.assertEqual(stats["mean_ms"], 4.0)
        self.assertEqual(stats["median_ms"], 3.0)
        self.assertEqual(stats["min_ms"], 1.0)
        self.assertEqual(stats["max_ms"], 10.0)
        self.assertEqual(stats["p95_ms"], 10.0)


class ExportAndQuantizeTest(unittest.TestCase):
    """Export an untrained MobileNetV2 and quantize it (smoke test of the pipeline)."""

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        cls.model = pb.build_model(weights=None).eval()
        cls.data = FakeImages(8)
        cls.fp32 = pb.export_onnx(cls.model, tmp / "fp32.onnx")
        cls.int8 = tmp / "int8.onnx"
        cls.int8_s8s8 = tmp / "int8_s8s8.onnx"
        pb.quantize_int8(cls.fp32, tmp / "pre.onnx", cls.int8,
                         pb.ImageCalibrationReader(cls.data, range(4)))
        pb.quantize_int8(cls.fp32, tmp / "pre.onnx", cls.int8_s8s8,
                         pb.ImageCalibrationReader(cls.data, range(4)), activation_type="QInt8",
                         reuse_preprocessed=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_fp32_export_is_self_contained_opset_13_and_matches_pytorch(self):
        summary = pb.onnx_summary(self.fp32)
        self.assertEqual(summary["opsets"]["ai.onnx"], pb.OPSET)
        self.assertFalse(summary["uses_external_data"])
        self.assertEqual(list(Path(self.fp32).parent.glob("*.data")), [])
        self.assertNotIn("QuantizeLinear", summary["op_types"])
        x = self.data[0][0].unsqueeze(0)
        with torch.no_grad():
            expected = self.model(x).numpy()
        got = pb.ort_session(self.fp32).run([pb.OUTPUT_NAME], {pb.INPUT_NAME: x.numpy()})[0]
        np.testing.assert_allclose(got, expected, atol=1e-4, rtol=1e-4)

    def test_int8_model_is_really_quantized_and_runs(self):
        summary = pb.onnx_summary(self.int8)
        self.assertGreater(summary["op_types"].get("QuantizeLinear", 0), 0)
        self.assertGreater(summary["op_types"].get("DequantizeLinear", 0), 0)
        # weights are stored as int8; float32 remains only for biases/scales
        self.assertGreater(summary["initializer_bytes_by_dtype"].get("INT8", 0),
                           summary["initializer_bytes_by_dtype"].get("FLOAT", 0))
        self.assertLess(summary["file_bytes"], pb.onnx_summary(self.fp32)["file_bytes"] / 3)
        predictions, times = pb.ort_predict_timed(pb.ort_session(self.int8), self.data, warmup=1)
        self.assertEqual(len(predictions), len(self.data))
        self.assertTrue(all(t > 0 for t in times))

    def test_all_models_take_float32_images_and_return_float32_logits(self):
        expected = {"inputs": [{"name": "input", "dtype": "float", "shape": [1, 3, 224, 224]}],
                    "outputs": [{"name": "logits", "dtype": "float", "shape": [1, 10]}]}
        for path in (self.fp32, self.int8, self.int8_s8s8):
            self.assertEqual(pb.onnx_io(path), expected)

    def test_sha256_file(self):
        import hashlib
        self.assertEqual(pb.sha256_file(self.int8), hashlib.sha256(self.int8.read_bytes()).hexdigest())

    def test_u8s8_runs_every_convolution_and_add_as_integer_kernels(self):
        executed = pb.executed_op_counts(self.int8)
        self.assertEqual(executed["QLinearConv"], 52)
        self.assertEqual(executed["QLinearAdd"], 10)
        self.assertEqual(executed["Conv"], 0)
        self.assertEqual(executed["Add"], 0)

    def test_both_quantized_variants_store_int8_weights(self):
        for path in (self.int8, self.int8_s8s8):
            summary = pb.onnx_summary(path)
            self.assertGreater(summary["initializer_bytes_by_dtype"].get("INT8", 0), 2_000_000)


if __name__ == "__main__":
    unittest.main()
