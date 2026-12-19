"""Unit tests for Part C: dataset preparation and recorded results (no CIFAR-10 download needed).

    python -m unittest discover -s tests -t . -v
"""

import copy
import io
import json
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from part_c import edge_impulse_results as eir
from part_c import prepare_dataset as prep

# Edge Impulse infers the label with ^[a-zA-Z0-9\s-_]+ (JavaScript, where "\s-_" is not a range);
# the Python equivalent escapes the hyphen.
EI_LABEL_REGEX = r"^[a-zA-Z0-9\s\-_]+"


class TestPrepareDataset(unittest.TestCase):
    def test_edge_impulse_infers_the_label_from_the_file_name(self):
        for label in prep.CLASSES:
            name = prep.file_name(label, "train", 29)
            self.assertEqual(re.match(EI_LABEL_REGEX, name).group(0), label)
        self.assertEqual(prep.file_name("airplane", "test", 7), "airplane.test_00007.png")

    def test_select_keeps_only_the_two_classes_in_original_order(self):
        labels = np.array([0, 3, 1, 1, 9, 0, 2])
        self.assertEqual(prep.select(labels),
                         [(0, "airplane"), (2, "automobile"), (3, "automobile"), (5, "airplane")])

    def test_png_export_is_lossless_and_keeps_32x32_rgb(self):
        pixels = np.random.default_rng(0).integers(0, 256, (32, 32, 3), dtype=np.uint8)
        data = prep.png_bytes(pixels)
        self.assertEqual(data, prep.png_bytes(pixels))          # deterministic
        with Image.open(io.BytesIO(data)) as image:
            self.assertEqual((image.format, image.mode, image.size), ("PNG", "RGB", (32, 32)))
            np.testing.assert_array_equal(np.asarray(image), pixels)

    def test_info_labels_gives_label_and_category_for_every_file_of_the_split(self):
        rows = [{"file": "training/airplane.train_00029.png", "category": "training", "label": "airplane"},
                {"file": "training/automobile.train_00004.png", "category": "training", "label": "automobile"},
                {"file": "testing/airplane.test_00003.png", "category": "testing", "label": "airplane"}]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "training"
            folder.mkdir()
            prep.write_info_labels(folder, rows)
            info = json.loads((folder / "info.labels").read_text())
        self.assertEqual(info["version"], 1)
        self.assertEqual(info["files"], [
            {"path": "airplane.train_00029.png", "name": "airplane.train_00029", "category": "training",
             "label": {"type": "label", "label": "airplane"}},
            {"path": "automobile.train_00004.png", "name": "automobile.train_00004", "category": "training",
             "label": {"type": "label", "label": "automobile"}},
        ])


class TestEdgeImpulseResults(unittest.TestCase):
    """The recorded Studio values must agree with each other and with the dataset manifest."""

    def setUp(self):
        self.data = eir.load()

    def test_counts_and_accuracies_follow_from_the_confusion_matrices(self):
        eir.check_test_results(self.data["test"])
        broken = copy.deepcopy(self.data["test"])
        broken["int8"]["confusion_matrix"][0][2] += 1
        with self.assertRaises(AssertionError):
            eir.check_test_results(broken)

    def test_examples_are_real_test_images_and_match_threshold_0_7(self):
        eir.check_examples(self.data["int8_examples"])
        broken = copy.deepcopy(self.data["int8_examples"])
        broken[2]["outcome"] = "correct"     # 0.52 is below 0.7, so it must be uncertain
        with self.assertRaises(AssertionError):
            eir.check_examples(broken)

    def test_margin_rule_boundaries(self):
        self.assertEqual(eir.margin_verdict(70, 100), "fits (30% margin)")
        self.assertEqual(eir.margin_verdict(180, 256), "fits only with 20% margin")   # 70.3%
        self.assertEqual(eir.margin_verdict(80, 100), "fits only with 20% margin")
        self.assertEqual(eir.margin_verdict(81, 100), "does not fit")

    def test_c7_verdict_needs_both_ram_and_flash(self):
        devices = {"tiny": (100.0, 60.0, "test device")}
        rows = eir.c7_rows(self.data, devices)
        verdicts = {r["model"]: r["verdict"] for r in rows}
        self.assertEqual(verdicts["float32"], "does not fit")        # flash 57.4 of 60 KB
        self.assertEqual(verdicts["int8"], "fits (30% margin)")      # 22.1 RAM, 38.3 flash


if __name__ == "__main__":
    unittest.main()
