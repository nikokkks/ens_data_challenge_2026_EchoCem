"""Tests unitaires de structure, constantes et logique numpy/pandas si disponible."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

from echocem.constants import (
    CLASS_NAMES,
    COCO_CAT_ID_TO_YOLO_CLASS,
    FOREGROUND_CLASS_IDS,
    NUM_CLASSES,
    PADDING_VALUE,
    PATCH_FULL_FLAT_LEN,
    PATCH_FULL_WIDTH,
    PATCH_HEIGHT,
    PATCH_NARROW_WIDTH,
    TARGET_CATEGORIES,
    YOLO_CLASS_NAMES,
)

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_PANDAS = importlib.util.find_spec("pandas") is not None


class TestConstants(unittest.TestCase):
    def test_patch_geometry(self) -> None:
        self.assertEqual(PATCH_HEIGHT, 160)
        self.assertEqual(PATCH_NARROW_WIDTH, 160)
        self.assertEqual(PATCH_FULL_WIDTH, 272)
        self.assertEqual(PATCH_FULL_FLAT_LEN, 160 * 272)
        self.assertEqual(PADDING_VALUE, -1)

    def test_class_mappings(self) -> None:
        self.assertEqual(NUM_CLASSES, 3)
        self.assertEqual(FOREGROUND_CLASS_IDS, (1, 2))
        self.assertEqual(CLASS_NAMES[0], "Background")
        self.assertEqual(CLASS_NAMES[1], "Casing")
        self.assertEqual(CLASS_NAMES[2], "TIE")
        self.assertEqual(TARGET_CATEGORIES, ["casing", "TIE"])
        self.assertEqual(YOLO_CLASS_NAMES, ["Casing", "TIE"])
        self.assertEqual(COCO_CAT_ID_TO_YOLO_CLASS, {1: 0, 2: 1})


@unittest.skipUnless(HAS_NUMPY, "numpy non installe dans cet environnement")
class TestNumpyIOAndMetrics(unittest.TestCase):
    def test_npy_to_uint8_rgb_shapes_and_modes(self) -> None:
        import numpy as np
        from echocem.data.io import load_npy_shape_hw, npy_to_uint8_rgb

        arr2d = np.linspace(-100, 100, 160 * 272, dtype=np.float32).reshape(160, 272)
        rgb = npy_to_uint8_rgb(arr2d, mode="minmax")
        self.assertEqual(rgb.shape, (160, 272, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertEqual(int(rgb.min()), 0)
        self.assertEqual(int(rgb.max()), 255)
        self.assertEqual(load_npy_shape_hw(arr2d), (160, 272))

        arr_chw = np.zeros((1, 160, 160), dtype=np.int16)
        rgb_const = npy_to_uint8_rgb(arr_chw, mode="percentile")
        self.assertEqual(rgb_const.shape, (160, 160, 3))
        self.assertTrue((rgb_const == 0).all())
        self.assertEqual(load_npy_shape_hw(arr_chw), (160, 160))

    def test_iou_metrics(self) -> None:
        import numpy as np
        from echocem.metrics.iou import compute_dataset_iou, compute_iou_binary, compute_per_image_miou

        empty = np.zeros((4, 4), dtype=np.uint8)
        self.assertEqual(compute_iou_binary(empty, empty), 1.0)

        pred = np.array([[1, 1, 0], [0, 2, 0]], dtype=np.uint8)
        gt = np.array([[1, 0, 0], [0, 2, 2]], dtype=np.uint8)
        miou, per_cls = compute_per_image_miou([pred], [gt])
        self.assertAlmostEqual(per_cls[1], 0.5)
        self.assertAlmostEqual(per_cls[2], 0.5)
        self.assertAlmostEqual(miou, 0.5)

        ds_res, acc, n_valid = compute_dataset_iou(pred, gt, class_ids=(1, 2), ignore_value=-1)
        self.assertEqual(n_valid, 6)
        self.assertAlmostEqual(ds_res[1]["iou"], 0.5)
        self.assertAlmostEqual(acc, 4 / 6)


@unittest.skipUnless(HAS_NUMPY and HAS_PANDAS, "numpy et pandas requis")
class TestSubmissionAndEnsemble(unittest.TestCase):
    def test_submission_writer_and_majority_vote(self) -> None:
        import numpy as np
        import pandas as pd
        from echocem.data.submission import SubmissionWriter, reconstruct_mask_from_row
        from echocem.ensemble.vote import majority_vote_submissions

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cols = [str(i) for i in range(160 * 272)]
            row_narrow = np.full(160 * 272, -1, dtype=np.int64)
            row_narrow[: 160 * 160] = 0
            row_wide = np.zeros(160 * 272, dtype=np.int64)

            tmpl_df = pd.DataFrame([row_narrow, row_wide], index=["p_narrow", "p_wide"], columns=cols)
            tmpl_path = tmp_dir / "template.csv"
            tmpl_df.to_csv(tmpl_path)

            writer = SubmissionWriter(tmpl_path)
            pred_narrow = np.ones((160, 160), dtype=np.uint8)
            pred_wide = np.full((160, 272), 2, dtype=np.uint8)
            writer.set_prediction("p_narrow", pred_narrow)
            writer.set_prediction("p_wide", pred_wide)
            out1 = tmp_dir / "sub1.csv"
            writer.save(out1)

            reconstructed = reconstruct_mask_from_row(pd.read_csv(out1, index_col=0).loc["p_narrow"].values, height=160)
            self.assertEqual(reconstructed.shape, (160, 160))
            self.assertTrue((reconstructed == 1).all())

            # Test majority voting with tie-breaker
            sub2 = tmpl_df.copy()
            sub2.loc["p_narrow", : str(160 * 160 - 1)] = 2
            out2 = tmp_dir / "sub2.csv"
            sub2.to_csv(out2)

            sub3 = tmpl_df.copy()
            sub3.loc["p_narrow", : str(160 * 160 - 1)] = 0
            out3 = tmp_dir / "sub3.csv"
            sub3.to_csv(out3)

            voted_df, stats = majority_vote_submissions([out1, out2, out3], tmp_dir / "voted.csv", tie_breaker_idx=1)
            # p_narrow had 1, 2, 0 -> strict 3-way tie -> resolved by tie_breaker sub2 (2)
            self.assertEqual(int(voted_df.loc["p_narrow"].iloc[0]), 2)
            self.assertEqual(int(voted_df.loc["p_narrow"].iloc[-1]), -1)
            self.assertEqual(stats["masked"], 160 * 272 - 160 * 160)


if __name__ == "__main__":
    unittest.main()
