"""Kiem tra eval_det.py: AP theo kieu COCO voi dap an biet truoc.
Chay: python test_eval_det.py   (khong can du lieu that, khong can mang)
Vao: khong. Ra: in OK hoac loi cua unittest.
"""
import importlib.util
import os
import unittest

import numpy as np

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
spec = importlib.util.spec_from_file_location("ev", os.path.join(HERE, "eval_det.py"))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def gt_frame(boxes):
    b = np.array(boxes, dtype=float).reshape(-1, 4)
    return np.arange(1, len(b) + 1), b


def det_frame(rows):
    return np.array(rows, dtype=float).reshape(-1, 5)


class APTest(unittest.TestCase):
    def test_perfect_detections_give_ap_one(self):
        gt = {1: gt_frame([[0, 0, 10, 10], [50, 50, 20, 20]]), 2: gt_frame([[5, 5, 10, 10]])}
        dets = {1: det_frame([[0, 0, 10, 10, 0.9], [50, 50, 20, 20, 0.8]]), 2: det_frame([[5, 5, 10, 10, 0.7]])}
        r = ev.average_precision(dets, gt)
        self.assertAlmostEqual(r["AP"], 1.0)
        self.assertAlmostEqual(r["AP50"], 1.0)
        self.assertEqual((r["n_gt"], r["n_det"]), (3, 3))

    def test_missing_half_of_ground_truth_gives_ap_half(self):
        gt = {1: gt_frame([[0, 0, 10, 10], [50, 50, 20, 20]]), 2: gt_frame([[5, 5, 10, 10], [80, 80, 10, 10]])}
        dets = {1: det_frame([[0, 0, 10, 10, 0.9]]), 2: det_frame([[5, 5, 10, 10, 0.8]])}      # chi bat mot nua
        r = ev.average_precision(dets, gt)
        # recall toi da 0.5; precision 1 tai moi diem recall <= 0.5: 51 trong 101 diem -> AP = 51/101
        self.assertAlmostEqual(r["AP50"], 51 / 101, places=6)
        self.assertAlmostEqual(r["recall_max_iou50"], 0.5)

    def test_false_positive_with_higher_score_lowers_precision(self):
        gt = {1: gt_frame([[0, 0, 10, 10]])}
        dets_good = {1: det_frame([[0, 0, 10, 10, 0.9], [100, 100, 10, 10, 0.5]])}           # TP truoc, FP sau
        dets_bad = {1: det_frame([[0, 0, 10, 10, 0.5], [100, 100, 10, 10, 0.9]])}            # FP truoc, TP sau
        self.assertAlmostEqual(ev.average_precision(dets_good, gt)["AP50"], 1.0)
        self.assertAlmostEqual(ev.average_precision(dets_bad, gt)["AP50"], 0.5)

    def test_duplicate_detection_of_same_gt_counts_as_false_positive(self):
        gt = {1: gt_frame([[0, 0, 10, 10]])}
        dets = {1: det_frame([[0, 0, 10, 10, 0.9], [0, 0, 10, 10, 0.8]])}                    # cung mot GT: chi mot TP
        r = ev.average_precision(dets, gt)
        self.assertAlmostEqual(r["AP50"], 1.0)                                                # TP dung truoc; FP sau khong anh huong
        dets2 = {1: det_frame([[0, 0, 10, 10, 0.8], [0, 0, 10, 10, 0.9]])}
        self.assertAlmostEqual(ev.average_precision(dets2, gt)["AP50"], 1.0)

    def test_ap_decreases_with_stricter_iou_when_boxes_are_shifted(self):
        gt = {1: gt_frame([[0, 0, 100, 100]])}
        dets = {1: det_frame([[6, 0, 100, 100, 0.9]])}                                        # IoU = 94 / 106 = 0.887
        r = ev.average_precision(dets, gt)
        self.assertAlmostEqual(r["AP50"], 1.0)
        self.assertAlmostEqual(r["AP75"], 1.0)
        self.assertLess(r["AP"], 1.0)                                                         # that bai o nguong 0.90 va 0.95: 2 / 10 nguong
        self.assertAlmostEqual(r["AP"], 0.8, places=6)

    def test_frames_without_detections_still_count_ground_truth(self):
        gt = {1: gt_frame([[0, 0, 10, 10]]), 2: gt_frame([[0, 0, 10, 10]])}
        dets = {1: det_frame([[0, 0, 10, 10, 0.9]])}
        self.assertAlmostEqual(ev.average_precision(dets, gt)["recall_max_iou50"], 0.5)

    def test_no_gt_or_no_dets(self):
        self.assertTrue(np.isnan(ev.average_precision({1: det_frame([[0, 0, 1, 1, 0.5]])}, {})["AP"]))
        self.assertEqual(ev.average_precision({}, {1: gt_frame([[0, 0, 10, 10]])})["AP"], 0.0)

    def test_max_det_cap(self):
        gt = {1: gt_frame([[0, 0, 10, 10]])}
        rows = [[100 + i, 100, 5, 5, 0.9 - i * 1e-3] for i in range(5)] + [[0, 0, 10, 10, 0.1]]     # TP o hang thu 6
        self.assertAlmostEqual(ev.average_precision({1: det_frame(rows)}, gt, max_det=300)["AP50"], 1 / 6, places=6)
        self.assertAlmostEqual(ev.average_precision({1: det_frame(rows)}, gt, max_det=5)["AP50"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
