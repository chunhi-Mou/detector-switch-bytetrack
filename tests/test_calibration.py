"""Kiem tra calibration.py: nhan TP theo IoU, hoi quy don dieu PAV, ap dung anh xa.
Chay: python test_calibration.py   (khong can du lieu that, khong can mang)
Vao: khong. Ra: in OK hoac loi cua unittest.
"""
import importlib.util
import os
import unittest

import numpy as np

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
spec = importlib.util.spec_from_file_location("cal", os.path.join(HERE, "calibration.py"))
cal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cal)


def brute_isotonic(y):
    """Dap an biet truoc: hoi quy don dieu tang toi uu binh phuong toi thieu bang vet can tren cac tap khoi lien tiep (n nho)."""
    n = len(y)
    best, best_cost = None, np.inf

    def rec(i, cuts):
        nonlocal best, best_cost
        if i == n:
            vals, prev, cost, start = [], -np.inf, 0.0, 0
            for c in cuts + [n]:
                seg = y[start:c]
                m = float(np.mean(seg))
                if m < prev - 1e-12:
                    return
                prev = m
                cost += float(np.sum((seg - m) ** 2))
                vals += [m] * (c - start)
                start = c
            if cost < best_cost - 1e-12:
                best, best_cost = vals, cost
            return
        rec(i + 1, cuts)
        if i > 0:
            rec(i + 1, cuts + [i])

    rec(0, [])
    return best


class LabelTest(unittest.TestCase):
    def test_greedy_matching_by_score_and_each_gt_used_once(self):
        gt = {1: (np.array([1, 2]), np.array([[0, 0, 10, 10], [100, 100, 10, 10]], dtype=float))}
        dets = {1: np.array([[0, 0, 10, 10, 0.9],         # khop GT 1
                             [1, 0, 10, 10, 0.8],         # cung GT 1, da bi ghep: sai
                             [100, 100, 10, 10, 0.7],     # khop GT 2
                             [300, 300, 10, 10, 0.6]])}   # khong khop
        s, y = cal.label_detections(dets, gt)
        self.assertEqual(s.tolist(), [0.9, 0.8, 0.7, 0.6])
        self.assertEqual(y.tolist(), [1, 0, 1, 0])

    def test_frame_without_gt_makes_all_negatives(self):
        dets = {5: np.array([[0, 0, 10, 10, 0.5]])}
        s, y = cal.label_detections(dets, {})
        self.assertEqual(y.tolist(), [0])


class IsotonicTest(unittest.TestCase):
    def test_matches_bruteforce_on_small_arrays(self):
        rng = np.random.default_rng(3)
        for _ in range(60):
            n = int(rng.integers(2, 9))
            scores = np.sort(rng.random(n))                              # diem phan biet
            labels = (rng.random(n) < 0.5).astype(float)
            c = cal.fit_isotonic(scores, labels)
            got = cal.apply_calibration(c, scores)
            want = brute_isotonic(labels)
            np.testing.assert_allclose(got, want, atol=1e-9)

    def test_monotone_and_probability_range(self):
        rng = np.random.default_rng(0)
        s = rng.random(5000)
        y = (rng.random(5000) < s ** 2).astype(float)                    # xac suat that = s^2
        c = cal.fit_isotonic(s, y)
        self.assertTrue(np.all(np.diff(c["y"]) >= -1e-12))
        grid = np.linspace(0.05, 0.95, 10)
        p = cal.apply_calibration(c, grid)
        self.assertTrue(np.all(np.diff(p) >= -1e-12))
        self.assertTrue(np.all((p >= 0) & (p <= 1)))
        np.testing.assert_allclose(p, grid ** 2, atol=0.12)              # gan xac suat that, cho phep nhieu mau
        self.assertEqual((c["n"], c["n_pos"]), (5000, int(y.sum())))

    def test_ties_are_pooled_not_split(self):
        c = cal.fit_isotonic([0.5, 0.5, 0.5, 0.9], [1, 0, 0, 1])
        self.assertEqual(c["x"], [0.5, 0.9])
        np.testing.assert_allclose(c["y"], [1 / 3, 1.0])
        np.testing.assert_allclose(cal.apply_calibration(c, [0.5]), [1 / 3])

    def test_apply_below_between_and_above_range(self):
        c = cal.fit_isotonic([0.2, 0.4, 0.6, 0.8], [0, 0, 1, 1])
        # khoi i phu khoang (x[i-1], x[i]]; duoi khoang dau lay khoi dau, tren khoang cuoi lay khoi cuoi
        p = cal.apply_calibration(c, [0.0, 0.2, 0.3, 0.5, 0.7, 0.99])
        np.testing.assert_allclose(p, [0, 0, 0, 1, 1, 1])
        self.assertTrue(np.all(np.diff(p) >= 0))

    def test_empty_input_rejected(self):
        with self.assertRaises(ValueError):
            cal.fit_isotonic([], [])

    def test_calibrate_dets_changes_only_scores(self):
        c = {"x": [0.5, 1.0], "y": [0.1, 0.9], "n": 2, "n_pos": 1}
        d = {3: np.array([[1.0, 2.0, 3.0, 4.0, 0.3], [5.0, 6.0, 7.0, 8.0, 0.8]])}
        out = cal.calibrate_dets(c, d)
        np.testing.assert_allclose(out[3][:, :4], d[3][:, :4])
        np.testing.assert_allclose(out[3][:, 4], [0.1, 0.9])
        np.testing.assert_allclose(d[3][:, 4], [0.3, 0.8])            # dau vao khong bi sua


if __name__ == "__main__":
    unittest.main(verbosity=2)
