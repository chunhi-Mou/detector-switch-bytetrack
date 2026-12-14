"""Kiem tra analyze_contrasts.py bang dong gia co dap an biet truoc.
Chay: python test_analyze_contrasts.py   (khong can du lieu that, khong can mang)
Vao: khong. Ra: in OK hoac loi cua unittest.
"""
import importlib.util
import os
import unittest

import numpy as np

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
spec = importlib.util.spec_from_file_location("ac", os.path.join(HERE, "analyze_contrasts.py"))
ac = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ac)


def event(cluster, clip, t, n, aa, ab, ba, bb, new_share=1.0):
    rows = []
    for (p, q), v in {("A", "A"): aa, ("A", "B"): ab, ("B", "A"): ba, ("B", "B"): bb}.items():
        new = int(round(v * new_share))
        rows.append({"cluster": cluster, "clip": clip, "t": t, "P": p, "Q": q, "n_support": n, "new": new, "swap": v - new,
                     "misses": 0, "obj_frames": n * 25})
    return rows


class AnalyzeTest(unittest.TestCase):
    def test_known_interaction_and_contrasts(self):
        # moi diem chuyen: n = 4; AA = 0, BB = 1, AB = 3, BA = 2  -> tuong phan 1 = 2, tuong phan 2 = 2, tuong tac = 2 tren moi 4 doi tuong
        rows = []
        for c in range(6):
            for t in (51, 101):
                rows += event(f"c{c}", f"clip{c}", t, 4, 0, 3, 2, 1)
        res = ac.analyze(rows, n_boot=300, seed=1)
        self.assertEqual((res["n_events"], res["n_clusters"], res["n_objects"]), (12, 6, 48))
        self.assertAlmostEqual(res["contrast_A_to_B"], 100 * 2 / 4)
        self.assertAlmostEqual(res["contrast_B_to_A"], 100 * 2 / 4)
        self.assertAlmostEqual(res["interaction"], 50.0)
        self.assertAlmostEqual(res["additivity_gap"], 0.0)
        self.assertAlmostEqual(res["rate_AA"], 0.0)
        self.assertAlmostEqual(res["rate_BB"], 25.0)
        self.assertAlmostEqual(res["baseline_gap_abs"], 25.0)
        lo, hi = res["ci"]["interaction"]
        self.assertAlmostEqual(lo, 50.0)                       # moi cum giong nhau: CI suy bien
        self.assertAlmostEqual(hi, 50.0)

    def test_additive_effects_give_zero_interaction(self):
        # tac dong cong duoc: b(P->Q) = f(P) + g(Q): AA = 1, AB = 3, BA = 2, BB = 4 -> (3 - 4) + (2 - 1) = 0
        rows = []
        for c in range(5):
            rows += event(f"c{c}", f"x{c}", 51, 5, 1, 3, 2, 4)
        res = ac.analyze(rows, n_boot=200, seed=0)
        self.assertAlmostEqual(res["interaction"], 0.0)
        self.assertAlmostEqual(res["additivity_gap"], 100 * ((3 - 4) - (2 - 1)) / 5)

    def test_weighting_by_objects_not_by_events(self):
        rows = event("a", "c1", 51, 10, 0, 10, 10, 0) + event("b", "c2", 51, 1, 0, 0, 0, 0)
        res = ac.analyze(rows, n_boot=50, seed=0)
        self.assertAlmostEqual(res["interaction"], 100 * (10 + 10) / 2 / 11)      # gop theo n, khong lay trung binh tung diem

    def test_bootstrap_is_by_cluster_and_deterministic(self):
        rows = []
        for c, v in enumerate([0, 4, 0, 4, 2, 2]):
            rows += event(f"c{c}", f"x{c}", 51, 4, 0, v, v, 0)
        r1 = ac.analyze(rows, n_boot=500, seed=7)
        r2 = ac.analyze(rows, n_boot=500, seed=7)
        self.assertEqual(r1["ci"], r2["ci"])
        lo, hi = r1["ci"]["interaction"]
        self.assertLess(lo, r1["interaction"])
        self.assertGreater(hi, r1["interaction"])
        # nhieu clip cung mot cum khong lam hep CI: gap doi so clip, cung cum, thi CI khong doi
        rows2 = []
        for c, v in enumerate([0, 4, 0, 4, 2, 2]):
            rows2 += event(f"c{c}", f"x{c}", 51, 4, 0, v, v, 0) + event(f"c{c}", f"y{c}", 51, 4, 0, v, v, 0)
        r3 = ac.analyze(rows2, n_boot=500, seed=7)
        self.assertEqual(r3["ci"]["interaction"], r1["ci"]["interaction"])

    def test_empty_support_events_are_dropped_and_missing_history_raises(self):
        rows = event("a", "c1", 51, 0, 0, 0, 0, 0) + event("a", "c2", 51, 4, 0, 1, 1, 0)
        self.assertEqual(ac.analyze(rows, n_boot=20)["n_events"], 1)
        bad = event("a", "c1", 51, 4, 0, 1, 1, 0)[:3]
        with self.assertRaises(ValueError):
            ac.analyze(bad)
        mismatch = event("a", "c1", 51, 4, 0, 1, 1, 0)
        mismatch[0]["n_support"] = 5
        with self.assertRaises(ValueError):
            ac.analyze(mismatch)

    def test_bootstrap_p_value_and_holm(self):
        self.assertAlmostEqual(ac.bootstrap_p([1.0] * 99), 2 * 1 / 100)           # moi mau > 0: p nho nhat co the
        self.assertAlmostEqual(ac.bootstrap_p([-1.0, 1.0] * 50), 1.0, places=1)    # cach deu hai ben 0: p lon
        self.assertTrue(np.isnan(ac.bootstrap_p([])))
        rows = []
        for c in range(8):
            rows += event(f"c{c}", f"x{c}", 51, 4, 0, 3, 3, 0)                      # tuong tac duong ro rang o moi cum
        res = ac.analyze(rows, n_boot=500, seed=0)
        self.assertLess(res["p_two_sided"], 0.01)
        # Holm: p = [0.01, 0.04, 0.03] -> sap xep 0.01, 0.03, 0.04 -> 3*0.01 = 0.03; max(0.03, 2*0.03) = 0.06; max(0.06, 0.04) = 0.06
        np.testing.assert_allclose(ac.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        np.testing.assert_allclose(ac.holm([0.5, 0.9]), [1.0, 1.0])                  # p hieu chinh khong giam theo thu tu sap xep

    def test_equivalence_decision(self):
        self.assertEqual(ac.equivalence(0.1, (-0.3, 0.4), delta=0.5), "tuong duong")
        self.assertEqual(ac.equivalence(1.0, (0.4, 1.6), delta=0.5), "khac")
        self.assertEqual(ac.equivalence(0.2, (-0.2, 0.9), delta=0.5), "chua du bang chung")
        self.assertEqual(ac.equivalence(-1.0, (-1.6, -0.4), delta=2.0), "tuong duong")   # CI trong bien nen tuong duong, du khac 0


if __name__ == "__main__":
    unittest.main(verbosity=2)
