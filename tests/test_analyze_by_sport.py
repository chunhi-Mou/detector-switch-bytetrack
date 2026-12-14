"""Kiem tra analyze_by_sport.py: tach theo mon dung cum, dung delta cua cap, Holm theo mon, tong cac mon khop phan tich chinh khi chi co mot mon.
Chay: python test_analyze_by_sport.py   (khong can mang)
Vao: khong. Ra: in OK hoac loi cua unittest.
"""
import importlib.util
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, HERE)


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


rap = load("run_all_pairs")
abs_ = load("analyze_by_sport")
ac = sys.modules["analyze_contrasts"]


def make_rows(a, b, clusters, breaks):
    """moi cum mot clip, hai diem chuyen; breaks[cum] = (AA, AB, BA, BB) so doi danh tinh tren 10 doi tuong."""
    rows = []
    for ci, cl in enumerate(clusters):
        for t in (51, 101):
            for h, (p, q) in zip(("AA", "AB", "BA", "BB"), ((a, a), (a, b), (b, a), (b, b))):
                new = breaks[cl]["AA AB BA BB".split().index(h)]
                rows.append({"dataset": "sportsmot_main", "cluster": cl, "clip": f"{cl}_c001", "fps": 25.0, "t": t, "P": p, "Q": q, "window": 25,
                             "n_support": 10, "new": new, "swap": 0, "misses": 0, "obj_frames": 250, "A": a, "B": b})
    return rows


class SportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = self.tmp.name
        with open(os.path.join(t, "roles.csv"), "w", encoding="utf-8") as f:
            f.write("split,source_id,clip,sport,frames,role\n")
            for s, sp in (("s1", "basketball"), ("s2", "basketball"), ("s3", "football"), ("s4", "football")):
                f.write(f"val,{s},{s}_c001,{sp},100,main\n")
        br = {"s1": (1, 3, 1, 1), "s2": (1, 3, 1, 1), "s3": (1, 1, 1, 1), "s4": (1, 1, 1, 1)}      # basketball: AB-BB = 2 va BA-AA = 0 -> I = 10 / 100 * ... ; football: 0
        rap.write_rows(os.path.join(t, "rows_main_X__Y.csv"), make_rows("X", "Y", ["s1", "s2", "s3", "s4"], br), "X", "Y")
        self.deltas = {"X|Y": {"delta": 1.0}}
        self.t = t

    def tearDown(self):
        self.tmp.cleanup()

    def test_split_matches_manual_and_uses_pair_delta(self):
        tab = abs_.analyze_by_sport(self.t, ["X", "Y"], os.path.join(self.t, "roles.csv"), self.deltas, n_boot=50)
        self.assertEqual(sorted(tab), ["basketball", "football"])
        b, f = tab["basketball"]["X|Y"], tab["football"]["X|Y"]
        self.assertEqual((b["n_clusters"], f["n_clusters"]), (2, 2))
        # basketball: tuong tac = (100*((3-1)+(1-1))/2) * 4 diem chuyen/ (4*10 doi tuong) = 100 * (2+0)/2 / 10 = 10 lan doi tren 100 doi tuong
        self.assertAlmostEqual(b["interaction"], 10.0)
        self.assertAlmostEqual(f["interaction"], 0.0)
        self.assertEqual((b["delta"], f["delta"]), (1.0, 1.0))
        self.assertEqual(f["decision"], "tuong duong")
        self.assertIn("p_holm", b)

    def test_cli_writes_json_and_markdown(self):
        out = os.path.join(self.t, "out")
        with open(os.path.join(self.t, "d.json"), "w", encoding="utf-8") as f:
            json.dump(self.deltas, f)
        rc = abs_.main(["--rows-dir", self.t, "--detectors", "X,Y", "--roles", os.path.join(self.t, "roles.csv"),
                        "--deltas", os.path.join(self.t, "d.json"), "--out-dir", out, "--n-boot", "20"])
        self.assertEqual(rc, 0)
        self.assertTrue(os.path.isfile(os.path.join(out, "summary_by_sport.json")))
        with open(os.path.join(out, "summary_by_sport.md"), encoding="utf-8") as f:
            txt = f.read()
        self.assertIn("## basketball", txt)
        self.assertIn("| X / Y |", txt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
