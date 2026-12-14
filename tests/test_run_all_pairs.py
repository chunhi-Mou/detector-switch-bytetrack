"""Kiem tra run_all_pairs.py: hai giai doan dev/main, bien delta, hieu chinh, Holm, tom tat; tren du lieu gia (dung lai tien ich cua test_run_replay).
Chay: python test_run_all_pairs.py   (khong can du lieu that, khong can mang)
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


def load_test(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(os.path.abspath(__file__)), name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


trr = load_test("test_run_replay")
rap = load("run_all_pairs")


class AllPairsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        cat = []
        # moi detector hoan hao voi diem khac nhau; hai bo: sportsmot_dev (1 clip) va sportsmot_main (2 clip, 2 cum)
        for det, score in (("D1", 0.9), ("D2", 0.8), ("D3", 0.75)):
            for dataset, clips in (("sportsmot_dev", [("dev0", "cd")]), ("sportsmot_main", [("m0", "c0"), ("m1", "c1")])):
                for clip, cluster in clips:
                    entry = trr.write_clip(self.root, dataset, clip, cluster, 160, det, score)
                    if det == "D1":
                        cat.append(entry)
        self.catalog_path = os.path.join(self.root, "catalog.json")
        with open(self.catalog_path, "w", encoding="utf-8") as f:
            json.dump(cat, f)
        self.out = os.path.join(self.root, "out")

    def tearDown(self):
        self.tmp.cleanup()

    def argv(self, stage, *extra):
        return ["--stage", stage, "--detectors", "D1,D2,D3", "--dets-root", os.path.join(self.root, "dets"),
                "--raw-root", os.path.join(self.root, "raw"), "--catalog", self.catalog_path, "--out-dir", self.out, *extra]

    def test_pairs_of(self):
        self.assertEqual(rap.pairs_of(["a", "b", "c"]), [("a", "b"), ("a", "c"), ("b", "c")])

    def test_dev_then_main(self):
        self.assertEqual(rap.main(self.argv("dev")), 0)
        with open(os.path.join(self.out, "deltas.json"), encoding="utf-8") as f:
            deltas = json.load(f)
        self.assertEqual(sorted(deltas), ["D1|D2", "D1|D3", "D2|D3"])
        # detector hoan hao: AA = BB = 0 -> khoang cach 0 nen delta = san 1.0
        self.assertTrue(all(v["delta"] == 1.0 and v["gap_dev"] == 0.0 for v in deltas.values()))
        for d in ("D1", "D2", "D3"):
            with open(os.path.join(self.out, f"calib_{d}.json"), encoding="utf-8") as f:
                cal = json.load(f)
            self.assertEqual(cal["fitted_on"], "sportsmot_dev")
            self.assertGreater(cal["n"], 0)
            self.assertAlmostEqual(cal["y"][-1], 1.0)                      # detection hoan hao: moi diem deu dung

        self.assertEqual(rap.main(self.argv("main", "--deltas", os.path.join(self.out, "deltas.json"), "--n-boot", "100")), 0)
        with open(os.path.join(self.out, "summary_main.json"), encoding="utf-8") as f:
            s = json.load(f)
        per = s["table"]["sportsmot_main"]
        self.assertEqual(sorted(per), ["D1|D2", "D1|D3", "D2|D3"])
        for k, r in per.items():
            self.assertEqual((r["n_events"], r["n_clusters"]), (4, 2))     # 2 clip x 2 diem chuyen, 2 cum
            self.assertAlmostEqual(r["interaction"], 0.0)
            self.assertEqual(r["decision"], "tuong duong")                  # KTC = {0} nam trong [-1, 1]
            self.assertIn("p_holm", r)
        self.assertEqual(s["table"]["indoor"]["D1|D2"], {"n_events": 0})    # bo khong co clip trong catalog
        self.assertTrue(os.path.isfile(os.path.join(self.out, "summary_main.md")))
        with open(os.path.join(self.out, "summary_main.md"), encoding="utf-8") as f:
            self.assertIn("| D1 / D2 |", f.read())

    def test_main_with_calibrated_scores(self):
        rap.main(self.argv("dev"))
        self.assertEqual(rap.main(self.argv("main", "--deltas", os.path.join(self.out, "deltas.json"), "--calibrated", "--n-boot", "50")), 0)
        self.assertTrue(os.path.isfile(os.path.join(self.out, "summary_main_cal.json")))
        with open(os.path.join(self.out, "summary_main_cal.json"), encoding="utf-8") as f:
            self.assertTrue(json.load(f)["calibrated"])

    def test_resume_reuses_finished_pairs_and_gives_identical_summary(self):
        rap.main(self.argv("dev"))
        dl = os.path.join(self.out, "deltas.json")
        rap.main(self.argv("main", "--deltas", dl, "--n-boot", "100"))
        with open(os.path.join(self.out, "summary_main.json"), encoding="utf-8") as f:
            clean = json.load(f)
        os.remove(os.path.join(self.out, "summary_main.json"))
        os.remove(os.path.join(self.out, "rows_main_D2__D3.csv"))                 # mo phong phien bi giet: con hai cap, mat mot cap
        calls = []
        orig = rap.rr.run

        def spy(catalog, dets_root, raw_root, a, b, *args, **kw):
            calls.append((a, b))
            return orig(catalog, dets_root, raw_root, a, b, *args, **kw)

        rap.rr.run = spy
        try:
            self.assertEqual(rap.main(self.argv("main", "--deltas", dl, "--n-boot", "100")), 0)
        finally:
            rap.rr.run = orig
        self.assertEqual(calls, [("D2", "D3")])                                    # chi tinh lai cap thieu
        with open(os.path.join(self.out, "summary_main.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f), clean)                                 # giong het ban chay sach (doc lai CSV khong doi kieu so)
        calls.clear()
        rap.rr.run = spy
        try:
            rap.main(self.argv("main", "--deltas", dl, "--n-boot", "10", "--no-resume"))
        finally:
            rap.rr.run = orig
        self.assertEqual(len(calls), 3)                                           # --no-resume tinh lai ca ba cap
        self.assertFalse([f for f in os.listdir(self.out) if f.endswith(".tmp")])  # khong de lai tep tam

    def test_window_variant_uses_suffix_and_shorter_window(self):
        rap.main(self.argv("dev"))
        dl = os.path.join(self.out, "deltas.json")
        rap.main(self.argv("main", "--deltas", dl, "--n-boot", "10"))
        rap.main(self.argv("main", "--deltas", dl, "--n-boot", "10", "--window-s", "0.5"))
        base = rap.read_rows(os.path.join(self.out, "rows_main_D1__D2.csv"))
        half = rap.read_rows(os.path.join(self.out, "rows_main_D1__D2_w0.5.csv"))
        self.assertTrue(os.path.isfile(os.path.join(self.out, "summary_main_w0.5.json")))
        self.assertGreater(len(half), 0)
        self.assertLess(max(r["window"] for r in half), min(r["window"] for r in base))   # 0,5 giay < 1 giay

    def test_main_requires_deltas_and_two_detectors(self):
        self.assertEqual(rap.main(self.argv("main")), 2)
        argv = self.argv("dev")
        argv[argv.index("--detectors") + 1] = "D1"
        self.assertEqual(rap.main(argv), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
