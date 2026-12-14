"""Kiem tra run_replay.py: doc detection NPZ + gt (dau phay / khoang trang), chay bon lich su, ghi CSV va thong ke; song song bang tien trinh.
Chay: python test_run_replay.py   (khong can du lieu that, khong can mang)
Vao: khong. Ra: in OK hoac loi cua unittest.
"""
import csv
import importlib.util
import json
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod            # de pickle tim duoc ham khi chay song song bang tien trinh con
    spec.loader.exec_module(mod)
    return mod


rr = load("run_replay")
ds = load("det_store")


def gt_boxes(f, k, vx=2.0):
    return [100 + 300 * k + vx * f, 100 + 50 * k, 40.0, 80.0]


def write_clip(root, dataset, clip, cluster, n, detector, score, fmt="comma", fps=25.0, drop=lambda f, k: False):
    """Ghi gt (mot lan) va detection NPZ cua mot detector. Detection = hop gt hoan hao voi diem `score`."""
    raw_dir = os.path.join(root, "raw", rr.DATASET_DIR[dataset], "gt")
    os.makedirs(raw_dir, exist_ok=True)
    gt_path = os.path.join(raw_dir, f"{clip}.txt")
    if not os.path.exists(gt_path):
        sep = "," if fmt == "comma" else " "
        with open(gt_path, "w", encoding="utf-8") as f:
            for fr in range(1, n + 1):
                for k in range(3):
                    x, y, w, h = gt_boxes(fr, k)
                    f.write(sep.join(str(v) for v in (fr, k + 1, x, y, w, h, 1, 1, 1)) + "\n")
    frames, boxes, scores = [], [], []
    for fr in range(1, n + 1):
        for k in range(3):
            if not drop(fr, k):
                frames.append(fr)
                boxes.append(gt_boxes(fr, k))
                scores.append(score)
    out = os.path.join(root, "dets", detector, dataset)
    os.makedirs(out, exist_ok=True)
    meta = {"n_frames": n, "dataset": dataset, "clip_id": clip, "cluster": cluster}
    if fps:
        meta["fps"] = fps
    ds.save_dets(os.path.join(out, clip.replace("/", "__") + ".npz"), frames, boxes, scores, meta)
    return {"dataset": dataset, "clip_id": clip, "cluster": cluster, "media": "x", "media_type": "images",
            "gt": f"gt/{clip}.txt", "role": "main"}


class ReplayDriverTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        cat = []
        for i, (fmt, fps) in enumerate((("comma", 25.0), ("space", 25.0), ("comma", 20.0))):
            clip = f"clip{i}"
            cat.append(write_clip(self.root, "sportsmot_main", clip, f"c{i}", 160, "A", 0.9, fmt, fps))
            write_clip(self.root, "sportsmot_main", clip, f"c{i}", 160, "B", 0.75, fmt, fps)
        self.catalog = os.path.join(self.root, "catalog.json")
        with open(self.catalog, "w", encoding="utf-8") as f:
            json.dump(cat, f)

    def tearDown(self):
        self.tmp.cleanup()

    def argv(self, *extra):
        return ["--dets-root", os.path.join(self.root, "dets"), "--raw-root", os.path.join(self.root, "raw"), "--catalog", self.catalog,
                "--a", "A", "--b", "B", "--datasets", "sportsmot_main", "--out", os.path.join(self.root, "rows.csv"), *extra]

    def read_rows(self):
        with open(os.path.join(self.root, "rows.csv"), encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def test_end_to_end_perfect_detectors_have_no_breaks(self):
        self.assertEqual(rr.main(self.argv("--analyze", os.path.join(self.root, "summary.json"), "--n-boot", "50")), 0)
        rows = self.read_rows()
        # clip 0, 1: fps 25 -> diem chuyen 51 va 101 (160 khung); clip 2: fps 20 -> 41, 81, 121 (W = 20: 121 + 19 = 140 <= 160; 161 > 160)
        by_clip = {}
        for r in rows:
            by_clip.setdefault(r["clip"], set()).add(int(r["t"]))
        self.assertEqual(by_clip["clip0"], {51, 101})
        self.assertEqual(by_clip["clip1"], {51, 101})
        self.assertEqual(by_clip["clip2"], {41, 81, 121})
        self.assertEqual(len(rows), (2 + 2 + 3) * 4)
        self.assertTrue(all(int(r["n_support"]) == 3 and int(r["new"]) == 0 and int(r["swap"]) == 0 and int(r["misses"]) == 0 for r in rows))
        with open(os.path.join(self.root, "summary.json"), encoding="utf-8") as f:
            s = json.load(f)
        res = s["per_dataset"]["sportsmot_main"]
        self.assertEqual((res["n_events"], res["n_clusters"], res["n_objects"]), (7, 3, 21))
        self.assertAlmostEqual(res["interaction"], 0.0)
        self.assertEqual(s["tracker"]["track_thresh"], 0.6)

    def test_parallel_matches_serial(self):
        self.assertEqual(rr.main(self.argv()), 0)
        serial = self.read_rows()
        self.assertEqual(rr.main(self.argv("--workers", "2")), 0)
        parallel = self.read_rows()
        key = lambda r: (r["clip"], int(r["t"]), r["P"], r["Q"])  # noqa: E731
        self.assertEqual(sorted(serial, key=key), sorted(parallel, key=key))

    def test_same_detector_for_a_and_b_is_rejected(self):
        argv = self.argv()
        argv[argv.index("--b") + 1] = "A"
        with self.assertRaises(ValueError):
            rr.main(argv)

    def test_mismatched_frame_counts_fail_loudly(self):
        with open(self.catalog, encoding="utf-8") as f:
            cat = json.load(f)
        write_clip(self.root, "sportsmot_main", "clipX", "cx", 160, "A", 0.9)
        write_clip(self.root, "sportsmot_main", "clipX", "cx", 150, "B", 0.9)     # B co it khung hon
        cat.append({"dataset": "sportsmot_main", "clip_id": "clipX", "cluster": "cx", "gt": "gt/clipX.txt"})
        with open(self.catalog, "w", encoding="utf-8") as f:
            json.dump(cat, f)
        with self.assertRaises(ValueError):
            rr.main(self.argv())

    def test_calibration_map_replaces_raw_scores(self):
        # detector C co diem tho 0.5 (duoi nguong tao track 0.7): khong tao duoc track nao -> tap chung rong;
        # anh xa hieu chinh dua 0.5 len 0.9 thi C tao duoc track -> tap chung day du
        for i in range(3):
            write_clip(self.root, "sportsmot_main", f"clip{i}", f"c{i}", 160, "C", 0.5, ("comma", "space", "comma")[i], (25.0, 25.0, 20.0)[i])
        base = ["--dets-root", os.path.join(self.root, "dets"), "--raw-root", os.path.join(self.root, "raw"), "--catalog", self.catalog,
                "--a", "A", "--b", "C", "--datasets", "sportsmot_main", "--out", os.path.join(self.root, "rows.csv")]
        self.assertEqual(rr.main(base), 0)
        self.assertTrue(all(int(r["n_support"]) == 0 for r in self.read_rows()))
        cal_path = os.path.join(self.root, "cal_c.json")
        with open(cal_path, "w", encoding="utf-8") as f:
            json.dump({"x": [1.0], "y": [0.9], "n": 10, "n_pos": 9}, f)
        self.assertEqual(rr.main(base + ["--calib-b", cal_path, "--analyze", os.path.join(self.root, "s.json"), "--n-boot", "20"]), 0)
        self.assertTrue(all(int(r["n_support"]) == 3 for r in self.read_rows()))
        with open(os.path.join(self.root, "s.json"), encoding="utf-8") as f:
            s = json.load(f)
        self.assertEqual(s["calibrated"], {"A": False, "B": True})

    def test_score_scale_only_changes_detector_b(self):
        # B voi diem 0.75 nhan 0.5 = 0.375: tracker chi con tang thap, khong tao duoc track o lich su B -> tap chung rong
        self.assertEqual(rr.main(self.argv("--score-scale-b", "0.5")), 0)
        rows = self.read_rows()
        self.assertTrue(all(int(r["n_support"]) == 0 for r in rows))


if __name__ == "__main__":
    unittest.main(verbosity=2)
