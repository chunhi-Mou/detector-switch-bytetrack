"""Kiem tra eval_all_ap.py va cac ham gop AP moi trong eval_det.py: _match_frame nhanh = ban cu (brute force), AP gop nhieu clip = AP cua cac khung noi lai,
max_frame bo khung thua, CLI tren bo du lieu gia.
Chay: python test_eval_all_ap.py   (khong can mang)
Vao: khong. Ra: in OK hoac loi cua unittest.
"""
import importlib.util
import json
import os
import tempfile
import unittest

import numpy as np

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ed, ds_mod, ea = load("eval_det"), load("det_store"), load("eval_all_ap")


def brute_match(d, gboxes, thrs):
    """Ban goc (truoc khi toi uu): vong lap tren moi detection."""
    tp = np.zeros((len(thrs), len(d)), dtype=bool)
    if len(d) == 0 or len(gboxes) == 0:
        return tp
    iou = ed._iou(d[:, :4], gboxes)
    for ti, thr in enumerate(thrs):
        used = np.zeros(len(gboxes), dtype=bool)
        for i in range(len(d)):
            cand = np.where(~used, iou[i], -1.0)
            j = int(cand.argmax())
            if cand[j] >= thr:
                used[j] = True
                tp[ti, i] = True
    return tp


def rand_frame(rng, n_gt, n_det):
    g = np.c_[rng.uniform(0, 600, (n_gt, 2)), rng.uniform(20, 80, (n_gt, 2))]
    pick = rng.integers(0, max(n_gt, 1), n_det)
    d = g[pick] + rng.normal(0, 6, (n_det, 4)) if n_gt else np.c_[rng.uniform(0, 600, (n_det, 2)), rng.uniform(20, 80, (n_det, 2))]
    d[:, 2:] = np.abs(d[:, 2:]) + 5
    s = np.sort(rng.uniform(0.01, 1, n_det))[::-1]
    return np.c_[d, s], g


class MatchTest(unittest.TestCase):
    def test_fast_match_equals_brute_force(self):
        rng = np.random.default_rng(0)
        for _ in range(60):
            d, g = rand_frame(rng, int(rng.integers(0, 15)), int(rng.integers(0, 80)))
            np.testing.assert_array_equal(ed._match_frame(d, g, ed.IOU_THRS), brute_match(d, g, ed.IOU_THRS))


class PartsTest(unittest.TestCase):
    def make_clip(self, rng, n_frames):
        dets, gt = {}, {}
        for f in range(1, n_frames + 1):
            d, g = rand_frame(rng, 6, 30)
            dets[f] = d
            gt[f] = (np.arange(6), g)
        return dets, gt

    def test_pooled_parts_equal_average_precision_of_concatenated_frames(self):
        rng = np.random.default_rng(1)
        (d1, g1), (d2, g2) = self.make_clip(rng, 8), self.make_clip(rng, 5)
        pooled = ed.ap_from_parts([ed.clip_parts(d1, g1), ed.clip_parts(d2, g2)])
        off = 100
        dd, gg = dict(d1), dict(g1)
        dd.update({f + off: v for f, v in d2.items()})
        gg.update({f + off: v for f, v in g2.items()})
        merged = ed.average_precision(dd, gg)
        for k in ("AP", "AP50", "AP75", "n_gt", "n_det"):
            self.assertAlmostEqual(pooled[k], merged[k], places=9)

    def test_max_frame_drops_extra_frames(self):
        rng = np.random.default_rng(2)
        d, g = self.make_clip(rng, 6)
        full = ed.clip_parts(d, g)
        cut = ed.clip_parts(d, g, max_frame=5)
        self.assertEqual(cut[2], full[2] - 6)                   # moi khung 6 doi tuong
        self.assertEqual(cut[0].shape[0], full[0].shape[0] - 30)

    def test_perfect_detections_ap_one(self):
        g = {1: (np.array([1, 2]), np.array([[10.0, 10, 30, 60], [100, 50, 40, 80]]))}
        d = {1: np.array([[10.0, 10, 30, 60, 0.9], [100, 50, 40, 80, 0.8]])}
        r = ed.average_precision(d, g)
        self.assertAlmostEqual(r["AP"], 1.0)


class CliTest(unittest.TestCase):
    def test_cli_on_fake_dataset(self):
        with tempfile.TemporaryDirectory() as t:
            raw = os.path.join(t, "raw", "trackid3x3-indoor-raw", "c1")
            os.makedirs(raw)
            with open(os.path.join(raw, "gt.txt"), "w") as f:
                for fr in (1, 2, 3):
                    f.write(f"{fr},1,10,10,30,60,1,1,1\n{fr},2,100,50,40,80,1,1,1\n")
            for det, score in (("good", 0.9), ("bad", 0.9)):
                dd = os.path.join(t, "dets", det, "indoor")
                os.makedirs(dd)
                boxes = [[10.0, 10, 30, 60], [100, 50, 40, 80]] if det == "good" else [[300.0, 300, 30, 60]]
                fr, tl, sc = [], [], []
                for k in (1, 2, 3):
                    for b in boxes:
                        fr.append(k), tl.append(b), sc.append(score)
                ds_mod.save_dets(os.path.join(dd, "c1.npz"), fr, tl, sc, {"n_frames": 3})
            cat = os.path.join(t, "catalog.json")
            json.dump([{"dataset": "indoor", "clip_id": "c1", "cluster": "s", "gt": "c1/gt.txt", "gt_max_frame": 3}], open(cat, "w"))
            out = os.path.join(t, "ap.json")
            rc = ea.main(["--dets-root", os.path.join(t, "dets"), "--raw-root", os.path.join(t, "raw"), "--catalog", cat, "--detectors", "good,bad",
                          "--datasets", "indoor", "--out", out, "--md", os.path.join(t, "ap.md")])
            self.assertEqual(rc, 0)
            res = json.load(open(out))
            self.assertAlmostEqual(res["good"]["indoor"]["AP"], 1.0)
            self.assertEqual(res["bad"]["indoor"]["AP"], 0.0)
            self.assertEqual((res["good"]["indoor"]["n_gt"], res["good"]["indoor"]["n_clips"]), (6, 1))


if __name__ == "__main__":
    unittest.main(verbosity=2)
