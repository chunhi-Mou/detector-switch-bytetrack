"""Kiem tra replay_core.py: ghep GT-tracker, luoi diem chuyen, dem doi danh tinh, tap chung, dieu phoi bon lich su.
Chay: python test_replay_core.py   (khong can du lieu that, khong can mang)
Vao: khong. Ra: in OK hoac loi cua unittest.
"""
import importlib.util
import os
import unittest

import numpy as np

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
spec = importlib.util.spec_from_file_location("rc", os.path.join(HERE, "replay_core.py"))
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)

A, B = "A", "B"
SCORE = {A: 0.91, B: 0.92}


class StubTracker:
    """Tracker gia khong co trang thai: id = chi so doi tuong (xep theo x) + 100 neu detection den tu B. Dung de kiem tra dieu phoi."""

    def __init__(self, fps):
        self.frame = 0

    def update(self, dets):
        dets = np.asarray(dets).reshape(-1, 5)
        order = np.argsort(dets[:, 0])
        ids = np.array([int(i) + 1 + (100 if abs(dets[o, 4] - SCORE[B]) < 1e-6 else 0) for i, o in enumerate(order)], dtype=int)
        return ids, dets[order][:, :4]

    def snapshot(self):
        return StubTracker(0)


def make_gt(n_frames, n_obj=3, vx=2.0):
    gt = {}
    for f in range(1, n_frames + 1):
        ids = np.arange(1, n_obj + 1)
        boxes = np.array([[100 + 300 * k + vx * f, 100 + 50 * k, 40.0, 80.0] for k in range(n_obj)])
        gt[f] = (ids, boxes)
    return gt


def make_dets(gt, score, skip=lambda f, k: False):
    out = {}
    for f, (ids, boxes) in gt.items():
        rows = [list(boxes[k]) + [score] for k in range(len(ids)) if not skip(f, k)]
        out[f] = np.array(rows, dtype=float).reshape(-1, 5)
    return out


class UnitTests(unittest.TestCase):
    def test_iou_matrix_known_values(self):
        iou = rc.iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 0, 10, 10], [20, 20, 5, 5]])
        self.assertAlmostEqual(iou[0, 0], 1.0)
        self.assertAlmostEqual(iou[0, 1], 50 / 150)
        self.assertAlmostEqual(iou[0, 2], 0.0)

    def test_match_frame_keeps_previous_pair_and_respects_threshold(self):
        gt_ids = np.array([1, 2])
        gt_box = np.array([[0, 0, 10, 10], [4, 0, 10, 10]], dtype=float)       # hai GT chong nhau nhieu
        trk_ids = np.array([7, 8])
        trk_box = np.array([[0, 0, 10, 10], [4, 0, 10, 10]], dtype=float)
        m = rc.match_frame(gt_ids, gt_box, trk_ids, trk_box, prev={})
        self.assertEqual(m, {1: 7, 2: 8})
        # giu cap cu: GT 1 truoc do ghep voi tracker 8, IoU(GT1, trk8) = 6/14 < 0.5 nen khong giu; ghep lai theo Hungarian
        m2 = rc.match_frame(gt_ids, gt_box, trk_ids, trk_box, prev={1: 8, 2: 7})
        self.assertEqual(m2, {1: 7, 2: 8})
        # duoi nguong: khong ghep
        far = np.array([[100, 100, 10, 10], [200, 200, 10, 10]], dtype=float)
        self.assertEqual(rc.match_frame(gt_ids, gt_box, trk_ids, far, prev={}), {})
        # giu cap cu khi van du IoU, du Hungarian co the chon cach khac
        trk2 = np.array([[1, 0, 10, 10], [2, 0, 10, 10]], dtype=float)         # ca hai deu IoU >= 0.5 voi GT 1
        m3 = rc.match_frame(np.array([1]), np.array([[0, 0, 10, 10]], dtype=float), np.array([7, 8]), trk2, prev={1: 8})
        self.assertEqual(m3, {1: 8})

    def test_event_frames_grid(self):
        ts, w = rc.event_frames(485, 25)
        self.assertEqual(w, 25)
        self.assertEqual(ts, [51 + 50 * k for k in range(9)])                   # 51, 101, ..., 451
        self.assertTrue(all(t + w - 1 <= 485 for t in ts))
        self.assertEqual(rc.event_frames(70, 25)[0], [])                        # clip qua ngan: khong co diem chuyen
        ts20, w20 = rc.event_frames(168, 19.98)                                 # Indoor ~20 fps
        self.assertEqual((w20, ts20[0]), (20, 41))

    def test_count_window_new_swap_and_miss(self):
        support = {1, 2, 3}
        before = {1: 10, 2: 11, 3: 12}
        owner0 = {10: 1, 11: 2, 12: 3}
        gt = {f: (np.array([1, 2, 3]), np.zeros((3, 4))) for f in (100, 101, 102)}
        win = [{1: 10, 2: 12}, {1: 20, 2: 12, 3: 11}, {1: 20, 2: 12, 3: 11}]
        r = rc.count_window(support, before, owner0, win, gt, 100)
        # khung 100: doi tuong 2 lay id 12 cua doi tuong 3 (swap), doi tuong 3 khong ghep duoc (miss)
        # khung 101: doi tuong 1 co id moi 20 (new); doi tuong 3 lay id 11 cu cua doi tuong 2 (swap)
        self.assertEqual((r["new"], r["swap"], r["misses"], r["obj_frames"], r["n_support"]), (1, 2, 1, 9, 3))

    def test_object_leaving_gt_is_not_counted_as_miss(self):
        gt = {100: (np.array([1]), np.zeros((1, 4))), 101: (np.array([], dtype=int), np.zeros((0, 4)))}
        r = rc.count_window({1}, {1: 5}, {5: 1}, [{1: 5}, {}], gt, 100)
        self.assertEqual((r["misses"], r["obj_frames"], r["new"], r["swap"]), (0, 1, 0, 0))


class OrchestrationTests(unittest.TestCase):
    def test_four_histories_with_stub_tracker(self):
        n, fps = 160, 25
        gt = make_gt(n)
        dets = {A: make_dets(gt, SCORE[A]), B: make_dets(gt, SCORE[B])}
        rows = rc.replay_clip(gt, dets, (A, B), n, fps, lambda f: StubTracker(f))
        self.assertEqual(len(rows), 2 * 4)                                      # 2 diem chuyen x 4 lich su
        self.assertEqual(sorted({r["t"] for r in rows}), [51, 101])
        for r in rows:
            self.assertEqual((r["n_support"], r["misses"], r["swap"]), (3, 0, 0))
            self.assertEqual(r["new"], 0 if r["P"] == r["Q"] else 3, r)         # chi lich su doi detector moi lam doi id

    def test_support_is_common_to_both_prefixes(self):
        n, fps = 160, 25
        gt = make_gt(n)
        late_b = lambda f, k: f < 60                                            # B khong thay gi truoc khung 60  # noqa: E731
        dets = {A: make_dets(gt, SCORE[A]), B: make_dets(gt, SCORE[B], skip=late_b)}
        rows = rc.replay_clip(gt, dets, (A, B), n, fps, lambda f: StubTracker(f))
        by_t = {t: {r["n_support"] for r in rows if r["t"] == t} for t in (51, 101)}
        self.assertEqual(by_t[51], {0})                                         # tien su B o khung 50 rong: tap chung rong
        self.assertEqual(by_t[101], {3})

    def test_with_real_bytetracker_perfect_detectors_give_no_breaks(self):
        n, fps = 160, 25
        gt = make_gt(n)
        dets = {A: make_dets(gt, 0.9), B: make_dets(gt, 0.75)}                   # B diem thap hon nhung van >= 0.7 (tao track)
        rows = rc.replay_clip(gt, dets, (A, B), n, fps, rc.byte_factory())
        self.assertEqual(len(rows), 8)
        for r in rows:
            self.assertEqual((r["n_support"], r["new"], r["swap"], r["misses"]), (3, 0, 0, 0), r)

    def test_with_real_bytetracker_object_dropped_by_one_detector(self):
        n, fps = 160, 25
        gt = make_gt(n)
        drop3 = lambda f, k: k == 2 and f >= 90                                  # B bo doi tuong 3 tu khung 90  # noqa: E731
        dets = {A: make_dets(gt, 0.9), B: make_dets(gt, 0.9, skip=drop3)}
        rows = rc.replay_clip(gt, dets, (A, B), n, fps, rc.byte_factory())
        s1 = {r["n_support"] for r in rows if r["t"] == 51}
        s2 = {r["n_support"] for r in rows if r["t"] == 101}
        self.assertEqual(s1, {3})
        self.assertEqual(s2, {2})                                                # doi tuong 3 khong con trong tap chung
        for r in rows:
            self.assertEqual((r["new"], r["swap"]), (0, 0), r)


if __name__ == "__main__":
    unittest.main(verbosity=2)
