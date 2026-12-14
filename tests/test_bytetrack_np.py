"""Kiem tra bytetrack_np.py bang tinh huong biet truoc dap an (vat chuyen dong thang, bo khung, diem thap, sao chep trang thai).
Chay: python test_bytetrack_np.py   (khong can du lieu that, khong can mang)
Vao: khong. Ra: in OK hoac loi cua unittest.
"""
import importlib.util
import itertools
import os
import unittest

import numpy as np

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
spec = importlib.util.spec_from_file_location("bt", os.path.join(HERE, "bytetrack_np.py"))
bt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bt)


def box(x, y, w=40.0, h=80.0, s=0.9):
    return [x, y, w, h, s]


def best_objective(cost, thresh):
    """Toi uu bang vet can: tong chi phi ghep + (hang chua ghep + cot chua ghep) * thresh / 2."""
    n, m = cost.shape
    best = (n + m) * thresh / 2
    for k in range(1, min(n, m) + 1):
        for rows in itertools.combinations(range(n), k):
            for cols in itertools.permutations(range(m), k):
                tot = sum(cost[r, c] for r, c in zip(rows, cols)) + (n + m - 2 * k) * thresh / 2
                best = min(best, tot)
    return best


class AssignmentTest(unittest.TestCase):
    def test_matches_bruteforce_objective_and_respects_limit(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            n, m = int(rng.integers(1, 5)), int(rng.integers(1, 5))
            cost = rng.random((n, m)) * 1.4
            thresh = float(rng.choice([0.5, 0.7, 0.8]))
            matches, ua, ub = bt.linear_assignment(cost, thresh)
            got = sum(cost[i, j] for i, j in matches) + (len(ua) + len(ub)) * thresh / 2
            self.assertAlmostEqual(got, best_objective(cost, thresh), places=9)
            self.assertTrue(all(cost[i, j] <= thresh + 1e-12 for i, j in matches))
            self.assertEqual(len(matches) + len(ua), n)
            self.assertEqual(len(matches) + len(ub), m)

    def test_empty(self):
        m, ua, ub = bt.linear_assignment(np.zeros((0, 3)), 0.8)
        self.assertEqual((len(m), ua, ub), (0, [], [0, 1, 2]))
        m, ua, ub = bt.linear_assignment(np.zeros((2, 0)), 0.8)
        self.assertEqual((len(m), ua, ub), (0, [0, 1], []))


class KalmanTest(unittest.TestCase):
    def test_converges_to_constant_velocity(self):
        kf = bt.KalmanFilter()
        meas = lambda t: bt.tlwh_to_xyah([100 + 5 * t, 200, 40, 80])  # noqa: E731
        mean, cov = kf.initiate(meas(0))
        for t in range(1, 30):
            mean, cov = kf.predict(mean, cov)
            mean, cov = kf.update(mean, cov, meas(t))
        self.assertAlmostEqual(mean[4], 5.0, delta=0.2)         # van toc x uoc luong
        self.assertAlmostEqual(mean[5], 0.0, delta=0.1)
        self.assertTrue(np.allclose(cov, cov.T, atol=1e-8))
        self.assertTrue(np.all(np.linalg.eigvalsh((cov + cov.T) / 2) > -1e-9))
        px, _ = kf.predict(mean, cov)
        self.assertAlmostEqual(px[0], meas(30)[0], delta=1.5)    # du doan khung ke tiep

    def test_update_reduces_uncertainty(self):
        kf = bt.KalmanFilter()
        mean, cov = kf.initiate(bt.tlwh_to_xyah([100, 200, 40, 80]))
        mean, cov = kf.predict(mean, cov)
        _, cov2 = kf.update(mean, cov, bt.tlwh_to_xyah([100, 200, 40, 80]))
        self.assertLess(np.trace(cov2[:4, :4]), np.trace(cov[:4, :4]))


def run(tracker, frames):
    """frames: danh sach (list cac hop) -> danh sach (ids, tlwhs)."""
    return [tracker.update(np.array(f, dtype=float).reshape(-1, 5)) for f in frames]


def ids_for(out_frame, gt_boxes):
    """Gan id tracker cho tung doi tuong GT theo IoU lon nhat (>= 0.5); None neu khong co."""
    ids, tlwhs = out_frame
    res = []
    for g in gt_boxes:
        if len(ids) == 0:
            res.append(None)
            continue
        iou = bt.bbox_ious([bt.tlwh_to_tlbr(g[:4])], [bt.tlwh_to_tlbr(t) for t in tlwhs])[0]
        j = int(iou.argmax())
        res.append(int(ids[j]) if iou[j] >= 0.5 else None)
    return res


def pos(k, t, vx):
    return box(100 + 300 * k + vx * t, 100 + 50 * k)


class TrackerTest(unittest.TestCase):
    def test_constant_motion_keeps_three_ids(self):
        vxs = [2.0, -1.5, 3.0]
        tr = bt.ByteTracker(frame_rate=30)
        frames = [[pos(k, t, vxs[k]) for k in range(3)] for t in range(60)]
        outs = run(tr, frames)
        seq = [ids_for(o, f) for o, f in zip(outs, frames)]
        for k in range(3):
            self.assertEqual(len({s[k] for s in seq}), 1, f"doi tuong {k} doi id: {[s[k] for s in seq]}")
            self.assertIsNotNone(seq[0][k])
        self.assertEqual(len({s[k] for s in seq for k in range(3)}), 3)

    def test_recovers_same_id_after_short_gap(self):
        tr = bt.ByteTracker(frame_rate=30)                  # buffer 30 khung
        frames = []
        for t in range(40):
            frames.append([] if 15 <= t < 25 else [pos(0, t, 2.0)])
        outs = run(tr, frames)
        before = ids_for(outs[14], [pos(0, 14, 2.0)])[0]
        after = ids_for(outs[26], [pos(0, 26, 2.0)])[0]
        self.assertIsNotNone(before)
        self.assertEqual(before, after)

    def test_new_id_after_gap_longer_than_buffer(self):
        tr = bt.ByteTracker(frame_rate=30)
        frames = [[] if 10 <= t < 50 else [pos(0, t, 0.0)] for t in range(70)]    # 40 khung vang > 30
        outs = run(tr, frames)
        before = ids_for(outs[9], [pos(0, 9, 0.0)])[0]
        after = ids_for(outs[60], [pos(0, 60, 0.0)])[0]
        self.assertIsNotNone(before)
        self.assertNotEqual(before, after)

    def test_low_score_detection_keeps_track_but_cannot_start_one(self):
        tr = bt.ByteTracker(frame_rate=30)
        out0 = tr.update(np.array([box(100, 100, s=0.3)]))        # diem thap o khung dau: khong tao track
        self.assertEqual(len(out0[0]), 0)
        tr = bt.ByteTracker(frame_rate=30)
        frames = [[pos(0, t, 1.0)] for t in range(10)] + [[box(110 + t, 100, s=0.3)] for t in range(10)] + [[pos(0, 20, 1.0)]]
        outs = run(tr, frames)
        start = ids_for(outs[5], [pos(0, 5, 1.0)])[0]
        mid = ids_for(outs[15], [box(120 + 5, 100)])[0]
        end = ids_for(outs[20], [pos(0, 20, 1.0)])[0]
        self.assertIsNotNone(start)
        self.assertEqual(start, mid)
        self.assertEqual(start, end)

    def test_unconfirmed_track_with_one_frame_is_never_output(self):
        tr = bt.ByteTracker(frame_rate=30)
        outs = run(tr, [[pos(0, 0, 0.0)]] * 3 + [[pos(0, 0, 0.0), box(700, 300)]] + [[pos(0, 0, 0.0)]] * 3)
        for o in outs[3:]:
            self.assertTrue(all(abs(b[0] - 700) > 50 for b in o[1]), "doi tuong chi hien mot khung khong duoc xuat")

    def test_snapshot_is_independent_of_original(self):
        tr = bt.ByteTracker(frame_rate=30)
        run(tr, [[pos(0, t, 2.0)] for t in range(20)])
        snap = tr.snapshot()
        next_before = tr.next_id
        # ban sao nhan them mot doi tuong moi; ban goc thi khong
        run(snap, [[pos(0, 20 + t, 2.0), box(900, 400)] for t in range(3)])
        self.assertEqual(tr.next_id, next_before)
        self.assertGreater(snap.next_id, next_before)
        # hai ban cung tiep tuc: doi tuong cu giu cung id
        o1 = run(tr, [[pos(0, 20, 2.0)]])[0]
        o2 = run(snap, [[pos(0, 23, 2.0), box(900, 400)]])[0]
        self.assertEqual(ids_for(o1, [pos(0, 20, 2.0)])[0], ids_for(o2, [pos(0, 23, 2.0)])[0])

    def test_two_snapshots_replay_identically(self):
        tr = bt.ByteTracker(frame_rate=25)
        run(tr, [[pos(0, t, 2.0), pos(1, t, -1.0)] for t in range(30)])
        s1, s2 = tr.snapshot(), tr.snapshot()
        fr = [[pos(0, 30 + t, 2.0), pos(1, 30 + t, -1.0)] for t in range(10)]
        a, b = run(s1, fr), run(s2, fr)
        for (ia, ba), (ib, bb) in zip(a, b):
            self.assertTrue(np.array_equal(ia, ib) and np.allclose(ba, bb))


if __name__ == "__main__":
    unittest.main(verbosity=2)
