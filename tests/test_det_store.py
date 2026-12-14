"""Kiem tra det_store.py: luu/doc detection khong mat thong tin, doc gt dau phay va khoang trang.
Chay: python test_det_store.py   (khong can du lieu that, khong can mang)
Vao: khong. Ra: in OK hoac loi cua unittest.
"""
import importlib.util
import os
import tempfile
import unittest

import numpy as np

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
spec = importlib.util.spec_from_file_location("ds", os.path.join(HERE, "det_store.py"))
ds = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ds)


class StoreTest(unittest.TestCase):
    def test_roundtrip_and_grouping(self):
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, "a.npz")
            frames = [3, 1, 1, 7, 3, 3]                                    # khung 2, 4..6 khong co detection; thu tu bi tron
            tlwh = np.arange(24, dtype=np.float32).reshape(6, 4)
            score = np.array([0.9, 0.5, 0.4, 0.3, 0.2, 0.1], dtype=np.float32)
            ds.save_dets(p, frames, tlwh, score, {"detector": "x", "n_frames": 7})
            dets, meta = ds.load_dets(p)
            self.assertEqual(meta, {"detector": "x", "n_frames": 7})
            self.assertEqual(sorted(dets), [1, 3, 7])
            self.assertEqual(dets[1].shape, (2, 5))
            self.assertEqual(dets[3].shape, (3, 5))
            np.testing.assert_allclose(dets[1][:, 4], [0.5, 0.4], rtol=1e-6)         # giu thu tu trong cung khung
            np.testing.assert_allclose(dets[7][0, :4], tlwh[3], rtol=1e-6)
            self.assertEqual(sum(len(v) for v in dets.values()), 6)

    def test_empty_detections(self):
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, "e.npz")
            ds.save_dets(p, [], np.zeros((0, 4)), [], {"n_frames": 5})
            dets, meta = ds.load_dets(p)
            self.assertEqual((dets, meta["n_frames"]), ({}, 5))

    def test_length_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(ValueError):
                ds.save_dets(os.path.join(t, "b.npz"), [1, 2], np.zeros((1, 4)), [0.5], {})

    def test_gt_comma_and_space_formats(self):
        with tempfile.TemporaryDirectory() as t:
            comma = os.path.join(t, "c.txt")
            space = os.path.join(t, "s.txt")
            with open(comma, "w", encoding="utf-8") as f:
                f.write("1,1,10,20,30,40,1,1,1\n1,2,50,60,70,80,1,1,1\n3,1,11,21,30,40,1,1,1\n")
            with open(space, "w", encoding="utf-8") as f:
                f.write("1 1 10.5 20.5 30 40 -1 -1 -1 -1\n2 7 1 2 3 4 -1 -1 -1 -1\n")
            g1, g2 = ds.load_gt(comma), ds.load_gt(space)
            self.assertEqual(sorted(g1), [1, 3])
            self.assertEqual(g1[1][0].tolist(), [1, 2])
            np.testing.assert_allclose(g1[1][1], [[10, 20, 30, 40], [50, 60, 70, 80]])
            self.assertEqual(sorted(g2), [1, 2])
            np.testing.assert_allclose(g2[1][1], [[10.5, 20.5, 30, 40]])
            self.assertEqual(g2[2][0].tolist(), [7])

    def test_gt_single_row_and_bom(self):
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, "one.txt")
            with open(p, "w", encoding="utf-8-sig") as f:
                f.write("5,3,1,2,3,4,1,1,1\n")
            g = ds.load_gt(p)
            self.assertEqual(g[5][0].tolist(), [3])


if __name__ == "__main__":
    unittest.main(verbosity=2)
