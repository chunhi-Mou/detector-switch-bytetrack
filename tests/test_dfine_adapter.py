"""Kiem tra dfine_adapter.py o phan khong can mo hinh D-FINE: doc khung (anh, video) theo thu tu va doi BGR sang RGB; tien xu ly neu co torch.
Chay: python test_dfine_adapter.py   (khong can GPU, khong can repo D-FINE, khong can mang)
Vao: khong. Ra: in OK hoac loi cua unittest; test tien xu ly tu bo qua khi may khong co torch/Pillow.
"""
import importlib.util
import os
import tempfile
import unittest

import numpy as np

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
spec = importlib.util.spec_from_file_location("dfine_adapter", os.path.join(HERE, "dfine_adapter.py"))
da = importlib.util.module_from_spec(spec)
spec.loader.exec_module(da)

HAS_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("PIL") is not None


class ReadFramesTest(unittest.TestCase):
    def test_images_in_order_and_rgb(self):
        import cv2
        with tempfile.TemporaryDirectory() as t:
            paths = []
            for i in range(3):
                im = np.zeros((8, 12, 3), dtype=np.uint8)
                im[:, :, 0] = 200          # kenh B cua BGR
                im[:, :, 1] = 10 * i       # kenh G
                p = os.path.join(t, f"{i + 1:06d}.jpg")
                cv2.imwrite(p, im)
                paths.append(p)
            frames = list(da.read_frames(paths))
            self.assertEqual(len(frames), 3)
            self.assertEqual(frames[0].shape, (8, 12, 3))
            self.assertGreater(int(frames[0][4, 6, 2]), 150)       # B cua BGR thanh kenh cuoi (R-G-B)
            self.assertLess(int(frames[0][4, 6, 0]), 60)
            self.assertGreater(int(frames[2][4, 6, 1]), int(frames[0][4, 6, 1]))    # thu tu giu nguyen

    def test_video_frames_in_order(self):
        import cv2
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, "v.mp4")
            vw = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (32, 24))
            for k in range(5):
                vw.write(np.full((24, 32, 3), 40 * k, dtype=np.uint8))
            vw.release()
            frames = list(da.read_frames(p))
            self.assertEqual(len(frames), 5)
            means = [float(f.mean()) for f in frames]
            self.assertEqual(means, sorted(means))
            self.assertEqual(frames[0].shape, (24, 32, 3))

    def test_unreadable_image_fails_loudly(self):
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, "x.jpg")
            with open(p, "wb") as f:
                f.write(b"nope")
            with self.assertRaises(IOError):
                list(da.read_frames([p]))


@unittest.skipUnless(HAS_TORCH, "may khong co torch/Pillow")
class PreprocessTest(unittest.TestCase):
    def test_shape_range_and_channel_order(self):
        rgb = np.zeros((72, 128, 3), dtype=np.uint8)
        rgb[:, :, 0] = 255                                   # do thuan
        x = da.preprocess(rgb)
        self.assertEqual(tuple(x.shape), (3, 640, 640))
        self.assertAlmostEqual(float(x[0].mean()), 1.0, places=3)
        self.assertAlmostEqual(float(x[1].mean()), 0.0, places=3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
