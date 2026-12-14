"""Kiem tra infer_worker.py voi Ultralytics gia: danh so khung, doi xyxy sang tlwh, gioi han khung, bo qua tep da co, tham so truyen xuong.
Chay: python test_infer_worker.py   (khong can GPU, khong can Ultralytics that, khong can mang)
Vao: khong. Ra: in OK hoac loi cua unittest.
"""
import importlib.util
import io
import json
import os
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout

import numpy as np

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, HERE)


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


iw = load("infer_worker")
ds = load("det_store")

CALLS = []


class T:                                   # gia lap tensor cua torch: .cpu().numpy()
    def __init__(self, a):
        self.a = np.asarray(a)

    def cpu(self):
        return self

    def numpy(self):
        return self.a

    def __len__(self):
        return len(self.a)


class Boxes:
    def __init__(self, xyxy, conf):
        self.xyxy, self.conf = T(xyxy), T(conf)

    def __len__(self):
        return len(self.xyxy)


class Result:
    def __init__(self, boxes):
        self.boxes = boxes
        self.orig_shape = (720, 1280)


def fake_boxes(k):
    """Khung thu k (1-based) co k hop: hop i = [10 i, 20, 10 i + 30, 80], diem 0.9 - 0.1 i."""
    xyxy = [[10 * i, 20, 10 * i + 30, 80] for i in range(1, k + 1)]
    return Boxes(np.array(xyxy, dtype=np.float32).reshape(-1, 4), np.array([0.9 - 0.1 * i for i in range(1, k + 1)], dtype=np.float32))


class FakeModel:
    def __init__(self, weights):
        self.weights = weights
        self.counter = 0

    def predict(self, source, **kw):
        CALLS.append({"source": source, **kw})
        if isinstance(source, list):                  # danh sach MANG anh: moi anh mot ket qua, dem khung xuyen cac lo
            for _ in source:
                self.counter += 1
                k = self.counter
                yield Result(fake_boxes(k) if k != 3 else Boxes(np.zeros((0, 4)), np.zeros(0)))   # khung 3: khong co detection
        else:                                         # duong dan video
            for k in range(1, 7):
                yield Result(fake_boxes(k) if k != 3 else Boxes(np.zeros((0, 4)), np.zeros(0)))


def install_fake_ultralytics():
    mod = types.ModuleType("ultralytics")
    mod.YOLO = FakeModel
    mod.RTDETR = FakeModel
    sys.modules["ultralytics"] = mod


def make_images_clip(raw, n=5):
    import cv2
    d = os.path.join(raw, "sportsmot-raw", "val", "val", "v_m_c001", "img1")
    os.makedirs(d)
    for i in range(1, n + 1):                                    # anh that: gia tri diem anh = 40 i de kiem tra thu tu
        cv2.imwrite(os.path.join(d, f"{i:06d}.jpg"), np.full((16, 16, 3), 40 * i, dtype=np.uint8))
    with open(os.path.join(d, "._000001.jpg"), "wb") as f:       # tep rac: phai bi bo qua
        f.write(b"junk")
    return {"dataset": "sportsmot_main", "clip_id": "v_m_c001", "cluster": "v_m", "media": "val/val/v_m_c001/img1",
            "media_type": "images", "gt": "val/val/v_m_c001/gt/gt.txt", "role": "main"}


class WorkerTest(unittest.TestCase):
    def setUp(self):
        install_fake_ultralytics()
        CALLS.clear()
        self.tmp = tempfile.TemporaryDirectory()
        self.raw = os.path.join(self.tmp.name, "raw")
        self.out = os.path.join(self.tmp.name, "out")
        self.clip = make_images_clip(self.raw)

    def tearDown(self):
        self.tmp.cleanup()

    def job(self, clips, **extra):
        j = {"family": "yolo", "weights": "w.pt", "weights_info": {"file": "w.pt", "sha256": "ab"}, "detector": "demo",
             "predict": {"imgsz": 640, "conf": 0.01, "iou": 0.7, "max_det": 300, "half": True, "batch": 16, "classes": [0]},
             "raw_root": self.raw, "out_dir": self.out, "clips": clips, "limit_frames": 0}
        j.update(extra)
        p = os.path.join(self.tmp.name, "job.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(j, f)
        return p

    def run_worker(self, path):
        buf = io.StringIO()
        with redirect_stdout(buf):
            iw.main(path)
        return [json.loads(ln) for ln in buf.getvalue().splitlines() if ln.startswith("{")]

    def test_frames_boxes_and_meta(self):
        rows = self.run_worker(self.job([self.clip]))
        self.assertEqual(rows[0]["frames"], 5)                                  # 5 anh, tep ._ bi bo
        self.assertEqual(rows[0]["dets"], 1 + 2 + 4 + 5)                        # khung 3 rong
        dets, meta = ds.load_dets(os.path.join(self.out, "sportsmot_main", "v_m_c001.npz"))
        self.assertEqual(sorted(dets), [1, 2, 4, 5])
        np.testing.assert_allclose(dets[2][:, :4], [[10, 20, 30, 60], [20, 20, 30, 60]])        # xyxy -> tlwh
        np.testing.assert_allclose(dets[2][:, 4], [0.8, 0.7], rtol=1e-5)
        self.assertEqual((meta["n_frames"], meta["detector"], meta["cluster"]), (5, "demo", "v_m"))
        self.assertEqual(meta["weights"]["sha256"], "ab")
        self.assertEqual(meta["predict"]["classes"], [0])

    def test_arguments_forwarded_and_images_read_in_order(self):
        self.run_worker(self.job([self.clip]))
        c = CALLS[0]
        self.assertEqual((c["stream"], c["verbose"], c["device"]), (False, False, 0))
        self.assertEqual((c["imgsz"], c["conf"], c["iou"], c["half"], c["classes"]), (640, 0.01, 0.7, True, [0]))
        self.assertNotIn("batch", c)                                    # lo do worker tu chia, khong de Ultralytics tu hieu
        self.assertTrue(all(isinstance(a, np.ndarray) for a in c["source"]))      # mang anh, KHONG phai danh sach duong dan
        vals = [int(round(float(a[0, 0, 0]))) for a in c["source"]]
        for got, want in zip(vals, [40, 80, 120, 160, 200]):            # thu tu anh 000001..000005 (JPEG co sai so nho)
            self.assertAlmostEqual(got, want, delta=3)

    def test_images_are_batched_by_worker_not_by_library(self):
        j = self.job([self.clip], predict={"imgsz": 640, "conf": 0.01, "iou": 0.7, "max_det": 300, "half": True, "batch": 2, "classes": [0]})
        rows = self.run_worker(j)
        self.assertEqual([len(c["source"]) for c in CALLS], [2, 2, 1])      # 5 anh chia thanh lo 2, 2, 1
        self.assertEqual(rows[0]["frames"], 5)
        dets, _ = ds.load_dets(os.path.join(self.out, "sportsmot_main", "v_m_c001.npz"))
        self.assertEqual(sorted(dets), [1, 2, 4, 5])                    # danh so khung lien tuc xuyen cac lo

    def test_non_consecutive_frame_names_fail_loudly(self):
        os.remove(os.path.join(self.raw, "sportsmot-raw", "val", "val", "v_m_c001", "img1", "000003.jpg"))
        with self.assertRaises(ValueError):
            self.run_worker(self.job([self.clip]))

    def test_unreadable_image_fails_loudly(self):
        with open(os.path.join(self.raw, "sportsmot-raw", "val", "val", "v_m_c001", "img1", "000002.jpg"), "wb") as f:
            f.write(b"not a jpeg")
        with self.assertRaises(IOError):
            self.run_worker(self.job([self.clip]))

    def test_limit_frames(self):
        self.run_worker(self.job([self.clip], limit_frames=2))
        dets, meta = ds.load_dets(os.path.join(self.out, "sportsmot_main", "v_m_c001.npz"))
        self.assertEqual((meta["n_frames"], sorted(dets), meta["limit_frames"]), (2, [1, 2], 2))

    def test_existing_output_is_skipped(self):
        self.run_worker(self.job([self.clip]))
        n_calls = len(CALLS)
        rows = self.run_worker(self.job([self.clip]))
        self.assertEqual(rows, [{"skip": "v_m_c001", "dataset": "sportsmot_main"}])
        self.assertEqual(len(CALLS), n_calls)                                   # khong goi lai predict

    def test_video_clip_uses_path_and_probe(self):
        import cv2
        d = os.path.join(self.raw, "trackid3x3-indoor-raw", "videos")
        os.makedirs(d)
        vp = os.path.join(d, "basket_S1T1_pre.mp4")
        vw = cv2.VideoWriter(vp, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (64, 48))
        for _ in range(6):
            vw.write(np.zeros((48, 64, 3), dtype=np.uint8))
        vw.release()
        clip = {"dataset": "indoor", "clip_id": "basket_S1T1_pre", "cluster": "S1", "media": "videos/basket_S1T1_pre.mp4",
                "media_type": "video", "gt": "g", "role": "main"}
        rows = self.run_worker(self.job([clip]))
        self.assertEqual(rows[0]["frames"], 6)
        self.assertTrue(CALLS[-1]["source"].endswith("basket_S1T1_pre.mp4"))
        _, meta = ds.load_dets(os.path.join(self.out, "indoor", "basket_S1T1_pre.npz"))
        self.assertAlmostEqual(meta["fps"], 20.0, delta=0.5)                    # fps GOC cua video, khong bi ghi de boi toc do xu ly
        self.assertIn("proc_fps", meta)
        self.assertEqual((meta["width"], meta["height"]), (64, 48))
        self.assertAlmostEqual(meta["frame_count_meta"], 6, delta=1)

    def test_dfine_family_dispatches_to_adapter_and_saves_same_format(self):
        fake = types.ModuleType("dfine_adapter")
        seen = {}

        def make_adapter(job):
            seen["weights"], seen["config"] = job["weights"], job["dfine_config"]

            def frames_of(src):
                seen["n_src"] = len(src)
                for k in range(1, len(src) + 1):
                    yield np.array([[10.0 * k, 20.0, 10.0 * k + 30.0, 80.0]]), np.array([0.5]), (720, 1280)
            return frames_of
        fake.make_adapter = make_adapter
        sys.modules["dfine_adapter"] = fake
        try:
            rows = self.run_worker(self.job([self.clip], family="dfine", weights="m.pth", dfine_config="c.yml"))
        finally:
            del sys.modules["dfine_adapter"]
        self.assertEqual((seen["weights"], seen["config"], seen["n_src"]), ("m.pth", "c.yml", 5))
        self.assertEqual((rows[0]["frames"], rows[0]["dets"]), (5, 5))
        dets, meta = ds.load_dets(os.path.join(self.out, "sportsmot_main", "v_m_c001.npz"))
        np.testing.assert_allclose(dets[3][0], [30.0, 20.0, 30.0, 60.0, 0.5])       # xyxy -> tlwh
        self.assertEqual(meta["detector"], "demo")

    def test_unknown_family_fails_loudly(self):
        with self.assertRaises(ValueError):
            self.run_worker(self.job([self.clip], family="khong-biet"))

    def test_path_with_slash_in_clip_id(self):
        c = dict(self.clip, dataset="drone", clip_id="1-1/1_1_6000_40_1215")
        self.assertTrue(iw.out_path_for(self.out, c).endswith(os.path.join("drone", "1-1__1_1_6000_40_1215.npz")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
