"""Kiem tra build_yolo_dataset.py bang cay SportsMOT gia co dap an biet truoc.
Chay: python test_build_yolo_dataset.py   (khong can du lieu that, khong can mang)
Vao: khong. Ra: in OK hoac loi cua unittest.
"""
import hashlib
import importlib.util
import json
import os
import tempfile
import unittest

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
spec = importlib.util.spec_from_file_location("byd", os.path.join(HERE, "build_yolo_dataset.py"))
byd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(byd)

W, H = 1280, 720


def put(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    mode = "wb" if isinstance(data, bytes) else "w"
    with open(path, mode, **({} if isinstance(data, bytes) else {"encoding": "utf-8", "newline": ""})) as f:
        f.write(data)


def make_clip(raw, split, clip, n, gt_rows):
    d = os.path.join(raw, split, split, clip)           # SportsMOT: train/train/<clip>
    for i in range(1, n + 1):
        put(os.path.join(d, "img1", f"{i:06d}.jpg"), f"{clip}-{i}".encode() * 3)
    put(os.path.join(d, "seqinfo.ini"),
        f"[Sequence]\nname={clip}\nimDir=img1\nframeRate=25\nseqLength={n}\nimWidth={W}\nimHeight={H}\nimExt=.jpg\n")
    put(os.path.join(d, "gt", "gt.txt"), "".join(",".join(str(v) for v in r) + "\n" for r in gt_rows))
    put(os.path.join(d, "img1", "._000001.jpg"), b"junk")   # tep rac macOS: khong duoc dung toi


def build_tree(raw):
    # frame, id, x, y, w, h, conf, class, vis
    make_clip(raw, "train", "v_a_c001", 7, [
        (1, 0, 100, 200, 50, 100, 1, 1, 1),
        (1, 1, 640, 360, 128, 72, 1, 1, 1),
        (1, 2, 10, 10, 20, 20, 0, 1, 1),          # conf = 0: bo
        (4, 0, -10, 200, 50, 100, 1, 1, 1),       # cat vao khung: x0 = 0, rong con 40
        (4, 5, 1270, 700, 30, 30, 1, 1, 1),       # cat: x1 = 1280, y1 = 720
        (4, 6, 2000, 100, 10, 10, 1, 1, 1),       # nam ngoai han: bo (rong sau khi cat)
        (7, 0, 300, 300, 40, 80, 1, 1, 1),
    ])
    make_clip(raw, "train", "v_dev_c001", 3, [(1, 0, 1, 1, 10, 10, 1, 1, 1)])          # clip dev: khong duoc vao train
    make_clip(raw, "val", "v_m_c001", 10, [(f, 0, 50, 60, 20, 40, 1, 1, 1) for f in range(1, 11)])


def write_roles(path):
    rows = [("train", "v_a", "v_a_c001", "basketball", 7, "ft_train"), ("train", "v_dev", "v_dev_c001", "football", 3, "dev"),
            ("val", "v_m", "v_m_c001", "volleyball", 10, "main")]
    put(path, "split,source_id,clip,sport,frames,role\n" + "".join(",".join(str(v) for v in r) + "\n" for r in rows))


class BuildTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.raw = os.path.join(self.tmp.name, "raw")
        self.roles = os.path.join(self.tmp.name, "roles.csv")
        self.out = os.path.join(self.tmp.name, "out")
        build_tree(self.raw)
        write_roles(self.roles)

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, *extra):
        return byd.main(["--raw", self.raw, "--roles", self.roles, "--out", self.out, "--workers", "2", *extra])

    def label(self, split, name):
        with open(os.path.join(self.out, "labels", split, name + ".txt"), encoding="utf-8") as f:
            return f.read().splitlines()

    def test_roles_strides_and_labels(self):
        self.assertEqual(self.run_main("--train-stride", "3", "--val-stride", "5"), 0)
        tr = sorted(os.listdir(os.path.join(self.out, "images", "train")))
        # clip ft_train co 7 khung, buoc 3 -> khung 1, 4, 7; clip dev khong vao
        self.assertEqual(tr, ["v_a_c001__000001.jpg", "v_a_c001__000004.jpg", "v_a_c001__000007.jpg"])
        va = sorted(os.listdir(os.path.join(self.out, "images", "val")))
        self.assertEqual(va, ["v_m_c001__000001.jpg", "v_m_c001__000006.jpg"])      # 10 khung, buoc 5 -> 1, 6
        # khung 1: hop 0 va hop 1 (hop conf=0 bi bo); toa do chuan hoa
        l1 = self.label("train", "v_a_c001__000001")
        self.assertEqual(len(l1), 2)
        self.assertEqual(l1[0], f"0 {(100 + 25) / W:.6f} {(200 + 50) / H:.6f} {50 / W:.6f} {100 / H:.6f}")
        # khung 4: hop bi cat vao khung hinh; hop ngoai han bi bo
        l4 = self.label("train", "v_a_c001__000004")
        self.assertEqual(len(l4), 2)
        self.assertEqual(l4[0], f"0 {(0 + 40 / 2) / W:.6f} {(200 + 50) / H:.6f} {40 / W:.6f} {100 / H:.6f}")
        self.assertEqual(l4[1], f"0 {(1270 + 5) / W:.6f} {(700 + 10) / H:.6f} {10 / W:.6f} {20 / H:.6f}")
        with open(os.path.join(self.out, "build_info.json"), encoding="utf-8") as f:
            info = json.load(f)
        self.assertEqual(info["stats"]["clipped_boxes"], 2)
        self.assertEqual(info["stats"]["degenerate_boxes"], 1)
        self.assertEqual(info["stats"]["conf0_skipped"], 1)
        self.assertEqual((info["train_images"], info["val_images"]), (3, 2))

    def test_images_are_byte_identical_and_junk_ignored(self):
        self.run_main()
        src = os.path.join(self.raw, "train", "train", "v_a_c001", "img1", "000004.jpg")
        dst = os.path.join(self.out, "images", "train", "v_a_c001__000004.jpg")
        with open(src, "rb") as fa, open(dst, "rb") as fb:
            self.assertEqual(hashlib.sha256(fa.read()).hexdigest(), hashlib.sha256(fb.read()).hexdigest())
        for split in ("train", "val"):
            self.assertFalse(any(n.startswith("._") or "junk" in n for n in os.listdir(os.path.join(self.out, "images", split))))

    def test_yaml_and_empty_label_files(self):
        self.run_main("--train-stride", "1", "--val-stride", "1")
        with open(os.path.join(self.out, "data.yaml"), encoding="utf-8") as f:
            y = f.read()
        self.assertIn("train: images/train", y)
        self.assertIn("val: images/val", y)
        self.assertIn("0: player", y)
        self.assertEqual(len(os.listdir(os.path.join(self.out, "labels", "train"))), 7)   # moi anh co mot tep nhan
        self.assertEqual(self.label("train", "v_a_c001__000002"), [])                       # khung khong co hop: tep rong

    def test_full_val_adds_every_val_frame(self):
        self.assertEqual(self.run_main("--train-stride", "7", "--val-stride", "5", "--full-val"), 0)
        full = sorted(os.listdir(os.path.join(self.out, "images", "val_full")))
        self.assertEqual(len(full), 10)                                       # clip val co 10 khung, lay het
        self.assertEqual(len(os.listdir(os.path.join(self.out, "labels", "val_full"))), 10)
        self.assertEqual(len(os.listdir(os.path.join(self.out, "images", "val"))), 2)    # tap theo doi van thua
        with open(os.path.join(self.out, "data_full.yaml"), encoding="utf-8") as f:
            y = f.read()
        self.assertIn("val: images/val_full", y)
        with open(os.path.join(self.out, "build_info.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["val_full_images"], 10)

    def test_no_full_val_by_default(self):
        self.run_main()
        self.assertFalse(os.path.exists(os.path.join(self.out, "images", "val_full")))
        self.assertFalse(os.path.exists(os.path.join(self.out, "data_full.yaml")))

    def test_errors(self):
        self.assertEqual(self.run_main("--train-stride", "0"), 2)
        self.assertEqual(self.run_main(), 0)
        self.assertEqual(self.run_main(), 2)                      # thu muc ra khong rong: khong ghi de
        bad = os.path.join(self.tmp.name, "bad_roles.csv")
        put(bad, "split,source_id,clip,sport,frames,role\ntrain,v_a,v_a_c001,basketball,7,dev\n")
        self.assertEqual(byd.main(["--raw", self.raw, "--roles", bad, "--out", os.path.join(self.tmp.name, "o2")]), 2)

    def test_viz(self):
        import cv2
        import numpy as np
        # thay mot anh gia bang anh JPEG that de ve duoc
        p = os.path.join(self.raw, "train", "train", "v_a_c001", "img1", "000001.jpg")
        cv2.imwrite(p, np.zeros((H, W, 3), dtype=np.uint8))
        self.run_main("--train-stride", "7", "--viz-n", "1")
        self.assertTrue(os.path.isfile(os.path.join(self.out, "viz", "v_a_c001__000001.jpg")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
