"""Kiem tra build_coco_dataset.py: dung dinh dang COCO, vai tro, va CUNG hop voi build_yolo_dataset.py tren cung du lieu gia.
Chay: python test_build_coco_dataset.py   (khong can du lieu that, khong can mang)
Vao: khong. Ra: in OK hoac loi cua unittest.
"""
import importlib.util
import json
import os
import tempfile
import unittest

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")


def load_test(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(os.path.abspath(__file__)), name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tby = load_test("test_build_yolo_dataset")        # dung lai cay SportsMOT gia
byd = tby.byd
bcd = load("build_coco_dataset")
W, H = tby.W, tby.H


def write_roles(path):
    rows = [("train", "v_a", "v_a_c001", "basketball", 7, "ft_train"), ("train", "v_dev", "v_dev_c001", "football", 3, "dev"),
            ("val", "v_m", "v_m_c001", "volleyball", 10, "main")]
    tby.put(path, "split,source_id,clip,sport,frames,role\n" + "".join(",".join(str(v) for v in r) + "\n" for r in rows))


class CocoBuildTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.raw = os.path.join(self.tmp.name, "raw")
        self.roles = os.path.join(self.tmp.name, "roles.csv")
        self.out = os.path.join(self.tmp.name, "coco")
        tby.build_tree(self.raw)
        write_roles(self.roles)

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, *extra, out=None):
        return bcd.main(["--raw", self.raw, "--roles", self.roles, "--out", out or self.out, "--workers", "2", *extra])

    def coco(self, split, out=None):
        with open(os.path.join(out or self.out, "annotations", f"instances_{split}.json"), encoding="utf-8") as f:
            return json.load(f)

    def test_structure_roles_and_dev_as_validation(self):
        self.assertEqual(self.run_main("--train-stride", "3", "--val-stride", "2"), 0)
        tr, va = self.coco("train"), self.coco("val")
        self.assertEqual([i["file_name"] for i in tr["images"]],
                         ["v_a_c001__000001.jpg", "v_a_c001__000004.jpg", "v_a_c001__000007.jpg"])    # chi clip ft_train
        self.assertEqual([i["file_name"] for i in va["images"]], ["v_dev_c001__000001.jpg", "v_dev_c001__000003.jpg"])  # val = dev
        self.assertEqual(tr["categories"], [{"id": 0, "name": "player"}])
        self.assertEqual({a["category_id"] for a in tr["annotations"]}, {0})
        self.assertEqual(len(os.listdir(os.path.join(self.out, "images", "train"))), 3)
        for im in tr["images"] + va["images"]:
            self.assertEqual((im["width"], im["height"]), (W, H))
        ids = [a["id"] for a in tr["annotations"]]
        self.assertEqual(ids, list(range(1, len(ids) + 1)))
        self.assertTrue(all(a["image_id"] in {i["id"] for i in tr["images"]} for a in tr["annotations"]))
        self.assertTrue(all(a["area"] == a["bbox"][2] * a["bbox"][3] and a["iscrowd"] == 0 for a in tr["annotations"]))

    def test_full_main_has_every_val_frame_of_main(self):
        self.assertEqual(self.run_main("--full-main"), 0)
        full = self.coco("main_full")
        self.assertEqual(len(full["images"]), 10)
        self.assertEqual(len(os.listdir(os.path.join(self.out, "images", "main_full"))), 10)

    def test_boxes_identical_to_yolo_builder(self):
        """Cung khung, cung hop (sau khi cat, doi sang toa do chuan hoa) giua hai bo dung."""
        yout = os.path.join(self.tmp.name, "yolo")
        self.assertEqual(byd.main(["--raw", self.raw, "--roles", self.roles, "--out", yout, "--train-stride", "1",
                                   "--val-stride", "10", "--workers", "2"]), 0)
        self.assertEqual(self.run_main("--train-stride", "1", "--val-stride", "10"), 0)
        tr = self.coco("train")
        by_img = {}
        for a in tr["annotations"]:
            by_img.setdefault(a["image_id"], []).append(a["bbox"])
        for im in tr["images"]:
            base = im["file_name"][:-4]
            with open(os.path.join(yout, "labels", "train", base + ".txt"), encoding="utf-8") as f:
                ylines = [[float(v) for v in ln.split()] for ln in f.read().splitlines()]
            boxes = by_img.get(im["id"], [])
            self.assertEqual(len(ylines), len(boxes), base)
            for yl, (x, y, w, h) in zip(ylines, boxes):
                self.assertAlmostEqual(yl[1], (x + w / 2) / W, places=5)
                self.assertAlmostEqual(yl[2], (y + h / 2) / H, places=5)
                self.assertAlmostEqual(yl[3], w / W, places=5)
                self.assertAlmostEqual(yl[4], h / H, places=5)
        with open(os.path.join(self.out, "build_info.json"), encoding="utf-8") as f:
            cstats = json.load(f)["stats"]
        with open(os.path.join(yout, "build_info.json"), encoding="utf-8") as f:
            ystats = json.load(f)["stats"]
        for k in ("clipped_boxes", "degenerate_boxes", "conf0_skipped"):
            self.assertEqual(cstats.get(k, 0), ystats.get(k, 0), k)

    def test_errors(self):
        self.assertEqual(self.run_main("--train-stride", "0"), 2)
        self.assertEqual(self.run_main(), 0)
        self.assertEqual(self.run_main(), 2)                            # thu muc ra khong rong


if __name__ == "__main__":
    unittest.main(verbosity=2)
