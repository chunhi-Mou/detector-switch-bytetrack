"""Kiem tra clip_catalog.py tren cay thu muc gia mo phong ban giai nen (thu muc long, tep rac ._*).
Chay: python test_clip_catalog.py   (khong can du lieu that, khong can mang)
Vao: khong. Ra: in OK hoac loi cua unittest.
"""
import importlib.util
import os
import tempfile
import unittest

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
spec = importlib.util.spec_from_file_location("cc", os.path.join(HERE, "clip_catalog.py"))
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)


def touch(root, rel, data=b"x"):
    p = os.path.join(root, *rel.split("/"))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(data)


def make_all(raw):
    # SportsMOT: thu muc long train/train, val/val; clip ft_train khong duoc dua vao
    for split, clip in (("train", "v_a_c001"), ("train", "v_dev_c001"), ("val", "v_m_c001")):
        touch(raw, f"sportsmot-raw/{split}/{split}/{clip}/gt/gt.txt")
        touch(raw, f"sportsmot-raw/{split}/{split}/{clip}/img1/000001.jpg")
        touch(raw, f"sportsmot-raw/{split}/{split}/._{clip}")
    # Indoor
    for stem in ("basket_S1T1_pre", "basket_S1T2_pre", "basket_S6T7_post"):
        touch(raw, f"trackid3x3-indoor-raw/videos/{stem}.mp4")
        touch(raw, f"trackid3x3-indoor-raw/ground_truth/MOT/{stem}.txt")
    touch(raw, "trackid3x3-indoor-raw/Indoor.jpg")
    # Drone: thu muc 1-1 co quy tac dat ten rieng
    touch(raw, "trackid3x3-drone-raw/split_clips/1-1/1_1_6000_40_1215.mp4")
    touch(raw, "trackid3x3-drone-raw/ground_truth_MOT/1-1/40_1215_gt.txt")
    touch(raw, "trackid3x3-drone-raw/split_clips/4-1/4-1_01.mp4")
    touch(raw, "trackid3x3-drone-raw/ground_truth_MOT/4-1/4-1_01.txt")
    # Outdoor: nhan nam trong thu muc long
    for stem in ("IMG_0104", "IMG_0105"):
        touch(raw, f"trackid3x3-outdoor-raw/{stem}.MOV")
        touch(raw, f"trackid3x3-outdoor-raw/ground_truth_MOT/ground_truth_MOT/{stem}.txt")
    touch(raw, "trackid3x3-outdoor-raw/delimitation_frames/delimitation_frames/IMG_0104.csv")


def write_roles(path):
    rows = [("train", "v_a", "v_a_c001", "basketball", 7, "ft_train"), ("train", "v_dev", "v_dev_c001", "football", 3, "dev"),
            ("val", "v_m", "v_m_c001", "volleyball", 10, "main")]
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("split,source_id,clip,sport,frames,role\n" + "".join(",".join(str(v) for v in r) + "\n" for r in rows))


class CatalogTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.raw = os.path.join(self.tmp.name, "raw")
        self.roles = os.path.join(self.tmp.name, "roles.csv")
        make_all(self.raw)
        write_roles(self.roles)

    def tearDown(self):
        self.tmp.cleanup()

    def test_full_catalog(self):
        cat = cc.build_catalog(self.raw, self.roles)
        by = {}
        for c in cat:
            by.setdefault(c["dataset"], []).append(c)
        self.assertEqual({k: len(v) for k, v in by.items()},
                         {"sportsmot_dev": 1, "sportsmot_main": 1, "indoor": 3, "drone": 2, "outdoor": 2})
        self.assertEqual([c["clip_id"] for c in by["sportsmot_dev"]], ["v_dev_c001"])        # ft_train khong vao
        self.assertEqual(by["sportsmot_main"][0]["media"], "val/val/v_m_c001/img1")
        self.assertEqual(by["sportsmot_main"][0]["gt"], "val/val/v_m_c001/gt/gt.txt")
        self.assertEqual({c["cluster"] for c in by["indoor"]}, {"S1", "S6"})
        d = {c["clip_id"]: c for c in by["drone"]}
        self.assertEqual(d["1-1/1_1_6000_40_1215"]["gt"], "ground_truth_MOT/1-1/40_1215_gt.txt")
        self.assertEqual(d["4-1/4-1_01"]["gt"], "ground_truth_MOT/4-1/4-1_01.txt")
        self.assertEqual({c["cluster"] for c in by["drone"]}, {"1-1", "4-1"})
        o = {c["clip_id"]: c for c in by["outdoor"]}
        self.assertEqual(o["IMG_0104"]["gt"], "ground_truth_MOT/ground_truth_MOT/IMG_0104.txt")
        self.assertEqual(o["IMG_0104"]["cluster"], "IMG_0104")

    def test_junk_and_extra_files_ignored(self):
        touch(self.raw, "trackid3x3-indoor-raw/videos/._basket_S9T9_pre.mp4")            # tep rac khong duoc coi la video
        cat = cc.build_catalog(self.raw, self.roles, which=("indoor",))
        self.assertEqual(len(cat), 3)

    def test_missing_gt_fails_loudly(self):
        os.remove(os.path.join(self.raw, "trackid3x3-indoor-raw", "ground_truth", "MOT", "basket_S1T2_pre.txt"))
        with self.assertRaises(ValueError):
            cc.build_catalog(self.raw, self.roles, which=("indoor",))
        os.remove(os.path.join(self.raw, "trackid3x3-drone-raw", "ground_truth_MOT", "1-1", "40_1215_gt.txt"))
        with self.assertRaises(ValueError):
            cc.build_catalog(self.raw, self.roles, which=("drone",))

    def test_missing_sportsmot_clip_fails_loudly(self):
        import shutil
        shutil.rmtree(os.path.join(self.raw, "sportsmot-raw", "val", "val", "v_m_c001"))
        with self.assertRaises(FileNotFoundError):
            cc.build_catalog(self.raw, self.roles, which=("sportsmot",))


if __name__ == "__main__":
    unittest.main(verbosity=2)
