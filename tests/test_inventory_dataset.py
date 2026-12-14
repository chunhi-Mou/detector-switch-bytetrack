"""Kiem tra inventory_dataset.py bang cay du lieu gia co dap an biet truoc.
Chay: python test_inventory_dataset.py        (khong can du lieu that, khong can mang)
Vao: khong. Ra: in OK hoac loi cua unittest.
"""
import hashlib
import importlib.util
import json
import os
import tempfile
import unittest

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
spec = importlib.util.spec_from_file_location("inv", os.path.join(HERE, "inventory_dataset.py"))
inv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inv)


def put(root, rel, data: bytes):
    p = os.path.join(root, *rel.split("/"))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(data)


def seq(n, fps=25):
    return f"[Sequence]\nname=x\nimDir=img1\nframeRate={fps}\nseqLength={n}\nimWidth=1280\nimHeight=720\nimExt=.jpg\n".encode()


def make_tree(root):
    # train: 2 video nguon (aaa co 2 clip, bbb co 1 clip); val: 1 video nguon (ccc) co seqLength sai
    for clip, n in (("train/train/v_aaa_c001", 2), ("train/train/v_aaa_c002", 1), ("train/train/v_bbb_c001", 2)):
        for i in range(1, n + 1):
            put(root, f"{clip}/img1/{i:06d}.jpg", f"{clip}-{i}".encode())
        put(root, f"{clip}/gt/gt.txt", b"1,1,0,0,1,1,1,1,1\n")
        put(root, f"{clip}/seqinfo.ini", seq(n))
    for i in range(1, 4):
        put(root, f"val/val/v_ccc_c001/img1/{i:06d}.jpg", f"ccc-{i}".encode())
    put(root, "val/val/v_ccc_c001/seqinfo.ini", seq(2, fps=30))
    put(root, "splits_txt/splits_txt/train.txt", b"v_aaa_c001\n")
    # tep rac macOS
    put(root, "train/train/._v_aaa_c001", b"x" * 176)
    put(root, "train/train/v_aaa_c001/img1/._000001.jpg", b"y" * 176)


def all_files(root):
    out = []
    for d, _, fs in os.walk(root):
        for f in fs:
            out.append(os.path.relpath(os.path.join(d, f), root).replace(os.sep, "/"))
    return sorted(out)


class InventoryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = os.path.join(self.tmp.name, "data")
        self.out = os.path.join(self.tmp.name, "out")
        make_tree(self.root)
        self.before = all_files(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, *extra):
        return inv.main(["--root", self.root, "--out", self.out, "--workers", "2", *extra])

    def test_counts_and_clips(self):
        self.assertEqual(self.run_main(), 0)
        s = json.load(open(os.path.join(self.out, "summary.json"), encoding="utf-8"))
        self.assertEqual(s["files_total"], len(self.before))
        self.assertEqual(s["junk_files"], 2)
        mc = s["mot_clips"]
        self.assertEqual(mc["count"], 4)
        tr, va = mc["by_split"]["train"], mc["by_split"]["val"]
        self.assertEqual((tr["clips"], tr["source_videos"], tr["frames"], tr["missing_gt"]), (3, 2, 5, 0))
        self.assertEqual((va["clips"], va["source_videos"], va["frames"], va["missing_gt"]), (1, 1, 3, 1))
        self.assertEqual(mc["frame_rates"], [25.0, 30.0])
        self.assertEqual(mc["resolutions"], ["1280x720"])
        self.assertEqual(mc["seq_length_mismatch"], ["v_ccc_c001"])

    def test_hash_and_manifest(self):
        self.run_main()
        mpath = os.path.join(self.out, "manifest.tsv")
        rows = [ln.rstrip("\n").split("\t") for ln in open(mpath, encoding="utf-8")]
        self.assertEqual(rows[0], ["path", "size", "sha256", "junk"])
        by_path = {r[0]: r for r in rows[1:]}
        target = "train/train/v_aaa_c001/img1/000002.jpg"
        self.assertEqual(by_path[target][2], hashlib.sha256(b"train/train/v_aaa_c001-2").hexdigest())
        self.assertEqual(int(by_path[target][1]), len(b"train/train/v_aaa_c001-2"))
        self.assertEqual(by_path["train/train/._v_aaa_c001"][3], "1")
        self.assertEqual([r[0] for r in rows[1:]], sorted(r[0] for r in rows[1:]))
        want = hashlib.sha256(open(mpath, "rb").read()).hexdigest()
        self.assertEqual(open(mpath + ".sha256", encoding="utf-8").read().split()[0], want)

    def test_root_untouched_and_no_hash(self):
        self.run_main("--no-hash")
        self.assertEqual(all_files(self.root), self.before)
        rows = [ln.split("\t") for ln in open(os.path.join(self.out, "manifest.tsv"), encoding="utf-8")]
        self.assertTrue(all(r[2] == "-" for r in rows[1:]))

    def test_missing_root(self):
        self.assertEqual(inv.main(["--root", os.path.join(self.tmp.name, "khong-co"), "--out", self.out]), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
