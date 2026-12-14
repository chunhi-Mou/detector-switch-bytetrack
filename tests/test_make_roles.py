"""Kiem tra make_roles.py bang du lieu gia co dap an biet truoc.
Chay: python test_make_roles.py   (khong can du lieu that, khong can mang)
Vao: khong. Ra: in OK hoac loi cua unittest.
"""
import hashlib
import importlib.util
import json
import os
import tempfile
import unittest

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
spec = importlib.util.spec_from_file_location("roles", os.path.join(HERE, "make_roles.py"))
roles = importlib.util.module_from_spec(spec)
spec.loader.exec_module(roles)

# (video nguon, mon, so clip, so khung moi clip)
TRAIN = [("v_a1", "basketball", 2, 600), ("v_a2", "basketball", 1, 4000), ("v_a3", "basketball", 3, 700),
         ("v_f1", "football", 2, 1200), ("v_f2", "football", 1, 300),
         ("v_v1", "volleyball", 2, 500), ("v_v2", "volleyball", 1, 1500), ("v_v3", "volleyball", 2, 600)]
VAL = [("v_x1", "basketball", 2, 800), ("v_x2", "football", 2, 900), ("v_x3", "volleyball", 1, 400)]


def build(train=TRAIN, val=VAL):
    clips, sport_of = [], {}
    for split, spec_ in (("train", train), ("val", val)):
        for src, sp, n, fr in spec_:
            for i in range(1, n + 1):
                name = f"{src}_c{i:03d}"
                clips.append({"split": split, "name": name, "source_id": src, "frames": fr})
                sport_of[name] = sp
    tr = [c["name"] for c in clips if c["split"] == "train"]
    va = [c["name"] for c in clips if c["split"] == "val"]
    return clips, sport_of, tr, va


class RolesTest(unittest.TestCase):
    def test_one_dev_source_per_sport_within_size_limits(self):
        clips, sport_of, tr, va = build()
        rows = roles.assign(clips, sport_of, tr, va)
        dev_src = {r["source_id"] for r in rows if r["role"] == "dev"}
        self.assertEqual(len(dev_src), 3)
        frames = {}
        for r in rows:
            if r["split"] == "train":
                frames[r["source_id"]] = frames.get(r["source_id"], 0) + r["frames"]
        for s in dev_src:
            self.assertTrue(roles.DEV_MIN <= frames[s] <= roles.DEV_MAX, (s, frames[s]))
        self.assertEqual(sorted({r["sport"] for r in rows if r["role"] == "dev"}), sorted(roles.SPORTS))
        # basketball: v_a1 = 1200, v_a2 = 4000, v_a3 = 2100 -> chi v_a1 va v_a3 du dieu kien; chon theo ma bam
        want = min(["v_a1", "v_a3"], key=lambda s: hashlib.sha256(f"{roles.SEED}|{s}".encode()).hexdigest())
        self.assertIn(want, dev_src)
        self.assertNotIn("v_a2", dev_src)   # 4000 khung, qua lon
        self.assertNotIn("v_f2", dev_src)   # 300 khung, qua nho

    def test_sources_never_split_across_roles_and_val_is_main(self):
        clips, sport_of, tr, va = build()
        rows = roles.assign(clips, sport_of, tr, va)
        by_src = {}
        for r in rows:
            by_src.setdefault(r["source_id"], set()).add(r["role"])
        self.assertTrue(all(len(v) == 1 for v in by_src.values()))
        self.assertEqual({r["role"] for r in rows if r["split"] == "val"}, {"main"})
        self.assertEqual(len(rows), len(clips))

    def test_deterministic(self):
        clips, sport_of, tr, va = build()
        a = roles.assign(clips, sport_of, tr, va)
        b = roles.assign(list(reversed(clips)), sport_of, tr, va)
        self.assertEqual(a, b)

    def test_fail_loudly(self):
        clips, sport_of, tr, va = build()
        with self.assertRaises(ValueError):                       # danh sach clip khong khop
            roles.assign(clips, sport_of, tr[:-1], va)
        clips2, sport2, tr2, va2 = build(train=[t for t in TRAIN if t[0] != "v_f1"])   # football khong con nguon du dieu kien
        with self.assertRaises(ValueError):
            roles.assign(clips2, sport2, tr2, va2)
        clips3, sport3, tr3, va3 = build(val=VAL + [("v_a1", "basketball", 1, 500)])    # trung video nguon train va val
        with self.assertRaises(ValueError):
            roles.assign(clips3, sport3, tr3, va3)

    def test_cli_writes_csv(self):
        clips, sport_of, tr, va = build()
        with tempfile.TemporaryDirectory() as t:
            sd = os.path.join(t, "splits")
            os.makedirs(sd)
            def write(name, items):
                with open(os.path.join(sd, name + ".txt"), "w", encoding="utf-8") as f:
                    f.write("\n".join(items) + "\n")
            write("train", tr)
            write("val", va)
            for sp in roles.SPORTS:
                write(sp, [c for c, s in sport_of.items() if s == sp])
            summ = os.path.join(t, "summary.json")
            with open(summ, "w", encoding="utf-8") as f:
                json.dump({"clips": clips}, f)
            out = os.path.join(t, "roles.csv")
            self.assertEqual(roles.main(["--summary", summ, "--splits-dir", sd, "--out", out]), 0)
            with open(out, encoding="utf-8") as f:
                lines = f.read().splitlines()
            self.assertEqual(lines[0], "split,source_id,clip,sport,frames,role")
            self.assertEqual(len(lines) - 1, len(clips))


if __name__ == "__main__":
    unittest.main(verbosity=2)
