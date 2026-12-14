"""Kiem tra fetch_finetune_result.py bang runner gia (khong goi Modal that): chep dung, lech SHA, chay lai, khong ghi de, tu choi GPU sai loai, sao chep len Volume.
Chay: python test_fetch_finetune_result.py   (khong can mang, khong can tai khoan Modal)
Vao: khong. Ra: in OK hoac loi cua unittest.
"""
import hashlib
import importlib.util
import json
import os
import tempfile
import unittest

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
spec = importlib.util.spec_from_file_location("fr", os.path.join(HERE, "fetch_finetune_result.py"))
fr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fr)

W = b"trong so gia " * 1000


def sha(b):
    return hashlib.sha256(b).hexdigest()


class P:
    def __init__(self, rc=0, out="", err=""):
        self.returncode, self.stdout, self.stderr = rc, out, err


class Fake:
    """Thay cho `modal` voi mot Volume gia (dict duong dan -> bytes): get/put/cp/ls. nested: `get` long them thu muc con; cp_rc/put_rc: ma loi gia."""

    def __init__(self, files, nested=False, put_rc=0, cp_rc=0):
        self.vol = dict(files)
        self.nested, self.put_rc, self.cp_rc, self.calls = nested, put_rc, cp_rc, []

    def __call__(self, args, profile):
        self.calls.append((list(args), profile))
        op = args[:2]
        if op == ["volume", "get"]:
            remote, dest = args[3], args[4]
            if remote not in self.vol:
                return P(1, "", f"khong co {remote}")
            d = os.path.join(dest, "weights") if self.nested else dest
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, os.path.basename(remote)), "wb") as f:
                f.write(self.vol[remote])
            return P(0)
        if op == ["volume", "put"]:
            if self.put_rc == 0:
                with open(args[3], "rb") as f:
                    self.vol[args[4]] = f.read()
            return P(self.put_rc, "", "" if self.put_rc == 0 else "da ton tai")
        if op == ["volume", "cp"]:
            if self.cp_rc != 0 or args[3] not in self.vol:
                return P(self.cp_rc or 1, "", "cp loi")
            self.vol[args[4]] = self.vol[args[3]]
            return P(0)
        if op == ["volume", "ls"]:
            base = args[3].rstrip("/") + "/"
            ents = [{"filename": k.lstrip("/"), "type": "file", "size": len(v)} for k, v in self.vol.items() if k.startswith(base)]
            return P(0, json.dumps(ents)) if ents else P(1, "", "path khong ton tai")
        return P(2, "", "lenh la")

    def of(self, *op):
        return [c for c in self.calls if c[0][:2] == list(op)]


def write_info(root, name, profile, info, kind="final"):
    d = os.path.join(root, "results", kind, f"{name}.{profile}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f)


def ultra_info(data=W, **kw):
    info = {"status": "ok", "gpu": "NVIDIA A10", "gpu_torch": "NVIDIA A10", "volume_path": "/results/final/yolo11l",
            "last_pt": {"sha256": sha(data), "bytes": len(data)}}
    info.update(kw)
    return info


def run(root, runner, name="yolo11l", profile="profA", extra=()):
    return fr.main(["--profile", profile, "--name", name, "--results-root", os.path.join(root, "results"),
                    "--weights-root", os.path.join(root, "weights"), *extra], runner=runner)


def manifest(root, name="yolo11l"):
    with open(os.path.join(root, "weights", name, "MANIFEST.json"), encoding="utf-8") as f:
        return json.load(f)


REMOTE = "/results/final/yolo11l/weights/last.pt"


class PlanTest(unittest.TestCase):
    def test_ultralytics_and_dfine_and_unfinished(self):
        p = fr.plan(ultra_info(), "final", "yolo11l")
        self.assertEqual([(x["remote"], x["volume_name"]) for x in p], [(REMOTE, "yolo11l_ft.pt")])
        d = fr.plan({"volume_path": "/results/final/dfinel", "final_checkpoint": {"file": "best_stg2.pth", "sha256": "ab", "bytes": 5}}, "final", "dfinel")
        self.assertEqual([(x["role"], x["remote"], x["volume_name"]) for x in d],
                         [("weights", "/results/final/dfinel/out/best_stg2.pth", "dfinel_ft.pth"),
                          ("config", "/results/final/dfinel/sportsmot_l.yml", "dfinel_ft.yml")])
        with self.assertRaises(ValueError):
            fr.plan({"status": "ok"}, "final", "x")


class FetchTest(unittest.TestCase):
    def test_ok_moves_file_after_verification_and_writes_manifest(self):
        with tempfile.TemporaryDirectory() as t:
            write_info(t, "yolo11l", "profA", ultra_info())
            fake = Fake({REMOTE: W})
            self.assertEqual(run(t, fake), 0)
            final = os.path.join(t, "weights", "yolo11l", "last.pt")
            self.assertEqual(sha(open(final, "rb").read()), sha(W))
            m = manifest(t)
            self.assertTrue(m["files"][0]["verified"])
            self.assertEqual(m["files"][0]["sha256"], sha(W))
            self.assertEqual(m["gpu"], "NVIDIA A10")
            self.assertFalse(os.path.exists(os.path.join(t, "weights", "yolo11l", ".incoming")))
            self.assertEqual(fake.of("volume", "get")[0][1], "profA")        # dung profile da chon

    def test_nested_download_is_found(self):
        with tempfile.TemporaryDirectory() as t:
            write_info(t, "yolo11l", "profA", ultra_info())
            self.assertEqual(run(t, Fake({REMOTE: W}, nested=True)), 0)
            self.assertTrue(os.path.exists(os.path.join(t, "weights", "yolo11l", "last.pt")))

    def test_sha_mismatch_is_not_placed(self):
        with tempfile.TemporaryDirectory() as t:
            write_info(t, "yolo11l", "profA", ultra_info())
            self.assertEqual(run(t, Fake({REMOTE: W + b"x"})), 1)
            self.assertFalse(os.path.exists(os.path.join(t, "weights", "yolo11l", "last.pt")))
            self.assertIs(manifest(t)["files"][0]["verified"], False)

    def test_missing_remote_file_fails_without_crash(self):
        with tempfile.TemporaryDirectory() as t:
            write_info(t, "yolo11l", "profA", ultra_info())
            self.assertEqual(run(t, Fake({})), 1)
            self.assertIn("error", manifest(t)["files"][0])

    def test_rerun_does_not_download_again(self):
        with tempfile.TemporaryDirectory() as t:
            write_info(t, "yolo11l", "profA", ultra_info())
            self.assertEqual(run(t, Fake({REMOTE: W})), 0)
            fake2 = Fake({})
            self.assertEqual(run(t, fake2), 0)
            self.assertEqual(fake2.of("volume", "get"), [])
            self.assertEqual(manifest(t)["files"][0]["source"], "da_co_va_khop")

    def test_existing_different_file_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as t:
            write_info(t, "yolo11l", "profA", ultra_info())
            final = os.path.join(t, "weights", "yolo11l", "last.pt")
            os.makedirs(os.path.dirname(final))
            with open(final, "wb") as f:
                f.write(b"khac")
            self.assertEqual(run(t, Fake({REMOTE: W})), 2)
            self.assertEqual(open(final, "rb").read(), b"khac")


class GateTest(unittest.TestCase):
    def test_wrong_or_missing_gpu_refused_before_any_download(self):
        for bad in ({"gpu": "NVIDIA A10G"}, {"gpu_torch": "NVIDIA A10G"}, {"gpu": None}):
            with tempfile.TemporaryDirectory() as t:
                write_info(t, "yolo11l", "profA", ultra_info(**bad))
                fake = Fake({REMOTE: W})
                self.assertEqual(run(t, fake), 4, bad)
                self.assertEqual(fake.calls, [])

    def test_unfinished_run_refused(self):
        with tempfile.TemporaryDirectory() as t:
            write_info(t, "yolo11l", "profA", ultra_info(status="train_failed"))
            self.assertEqual(run(t, Fake({})), 1)
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(run(t, Fake({})), 1)                                    # khong co info.json


class PullInfoTest(unittest.TestCase):
    def volume_without_local_info(self):
        orig = ultra_info()
        del orig["volume_path"]                                                       # Volume khong luu truong nay cho Ultralytics
        return orig, Fake({REMOTE: W, "/results/final/yolo11l/info.json": json.dumps(orig).encode("utf-8"),
                           "/results/final/yolo11l/results.csv": b"epoch,x\n1,2\n", "/results/final/yolo11l/args.yaml": b"a: 1\n"})

    def test_pull_info_when_client_died(self):
        with tempfile.TemporaryDirectory() as t:
            orig, fake = self.volume_without_local_info()
            self.assertEqual(run(t, fake, extra=["--pull-info"]), 0)
            rdir = os.path.join(t, "results", "final", "yolo11l.profA")
            got = json.load(open(os.path.join(rdir, "info.json"), encoding="utf-8"))
            self.assertEqual((got["volume_path"], got["pulled_from_volume"]), ("/results/final/yolo11l", True))
            self.assertEqual(json.load(open(os.path.join(rdir, "info.volume.json"), encoding="utf-8")), orig)   # ban goc giu nguyen
            self.assertTrue(os.path.exists(os.path.join(rdir, "results.csv")) and os.path.exists(os.path.join(rdir, "args.yaml")))
            self.assertFalse(os.path.exists(os.path.join(rdir, "sportsmot_l.yml")))        # khong co tren Volume: bo qua, khong loi
            self.assertTrue(os.path.exists(os.path.join(t, "weights", "yolo11l", "last.pt")))

    def test_without_flag_or_without_remote_info_fails(self):
        with tempfile.TemporaryDirectory() as t:
            _, fake = self.volume_without_local_info()
            self.assertEqual(run(t, fake), 1)
            self.assertEqual(fake.of("volume", "get"), [])
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(run(t, Fake({REMOTE: W}), extra=["--pull-info"]), 1)


class CopyToVolumeTest(unittest.TestCase):
    def test_server_side_copy_not_local_upload_and_manifest_saved_on_volume(self):
        with tempfile.TemporaryDirectory() as t:
            write_info(t, "yolo11l", "profA", ultra_info())
            fake = Fake({REMOTE: W})
            self.assertEqual(run(t, fake, extra=["--put-to-volume"]), 0)
            cps = fake.of("volume", "cp")
            self.assertEqual(len(cps), 1)
            args, prof = cps[0]
            self.assertEqual((args[2], args[3], args[4], prof), (fr.VOLUME, REMOTE, "/weights/yolo11l_ft.pt", "profA"))
            puts = fake.of("volume", "put")                                          # chi con tep MANIFEST nho duoc tai len, khong co trong so
            self.assertEqual([c[0][4] for c in puts], ["/weights/yolo11l_ft.manifest.json"])
            self.assertNotIn("--force", [x for c in fake.of("volume", "cp") + fake.of("volume", "put") for x in c[0]])   # khong bao gio ghi de tren Volume
            self.assertEqual(fake.vol["/weights/yolo11l_ft.pt"], W)
            m = manifest(t)
            self.assertTrue(all(x["ok"] for x in m["copy_to_volume"]))

    def test_rerun_is_idempotent_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as t:
            write_info(t, "yolo11l", "profA", ultra_info())
            fake = Fake({REMOTE: W})
            self.assertEqual(run(t, fake, extra=["--put-to-volume"]), 0)
            n_cp, n_put = len(fake.of("volume", "cp")), len(fake.of("volume", "put"))
            self.assertEqual(run(t, fake, extra=["--put-to-volume"]), 0)
            self.assertEqual((len(fake.of("volume", "cp")), len(fake.of("volume", "put"))), (n_cp, n_put))
            self.assertEqual(manifest(t)["copy_to_volume"][0]["how"], "da_co")

    def test_existing_target_with_other_size_is_error_not_overwritten(self):
        with tempfile.TemporaryDirectory() as t:
            write_info(t, "yolo11l", "profA", ultra_info())
            fake = Fake({REMOTE: W, "/weights/yolo11l_ft.pt": b"cu"})
            self.assertEqual(run(t, fake, extra=["--put-to-volume"]), 3)
            self.assertEqual(fake.vol["/weights/yolo11l_ft.pt"], b"cu")
            self.assertEqual(fake.of("volume", "cp"), [])

    def test_cp_failure_returns_3_and_mismatch_never_copies(self):
        with tempfile.TemporaryDirectory() as t:
            write_info(t, "yolo11l", "profA", ultra_info())
            self.assertEqual(run(t, Fake({REMOTE: W}, cp_rc=1), extra=["--put-to-volume"]), 3)
        with tempfile.TemporaryDirectory() as t:
            write_info(t, "yolo11l", "profA", ultra_info())
            fake = Fake({REMOTE: b"hong"})
            self.assertEqual(run(t, fake, extra=["--put-to-volume"]), 1)
            self.assertEqual(fake.of("volume", "cp"), [])

    def test_dfine_checkpoint_and_config(self):
        ck = b"checkpoint dfine" * 50
        cfg = b"task: detection\r\n"
        info = {"status": "ok", "gpu": "NVIDIA A10", "gpu_torch": "NVIDIA A10", "volume_path": "/results/final/dfinel",
                "final_checkpoint": {"file": "best_stg2.pth", "sha256": sha(ck), "bytes": len(ck)}}
        with tempfile.TemporaryDirectory() as t:
            write_info(t, "dfinel", "profB", info)
            fake = Fake({"/results/final/dfinel/out/best_stg2.pth": ck, "/results/final/dfinel/sportsmot_l.yml": cfg})
            self.assertEqual(run(t, fake, name="dfinel", profile="profB", extra=["--put-to-volume"]), 0)
            m = manifest(t, "dfinel")
            self.assertEqual([f["role"] for f in m["files"]], ["weights", "config"])
            self.assertTrue(m["files"][0]["verified"])
            self.assertIsNone(m["files"][1]["verified"])
            self.assertEqual([p["target"] for p in m["copy_to_volume"]],
                             ["/weights/dfinel_ft.manifest.json", "/weights/dfinel_ft.pth", "/weights/dfinel_ft.yml"])
            self.assertEqual(fake.vol["/weights/dfinel_ft.pth"], ck)


if __name__ == "__main__":
    unittest.main(verbosity=2)
