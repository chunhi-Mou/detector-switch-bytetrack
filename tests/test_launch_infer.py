"""Kiem tra launch_infer.py: dung lenh, kiem MANIFEST, bo qua job da xong, thu ket qua (runner va spawn gia).
Chay: python test_launch_infer.py   (khong can mang, khong goi Modal)
Vao: khong. Ra: in OK hoac loi cua unittest.
"""
import importlib.util
import json
import os
import tempfile
import unittest

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
spec = importlib.util.spec_from_file_location("li", os.path.join(HERE, "launch_infer.py"))
li = importlib.util.module_from_spec(spec)
spec.loader.exec_module(li)
PLAN_PATH = os.path.join(HERE, "..", "infer_plan.json")


def write_manifest(root, name, verified=True):
    d = os.path.join(root, "weights", name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump({"name": name, "files": [{"role": "weights", "local": f"{name}/x.pt", "verified": verified}]}, f)


class FakeProc:
    def __init__(self, pid):
        self.pid = pid

    def wait(self):
        return 0


class Spawner:
    def __init__(self):
        self.calls = []

    def __call__(self, cmd, env, log):
        self.calls.append((cmd, env, log))
        return FakeProc(1000 + len(self.calls))


def run(root, *args, spawn=None, runner=None):
    base = ["--plan", PLAN_PATH, "--weights-root", os.path.join(root, "weights"), "--results-root", os.path.join(root, "results"),
            "--dets-root", os.path.join(root, "dets")]
    return li.main(base + list(args), spawn=spawn or Spawner(), runner=runner)


FIVE = ["yolo11l", "yolov8l", "yolo26l", "rtdetrl", "dfinel"]


class PlanTest(unittest.TestCase):
    def test_plan_has_five_finetuned_four_zeroshot_one_control_unique_names(self):
        plan = li.load_plan(PLAN_PATH)
        groups = [j["group"] for j in plan["jobs"]]
        self.assertEqual((groups.count("finetuned"), groups.count("zeroshot"), groups.count("control")), (5, 4, 1))
        self.assertEqual(len({j["name"] for j in plan["jobs"]}), len(plan["jobs"]))
        self.assertEqual([j["name"] for j in plan["jobs"] if j["group"] == "finetuned"], FIVE)
        self.assertEqual(plan["datasets"], "sportsmot_main,sportsmot_dev,indoor,drone,outdoor")
        for j in plan["jobs"]:
            self.assertIn(j["profile"], ("profA", "profB"))

    def test_build_cmd_flags(self):
        plan = li.load_plan(PLAN_PATH)
        by = {j["name"]: j for j in plan["jobs"]}
        c = li.build_cmd(by["yolo26l"], plan["datasets"], py="py")
        self.assertEqual(c[c.index("--end2end") + 1], "true")
        self.assertNotIn("--classes", c)
        z = li.build_cmd(by["yolo26l-zs"], plan["datasets"], py="py")
        self.assertEqual((z[z.index("--classes") + 1], z[z.index("--end2end") + 1], z[z.index("--weights") + 1]), ("0", "true", "yolo26l.pt"))
        d = li.build_cmd(by["dfinel"], plan["datasets"], py="py")
        self.assertEqual((d[d.index("--family") + 1], d[d.index("--dfine-config") + 1]), ("dfine", "dfinel_ft.yml"))
        n = li.build_cmd(by["yolo26l-nonms"], plan["datasets"], py="py")
        self.assertEqual(n[n.index("--end2end") + 1], "false")
        self.assertIn("--detach", c)

    def test_env_only_dfine_sets_image_family(self):
        plan = li.load_plan(PLAN_PATH)
        by = {j["name"]: j for j in plan["jobs"]}
        os.environ["INFER_FAMILY"] = "dfine"                                   # bien con sot cua phien truoc khong duoc lan sang job khac
        try:
            self.assertNotIn("INFER_FAMILY", li.job_env(by["yolo11l"]))
            self.assertEqual(li.job_env(by["dfinel"])["INFER_FAMILY"], "dfine")
            self.assertEqual(li.job_env(by["rtdetrl"])["MODAL_PROFILE"], "profB")
        finally:
            del os.environ["INFER_FAMILY"]


class LaunchTest(unittest.TestCase):
    def test_skips_finetuned_job_without_verified_manifest(self):
        with tempfile.TemporaryDirectory() as t:
            write_manifest(t, "yolo26l")
            write_manifest(t, "yolov8l", verified=False)
            sp = Spawner()
            rc = run(t, "--launch", "--only", "yolo26l,yolo11l,yolov8l,yolo11l-zs", spawn=sp)
            self.assertEqual(rc, 1)
            self.assertEqual([c[0][c[0].index("--name") + 1] for c in sp.calls], ["yolo26l", "yolo11l-zs"])

    def test_control_job_needs_manifest_of_its_finetuned_weights(self):
        with tempfile.TemporaryDirectory() as t:
            for n in FIVE:
                write_manifest(t, n)
            sp = Spawner()
            self.assertEqual(run(t, "--launch", "--group", "control", spawn=sp), 0)
            self.assertEqual(len(sp.calls), 1)
            self.assertEqual(sp.calls[0][2].replace("\\", "/").split("/")[-1], "yolo26l-nonms.profB.log")

    def test_skip_done_job_unless_force_and_records_launch(self):
        with tempfile.TemporaryDirectory() as t:
            for n in FIVE:
                write_manifest(t, n)
            d = os.path.join(t, "results", "infer", "yolo11l.profA")
            os.makedirs(d)
            json.dump({"status": "ok"}, open(os.path.join(d, "summary.json"), "w"))
            sp = Spawner()
            run(t, "--launch", "--only", "yolo11l", spawn=sp)
            self.assertEqual(sp.calls, [])
            run(t, "--launch", "--only", "yolo11l", "--force", spawn=sp)
            self.assertEqual(len(sp.calls), 1)
            rec = json.load(open(os.path.join(t, "results", "launch", "launched.json"), encoding="utf-8"))
            self.assertEqual((rec[0]["name"], rec[0]["pid"]), ("yolo11l", 1001))

    def test_wait_waits_for_every_client(self):
        waited = []

        class P(FakeProc):
            def wait(self):
                waited.append(self.pid)
                return 0

        class Sp(Spawner):
            def __call__(self, cmd, env, log):
                self.calls.append((cmd, env, log))
                return P(2000 + len(self.calls))

        with tempfile.TemporaryDirectory() as t:
            for n in FIVE:
                write_manifest(t, n)
            self.assertEqual(run(t, "--launch", "--wait", "--group", "zeroshot", spawn=Sp()), 0)
            self.assertEqual(waited, [2001, 2002, 2003, 2004])

    def test_list_does_not_spawn(self):
        with tempfile.TemporaryDirectory() as t:
            sp = Spawner()
            self.assertEqual(run(t, "--list", spawn=sp), 0)
            self.assertEqual(sp.calls, [])


def fake_modal(summary, n_npz, nested_name="x"):
    """runner gia: `volume get /dets/<ten>/summary.json` va `/dets/<ten>` ghi tep vao thu muc dich."""
    calls = []

    def runner(args, profile):
        calls.append((args, profile))
        remote, dest = args[3], args[4]
        os.makedirs(dest, exist_ok=True)
        if remote.endswith("summary.json"):
            json.dump(summary, open(os.path.join(dest, "summary.json"), "w"))
        else:
            name = remote.rstrip("/").split("/")[-1]
            for i in range(n_npz):
                p = os.path.join(dest, name, "sportsmot_main")
                os.makedirs(p, exist_ok=True)
                open(os.path.join(p, f"c{i}.npz"), "wb").write(b"x")

        class P:
            returncode, stdout, stderr = 0, "", ""
        return P()
    runner.calls = calls
    return runner


GOOD = {"status": "ok", "gpu": "NVIDIA A10", "gpu_torch": "NVIDIA A10", "npz_total": 3, "missing_clips": [], "worker_returncodes": [0, 0], "frames_new": 90,
        "weights_info": {"sha256": "ab" * 32}}


class CollectTest(unittest.TestCase):
    def test_collect_ok_downloads_summary_and_dets(self):
        with tempfile.TemporaryDirectory() as t:
            r = fake_modal(GOOD, 3)
            self.assertEqual(run(t, "--collect", "--only", "yolo11l", runner=r), 0)
            self.assertTrue(os.path.exists(os.path.join(t, "results", "infer", "yolo11l.profA", "summary.json")))
            self.assertEqual(len([c for c in r.calls if not c[0][3].endswith("summary.json")]), 1)

    def test_collect_checks_weights_sha_against_manifest(self):
        with tempfile.TemporaryDirectory() as t:
            d = os.path.join(t, "weights", "yolo11l")
            os.makedirs(d)
            json.dump({"files": [{"role": "weights", "sha256": "cd" * 32, "verified": True, "local": "x"}]}, open(os.path.join(d, "MANIFEST.json"), "w"))
            self.assertEqual(run(t, "--collect", "--only", "yolo11l", runner=fake_modal(GOOD, 3)), 1)          # "ab.." khac "cd.."
        with tempfile.TemporaryDirectory() as t:
            d = os.path.join(t, "weights", "yolo11l")
            os.makedirs(d)
            json.dump({"files": [{"role": "weights", "sha256": "ab" * 32, "verified": True, "local": "x"}]}, open(os.path.join(d, "MANIFEST.json"), "w"))
            self.assertEqual(run(t, "--collect", "--only", "yolo11l", runner=fake_modal(GOOD, 3)), 0)
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(run(t, "--collect", "--only", "yolo11l-zs", runner=fake_modal(GOOD, 3)), 0)       # zero-shot: khong co MANIFEST, khong kiem

    def test_collect_rejects_wrong_gpu_missing_clips_or_count(self):
        for bad, n in ((dict(GOOD, gpu="NVIDIA A10G"), 3), (dict(GOOD, gpu_torch="NVIDIA A10G"), 3), (dict(GOOD, missing_clips=["a"]), 3),
                       (dict(GOOD, status="error"), 3), (dict(GOOD, worker_returncodes=[0, 1]), 3), (GOOD, 2)):
            with tempfile.TemporaryDirectory() as t:
                self.assertEqual(run(t, "--collect", "--only", "yolo11l", runner=fake_modal(bad, n)), 1, bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
