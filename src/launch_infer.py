"""Chay suy luan theo infer_plan.json: dung lenh, chay tung job bang `modal run --detach`, thu ket qua.
Chay: python launch_infer.py --list [--group finetuned|zeroshot|control] [--only a,b]
      python launch_infer.py --launch [--group ...] [--only ...] [--force] [--wait]
      python launch_infer.py --collect [--group ...] [--only ...]
Vao: infer_plan.json; weights/<ten>/MANIFEST.json (fetch_finetune_result.py ghi). Ra: log moi job o results/launch/<ten>.<profile>.log va launched.json;
--collect tai detection ve dets/<ten>/ va ban tom tat ve results/infer/<ten>.<profile>/summary.json, kiem so tep NPZ, trang thai, GPU.

Job finetuned/control can MANIFEST da kiem SHA-256 cua trong so. Job da co summary.json status ok duoc bo qua tru khi --force.
Moi job la mot tien trinh `modal run --detach`: client thoat thi app van chay xong, khi do --collect keo ket qua tu Volume.
"""
import argparse
import datetime
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
VOLUME = "detswitch-data"
GPU_OK = "NVIDIA A10"


def load_plan(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def select(plan, group=None, only=None):
    jobs = plan["jobs"]
    if group:
        jobs = [j for j in jobs if j["group"] == group]
    if only:
        names = [x for x in only.split(",") if x]
        unknown = set(names) - {j["name"] for j in plan["jobs"]}
        if unknown:
            raise SystemExit(f"khong co job: {sorted(unknown)}")
        jobs = [j for j in jobs if j["name"] in names]
    return jobs


def manifest_ok(weights_root, name):
    """(ok, ly do): MANIFEST.json cua <name> ton tai va moi tep trong so `verified` la True (tep cau hinh co the None)."""
    p = os.path.join(weights_root, name, "MANIFEST.json")
    if not os.path.exists(p):
        return False, f"thieu {p}"
    with open(p, encoding="utf-8") as f:
        m = json.load(f)
    bad = [x.get("local") for x in m.get("files", []) if x.get("role") == "weights" and x.get("verified") is not True]
    if not m.get("files") or bad:
        return False, f"{p}: trong so chua kiem SHA-256 ({bad or 'khong co tep'})"
    return True, ""


def manifest_sha(weights_root, name):
    """sha256 cua tep trong so (role weights) ghi trong MANIFEST.json, hoac None."""
    p = os.path.join(weights_root, name, "MANIFEST.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return next((x.get("sha256") for x in json.load(f).get("files", []) if x.get("role") == "weights"), None)


def build_cmd(job, datasets, py=None):
    cmd = [py or sys.executable, "-W", "ignore", "-m", "modal", "run", "--detach", os.path.join("src", "modal_infer.py"),
           "--name", job["name"], "--weights", job["weights"], "--family", job["family"], "--datasets", datasets]
    if job.get("end2end"):
        cmd += ["--end2end", job["end2end"]]
    if job.get("classes"):
        cmd += ["--classes", job["classes"]]
    if job.get("dfine_config"):
        cmd += ["--dfine-config", job["dfine_config"]]
    return cmd


def job_env(job):
    env = dict(os.environ, MODAL_PROFILE=job["profile"], PYTHONIOENCODING="utf-8")
    env.pop("INFER_FAMILY", None)
    if job["family"] == "dfine":
        env["INFER_FAMILY"] = "dfine"           # chon anh container D-FINE (modal_infer.py doc bien nay luc import)
    return env


def default_spawn(cmd, env, logpath):
    os.makedirs(os.path.dirname(logpath), exist_ok=True)
    fh = open(logpath, "ab")
    return subprocess.Popen(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT)


def summary_ok(results_root, job):
    p = os.path.join(results_root, "infer", f"{job['name']}.{job['profile']}", "summary.json")
    if not os.path.exists(p):
        return False
    with open(p, encoding="utf-8") as f:
        return json.load(f).get("status") == "ok"


def launch(plan, jobs, a, spawn=default_spawn):
    launched, procs, rc = [], [], 0
    for j in jobs:
        if j["group"] in ("finetuned", "control"):
            ok, why = manifest_ok(a.weights_root, j.get("finetuned_as", j["name"]))
            if not ok:
                print(f"BO QUA {j['name']}: {why}")
                rc = 1
                continue
        if summary_ok(a.results_root, j) and not a.force:
            print(f"BO QUA {j['name']}: da co summary.json status ok (dung --force de chay lai)")
            continue
        cmd = build_cmd(j, plan["datasets"])
        log = os.path.join(a.results_root, "launch", f"{j['name']}.{j['profile']}.log")
        proc = spawn(cmd, job_env(j), log)
        procs.append((j["name"], proc))
        launched.append({"name": j["name"], "profile": j["profile"], "pid": proc.pid, "cmd": cmd, "log": log.replace("\\", "/"),
                         "launched_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
        print(f"da chay {j['name']} ({j['profile']}) pid {proc.pid}", flush=True)
    lp = os.path.join(a.results_root, "launch", "launched.json")
    os.makedirs(os.path.dirname(lp), exist_ok=True)
    old = json.load(open(lp, encoding="utf-8")) if os.path.exists(lp) else []
    with open(lp, "w", encoding="utf-8") as f:
        json.dump(old + launched, f, ensure_ascii=False, indent=1)
    if a.wait:                                          # giu tien trinh nay song cung cac client (chay no o che do nen); client chet thi app detach van xong, dung --collect
        for name, proc in procs:
            code = proc.wait()
            print(f"{name}: client thoat ma {code}", flush=True)
    return rc


def run_modal(args, profile):
    env = dict(os.environ, MODAL_PROFILE=profile, PYTHONIOENCODING="utf-8")
    return subprocess.run([sys.executable, "-W", "ignore", "-m", "modal", *args], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")


def collect(jobs, a, runner=run_modal):
    rc = 0
    for j in jobs:
        sdir = os.path.join(a.results_root, "infer", f"{j['name']}.{j['profile']}")
        spath = os.path.join(sdir, "summary.json")
        os.makedirs(sdir, exist_ok=True)
        if not os.path.exists(spath):
            p = runner(["volume", "get", VOLUME, f"/dets/{j['name']}/summary.json", sdir, "--force"], j["profile"])
            if p.returncode != 0 or not os.path.exists(spath):
                print(f"{j['name']}: chua co summary tren Volume (lan chay chua xong?)")
                rc = 1
                continue
        s = json.load(open(spath, encoding="utf-8"))
        bad = []
        if s.get("status") != "ok":
            bad.append(f"status={s.get('status')!r}")
        if s.get("missing_clips"):
            bad.append(f"thieu clip {s['missing_clips'][:3]}")
        if any(c != 0 for c in s.get("worker_returncodes", [])):
            bad.append("tien trinh con loi")
        if s.get("gpu") != GPU_OK or s.get("gpu_torch") not in (None, GPU_OK):
            bad.append(f"GPU {s.get('gpu')}/{s.get('gpu_torch')}")
        if j["group"] in ("finetuned", "control"):                  # trong so dung luc suy luan phai chinh la tep da kiem SHA-256 o may local
            want = manifest_sha(a.weights_root, j.get("finetuned_as", j["name"]))
            got = (s.get("weights_info") or {}).get("sha256")
            if want and got != want:
                bad.append(f"sha256 trong so luc suy luan {str(got)[:12]} khac MANIFEST {want[:12]}")
        if bad:
            print(f"{j['name']}: KHONG DAT ({'; '.join(bad)}); loai va chay lai")
            rc = 1
            continue
        ddir = os.path.join(a.dets_root, j["name"])
        n_have = sum(1 for _, _, fs in os.walk(ddir) for f in fs if f.endswith(".npz")) if os.path.isdir(ddir) else 0
        if n_have != s.get("npz_total"):
            os.makedirs(a.dets_root, exist_ok=True)
            p = runner(["volume", "get", VOLUME, f"/dets/{j['name']}", a.dets_root, "--force"], j["profile"])
            n_have = sum(1 for _, _, fs in os.walk(ddir) for f in fs if f.endswith(".npz")) if os.path.isdir(ddir) else 0
            if p.returncode != 0:
                print(f"{j['name']}: tai that bai: {(p.stderr or p.stdout)[-200:]}")
                rc = 1
                continue
        ok = n_have == s.get("npz_total")
        print(f"{'OK ' if ok else 'LOI'} {j['name']:<14} {j['profile']:<12} npz {n_have}/{s.get('npz_total')} khung {s.get('frames_new')} sha256 trong so {str((s.get('weights_info') or {}).get('sha256'))[:12]}")
        rc = rc if ok else 1
    return rc


def main(argv=None, spawn=default_spawn, runner=run_modal) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plan", default=os.path.join("infer_plan.json"))
    ap.add_argument("--group")
    ap.add_argument("--only")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--launch", action="store_true")
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--wait", action="store_true", help="cho cac client modal thoat roi moi ket thuc (dung khi chay o che do nen)")
    ap.add_argument("--weights-root", default=os.path.join("weights"))
    ap.add_argument("--results-root", default=os.path.join("results"))
    ap.add_argument("--dets-root", default=os.path.join("dets"))
    a = ap.parse_args(argv)
    plan = load_plan(a.plan)
    jobs = select(plan, a.group, a.only)
    if a.list or not (a.launch or a.collect):
        for j in jobs:
            print(f"{j['name']:<14} {j['group']:<9} {j['profile']:<12} {' '.join(build_cmd(j, plan['datasets'], py='python')[3:])}")
        return 0
    if a.launch:
        return launch(plan, jobs, a, spawn)
    return collect(jobs, a, runner)


if __name__ == "__main__":
    sys.exit(main())
