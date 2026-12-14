"""Suy luan mot detector Ultralytics (da finetune hoac COCO goc) tren cac clip va luu detection (box + diem) len Volume, tren Modal A10.
Chay thu (re; chon tai khoan bang MODAL_PROFILE):
    MODAL_PROFILE=<profile> modal run modal_infer.py --name pilot-yolo11l-zs --weights yolo11l.pt --family yolo \
        --classes 0 --datasets sportsmot_main --clips-per-dataset 2 --limit-frames 300
Chay day du: bo gioi han (--clips-per-dataset 0 --limit-frames 0, mac dinh).
Vao: Volume detswitch-data (/raw/..., /meta/roles_sportsmot.csv, /weights/<ten>.pt neu dung trong so da finetune). Ra: /dets/<ten>/<bo>/<clip>.npz
va /dets/<ten>/summary.json tren Volume; summary o may cuc bo results/infer/<ten>.<profile>/.

Cai dat suy luan: imgsz 640, conf 0.01, iou 0.7 (NMS neu mo hinh dung NMS), max_det 300,
half (FP16), mot hat giong khong ap dung (suy luan khong ngau nhien). Mot loai GPU: dung `NVIDIA A10`. Nhieu tien trinh cung dung mot GPU de giai ma
video 4K song song.
"""
import datetime
import json
import os
import pathlib
import subprocess
import sys
import threading
import time

import modal

HERE = pathlib.Path(__file__).resolve().parent
VOLUME_NAME = "detswitch-data"
GPU = "A10"
CPU_CORES = 8
MEMORY_MIB = 32768
SAMPLE_EVERY_S = 15

DFINE_COMMIT = "956d1709314c2c6a4df6f34de232054578a7449f"   # cung commit voi modal_finetune_dfine.py
IMAGE_KIND = os.environ.get("INFER_FAMILY", "ultralytics")   # "dfine" de dung anh container cua D-FINE (dat bien truoc khi chay)

app = modal.App("detswitch-infer")
vol = modal.Volume.from_name(VOLUME_NAME)
_base = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("numpy==2.4.6", "opencv-python==4.13.0.92", "torch==2.12.1", "torchvision==0.27.1",
                 extra_index_url="https://download.pytorch.org/whl/cu126")
)
if IMAGE_KIND == "dfine":
    image = (
        _base
        .pip_install("pillow", "faster-coco-eval==1.6.7", "PyYAML", "tensorboard", "scipy", "calflops", "transformers", "loguru",
                     "matplotlib", "defusedxml", "rich", "pycocotools")
        .run_commands(f"git clone https://github.com/Peterande/D-FINE.git /opt/dfine && cd /opt/dfine && git checkout {DFINE_COMMIT}")
    )
else:
    image = _base.pip_install("ultralytics==8.4.51", "ultralytics-thop==2.2.3")
image = (
    image
    .env({"INFER_FAMILY": IMAGE_KIND})     # container nhap lai mo-dun nay: phai thay cung IMAGE_KIND (thieu dong nay lam lan thu D-FINE dau tien bao sai loai anh)
    .add_local_file(str(HERE / "infer_worker.py"), "/app/infer_worker.py")
    .add_local_file(str(HERE / "det_store.py"), "/app/det_store.py")
    .add_local_file(str(HERE / "clip_catalog.py"), "/app/clip_catalog.py")
    .add_local_file(str(HERE / "dfine_adapter.py"), "/app/dfine_adapter.py")
)


def _utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def require_a10(log=print):
    """Hai kiem tra doc lap, ca hai phai la CHINH XAC 'NVIDIA A10' (khong 'NVIDIA A10G'): nvidia-smi va ten GPU ma PyTorch thay.
    Sai loai thi thoat tien trinh (ma 17) truoc khi lam bat ky viec nao de Modal chay lai tren container khac. Tra ve (nvidia-smi, torch)."""
    q = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout
    name = (q.strip().splitlines() or [""])[0].strip()
    try:
        import torch
        tname = torch.cuda.get_device_name(0)
    except Exception as e:  # noqa: BLE001
        tname = f"torch_loi:{e!r}"[:80]
    if name != "NVIDIA A10" or tname != "NVIDIA A10":
        log(f"GPU_SAI_LOAI: {name!r} (nvidia-smi), {tname!r} (torch) khac 'NVIDIA A10' -> thoat de Modal chay lai tren container khac")
        sys.stdout.flush()
        os._exit(17)
    log("GPU dung loai:", name, "| torch:", tname)
    return name, tname


def _sha256(path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _sampler(path: pathlib.Path, stop: threading.Event):
    import psutil
    path.write_text("utc,gpu_util_pct,gpu_mem_used_mib,cpu_pct\n")
    while not stop.is_set():
        try:
            q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True).stdout.strip()
            u, mu = [x.strip() for x in q.splitlines()[0].split(",")]
        except Exception:  # noqa: BLE001
            u = mu = ""
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{_utc()},{u},{mu},{psutil.cpu_percent()}\n")
        stop.wait(SAMPLE_EVERY_S)


@app.function(image=image, gpu=GPU, cpu=CPU_CORES, memory=MEMORY_MIB, volumes={"/data": vol}, timeout=12 * 3600,
              retries=modal.Retries(max_retries=8, initial_delay=2.0, backoff_coefficient=1.0))
def infer(spec: dict) -> dict:
    import shutil
    gpu_name, gpu_torch = require_a10()
    t0 = time.time()
    sys.path.insert(0, "/app")
    import clip_catalog

    work = pathlib.Path("/tmp/work")
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    os.environ["YOLO_CONFIG_DIR"] = "/tmp/ul_cfg"
    name = spec["name"]
    w = spec["weights"]
    is_dfine = spec["family"] == "dfine"
    if is_dfine and IMAGE_KIND != "dfine":
        raise RuntimeError("family dfine can anh container D-FINE: dat INFER_FAMILY=dfine truoc khi chay")
    wpath = pathlib.Path("/data/weights") / w
    if wpath.exists():
        weights = str(wpath)
    elif is_dfine:
        raise FileNotFoundError(f"khong thay trong so D-FINE {wpath}")
    else:
        weights = w                                   # ten trong so COCO cua Ultralytics, tu tai ve thu muc hien tai
    which = sorted({"sportsmot" if d.startswith("sportsmot") else d for d in spec["datasets"]})
    cat = clip_catalog.build_catalog("/data/raw", "/data/meta/roles_sportsmot.csv", which=tuple(which))
    cat = [c for c in cat if c["dataset"] in spec["datasets"]]
    if spec.get("clips_per_dataset"):
        per = {}
        keep = []
        for c in cat:
            per[c["dataset"]] = per.get(c["dataset"], 0) + 1
            if per[c["dataset"]] <= spec["clips_per_dataset"]:
                keep.append(c)
        cat = keep
    info = {"spec": spec, "gpu": gpu_name, "gpu_torch": gpu_torch, "started_utc": _utc(), "clips_planned": len(cat)}

    pred = {"imgsz": spec["imgsz"], "conf": spec["conf"], "iou": spec["iou"], "max_det": spec["max_det"], "half": spec["half"],
            "batch": spec["batch"]}
    if spec.get("classes"):
        pred["classes"] = spec["classes"]
    if spec.get("end2end") in (True, False):
        pred["end2end"] = spec["end2end"]
    dfine_config = None
    if is_dfine:
        dfine_config = str(pathlib.Path("/data/weights") / spec["dfine_config"])
        if not pathlib.Path(dfine_config).exists():
            raise FileNotFoundError(f"khong thay cau hinh D-FINE {dfine_config}")
    else:
        # kiem tra som: tai/khoi tao mot lan de lay sha256 va bao loi truoc khi chia viec
        if spec["family"] == "rtdetr":
            from ultralytics import RTDETR as Model
        else:
            from ultralytics import YOLO as Model
        Model(weights)
    wfile = pathlib.Path(weights) if pathlib.Path(weights).exists() else (work / weights)
    weights_info = {"file": w, "sha256": _sha256(wfile) if wfile.exists() else None,
                    "bytes": os.path.getsize(wfile) if wfile.exists() else None}
    info["weights_info"] = weights_info

    local_out = pathlib.Path("/tmp/dets") / name
    vol_out = pathlib.Path("/data/dets") / name
    vol_out.mkdir(parents=True, exist_ok=True)
    if vol_out.exists():                                # lan chay lai: dung lai cac tep da co tren Volume
        for p in vol_out.rglob("*.npz"):
            dst = local_out / p.relative_to(vol_out)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
    k = max(1, int(spec["workers"]))
    shards = [cat[i::k] for i in range(k)]
    stop = threading.Event()
    util_csv = pathlib.Path("/tmp/gpu_util.csv")
    th = threading.Thread(target=_sampler, args=(util_csv, stop), daemon=True)
    th.start()
    procs, logs = [], []
    for i, shard in enumerate(shards):
        if not shard:
            continue
        job = {"family": spec["family"], "weights": weights, "weights_info": weights_info, "detector": name, "predict": pred,
               "raw_root": "/data/raw", "out_dir": str(local_out), "clips": shard, "limit_frames": spec.get("limit_frames") or 0,
               "dfine_config": dfine_config}
        jp = pathlib.Path(f"/tmp/job_{i}.json")
        jp.write_text(json.dumps(job), encoding="utf-8")
        lf = open(f"/tmp/worker_{i}.log", "wb")
        logs.append(lf)
        procs.append(subprocess.Popen([sys.executable, "-u", "/app/infer_worker.py", str(jp)], stdout=lf, stderr=subprocess.STDOUT,
                                      cwd=str(work), env=dict(os.environ, PYTHONUNBUFFERED="1",
                                                              **({"INFER_DEBUG": "1"} if spec.get("debug") else {}))))
    t_inf = time.time()
    rcs = [p.wait() for p in procs]
    stop.set()
    th.join(timeout=15)
    for lf in logs:
        lf.close()
    info["worker_returncodes"] = rcs
    info["infer_seconds"] = round(time.time() - t_inf, 1)
    info["worker_log_tails"] = {}
    for i, rc in enumerate(rcs):
        txt = pathlib.Path(f"/tmp/worker_{i}.log").read_text(encoding="utf-8", errors="replace")
        if rc != 0:
            info["worker_log_tails"][str(i)] = txt[:1500] + "\n...\n" + txt[-1500:]
        elif spec.get("debug"):
            info["worker_log_tails"][str(i)] = txt[-1500:]

    rows = []
    for i in range(len(procs)):
        for ln in pathlib.Path(f"/tmp/worker_{i}.log").read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.startswith("{"):
                try:
                    rows.append(json.loads(ln))
                except ValueError:
                    pass
    per_ds = {}
    for r in rows:
        if "frames" not in r:
            continue
        d = per_ds.setdefault(r["dataset"], {"clips": 0, "frames": 0, "dets": 0, "seconds": 0.0, "frame_count_meta_mismatch": 0})
        d["clips"] += 1
        d["frames"] += r["frames"]
        d["dets"] += r["dets"]
        d["seconds"] += r["seconds"]
        if r.get("frame_count_meta") not in (None, r["frames"]) and r["frames"] and not spec.get("limit_frames"):
            d["frame_count_meta_mismatch"] += 1
    for d in per_ds.values():
        d["seconds"] = round(d["seconds"], 1)
    info["per_dataset_new"] = per_ds
    done = sorted(str(p.relative_to(local_out)) for p in local_out.rglob("*.npz"))
    info["npz_total"] = len(done)
    missing = [c for c in cat if not (local_out / c["dataset"] / (c["clip_id"].replace("/", "__") + ".npz")).exists()]
    info["missing_clips"] = [f"{c['dataset']}/{c['clip_id']}" for c in missing][:20]
    info["status"] = "ok" if not missing and all(rc == 0 for rc in rcs) else "incomplete"
    if util_csv.exists():
        import csv
        with open(util_csv, newline="", encoding="utf-8") as f:
            ur = list(csv.DictReader(f))
        gu = [float(r["gpu_util_pct"]) for r in ur if r["gpu_util_pct"]]
        cu = [float(r["cpu_pct"]) for r in ur if r["cpu_pct"]]
        if gu:
            info["gpu_util_mean_pct"] = round(sum(gu) / len(gu), 1)
            info["gpu_mem_used_max_mib"] = max(float(r["gpu_mem_used_mib"]) for r in ur if r["gpu_mem_used_mib"])
            info["cpu_mean_pct"] = round(sum(cu) / len(cu), 1)
    tot_frames = sum(d["frames"] for d in per_ds.values())
    info["frames_new"] = tot_frames
    info["fps_overall_new"] = round(tot_frames / info["infer_seconds"], 1) if info["infer_seconds"] > 0 and tot_frames else None

    shutil.copytree(local_out, vol_out, dirs_exist_ok=True)
    info["ended_utc"] = _utc()
    info["wall_seconds"] = round(time.time() - t0, 1)
    (vol_out / "summary.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    if util_csv.exists():
        shutil.copy2(util_csv, vol_out / "gpu_util.csv")
    vol.commit()
    return info


@app.local_entrypoint()
def main(name: str, weights: str, family: str = "yolo", end2end: str = "", classes: str = "", datasets: str = "sportsmot_main",
         conf: float = 0.01, iou: float = 0.7, max_det: int = 300, imgsz: int = 640, batch: int = 16, half: bool = True,
         workers: int = 6, clips_per_dataset: int = 0, limit_frames: int = 0, debug: bool = False,
         dfine_config: str = ""):
    if family not in ("yolo", "rtdetr", "dfine"):
        raise SystemExit("--family chi nhan yolo, rtdetr hoac dfine")
    if family == "dfine" and (IMAGE_KIND != "dfine" or not dfine_config):
        raise SystemExit("--family dfine can bien moi truong INFER_FAMILY=dfine va --dfine-config <tep .yml trong /weights>")
    from modal_wait import wait_call
    profile = os.environ.get("MODAL_PROFILE") or "default"
    e2e = {"": None, "none": None, "true": True, "false": False}[end2end.lower()]
    spec = {"name": name, "weights": weights, "family": family, "end2end": e2e,
            "classes": [int(x) for x in classes.split(",") if x != ""], "datasets": [d for d in datasets.split(",") if d],
            "conf": conf, "iou": iou, "max_det": max_det, "imgsz": imgsz, "batch": batch, "half": half, "workers": workers,
            "clips_per_dataset": clips_per_dataset, "limit_frames": limit_frames, "debug": debug, "dfine_config": dfine_config}
    print(f"== infer {name} (profile {profile}), spec: {json.dumps(spec)}")
    fc = infer.spawn(spec)                  # spawn + wait_call (khong .remote): client khong chet khi mat mang tam thoi
    print("function_call_id:", fc.object_id, flush=True)
    info = wait_call(fc)
    out = pathlib.Path("results/infer") / f"{name}.{profile}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    keep = ("status", "gpu", "clips_planned", "npz_total", "missing_clips", "worker_returncodes", "infer_seconds", "wall_seconds",
            "frames_new", "fps_overall_new", "gpu_util_mean_pct", "gpu_mem_used_max_mib", "cpu_mean_pct", "weights_info", "per_dataset_new")
    print(json.dumps({k: info[k] for k in keep if k in info}, ensure_ascii=False, indent=1))
    for i, tail in info.get("worker_log_tails", {}).items():
        print(f"--- cuoi log worker {i} ---")
        print(tail)
