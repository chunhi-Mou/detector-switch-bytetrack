"""Finetune mot detector Ultralytics (YOLO11l, YOLOv8l, YOLO26l, RT-DETR-L) tren SportsMOT `ft_train`, tren Modal A10.
Chay thu (chon tai khoan bang MODAL_PROFILE):
    MODAL_PROFILE=<profile> modal run modal_finetune.py --weights yolo11l.pt --name yolo11l-s640 --kind pilot
Chay chinh thuc:
    MODAL_PROFILE=<profile> modal run --detach modal_finetune.py --weights rtdetr-l.pt --name rtdetrl --kind final \
        --epochs 30 --imgsz 640 --train-stride 3
Vao: Volume detswitch-data (/raw/sportsmot-raw, /meta/roles_sportsmot.csv). Ra: /results/<kind>/<name>/ tren Volume; ban tom tat,
results.csv, args.yaml, gpu_util.csv o may cuc bo results/finetune/<kind>/<name>.<profile>/.

Luat: mot loai GPU, chinh xac `NVIDIA A10` (sai loai thi thoat tien trinh de Modal chay lai tren container khac);
khong albumentations; deterministic=False cho moi detector (RT-DETR tren CUDA bat buoc, tai lieu Ultralytics) nen dung `last.pt`, khong `best.pt`.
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
GPU = "A10"            # luon ghi ten day du
CPU_CORES = 8          # loi vat ly; mac dinh cua Modal chi 0,125
MEMORY_MIB = 32768     # mac dinh chi 128 MiB
SAMPLE_EVERY_S = 10

app = modal.App("detswitch-finetune")
vol = modal.Volume.from_name(VOLUME_NAME)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    # bo phien ban da chay duoc o root (src/modal_app/train.py)
    .pip_install("numpy==2.4.6", "opencv-python==4.13.0.92", "torch==2.12.1", "torchvision==0.27.1",
                 extra_index_url="https://download.pytorch.org/whl/cu126")
    .pip_install("ultralytics==8.4.51", "ultralytics-thop==2.2.3")
    .add_local_file(str(HERE / "build_yolo_dataset.py"), "/app/build_yolo_dataset.py")
)


def _utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def require_a10(log=print):
    """Chi chay tren dung 'NVIDIA A10'. Sai loai: ghi log roi THOAT TIEN TRINH (khong chi raise) de Modal chay lai dau vao."""
    q = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout
    name = (q.strip().splitlines() or [""])[0].strip()
    if name != "NVIDIA A10":
        log(f"GPU_SAI_LOAI: {name!r} khac 'NVIDIA A10' -> thoat de Modal chay lai tren container khac")
        sys.stdout.flush()
        os._exit(17)
    log("GPU dung loai:", name)
    return name


def _sha256(path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _sampler(path: pathlib.Path, stop: threading.Event):
    import psutil
    path.write_text("utc,gpu_util_pct,gpu_mem_used_mib,gpu_mem_total_mib,cpu_pct,ram_used_mib\n")
    while not stop.is_set():
        try:
            q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
            u, mu, mt = [x.strip() for x in q.splitlines()[0].split(",")]
        except Exception:  # noqa: BLE001
            u = mu = mt = ""
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{_utc()},{u},{mu},{mt},{psutil.cpu_percent()},{psutil.virtual_memory().used // (1 << 20)}\n")
        stop.wait(SAMPLE_EVERY_S)


@app.function(image=image, gpu=GPU, cpu=CPU_CORES, memory=MEMORY_MIB, volumes={"/data": vol}, timeout=8 * 3600,
              retries=modal.Retries(max_retries=8, initial_delay=2.0, backoff_coefficient=1.0))
def finetune(spec: dict) -> dict:
    import importlib.util
    import shutil

    gpu_name = require_a10()
    t0 = time.time()
    run_id, kind = spec["name"], spec["kind"]
    info = {"spec": spec, "gpu": gpu_name, "started_utc": _utc()}
    work = pathlib.Path("/tmp/work")
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)                                   # Ultralytics tai trong so va AMP-check ve thu muc hien tai
    os.environ["YOLO_CONFIG_DIR"] = "/tmp/ul_cfg"

    if importlib.util.find_spec("albumentations") is not None:   # root: Ultralytics tu them CLAHE neu thay thu vien nay
        raise RuntimeError("albumentations duoc cai: se tu them tang cuong du lieu khong kiem soat")

    data = pathlib.Path("/tmp/data")
    if data.exists():
        shutil.rmtree(data)
    b = subprocess.run([sys.executable, "/app/build_yolo_dataset.py", "--raw", "/data/raw/sportsmot-raw",
                        "--roles", "/data/meta/roles_sportsmot.csv", "--out", str(data),
                        "--train-stride", str(spec["train_stride"]), "--val-stride", str(spec["val_stride"]),
                        "--workers", "32", "--viz-n", "8", *(["--full-val"] if spec.get("full_val") else [])],
                       capture_output=True, text=True)
    if b.returncode != 0:
        raise RuntimeError("dung du lieu loi: " + (b.stdout + b.stderr)[-800:])
    info["build_info"] = json.loads((data / "build_info.json").read_text(encoding="utf-8"))
    info["prepare_seconds"] = round(time.time() - t0, 1)

    import torch
    import ultralytics
    info["versions"] = {"python": sys.version.split()[0], "torch": str(torch.__version__), "ultralytics": ultralytics.__version__,
                        "cuda": str(torch.version.cuda)}
    weights = spec["weights"]
    if weights.startswith("rtdetr"):
        from ultralytics import RTDETR as Model
    else:
        from ultralytics import YOLO as Model
    model = Model(weights)                            # tu tai ve thu muc hien tai neu chua co
    info["pretrained_weights"] = {"file": weights, "sha256": _sha256(work / weights) if (work / weights).exists() else None,
                                  "bytes": os.path.getsize(work / weights) if (work / weights).exists() else None}

    proj = pathlib.Path("/tmp/runs")
    stop = threading.Event()
    util_csv = proj / "gpu_util.csv"
    proj.mkdir(parents=True, exist_ok=True)
    th = threading.Thread(target=_sampler, args=(util_csv, stop), daemon=True)
    th.start()
    t_train = time.time()
    args = dict(data=str(data / "data.yaml"), epochs=spec["epochs"], imgsz=spec["imgsz"], batch=spec["batch"], seed=spec["seed"],
                deterministic=False, workers=spec["workers"], cache=spec["cache"], device=0, project=str(proj), name=run_id,
                exist_ok=True, patience=spec["epochs"], amp=True, plots=bool(spec["plots"]), val=True, pretrained=True)
    args.update(spec.get("extra", {}))
    info["train_args"] = {k: v for k, v in args.items() if k not in ("data", "project")}
    try:
        model.train(**args)
        info["status"] = "ok"
    except Exception as e:  # noqa: BLE001
        info["status"] = "train_failed"
        info["error"] = repr(e)[:800]
    finally:
        stop.set()
        th.join(timeout=15)
    info["train_seconds"] = round(time.time() - t_train, 1)

    out = proj / run_id
    if spec.get("full_val") and info["status"] == "ok" and (out / "weights" / "last.pt").exists():
        # danh gia cuoi bang last.pt tren TOAN BO val (khong dung best.pt); chi de bao cao chat luong detector
        t_ev = time.time()
        try:
            r = Model(str(out / "weights" / "last.pt")).val(
                data=str(data / "data_full.yaml"), imgsz=spec["imgsz"], batch=spec["batch"], device=0, workers=spec["workers"],
                conf=0.001, iou=0.7, plots=False, verbose=False, project=str(proj), name=run_id + "_valfull", exist_ok=True)
            info["val_full"] = {"weights": "last.pt", "images": info["build_info"].get("val_full_images"),
                                "map50": float(r.box.map50), "map50_95": float(r.box.map),
                                "precision": float(r.box.mp), "recall": float(r.box.mr),
                                "seconds": round(time.time() - t_ev, 1)}
        except Exception as e:  # noqa: BLE001
            info["val_full_error"] = repr(e)[:500]
    res = {}
    if (out / "results.csv").exists():
        import csv
        with open(out / "results.csv", newline="", encoding="utf-8") as f:
            rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
        info["epochs_done"] = len(rows)
        res = {"results_csv": (out / "results.csv").read_text(encoding="utf-8")}
        if rows:
            info["last_epoch_metrics"] = {k: v for k, v in rows[-1].items()
                                          if k in ("epoch", "time", "metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)",
                                                   "metrics/mAP50-95(B)", "val/box_loss", "val/cls_loss", "train/box_loss", "train/cls_loss")}
            if len(rows) >= 1 and "time" in rows[-1]:
                info["seconds_per_epoch_mean"] = round(float(rows[-1]["time"]) / len(rows), 1)
    last = out / "weights" / "last.pt"
    if last.exists():
        info["last_pt"] = {"sha256": _sha256(last), "bytes": os.path.getsize(last)}
    if util_csv.exists():
        import csv
        with open(util_csv, newline="", encoding="utf-8") as f:
            ur = list(csv.DictReader(f))
        vals = lambda k: [float(r[k]) for r in ur if r[k] not in ("", None)]  # noqa: E731
        if vals("gpu_util_pct"):
            info["gpu_util_mean_pct"] = round(sum(vals("gpu_util_pct")) / len(vals("gpu_util_pct")), 1)
            info["gpu_mem_used_max_mib"] = max(vals("gpu_mem_used_mib"))
            info["cpu_mean_pct"] = round(sum(vals("cpu_pct")) / len(vals("cpu_pct")), 1)
        shutil.copy2(util_csv, out / "gpu_util.csv")
    (out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")

    dest = pathlib.Path("/data/results") / kind / run_id
    if dest.exists():
        n = 1
        while (dest.parent / f"{run_id}__attempt{n}").exists():
            n += 1
        shutil.move(str(dest), str(dest.parent / f"{run_id}__attempt{n}"))     # khong ghi de ket qua cu
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(out, dest)
    shutil.copytree(data / "viz", dest / "viz") if (data / "viz").exists() else None
    shutil.copy2(data / "build_info.json", dest / "build_info.json")
    vol.commit()
    info["ended_utc"] = _utc()
    info["wall_seconds"] = round(time.time() - t0, 1)
    info["volume_path"] = f"/results/{kind}/{run_id}"
    res["args_yaml"] = (out / "args.yaml").read_text(encoding="utf-8") if (out / "args.yaml").exists() else ""
    res["gpu_util_csv"] = util_csv.read_text(encoding="utf-8") if util_csv.exists() else ""
    res["info"] = info
    return res


@app.local_entrypoint()
def main(weights: str, name: str, kind: str = "pilot", epochs: int = 3, imgsz: int = 640, batch: int = 16,
         train_stride: int = 5, val_stride: int = 20, seed: int = 0, workers: int = 8, cache: str = "ram",
         plots: bool = False, extra: str = "{}", full_val: bool = False):
    if kind not in ("pilot", "final"):
        raise SystemExit("--kind chi nhan pilot hoac final")
    from modal_wait import wait_call
    profile = os.environ.get("MODAL_PROFILE") or "default"
    spec = {"weights": weights, "name": name, "kind": kind, "epochs": epochs, "imgsz": imgsz, "batch": batch,
            "train_stride": train_stride, "val_stride": val_stride, "seed": seed, "workers": workers, "cache": cache,
            "plots": plots, "extra": json.loads(extra), "full_val": full_val}
    print(f"== {weights} -> {kind}/{name} (profile {profile}), spec: {json.dumps(spec)}")
    fc = finetune.spawn(spec)               # spawn + wait_call (khong .remote): app van chay khi client mat mang tam thoi
    print("function_call_id:", fc.object_id, flush=True)
    res = wait_call(fc)
    out = pathlib.Path("results/finetune") / kind / f"{name}.{profile}"
    out.mkdir(parents=True, exist_ok=True)
    info = res["info"]
    (out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    for fn, key in (("results.csv", "results_csv"), ("args.yaml", "args_yaml"), ("gpu_util.csv", "gpu_util_csv")):
        if res.get(key):
            (out / fn).write_text(res[key], encoding="utf-8")
    keep = ("status", "error", "gpu", "epochs_done", "seconds_per_epoch_mean", "train_seconds", "prepare_seconds", "wall_seconds",
            "gpu_util_mean_pct", "gpu_mem_used_max_mib", "cpu_mean_pct", "last_epoch_metrics", "versions", "pretrained_weights",
            "last_pt", "val_full", "val_full_error", "volume_path")
    print(json.dumps({k: info[k] for k in keep if k in info}, ensure_ascii=False, indent=1))
    print("train images:", info.get("build_info", {}).get("train_images"), "| val images:", info.get("build_info", {}).get("val_images"))
