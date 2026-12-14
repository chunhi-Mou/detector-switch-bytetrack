"""Finetune D-FINE-L (repo Peterande/D-FINE, commit co dinh) tren SportsMOT `ft_train`, tren Modal A10, mot lop `player`.
Chay thu: MODAL_PROFILE=<profile> modal run modal_finetune_dfine.py --name dfinel-pilot --kind pilot
Chinh thuc: MODAL_PROFILE=<profile> modal run --detach modal_finetune_dfine.py \
    --name dfinel --kind final --epochs 30 --stop-epoch 28 --train-stride 3 --val-stride 10 --full-main
Vao: Volume detswitch-data. Ra: /results/<kind>/<name>/ tren Volume; ban tom tat va log o may cuc bo results/finetune/<kind>/<name>.<profile>/.

Khac Ultralytics: (1) cong thuc la cong thuc mac dinh cua D-FINE cho du lieu rieng, chi doi epoch (30), EMA decay (0.999, vi
chi khoang 13.6 nghin lan lap), batch 16 (mac dinh 32), epoch dung tang cuong manh (28); (2) vong huan luyen cua D-FINE CHON checkpoint tot nhat theo AP
tren tap val va nap lai o epoch dung, nen tap val o day la `dev` (da tach khoi huan luyen), KHONG phai `main`; ban cuoi la checkpoint tot nhat (best_stg2.pth, khong co thi best_stg1.pth);
(3) danh gia cuoi tren toan bo `main` bang cach chay lai voi --test-only. Cung luat: dung `NVIDIA A10`, mot hat giong 0.
"""
import datetime
import json
import os
import pathlib
import re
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
SAMPLE_EVERY_S = 10
DFINE_COMMIT = "956d1709314c2c6a4df6f34de232054578a7449f"
COCO_WEIGHTS_URL = "https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_l_coco.pth"

app = modal.App("detswitch-finetune-dfine")
vol = modal.Volume.from_name(VOLUME_NAME)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("numpy==2.4.6", "torch==2.12.1", "torchvision==0.27.1", extra_index_url="https://download.pytorch.org/whl/cu126")
    # faster-coco-eval ghim 1.6.7: ban moi (1.8.x) khong tuong thich cach D-FINE goi (COCO cua pycocotools thieu getAnns)
    .pip_install("pillow", "faster-coco-eval==1.6.7", "PyYAML", "tensorboard", "scipy", "calflops", "transformers", "loguru",
                 "opencv-python==4.13.0.92", "matplotlib", "defusedxml", "rich", "pycocotools")   # cac goi nay khong co trong requirements.txt cua D-FINE
    .run_commands(f"git clone https://github.com/Peterande/D-FINE.git /opt/dfine && cd /opt/dfine && git checkout {DFINE_COMMIT}")
    .add_local_file(str(HERE / "build_coco_dataset.py"), "/app/build_coco_dataset.py")
    .add_local_file(str(HERE / "build_yolo_dataset.py"), "/app/build_yolo_dataset.py")
    .add_local_file(str(HERE / "dfine_train_wrapper.py"), "/app/dfine_train_wrapper.py")
)

CONFIG = """__include__: [
  '/opt/dfine/configs/dataset/custom_detection.yml',
  '/opt/dfine/configs/runtime.yml',
  '/opt/dfine/configs/dfine/include/dataloader.yml',
  '/opt/dfine/configs/dfine/include/optimizer.yml',
  '/opt/dfine/configs/dfine/include/dfine_hgnetv2.yml',
]

output_dir: {out}
num_classes: 1
remap_mscoco_category: False

train_dataloader:
  dataset:
    img_folder: {data}/images/train
    ann_file: {data}/annotations/instances_train.json
    transforms:
      policy:
        epoch: {stop}
  total_batch_size: {batch}
  num_workers: {workers}
  collate_fn:
    stop_epoch: {stop}
    ema_restart_decay: {ema}
    base_size_repeat: 4

val_dataloader:
  dataset:
    img_folder: {data}/images/val
    ann_file: {data}/annotations/instances_val.json
  num_workers: {workers}

HGNetv2:
  name: 'B4'
  return_idx: [1, 2, 3]
  freeze_stem_only: True
  freeze_at: 0
  freeze_norm: True

optimizer:
  type: AdamW
  params:
    -
      params: '^(?=.*backbone)(?!.*norm|bn).*$'
      lr: 0.0000125
    -
      params: '^(?=.*(?:encoder|decoder))(?=.*(?:norm|bn)).*$'
      weight_decay: 0.
  lr: 0.00025
  betas: [0.9, 0.999]
  weight_decay: 0.000125

epochs: {epochs}
ema:
  decay: {ema}
checkpoint_freq: 12
print_freq: 100
"""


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


def _run(cmd, log_path, cwd):
    with open(log_path, "ab") as lf:
        return subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=cwd,
                              env=dict(os.environ, PYTHONUNBUFFERED="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")).returncode


@app.function(image=image, gpu=GPU, cpu=CPU_CORES, memory=MEMORY_MIB, volumes={"/data": vol}, timeout=10 * 3600,
              retries=modal.Retries(max_retries=8, initial_delay=2.0, backoff_coefficient=1.0))
def finetune(spec: dict) -> dict:
    import shutil
    import urllib.request

    gpu_name, gpu_torch = require_a10()
    t0 = time.time()
    run_id, kind = spec["name"], spec["kind"]
    info = {"spec": spec, "gpu": gpu_name, "gpu_torch": gpu_torch, "started_utc": _utc(), "dfine_commit": DFINE_COMMIT}
    data, run_dir = pathlib.Path("/tmp/data"), pathlib.Path("/tmp/dfine_run")
    for p in (data, run_dir):
        if p.exists():
            shutil.rmtree(p)
    run_dir.mkdir(parents=True)

    b = subprocess.run([sys.executable, "/app/build_coco_dataset.py", "--raw", "/data/raw/sportsmot-raw",
                        "--roles", "/data/meta/roles_sportsmot.csv", "--out", str(data), "--train-stride", str(spec["train_stride"]),
                        "--val-role", "dev", "--val-stride", str(spec["val_stride"]), "--workers", "32",
                        *(["--full-main"] if spec.get("full_main") else [])], capture_output=True, text=True)
    if b.returncode != 0:
        raise RuntimeError("dung du lieu loi: " + (b.stdout + b.stderr)[-800:])
    info["build_info"] = json.loads((data / "build_info.json").read_text(encoding="utf-8"))
    info["prepare_seconds"] = round(time.time() - t0, 1)

    w = pathlib.Path("/tmp/weights/dfine_l_coco.pth")
    w.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(COCO_WEIGHTS_URL, str(w))
    info["pretrained_weights"] = {"url": COCO_WEIGHTS_URL, "sha256": _sha256(w), "bytes": os.path.getsize(w)}
    info["pip_freeze"] = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout.splitlines()

    cfg = run_dir / "sportsmot_l.yml"
    out = run_dir / "out"
    cfg.write_text(CONFIG.format(out=out, data=data, stop=spec["stop_epoch"], batch=spec["batch"], workers=spec["workers"],
                                 ema=spec["ema_decay"], epochs=spec["epochs"]), encoding="utf-8")
    log = run_dir / "train.log"
    stop = threading.Event()
    util_csv = run_dir / "gpu_util.csv"
    th = threading.Thread(target=_sampler, args=(util_csv, stop), daemon=True)
    th.start()
    t_train = time.time()
    rc = _run([sys.executable, "/app/dfine_train_wrapper.py", "-c", str(cfg), "--use-amp", "--seed", str(spec["seed"]),
               "-t", str(w)], log, "/opt/dfine")
    info["train_returncode"] = rc
    info["status"] = "ok" if rc == 0 else "train_failed"
    stop.set()
    th.join(timeout=15)
    info["train_seconds"] = round(time.time() - t_train, 1)

    # tom tat theo epoch tu log.txt (moi dong la mot JSON)
    rows = []
    lt = out / "log.txt"
    if lt.exists():
        for ln in lt.read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(ln)
            except ValueError:
                continue
            ev = d.get("test_coco_eval_bbox") or []
            rows.append({"epoch": d.get("epoch"), "train_loss": d.get("train_loss"), "ap50_95": ev[0] if ev else None,
                         "ap50": ev[1] if len(ev) > 1 else None})
    info["epochs_done"] = len(rows)
    info["per_epoch"] = rows
    if rows:
        info["seconds_per_epoch_mean"] = round(info["train_seconds"] / len(rows), 1)
    final = next((out / n for n in ("best_stg2.pth", "best_stg1.pth", "last.pth") if (out / n).exists()), None)
    if final is not None:
        info["final_checkpoint"] = {"file": final.name, "sha256": _sha256(final), "bytes": os.path.getsize(final)}

    if spec.get("full_main") and final is not None and rc == 0:
        t_ev = time.time()
        main_cfg = run_dir / "eval_main.yml"
        main_cfg.write_text(cfg.read_text(encoding="utf-8").replace("/images/val", "/images/main_full")
                            .replace("instances_val.json", "instances_main_full.json"), encoding="utf-8")
        ev_log = run_dir / "eval_main.log"
        erc = _run([sys.executable, "/app/dfine_train_wrapper.py", "-c", str(main_cfg), "--test-only", "-r", str(final),
                    "--output-dir", str(run_dir / "eval_out")], ev_log, "/opt/dfine")
        txt = ev_log.read_text(encoding="utf-8", errors="replace") if ev_log.exists() else ""
        ap = re.findall(r"Average Precision\s+\(AP\)\s+@\[\s*IoU=([0-9.:]+)\s*\|\s*area=\s*all\s*\|\s*maxDets=\s*100\s*\]\s*=\s*([0-9.]+)", txt)
        info["val_full"] = {"checkpoint": final.name, "returncode": erc, "images": info["build_info"]["counts"].get("main_full", {}).get("images"),
                            "ap": {k: float(v) for k, v in ap[:2]}, "seconds": round(time.time() - t_ev, 1)}

    vals = []
    if util_csv.exists():
        import csv
        with open(util_csv, newline="", encoding="utf-8") as f:
            ur = list(csv.DictReader(f))
        for key in ("gpu_util_pct", "gpu_mem_used_mib", "cpu_pct"):
            vals.append([float(r[key]) for r in ur if r[key] not in ("", None)])
        if vals[0]:
            info["gpu_util_mean_pct"] = round(sum(vals[0]) / len(vals[0]), 1)
            info["gpu_mem_used_max_mib"] = max(vals[1])
            info["cpu_mean_pct"] = round(sum(vals[2]) / len(vals[2]), 1)

    dest = pathlib.Path("/data/results") / kind / run_id
    if dest.exists():
        n = 1
        while (dest.parent / f"{run_id}__attempt{n}").exists():
            n += 1
        shutil.move(str(dest), str(dest.parent / f"{run_id}__attempt{n}"))
    dest.mkdir(parents=True)
    for name in ("train.log", "eval_main.log", "gpu_util.csv", "sportsmot_l.yml"):
        if (run_dir / name).exists():
            shutil.copy2(run_dir / name, dest / name)
    if out.exists():
        shutil.copytree(out, dest / "out")
    shutil.copy2(data / "build_info.json", dest / "build_info.json")
    info["ended_utc"] = _utc()
    info["wall_seconds"] = round(time.time() - t0, 1)
    info["volume_path"] = f"/results/{kind}/{run_id}"
    (dest / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    vol.commit()
    return {"info": info, "log_tail": (log.read_text(encoding="utf-8", errors="replace")[-3000:] if log.exists() else ""),
            "gpu_util_csv": util_csv.read_text(encoding="utf-8") if util_csv.exists() else "",
            "config": cfg.read_text(encoding="utf-8")}


@app.local_entrypoint()
def main(name: str, kind: str = "pilot", epochs: int = 3, stop_epoch: int = 2, batch: int = 16, train_stride: int = 5,
         val_stride: int = 10, seed: int = 0, workers: int = 8, ema_decay: float = 0.999, full_main: bool = False):
    if kind not in ("pilot", "final"):
        raise SystemExit("--kind chi nhan pilot hoac final")
    from modal_wait import wait_call
    profile = os.environ.get("MODAL_PROFILE") or "default"
    spec = {"name": name, "kind": kind, "epochs": epochs, "stop_epoch": stop_epoch, "batch": batch, "train_stride": train_stride,
            "val_stride": val_stride, "seed": seed, "workers": workers, "ema_decay": ema_decay, "full_main": full_main}
    print(f"== D-FINE-L -> {kind}/{name} (profile {profile}), spec: {json.dumps(spec)}")
    fc = finetune.spawn(spec)               # spawn + wait_call (khong .remote): app van chay khi client mat mang tam thoi
    print("function_call_id:", fc.object_id, flush=True)
    res = wait_call(fc)
    out = pathlib.Path("results/finetune") / kind / f"{name}.{profile}"
    out.mkdir(parents=True, exist_ok=True)
    info = res["info"]
    (out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "gpu_util.csv").write_text(res["gpu_util_csv"], encoding="utf-8")
    (out / "sportsmot_l.yml").write_text(res["config"], encoding="utf-8")
    (out / "train_log_tail.txt").write_text(res["log_tail"], encoding="utf-8")
    keep = ("status", "train_returncode", "gpu", "epochs_done", "seconds_per_epoch_mean", "train_seconds", "prepare_seconds", "wall_seconds",
            "gpu_util_mean_pct", "gpu_mem_used_max_mib", "cpu_mean_pct", "pretrained_weights", "final_checkpoint", "val_full", "volume_path")
    print(json.dumps({k: info[k] for k in keep if k in info}, ensure_ascii=False, indent=1))
    print("per epoch:", json.dumps(info.get("per_epoch"), ensure_ascii=False))
    if info.get("status") != "ok":
        print("--- cuoi log huan luyen ---")
        print(res["log_tail"][-1800:])
