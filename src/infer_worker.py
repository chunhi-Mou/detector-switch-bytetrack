"""Worker suy luan: chay mot detector (Ultralytics hoac D-FINE) tren cac clip duoc giao va ghi NPZ (box tlwh + diem) moi clip.
Chay (trong container Modal): python /app/infer_worker.py <job.json>
Vao: job.json {family: yolo|rtdetr|dfine, weights, predict:{imgsz, conf, iou, max_det, half, batch, classes?, end2end?}, raw_root, out_dir, clips, limit_frames,
dfine_config?}. Ra: <out_dir>/<dataset>/<clip_id voi / thanh __>.npz; moi clip in mot dong JSON (so khung, so detection, giay, proc_fps) ra stdout.

Khung duoc danh so tu 1 theo thu tu doc (anh: ten tep da sap xep; video: thu tu giai ma), khop voi gt. Tep da co thi bo qua (chay lai duoc).
Khong chinh diem hay loc loai ngoai conf/iou/max_det/classes nhu da khai bao. Cac bo chuyen doi nguon (adapter) tra ve moi khung
(hop xyxy float64, diem, hinh dang goc) de phan luu NPZ dung chung cho moi detector.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import det_store  # noqa: E402

DATASET_DIR = {"sportsmot_main": "sportsmot-raw", "sportsmot_dev": "sportsmot-raw", "indoor": "trackid3x3-indoor-raw",
               "drone": "trackid3x3-drone-raw", "outdoor": "trackid3x3-outdoor-raw"}
IMG_EXT = (".jpg", ".jpeg", ".png")


def clip_source(raw_root, c):
    base = os.path.join(raw_root, DATASET_DIR[c["dataset"]])
    path = os.path.join(base, *c["media"].split("/"))
    if c["media_type"] == "images":
        names = sorted(n for n in os.listdir(path) if n.lower().endswith(IMG_EXT) and not n.startswith("._"))
        expected = [f"{i:06d}.jpg" for i in range(1, len(names) + 1)]
        if [n.lower() for n in names] != expected:      # khung phai la 000001..N lien tuc de khop gt (MOT17)
            raise ValueError(f"{c['clip_id']}: ten anh khong phai 000001..{len(names):06d}")
        return [os.path.join(path, n) for n in names]
    return path


def video_info(path):
    import cv2
    cap = cv2.VideoCapture(path)
    info = {"fps": float(cap.get(cv2.CAP_PROP_FPS)), "frame_count_meta": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    cap.release()
    return info


def out_path_for(out_dir, c):
    return os.path.join(out_dir, c["dataset"], c["clip_id"].replace("/", "__") + ".npz")


def image_results(model, paths, predict_kw, batch):
    """Doc anh bang OpenCV theo tung lo `batch` roi goi predict tren mang anh. KHONG truyen danh sach duong dan: Ultralytics coi
    ca danh sach duong dan la MOT lo duy nhat (bo qua `batch`), lam het bo nho GPU voi clip dai."""
    import cv2
    kw = {k: v for k, v in predict_kw.items() if k != "batch"}
    for i in range(0, len(paths), max(1, int(batch))):
        imgs = []
        for p in paths[i:i + max(1, int(batch))]:
            im = cv2.imread(p, cv2.IMREAD_COLOR)
            if im is None:
                raise IOError(f"khong doc duoc anh {p}")
            imgs.append(im)
        for r in model.predict(source=imgs, stream=False, verbose=False, device=0, **kw):
            yield r


def ultralytics_frames(model, src, job, debug=False):
    """Adapter Ultralytics: tra ve (xyxy float64 (n, 4), diem (n,), hinh dang goc) moi khung."""
    if isinstance(src, list):
        results = image_results(model, src, job["predict"], job["predict"].get("batch", 1))
    else:
        results = model.predict(source=src, stream=True, verbose=False, device=0, **job["predict"])
    first = True
    for r in results:
        if first and debug:
            p = getattr(model, "predictor", None)
            try:
                import torch
                mem = round(torch.cuda.memory_allocated() / 2 ** 20, 1)
            except Exception:  # noqa: BLE001
                mem = None
            print(json.dumps({"debug": "first_frame", "orig_shape": list(r.orig_shape), "predictor_imgsz": getattr(p, "imgsz", None),
                              "predictor_bs": getattr(getattr(p, "dataset", None), "bs", None),
                              "args_batch": getattr(getattr(p, "args", None), "batch", None), "cuda_mem_mib": mem}), flush=True)
        first = False
        b = r.boxes
        if b is not None and len(b):
            yield b.xyxy.cpu().numpy().astype(np.float64), b.conf.cpu().numpy(), tuple(r.orig_shape)
        else:
            yield np.zeros((0, 4)), np.zeros(0), tuple(r.orig_shape)


def run_clip(frames_iter, c, job):
    limit = int(job.get("limit_frames") or 0)
    meta = {"dataset": c["dataset"], "clip_id": c["clip_id"], "cluster": c["cluster"], "media_type": c["media_type"],
            "detector": job["detector"], "weights": job["weights_info"], "predict": job["predict"]}
    if c["media_type"] == "video":
        meta.update(video_info(clip_source(job["raw_root"], c)))
    frames, boxes, scores = [], [], []
    n, shape = 0, None
    t0 = time.time()
    for xyxy, conf, orig_shape in frames_iter:
        n += 1
        if limit and n > limit:
            n -= 1
            break
        shape = orig_shape
        if len(xyxy):
            frames.append(np.full(len(xyxy), n, dtype=np.int32))
            boxes.append(np.c_[xyxy[:, 0], xyxy[:, 1], xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]])
            scores.append(np.asarray(conf))
    secs = time.time() - t0
    nd = int(sum(len(x) for x in frames))
    meta.update({"n_frames": n, "n_dets": nd, "height_width": list(shape) if shape else None, "limit_frames": limit or None,
                 "infer_seconds": round(secs, 2), "proc_fps": round(n / secs, 2) if secs > 0 else None})   # `fps` = fps goc cua video
    det_store.save_dets(out_path_for(job["out_dir"], c),
                        np.concatenate(frames) if frames else np.zeros(0, dtype=np.int32),
                        np.concatenate(boxes) if boxes else np.zeros((0, 4)),
                        np.concatenate(scores) if scores else np.zeros(0), meta)
    return {"dataset": c["dataset"], "clip": c["clip_id"], "frames": n, "dets": nd, "seconds": round(secs, 1),
            "proc_fps": meta["proc_fps"], "frame_count_meta": meta.get("frame_count_meta")}


def build_adapter(job):
    """Tra ve ham frames(src) -> iterator (xyxy, diem, hinh dang goc) cho mot clip."""
    fam = job["family"]
    if fam in ("yolo", "rtdetr"):
        if fam == "rtdetr":
            from ultralytics import RTDETR as Model
        else:
            from ultralytics import YOLO as Model
        model = Model(job["weights"])
        debug = bool(os.environ.get("INFER_DEBUG"))
        return lambda src: ultralytics_frames(model, src, job, debug)
    if fam == "dfine":
        import dfine_adapter
        return dfine_adapter.make_adapter(job)
    raise ValueError(f"family khong ho tro: {fam}")


def main(job_path):
    with open(job_path, "r", encoding="utf-8") as f:
        job = json.load(f)
    frames_of = build_adapter(job)
    for c in job["clips"]:
        if os.path.exists(out_path_for(job["out_dir"], c)):
            print(json.dumps({"skip": c["clip_id"], "dataset": c["dataset"]}), flush=True)
            continue
        os.makedirs(os.path.dirname(out_path_for(job["out_dir"], c)), exist_ok=True)
        src = clip_source(job["raw_root"], c)
        print(json.dumps(run_clip(frames_of(src), c, job), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
