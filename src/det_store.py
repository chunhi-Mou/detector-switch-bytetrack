"""Luu va doc detection (box + diem) theo clip, va doc nhan gt cua SportsMOT / TrackID3x3 (tu nhan dau phan cach).
Dung: save_dets(path, frames, tlwh, scores, meta); dets, meta = load_dets(path); gt = load_gt(path)
Vao/ra: NPZ nen {frame int32, tlwh float32 (n, 4), score float32, meta json}; gt {khung: (ids, tlwh)} (khung tinh tu 1).

Khong bien doi tep goc: gt Indoor tach bang dau phay, gt Drone tach bang khoang trang; bo doc tu nhan dau phan cach .
"""
import json
import numpy as np


def save_dets(path, frames, tlwh, scores, meta):
    frames = np.asarray(frames, dtype=np.int32).reshape(-1)
    tlwh = np.asarray(tlwh, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if not (len(frames) == len(tlwh) == len(scores)):
        raise ValueError("do dai frames, tlwh, scores khong bang nhau")
    np.savez_compressed(path, frame=frames, tlwh=tlwh, score=scores, meta=np.array(json.dumps(meta, ensure_ascii=False)))


def load_dets(path):
    """Tra ve ({khung: mang (n, 5) = x, y, w, h, diem}, meta). Khung khong co detection khong co khoa."""
    with np.load(path, allow_pickle=False) as z:
        frame, tlwh, score = z["frame"], z["tlwh"], z["score"]
        meta = json.loads(str(z["meta"]))
    out = {}
    if len(frame):
        order = np.argsort(frame, kind="stable")
        frame, tlwh, score = frame[order], tlwh[order], score[order]
        cuts = np.flatnonzero(np.diff(frame)) + 1
        for idx in np.split(np.arange(len(frame)), cuts):
            out[int(frame[idx[0]])] = np.c_[tlwh[idx].astype(np.float64), score[idx].astype(np.float64)]
    return out, meta


def load_gt(path):
    """gt kieu MOT: frame, id, x, y, w, h, ... (dau phay hoac khoang trang). Tra ve {khung: (ids int, tlwh float)}."""
    with open(path, "r", encoding="utf-8-sig") as f:
        first = f.readline()
    delim = "," if "," in first else None
    rows = np.loadtxt(path, delimiter=delim, ndmin=2, encoding="utf-8-sig")
    if rows.shape[1] < 6:
        raise ValueError(f"{path}: chi co {rows.shape[1]} cot")
    out = {}
    frames = rows[:, 0].astype(int)
    for f in np.unique(frames):
        r = rows[frames == f]
        out[int(f)] = (r[:, 1].astype(int), r[:, 2:6].astype(np.float64))
    return out
