"""Hieu chinh diem tin cay cua tung detector tren cac clip `dev` (ke hoach thi nghiem buoc 4): anh xa don dieu diem tho -> xac suat "detection dung".
Dung: s, y = label_detections(dets, gt); cal = fit_isotonic(s, y); p = apply_calibration(cal, scores)
Vao: detection {khung: mang (n, 5)}, gt {khung: (ids, tlwh)}. Ra: bang anh xa (JSON-able) va diem da hieu chinh.

Nhan: mot detection la dung (1) neu ghep duoc voi mot hop GT chua bi ghep bang IoU >= 0.5 theo thu tu diem giam dan trong tung khung (kieu COCO); nguoc lai 0.
Anh xa: hoi quy don dieu khong tham so (PAV), hang so tung doan; diem bang nhau duoc gop truoc khi gop khoi de khong tach cap diem trung.
Khong chinh theo ket qua phat lai: chi dung `dev`, khong dung `main`; moi detector mot anh xa rieng, cung phuong phap.
"""
import numpy as np


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a[:, 0], a[:, 1], a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(ax1[:, None], bx1[None]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(ay1[:, None], by1[None]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def label_detections(dets, gt, iou_thr=0.5):
    """Tra ve (diem, nhan) cua moi detection (moi khung). Cac khung chi co gt hoac chi co detection van duoc tinh dung."""
    scores, labels = [], []
    for f, d in dets.items():
        order = np.argsort(-d[:, 4], kind="stable")
        d = d[order]
        gboxes = gt[f][1] if f in gt else np.zeros((0, 4))
        used = np.zeros(len(gboxes), dtype=bool)
        iou = _iou(d[:, :4], gboxes) if len(gboxes) else np.zeros((len(d), 0))
        for i in range(len(d)):
            ok = 0
            if len(gboxes):
                cand = np.where(~used, iou[i], -1.0)
                j = int(cand.argmax())
                if cand[j] >= iou_thr:
                    used[j] = True
                    ok = 1
            scores.append(d[i, 4])
            labels.append(ok)
    return np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=np.float64)


def fit_isotonic(scores, labels):
    """PAV tren cac diem da gop theo gia tri. Tra ve {'x': canh tren cua tung khoi, 'y': xac suat cua khoi, 'n', 'n_pos'}."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if len(scores) == 0:
        raise ValueError("khong co detection de hieu chinh")
    order = np.argsort(scores, kind="stable")
    s, y = scores[order], labels[order]
    uniq, start = np.unique(s, return_index=True)
    sums = np.add.reduceat(y, start)
    counts = np.diff(np.r_[start, len(s)]).astype(np.float64)
    blocks = []                                            # [tong, so luong, canh tren]
    for u, su, cn in zip(uniq, sums, counts):
        blocks.append([su, cn, u])
        while len(blocks) >= 2 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            top = blocks.pop()
            blocks[-1][0] += top[0]
            blocks[-1][1] += top[1]
            blocks[-1][2] = top[2]
    return {"x": [b[2] for b in blocks], "y": [b[0] / b[1] for b in blocks], "n": int(len(s)), "n_pos": int(labels.sum())}


def apply_calibration(cal, scores):
    x = np.asarray(cal["x"], dtype=np.float64)
    y = np.asarray(cal["y"], dtype=np.float64)
    idx = np.searchsorted(x, np.asarray(scores, dtype=np.float64), side="left")
    idx = np.clip(idx, 0, len(y) - 1)
    return y[idx]


def calibrate_dets(cal, dets):
    out = {}
    for f, d in dets.items():
        e = d.copy()
        e[:, 4] = apply_calibration(cal, d[:, 4])
        out[f] = e
    return out
