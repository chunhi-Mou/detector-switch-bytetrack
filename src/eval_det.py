"""AP theo kieu COCO (mot lop) tinh truc tiep tu detection da luu (NPZ) va nhan gt; cung mot cong cu cho moi detector (ke ca COCO goc va D-FINE).
Dung: res = average_precision(dets, gt)   # dets {khung: (n, 5)}, gt {khung: (ids, tlwh)}  ->  {"AP", "AP50", "AP75", "recall_max", "n_gt", "n_det"}
Vao: detection (x, y, w, h, diem) va gt cua cac khung; Ra: AP trung binh IoU 0.50:0.05:0.95, AP50, AP75, recall toi da.

Quy uoc (giong COCOeval, mot lop, khong co vung bo qua): moi khung, detection xep theo diem giam dan, moi detection ghep voi hop GT chua bi ghep co IoU lon nhat
neu IoU >= nguong; AP = trung binh precision noi suy tai 101 diem recall. Khung khong co detection van tinh GT vao mau so recall. max_det mac dinh 300 (nhu val Ultralytics).
"""
import numpy as np

IOU_THRS = np.round(np.arange(0.5, 0.951, 0.05), 2)


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a[:, 0], a[:, 1], a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(ax1[:, None], bx1[None]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(ay1[:, None], by1[None]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def _match_frame(d, gboxes, thrs):
    """d da xep theo diem giam dan. Tra ve mang bool (len(thrs), n_det): detection co phai TP o tung nguong."""
    tp = np.zeros((len(thrs), len(d)), dtype=bool)
    if len(d) == 0 or len(gboxes) == 0:
        return tp
    iou = _iou(d[:, :4], gboxes)
    # chi detection co IoU >= nguong thap nhat voi it nhat mot GT moi co the khop o bat ky nguong nao; cac detection con lai luon la FP va khong doi trang thai `used`,
    # nen bo qua chung cho ket qua giong het ma nhanh hon nhieu (D-FINE va RT-DETR giu gan 300 box moi khung)
    cand_idx = np.flatnonzero(iou.max(axis=1) >= float(np.min(thrs)) - 1e-12)
    for ti, thr in enumerate(thrs):
        used = np.zeros(len(gboxes), dtype=bool)
        for i in cand_idx:
            cand = np.where(~used, iou[i], -1.0)
            j = int(cand.argmax())
            if cand[j] >= thr:
                used[j] = True
                tp[ti, i] = True
    return tp


def _ap_from(scores, tp, n_gt):
    if n_gt == 0:
        return float("nan"), 0.0
    if len(scores) == 0:
        return 0.0, 0.0
    order = np.argsort(-scores, kind="stable")
    tp = tp[order].astype(np.float64)
    fp = 1.0 - tp
    ctp, cfp = np.cumsum(tp), np.cumsum(fp)
    rec = ctp / n_gt
    prec = ctp / (ctp + cfp)
    for i in range(len(prec) - 2, -1, -1):          # noi suy: precision khong tang khi recall tang
        prec[i] = max(prec[i], prec[i + 1])
    rs = np.linspace(0, 1, 101)
    idx = np.searchsorted(rec, rs, side="left")
    q = np.array([prec[i] if i < len(prec) else 0.0 for i in idx])
    return float(q.mean()), float(rec[-1])


def clip_parts(dets, gt, iou_thrs=IOU_THRS, max_det=300, max_frame=None):
    """Phan cua mot clip de gop AP nhieu clip: (scores, tp (so nguong, n_det), n_gt). max_frame: chi tinh khung <= max_frame (bo khung giai ma them khong co nhan)."""
    keep = (lambda f: max_frame is None or f <= max_frame)
    frames = sorted(f for f in (set(dets) | set(gt)) if keep(f))
    n_gt = sum(len(gt[f][0]) for f in gt if keep(f))
    all_scores, all_tp = [], []
    for f in frames:
        d = dets.get(f)
        if d is None or len(d) == 0:
            continue
        d = d[np.argsort(-d[:, 4], kind="stable")][:max_det]
        gboxes = gt[f][1] if f in gt else np.zeros((0, 4))
        all_scores.append(d[:, 4])
        all_tp.append(_match_frame(d, gboxes, iou_thrs))
    scores = np.concatenate(all_scores) if all_scores else np.zeros(0)
    tp = np.concatenate(all_tp, axis=1) if all_tp else np.zeros((len(iou_thrs), 0), dtype=bool)
    return scores, tp, int(n_gt)


def ap_from_parts(parts, iou_thrs=IOU_THRS):
    """AP gop tu danh sach (scores, tp, n_gt) cua nhieu clip: dung chung mot duong cong precision-recall nhu COCOeval tren ca bo."""
    n_gt = sum(p[2] for p in parts)
    scores = np.concatenate([p[0] for p in parts]) if parts else np.zeros(0)
    tp = np.concatenate([p[1] for p in parts], axis=1) if parts else np.zeros((len(iou_thrs), 0), dtype=bool)
    aps, recs = [], []
    for ti in range(len(iou_thrs)):
        ap, rc = _ap_from(scores, tp[ti], n_gt)
        aps.append(ap)
        recs.append(rc)
    by_thr = dict(zip((float(t) for t in iou_thrs), aps))
    return {"AP": float(np.mean(aps)), "AP50": by_thr.get(0.5), "AP75": by_thr.get(0.75), "recall_max_iou50": recs[0],
            "n_gt": int(n_gt), "n_det": int(len(scores))}


def average_precision(dets, gt, iou_thrs=IOU_THRS, max_det=300):
    return ap_from_parts([clip_parts(dets, gt, iou_thrs, max_det)], iou_thrs)
