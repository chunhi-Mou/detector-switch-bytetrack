"""Phat lai bon lich su (A->A, A->B, B->A, B->B) tai cac diem chuyen detector va dem lan doi danh tinh .
Dung: rows = replay_clip(gt, dets_a, dets_b, n_frames, fps, tracker_factory)  # moi dong = mot diem chuyen x mot lich su
Vao: gt {khung: (ids, tlwh)}, detection moi detector {khung: mang (n, 5) tlwh + diem}, so khung, fps. Ra: danh sach dict dem.

Dinh nghia:
- Diem chuyen o khung t: tracker chay bang P tu khung 1 den t-1, tu khung t dung Q. Tien su luon thuan P (cac diem chuyen trong cung clip
  doc lap nhau). Luoi diem chuyen: t = 2 s * fps + 1, roi cach nhau 2 s, mien la [t, t + W - 1] nam tron trong clip (W = 1 s).
- Tap chung C: cac doi tuong GT duoc ghep (IoU >= 0.5) o khung t-1 trong CA HAI tien su (A va B) va con co mat trong GT o khung t.
- Doi tuong thuoc C bi "doi danh tinh" khi id tracker ghep voi no trong cua so khac id truoc do (id luc t-1, hoac id ghep gan nhat).
  `new` neu id moi chua tung gan cho doi tuong GT khac; `swap` neu id do dang/da gan cho doi tuong GT khac. `misses` = so (doi tuong, khung)
  trong cua so khong ghep duoc; tinh rieng, khong tinh la doi danh tinh.
- Ghep GT-tracker: giu cap cu neu IoU >= 0.5, phan con lai ghep Hungarian theo IoU (kieu MOTChallenge / py-motmetrics).
"""
import copy
import importlib.util
import os

import numpy as np
from scipy.optimize import linear_sum_assignment

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bt = _load("bytetrack_np")
IOU_THR = 0.5
EMPTY_DET = np.zeros((0, 5))
EMPTY_GT = (np.zeros(0, dtype=int), np.zeros((0, 4)))


def iou_matrix(a_tlwh, b_tlwh):
    """IoU thuan (khong +1) giua hai tap hop tlwh; dung cho ghep GT-tracker."""
    a = np.asarray(a_tlwh, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b_tlwh, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ax1, ay1, ax2, ay2 = a[:, 0], a[:, 1], a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(ax1[:, None], bx1[None]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(ay1[:, None], by1[None]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def match_frame(gt_ids, gt_tlwh, trk_ids, trk_tlwh, prev, thr=IOU_THR):
    """Tra ve {id GT: id tracker} cua khung nay. `prev` = anh xa gan nhat da biet (giu qua cac khung vang)."""
    res = {}
    if len(gt_ids) == 0 or len(trk_ids) == 0:
        return res
    iou = iou_matrix(gt_tlwh, trk_tlwh)
    trk_pos = {int(t): j for j, t in enumerate(trk_ids)}
    used_g, used_t = set(), set()
    for i, g in enumerate(gt_ids):
        t = prev.get(int(g))
        if t is not None and t in trk_pos and iou[i, trk_pos[t]] >= thr:
            res[int(g)] = int(t)
            used_g.add(i)
            used_t.add(trk_pos[t])
    rem_g = [i for i in range(len(gt_ids)) if i not in used_g]
    rem_t = [j for j in range(len(trk_ids)) if j not in used_t]
    if rem_g and rem_t:
        sub = iou[np.ix_(rem_g, rem_t)]
        cost = np.where(sub >= thr, 1.0 - sub, 1e6)
        rows, cols = linear_sum_assignment(cost)
        for r, c in zip(rows, cols):
            if sub[r, c] >= thr:
                res[int(gt_ids[rem_g[r]])] = int(trk_ids[rem_t[c]])
    return res


def event_frames(n_frames, fps, window_s=1.0, history_s=2.0, spacing_s=2.0):
    """Luoi diem chuyen co dinh. Tra ve (danh sach khung bat dau t, W)."""
    w = int(round(window_s * fps))
    first = int(round(history_s * fps)) + 1
    step = int(round(spacing_s * fps))
    ts, t = [], first
    while t + w - 1 <= n_frames:
        ts.append(t)
        t += step
    return ts, w


class _Prefix:
    """Ket qua chay mot detector tu khung 1: ban chup tracker truoc moi diem chuyen, anh xa ghep, anh xa gan nhat."""

    def __init__(self):
        self.snaps, self.matches, self.prev_before = {}, {}, {}


def prefix_pass(dets, gt, n_frames, fps, factory, snap_frames):
    pre = _Prefix()
    tr = factory(fps)
    prev = {}
    for f in range(1, n_frames + 1):
        if f in snap_frames:
            pre.snaps[f] = tr.snapshot()
            pre.prev_before[f] = dict(prev)
        ids, tlwh = tr.update(dets.get(f, EMPTY_DET))
        gids, gbox = gt.get(f, EMPTY_GT)
        m = match_frame(gids, gbox, ids, tlwh, prev)
        prev.update(m)
        pre.matches[f] = m
    return pre


def count_window(support, match_before, owner0, window_matches, gt, t):
    """Dem lan doi danh tinh cua cac doi tuong trong `support` trong cua so [t, t + len(window_matches) - 1]."""
    owner = dict(owner0)             # id tracker -> id GT dang giu id do
    new = swap = misses = obj_frames = 0
    for o in sorted(support):
        last = match_before[o]
        for k, m in enumerate(window_matches):
            f = t + k
            gids = gt.get(f, EMPTY_GT)[0]
            if o not in set(int(x) for x in gids):
                continue
            obj_frames += 1
            tid = m.get(o)
            if tid is None:
                misses += 1
                continue
            if tid != last:
                if tid in owner and owner[tid] != o:
                    swap += 1
                else:
                    new += 1
                last = tid
            owner[tid] = o
    return {"n_support": len(support), "new": new, "swap": swap, "misses": misses, "obj_frames": obj_frames}


def replay_clip(gt, dets, names, n_frames, fps, factory, window_s=1.0, history_s=2.0, spacing_s=2.0):
    """dets: {ten detector: {khung: mang (n, 5)}}, names = (A, B). Tra ve cac dong: clip-chua-gan, t, P, Q va so dem."""
    a_name, b_name = names
    ts, w = event_frames(n_frames, fps, window_s, history_s, spacing_s)
    if not ts:
        return []
    pre = {p: prefix_pass(dets[p], gt, n_frames, fps, factory, set(ts)) for p in names}
    rows = []
    for t in ts:
        present = set(int(x) for x in gt.get(t, EMPTY_GT)[0])
        support = set(pre[a_name].matches[t - 1]) & set(pre[b_name].matches[t - 1]) & present
        for p in names:
            for q in names:
                tr = copy_tracker(pre[p].snaps[t])
                prev = dict(pre[p].prev_before[t])
                win = []
                for f in range(t, t + w):
                    ids, tlwh = tr.update(dets[q].get(f, EMPTY_DET))
                    gids, gbox = gt.get(f, EMPTY_GT)
                    m = match_frame(gids, gbox, ids, tlwh, prev)
                    prev.update(m)
                    win.append(m)
                before = pre[p].matches[t - 1]
                owner0 = {tid: g for g, tid in before.items()}
                row = {"t": t, "P": p, "Q": q, "window": w}
                row.update(count_window(support, before, owner0, win, gt, t))
                rows.append(row)
    return rows


def copy_tracker(tr):
    return tr.snapshot() if hasattr(tr, "snapshot") else copy.deepcopy(tr)


def byte_factory(**cfg):
    return lambda fps: bt.ByteTracker(frame_rate=fps, **cfg)
