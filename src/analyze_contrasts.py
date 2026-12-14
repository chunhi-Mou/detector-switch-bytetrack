"""Tinh hieu ung tuong tac P x Q, hai tuong phan theo huong, nen A->A va B->B, khoang tin cay bootstrap THEO CUM va quyet dinh tuong duong.
Dung: res = analyze(rows, names=("A", "B"), n_boot=2000, seed=0); decision = equivalence(res["interaction"], delta)
Vao: rows = cac dong cua replay_core.replay_clip, moi dong them truong `cluster` (video nguon / phien). Ra: dict thong ke.

Dinh nghia (ke hoach thi nghiem 5.1). Voi moi diem chuyen e (cung tap chung C_e, n_e = |C_e|), b_e(P->Q) = new + swap:
  tuong phan 1 = b(A->B) - b(B->B);  tuong phan 2 = b(B->A) - b(A->A);  tuong tac = (tuong phan 1 + tuong phan 2) / 2.
Uoc luong gop = 100 * tong_e(tu so) / tong_e(n_e), tuc so lan doi danh tinh them tren moi 100 doi tuong tiep tuc xuat hien (gia quyen theo n_e).
Bootstrap lay lai theo CUM (video nguon), khong theo clip hay khung, vi cac clip cung video nguon gan nhu trung nhau. Diem chuyen co n_e = 0 bi bo.
"""
import collections

import numpy as np

HISTORIES = ("AA", "AB", "BA", "BB")


def group_events(rows, names=("A", "B")):
    """Gom cac dong thanh moi diem chuyen mot ban ghi co 4 lich su. Tra ve danh sach (cluster, n, {lich su: so doi danh tinh})."""
    a, b = names
    ev = collections.defaultdict(dict)
    for r in rows:
        key = (r["cluster"], r["clip"], r["t"])
        h = {a: "A", b: "B"}[r["P"]] + {a: "A", b: "B"}[r["Q"]]
        ev[key][h] = r
    out = []
    for (cluster, clip, t), hs in ev.items():
        if set(hs) != set(HISTORIES):
            raise ValueError(f"diem chuyen {clip}@{t} thieu lich su: {sorted(hs)}")
        ns = {hs[h]["n_support"] for h in HISTORIES}
        if len(ns) != 1:
            raise ValueError(f"diem chuyen {clip}@{t}: tap chung khac nhau giua cac lich su {ns}")
        n = ns.pop()
        if n == 0:
            continue
        out.append((cluster, n, {h: hs[h]["new"] + hs[h]["swap"] for h in HISTORIES},
                    {h: hs[h]["misses"] for h in HISTORIES}, hs["AA"]["obj_frames"]))
    return out


def _cluster_arrays(events):
    clusters = sorted({e[0] for e in events})
    idx = {c: i for i, c in enumerate(clusters)}
    k = len(clusters)
    den = np.zeros(k)
    sums = {h: np.zeros(k) for h in HISTORIES}
    for cluster, n, b, _, _ in events:
        i = idx[cluster]
        den[i] += n
        for h in HISTORIES:
            sums[h][i] += b[h]
    return clusters, den, sums


def _stats(den, sums):
    d = den.sum()
    if d == 0:
        return None
    s = {h: sums[h].sum() for h in HISTORIES}
    c1 = 100 * (s["AB"] - s["BB"]) / d
    c2 = 100 * (s["BA"] - s["AA"]) / d
    return {"interaction": (c1 + c2) / 2, "contrast_A_to_B": c1, "contrast_B_to_A": c2,
            "rate_AA": 100 * s["AA"] / d, "rate_BB": 100 * s["BB"] / d, "rate_AB": 100 * s["AB"] / d, "rate_BA": 100 * s["BA"] / d,
            "additivity_gap": c1 - c2}


def analyze(rows, names=("A", "B"), n_boot=2000, seed=0, alpha=0.05):
    events = group_events(rows, names)
    if not events:
        return {"n_events": 0, "n_clusters": 0}
    clusters, den, sums = _cluster_arrays(events)
    point = _stats(den, sums)
    rng = np.random.default_rng(seed)
    k = len(clusters)
    keys = ("interaction", "contrast_A_to_B", "contrast_B_to_A", "additivity_gap", "rate_AA", "rate_BB")
    boots = {key: [] for key in keys}
    for _ in range(n_boot):
        pick = rng.integers(0, k, size=k)
        st = _stats(den[pick], {h: sums[h][pick] for h in HISTORIES})
        if st is None:
            continue
        for key in keys:
            boots[key].append(st[key])
    res = {"n_events": len(events), "n_clusters": k, "n_objects": int(den.sum()), "n_boot": n_boot, "seed": seed, **point}
    res["ci"] = {key: (float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))) for key, v in boots.items() if v}
    res["baseline_gap_abs"] = abs(point["rate_AA"] - point["rate_BB"])
    res["p_two_sided"] = bootstrap_p(boots["interaction"])
    return res


def bootstrap_p(samples):
    """p hai phia cho H0: tuong tac = 0, tu phan phoi bootstrap theo cum: 2 * min(P(b <= 0), P(b >= 0)), lam muot (r + 1) / (B + 1), toi da 1."""
    b = np.asarray(samples, dtype=np.float64)
    if len(b) == 0:
        return float("nan")
    lo = (np.sum(b <= 0) + 1) / (len(b) + 1)
    hi = (np.sum(b >= 0) + 1) / (len(b) + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def holm(pvals):
    """Hieu chinh Holm-Bonferroni. Tra ve p da hieu chinh theo thu tu dau vao (khong giam theo thu tu sap xep, toi da 1)."""
    p = np.asarray(pvals, dtype=np.float64)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def equivalence(point, ci, delta):
    """'tuong duong' neu CI nam tron trong [-delta, +delta]; 'khac' neu CI khong chua 0; nguoc lai 'chua du bang chung'."""
    lo, hi = ci
    if -delta <= lo and hi <= delta:
        return "tuong duong"
    if lo > 0 or hi < 0:
        return "khac"
    return "chua du bang chung"
