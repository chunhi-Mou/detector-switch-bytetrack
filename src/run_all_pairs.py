"""Dieu phoi phat lai cho moi cap detector theo hai giai doan: `dev` (co dinh bien tuong duong va ban do hieu chinh) roi `main` (phan tich chinh).
Chay: python run_all_pairs.py --stage dev  --detectors d1,d2,... --dets-root R --raw-root G --catalog C --out-dir O [--workers 8]
      python run_all_pairs.py --stage main --detectors d1,d2,... --dets-root R --raw-root G --catalog C --out-dir O --deltas O/deltas.json
Vao: detection NPZ, gt, catalog. Ra (trong --out-dir): deltas.json (giai doan dev), calib_<detector>.json, rows_<giai doan>_<A>__<B>[_cal].csv,
summary_main[_cal].json va .md (giai doan main: tuong tac, KTC bootstrap theo cum, p Holm theo tung bo, quyet dinh tuong duong).

Quy tac:
- Bien tuong duong cua mot cap = max(|A->A - B->B| do tren clip `dev`, san 1.0 lan doi tren 100 doi tuong); do tren `dev`, KHONG dung `main`.
- Ban do hieu chinh diem cua moi detector khop tren `dev`; phan tich hieu chinh la phan tich phu (--calibrated), phan tich chinh dung diem tho.
- p-value hai phia tu bootstrap theo cum; Holm theo tung bo du lieu tren tat ca cac cap.
"""
import argparse
import itertools
import json
import os
import sys
import hashlib

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import analyze_contrasts as ac  # noqa: E402
import calibration  # noqa: E402
import det_store  # noqa: E402
import run_replay as rr  # noqa: E402

FLOOR = 1.0
MAIN_DATASETS = ("sportsmot_main", "indoor", "drone", "outdoor")


def pairs_of(detectors):
    return list(itertools.combinations(detectors, 2))


def fit_calibrations(detectors, dets_root, raw_root, catalog, out_dir):
    """Ban do PAV cho tung detector tren clip dev (diem tho -> xac suat dung). Ghi calib_<detector>.json."""
    dev = [c for c in catalog if c["dataset"] == "sportsmot_dev"]
    maps = {}
    for d in detectors:
        scores, labels = [], []
        for c in dev:
            dets, _ = det_store.load_dets(rr.npz_path(dets_root, d, c))
            gt = det_store.load_gt(os.path.join(raw_root, rr.DATASET_DIR[c["dataset"]], *c["gt"].split("/")))
            s, y = calibration.label_detections(dets, gt)
            scores.append(s)
            labels.append(y)
        import numpy as np
        cal = calibration.fit_isotonic(np.concatenate(scores), np.concatenate(labels))
        cal["fitted_on"] = "sportsmot_dev"
        cal["detector"] = d
        with open(os.path.join(out_dir, f"calib_{d}.json"), "w", encoding="utf-8") as f:
            json.dump(cal, f)
        maps[d] = cal
    return maps


def load_calibrations(detectors, out_dir):
    maps = {}
    for d in detectors:
        with open(os.path.join(out_dir, f"calib_{d}.json"), "r", encoding="utf-8") as f:
            maps[d] = json.load(f)
    return maps


INT_FIELDS = ("t", "window", "n_support", "new", "swap", "misses", "obj_frames")


def write_rows(path, rows, a, b):
    """Ghi nguyen tu (tep tam roi doi ten) de phien bi giet giua chung khong de lai tep cut dau; tiep tuc chay doc lai duoc (read_rows)."""
    import csv
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rr.FIELDS + ["A", "B"], lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({**r, "A": a, "B": b})
    os.replace(tmp, path)


def read_rows(path):
    """Doc lai cac dong da ghi boi write_rows (so nguyen cho cac cot dem, so thuc cho fps)."""
    import csv
    out = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            for k in INT_FIELDS:
                if k in r and r[k] != "":
                    r[k] = int(float(r[k]))
            r["fps"] = float(r["fps"])
            out.append(r)
    return out


def stage_dev(detectors, dets_root, raw_root, catalog, out_dir, workers):
    deltas = {}
    for a, b in pairs_of(detectors):
        rows = rr.run(catalog, dets_root, raw_root, a, b, ["sportsmot_dev"], workers)
        write_rows(os.path.join(out_dir, f"rows_dev_{a}__{b}.csv"), rows, a, b)
        res = ac.analyze(rows, (a, b), n_boot=500, seed=0)
        if not res.get("n_events"):
            deltas[f"{a}|{b}"] = {"delta": FLOOR, "gap_dev": None, "floor": FLOOR, "n_events_dev": 0, "note": "khong co diem chuyen nao tren dev"}
            continue
        gap = res["baseline_gap_abs"]
        deltas[f"{a}|{b}"] = {"delta": max(gap, FLOOR), "gap_dev": gap, "floor": FLOOR, "n_events_dev": res["n_events"],
                              "n_objects_dev": res["n_objects"], "rate_AA_dev": res["rate_AA"], "rate_BB_dev": res["rate_BB"],
                              "interaction_dev": res["interaction"]}
    path = os.path.join(out_dir, "deltas.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(deltas, f, ensure_ascii=False, indent=1, sort_keys=True)
    with open(path, "rb") as f:
        print("deltas.json SHA-256:", hashlib.sha256(f.read()).hexdigest())
    return deltas


def stage_main(detectors, dets_root, raw_root, catalog, out_dir, deltas, workers, calibrated=False, n_boot=2000, resume=True, window_s=1.0):
    maps = load_calibrations(detectors, out_dir) if calibrated else {}
    suffix = ("_cal" if calibrated else "") + ("" if window_s == 1.0 else f"_w{window_s:g}")       # tep ket qua cua cua so khac 1 giay mang hau to _w0.5 / _w2
    table = {}
    for a, b in pairs_of(detectors):
        rows_path = os.path.join(out_dir, f"rows_main_{a}__{b}{suffix}.csv")
        if resume and os.path.isfile(rows_path):          # cap da phat lai xong o lan chay truoc bi ngat (phien bi dong): cung ma, cung detection, ket qua xac dinh
            rows = read_rows(rows_path)
            print(f"tiep tuc: dung lai {rows_path} ({len(rows)} dong)", flush=True)
        else:
            rows = rr.run(catalog, dets_root, raw_root, a, b, list(MAIN_DATASETS), workers, cal_a=maps.get(a), cal_b=maps.get(b), window_s=window_s)
            write_rows(rows_path, rows, a, b)
        for d in MAIN_DATASETS:
            sub = [r for r in rows if r["dataset"] == d]
            res = ac.analyze(sub, (a, b), n_boot=n_boot, seed=0) if sub else {"n_events": 0}
            if res.get("n_events"):
                delta = deltas[f"{a}|{b}"]["delta"]
                res["delta"] = delta
                res["decision"] = ac.equivalence(res["interaction"], res["ci"]["interaction"], delta)
            table.setdefault(d, {})[f"{a}|{b}"] = res
    for d, per in table.items():                       # Holm theo bo, tren cac cap co du lieu
        keys = [k for k, v in per.items() if v.get("n_events")]
        adj = ac.holm([per[k]["p_two_sided"] for k in keys]) if keys else []
        for k, p in zip(keys, adj):
            per[k]["p_holm"] = p
    with open(os.path.join(out_dir, f"summary_main{suffix}.json"), "w", encoding="utf-8") as f:
        json.dump({"detectors": detectors, "calibrated": calibrated, "tracker": rr.TRACKER_CFG, "floor_delta": FLOOR, "table": table},
                  f, ensure_ascii=False, indent=1)
    write_markdown(os.path.join(out_dir, f"summary_main{suffix}.md"), table, calibrated)
    return table


def write_markdown(path, table, calibrated):
    lines = [f"# Tuong tac P x Q ({'diem da hieu chinh' if calibrated else 'diem tho'})", "",
             "Don vi: so lan doi danh tinh them tren 100 doi tuong tiep tuc xuat hien; KTC 95% bootstrap theo cum.", ""]
    for d, per in table.items():
        lines += [f"## {d}", "", "| Cap | Diem chuyen | Cum | Tuong tac [KTC] | Nen AA / BB | delta | p Holm | Ket luan |", "|---|---|---|---|---|---|---|---|"]
        for k, r in per.items():
            k = k.replace("|", " / ")                   # dau | trong ten cap lam vo bang markdown
            if not r.get("n_events"):
                lines.append(f"| {k} | 0 | 0 | | | | | khong co du lieu |")
                continue
            ci = r["ci"]["interaction"]
            lines.append(f"| {k} | {r['n_events']} | {r['n_clusters']} | {r['interaction']:.2f} [{ci[0]:.2f}; {ci[1]:.2f}] | "
                         f"{r['rate_AA']:.2f} / {r['rate_BB']:.2f} | {r['delta']:.2f} | {r['p_holm']:.3f} | {r['decision']} |")
        lines.append("")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", choices=("dev", "main"), required=True)
    ap.add_argument("--detectors", required=True)
    ap.add_argument("--dets-root", required=True)
    ap.add_argument("--raw-root", required=True)
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--deltas")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--calibrated", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--no-resume", action="store_true", help="tinh lai tu dau, bo qua rows_main_*.csv da co")
    ap.add_argument("--window-s", type=float, default=1.0, help="cua so sau diem chuyen, giay (1.0 chinh; 0.5 va 2.0 phan tich phu)")
    a = ap.parse_args(argv)
    detectors = [d for d in a.detectors.split(",") if d]
    if len(detectors) < 2:
        print("can it nhat hai detector", file=sys.stderr)
        return 2
    os.makedirs(a.out_dir, exist_ok=True)
    with open(a.catalog, "r", encoding="utf-8") as f:
        catalog = json.load(f)
    if a.stage == "dev":
        fit_calibrations(detectors, a.dets_root, a.raw_root, catalog, a.out_dir)
        stage_dev(detectors, a.dets_root, a.raw_root, catalog, a.out_dir, a.workers)
        return 0
    if not a.deltas:
        print("giai doan main can --deltas (deltas.json tu giai doan dev)", file=sys.stderr)
        return 2
    with open(a.deltas, "r", encoding="utf-8") as f:
        deltas = json.load(f)
    stage_main(detectors, a.dets_root, a.raw_root, catalog, a.out_dir, deltas, a.workers, a.calibrated, a.n_boot, resume=not a.no_resume, window_s=a.window_s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
