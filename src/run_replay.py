"""Chay phat lai bon lich su cho mot cap detector tren cac clip da luu detection; ghi cac dong dem lan doi danh tinh (CSV) va thong ke.
Chay: python run_replay.py --dets-root <thu muc co <detector>/<bo>/*.npz> --raw-root <thu muc cha cua cac bo raw> --catalog catalog.json
      --a <ten detector A> --b <ten detector B> --datasets sportsmot_main,indoor --out rows.csv [--workers 4] [--analyze summary.json]
Vao: detection NPZ (det_store), nhan gt (trong <raw-root>/<thu muc bo>/<duong dan gt trong catalog>), catalog.json (clip_catalog). Ra: CSV moi dong
mot (diem chuyen x lich su) va, neu co --analyze, tom tat tuong tac theo tung bo (analyze_contrasts) kem tham so tracker.

Tham so tracker co dinh, KHONG chinh theo detector: track_thresh 0.6, match_thresh 0.8, track_buffer 30 (tinh theo fps), nguong thap 0.1 (mac dinh ByteTrack).
`--score-scale-b` chi de thu nghiem (nhan diem cua detector B truoc khi dua vao tracker); khong dung cho ket qua chinh.
"""
import argparse
import concurrent.futures as cf
import csv
import importlib.util
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


replay = _load("replay_core")
det_store = _load("det_store")
analyze_contrasts = _load("analyze_contrasts")
calibration = _load("calibration")

DATASET_DIR = {"sportsmot_main": "sportsmot-raw", "sportsmot_dev": "sportsmot-raw", "indoor": "trackid3x3-indoor-raw",
               "drone": "trackid3x3-drone-raw", "outdoor": "trackid3x3-outdoor-raw"}
TRACKER_CFG = {"track_thresh": 0.6, "match_thresh": 0.8, "track_buffer": 30, "low_thresh": 0.1}
FIELDS = ["dataset", "cluster", "clip", "fps", "t", "P", "Q", "window", "n_support", "new", "swap", "misses", "obj_frames"]


def npz_path(dets_root, detector, c):
    return os.path.join(dets_root, detector, c["dataset"], c["clip_id"].replace("/", "__") + ".npz")


def scale_scores(dets, k):
    if k == 1.0:
        return dets
    return {f: np_scale(v, k) for f, v in dets.items()}


def np_scale(arr, k):
    out = arr.copy()
    out[:, 4] = out[:, 4] * k
    return out


def process(task):
    c, dets_root, raw_root, a, b, scale_b, cfg, cal_a, cal_b, *rest = task
    window_s = rest[0] if rest else 1.0                 # cua so sau diem chuyen (giay); 1.0 la phan tich chinh, 0.5 va 2.0 la phan tich phu
    da, ma = det_store.load_dets(npz_path(dets_root, a, c))
    db, mb = det_store.load_dets(npz_path(dets_root, b, c))
    if cal_a:                                   # diem da hieu chinh thay cho diem tho (anh xa rieng tung detector, khop tren dev)
        da = calibration.calibrate_dets(cal_a, da)
    if cal_b:
        db = calibration.calibrate_dets(cal_b, db)
    if ma["n_frames"] != mb["n_frames"]:
        raise ValueError(f"{c['dataset']}/{c['clip_id']}: so khung khac nhau giua hai detector ({ma['n_frames']} vs {mb['n_frames']})")
    gt = det_store.load_gt(os.path.join(raw_root, DATASET_DIR[c["dataset"]], *c["gt"].split("/")))
    n = int(ma["n_frames"])
    fps = float(ma.get("fps") or c.get("fps") or 25.0)
    rows = replay.replay_clip(gt, {a: da, b: scale_scores(db, scale_b)}, (a, b), n, fps, replay.byte_factory(**cfg), window_s=window_s)
    for r in rows:
        r.update({"dataset": c["dataset"], "cluster": c["cluster"], "clip": c["clip_id"], "fps": round(fps, 3)})
    return rows


def run(catalog, dets_root, raw_root, a, b, datasets, workers=1, scale_b=1.0, cfg=None, cal_a=None, cal_b=None, window_s=1.0):
    if a == b:
        raise ValueError("A va B phai la hai detector khac nhau (cung ten se tron lich su)")
    cfg = cfg or TRACKER_CFG
    tasks = [(c, dets_root, raw_root, a, b, scale_b, cfg, cal_a, cal_b, window_s) for c in catalog if c["dataset"] in datasets]
    rows = []
    if workers <= 1:
        for t in tasks:
            rows += process(t)
    else:
        with cf.ProcessPoolExecutor(max_workers=workers) as ex:
            for r in ex.map(process, tasks):
                rows += r
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dets-root", required=True)
    ap.add_argument("--raw-root", required=True)
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--datasets", default="sportsmot_main")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--score-scale-b", type=float, default=1.0)
    ap.add_argument("--calib-a", help="JSON anh xa hieu chinh diem cua detector A (calibration.fit_isotonic)")
    ap.add_argument("--calib-b", help="JSON anh xa hieu chinh diem cua detector B")
    ap.add_argument("--analyze")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args(argv)
    with open(a.catalog, "r", encoding="utf-8") as f:
        catalog = json.load(f)
    datasets = [d for d in a.datasets.split(",") if d]

    def read_cal(p):
        if not p:
            return None
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)

    rows = run(catalog, a.dets_root, a.raw_root, a.a, a.b, datasets, a.workers, a.score_scale_b,
               cal_a=read_cal(a.calib_a), cal_b=read_cal(a.calib_b))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS + ["A", "B"], lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({**r, "A": a.a, "B": a.b})
    print(f"{len(rows)} dong ghi vao {a.out}")
    if a.analyze:
        summary = {"A": a.a, "B": b_name(a), "tracker": TRACKER_CFG, "score_scale_b": a.score_scale_b,
                   "calibrated": {"A": bool(a.calib_a), "B": bool(a.calib_b)}, "per_dataset": {}}
        for d in datasets:
            sub = [r for r in rows if r["dataset"] == d]
            if sub:
                summary["per_dataset"][d] = analyze_contrasts.analyze(sub, (a.a, a.b), n_boot=a.n_boot, seed=0)
        with open(a.analyze, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=1)
        for d, res in summary["per_dataset"].items():
            if res.get("n_events"):
                ci = res["ci"]["interaction"]
                print(f"{d}: {res['n_events']} diem chuyen, {res['n_clusters']} cum, {res['n_objects']} doi tuong | tuong tac {res['interaction']:.2f} "
                      f"[{ci[0]:.2f}; {ci[1]:.2f}] | nen AA {res['rate_AA']:.2f}, BB {res['rate_BB']:.2f} lan doi / 100 doi tuong")
    return 0


def b_name(a):
    return a.b


if __name__ == "__main__":
    sys.exit(main())
