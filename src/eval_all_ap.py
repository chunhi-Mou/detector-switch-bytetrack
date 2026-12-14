"""AP (kieu COCO, mot lop) cua tung detector tren tung bo du lieu, tinh lai tu detection da luu bang MOT cong cu (eval_det.py) nen so sanh cong bang giua cac ho detector.
Chay: python eval_all_ap.py --dets-root dets --raw-root local/raw --catalog catalog.json --detectors a,b
      --datasets sportsmot_main,sportsmot_dev,indoor,drone,outdoor [--workers 6] [--out ap.json] [--md ap.md]
Vao: NPZ detection, gt cuc bo, catalog.json. Ra: ap.json {detector: {bo: {AP, AP50, AP75, recall_max_iou50, n_gt, n_det, n_clips}}} va bang markdown.
Quy uoc: gop moi clip cua mot bo thanh mot duong cong precision-recall (nhu COCOeval tren ca bo); chi tinh khung <= gt_max_frame cua clip (video Drone 4-1, 5-1, 6-1 giai ma
them 1 khung cuoi khong co nhan: 47 khung); max_det 300; AP la so mo ta chat luong detector, KHONG dung de chon hay loai detector .
"""
import argparse
import concurrent.futures as cf
import importlib.util
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = {"sportsmot_main": "sportsmot-raw", "sportsmot_dev": "sportsmot-raw", "indoor": "trackid3x3-indoor-raw",
               "drone": "trackid3x3-drone-raw", "outdoor": "trackid3x3-outdoor-raw"}


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def npz_path(dets_root, detector, c):
    return os.path.join(dets_root, detector, c["dataset"], c["clip_id"].replace("/", "__") + ".npz")


def task(args):
    detector, c, dets_root, raw_root = args
    det_store, eval_det = _load("det_store"), _load("eval_det")
    d, _ = det_store.load_dets(npz_path(dets_root, detector, c))
    gt = det_store.load_gt(os.path.join(raw_root, DATASET_DIR[c["dataset"]], *c["gt"].split("/")))
    return detector, c["dataset"], eval_det.clip_parts(d, gt, max_frame=int(c["gt_max_frame"]))


def run(catalog, dets_root, raw_root, detectors, datasets, workers=1):
    eval_det = _load("eval_det")
    tasks = [(det, c, dets_root, raw_root) for det in detectors for c in catalog if c["dataset"] in datasets]
    parts = {}
    if workers <= 1:
        results = map(task, tasks)
    else:
        ex = cf.ProcessPoolExecutor(max_workers=workers)
        results = ex.map(task, tasks, chunksize=1)
    for det, ds, p in results:
        parts.setdefault((det, ds), []).append(p)
    out = {}
    for (det, ds), ps in parts.items():
        r = eval_det.ap_from_parts(ps)
        r["n_clips"] = len(ps)
        out.setdefault(det, {})[ds] = r
    return out


def to_markdown(res, datasets):
    head = "| detector | " + " | ".join(f"{d} AP / AP50" for d in datasets) + " |"
    rows = [head, "|" + "---|" * (len(datasets) + 1)]
    for det, per in res.items():
        cells = [f"{per[d]['AP']:.3f} / {per[d]['AP50']:.3f}" if d in per else "-" for d in datasets]
        rows.append(f"| {det} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dets-root", required=True)
    ap.add_argument("--raw-root", required=True)
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--detectors", required=True)
    ap.add_argument("--datasets", default="sportsmot_main,sportsmot_dev,indoor,drone,outdoor")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out")
    ap.add_argument("--md")
    a = ap.parse_args(argv)
    with open(a.catalog, encoding="utf-8") as f:
        cat = json.load(f)
    catalog = cat["clips"] if isinstance(cat, dict) else cat
    datasets = [d for d in a.datasets.split(",") if d]
    res = run(catalog, a.dets_root, a.raw_root, [d for d in a.detectors.split(",") if d], datasets, a.workers)
    md = to_markdown(res, datasets)
    print(md)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
    if a.md:
        with open(a.md, "w", encoding="utf-8") as f:
            f.write(md + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
