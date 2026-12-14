"""Dung bo du lieu dang COCO JSON (cho D-FINE) tu SportsMOT goc theo vai tro; cung cach lay mau va cat hop voi build_yolo_dataset.py.
Chay: python build_coco_dataset.py --raw <thu muc goc> --roles roles_sportsmot.csv --out <thu muc ra> [--train-stride 3]
      [--val-role dev|main] [--val-stride 10] [--full-main] [--workers 16]
Vao: du lieu goc (chi doc), roles CSV. Ra: <out>/images/{train,val[,main_full]}, <out>/annotations/instances_*.json, build_info.json.

Quy tac nhu build_yolo_dataset.py: anh chep nguyen byte; mot lop `player` voi category_id = 0 (D-FINE dung truc tiep category_id lam nhan,
num_classes = 1); dong conf=0 bi bo; hop cat vao khung hinh; hop rong sau khi cat bi bo; khung lay theo buoc (f - 1) % stride == 0.
`--val-role dev` (mac dinh cho D-FINE): vong huan luyen cua D-FINE CHON checkpoint tot nhat theo AP tren tap val va nap lai no o epoch dung
giai doan 1, nen tap val phai la `dev` (da tach khoi huan luyen), KHONG phai `main`. `--full-main` them images/main_full (moi khung cua val)
va instances_main_full.json de danh gia cuoi.
"""
import argparse
import collections
import concurrent.futures as cf
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("byd", os.path.join(_HERE, "build_yolo_dataset.py"))
byd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(byd)
SCRIPT_PATH = os.path.abspath(__file__)


def clip_box(x, y, w, h, width, height):
    """Cung phep cat nhu byd.to_yolo_lines. Tra ve (x0, y0, x1, y1) hoac None (nam hoan toan ngoai anh)."""
    x0, y0, x1, y1 = max(0.0, x), max(0.0, y), min(float(width), x + w), min(float(height), y + h)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def plan_split(raw, clips, split_name, stride, stats):
    """Tra ve (danh sach (anh nguon, ten tep dich), danh sach image dict, danh sach annotation dict) cho mot split."""
    jobs, images, anns = [], [], []
    for split, clip in clips:
        cdir = byd.find_clip_dir(raw, split, clip)
        info = byd.read_seqinfo(cdir)
        gt = byd.read_gt(os.path.join(cdir, "gt", "gt.txt"))
        for f in range(1, info["length"] + 1, stride):
            src = os.path.join(cdir, "img1", f"{f:06d}.jpg")
            if not os.path.isfile(src):
                raise FileNotFoundError(src)
            name = f"{clip}__{f:06d}.jpg"
            image_id = len(images) + 1
            images.append({"id": image_id, "file_name": name, "width": info["width"], "height": info["height"]})
            jobs.append((src, name))
            n = 0
            for x, y, w, h, conf in gt.get(f, []):
                if conf == 0:
                    stats["conf0_skipped"] += 1
                    continue
                box = clip_box(x, y, w, h, info["width"], info["height"])
                if box is None:
                    stats["degenerate_boxes"] += 1
                    continue
                x0, y0, x1, y1 = box
                if (x0, y0, x1, y1) != (x, y, x + w, y + h):
                    stats["clipped_boxes"] += 1
                anns.append({"id": len(anns) + 1, "image_id": image_id, "category_id": 0,
                             "bbox": [x0, y0, x1 - x0, y1 - y0], "area": (x1 - x0) * (y1 - y0), "iscrowd": 0})
                stats["boxes"] += 1
                n += 1
            if n == 0:
                stats["empty_label_images"] += 1
        stats[f"{split_name}_clips"] += 1
    return jobs, images, anns


def write_split(out, split_name, jobs, images, anns, workers, img_subdir=None):
    img_dir = os.path.join(out, "images", img_subdir or split_name)
    os.makedirs(img_dir, exist_ok=True)

    def one(job):
        src, name = job
        dst = os.path.join(img_dir, name)
        shutil.copyfile(src, dst)
        if os.path.getsize(src) != os.path.getsize(dst):
            raise IOError(f"kich thuoc khac sau khi chep: {src}")
        return os.path.getsize(dst)

    with cf.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        nbytes = sum(ex.map(one, jobs))
    os.makedirs(os.path.join(out, "annotations"), exist_ok=True)
    coco = {"images": images, "annotations": anns, "categories": [{"id": 0, "name": "player"}]}
    with open(os.path.join(out, "annotations", f"instances_{split_name}.json"), "w", encoding="utf-8") as f:
        json.dump(coco, f)
    return nbytes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", required=True)
    ap.add_argument("--roles", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-stride", type=int, default=3)
    ap.add_argument("--val-role", choices=("dev", "main"), default="dev")
    ap.add_argument("--val-stride", type=int, default=10)
    ap.add_argument("--full-main", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args(argv)
    if a.train_stride < 1 or a.val_stride < 1:
        print("stride phai >= 1", file=sys.stderr)
        return 2
    with open(a.roles, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    pick = lambda role: sorted((r["split"], r["clip"]) for r in rows if r["role"] == role)  # noqa: E731
    train, val, main_clips = pick("ft_train"), pick(a.val_role), pick("main")
    if not train or not val or not main_clips:
        print("roles.csv khong dung", file=sys.stderr)
        return 2
    out = os.path.abspath(a.out)
    if os.path.exists(out) and os.listdir(out):
        print(f"thu muc ra khong rong: {out}", file=sys.stderr)
        return 2
    stats = collections.Counter()
    nbytes, counts = 0, {}
    plans = [("train", train, a.train_stride, None), ("val", val, a.val_stride, None)]
    if a.full_main:
        plans.append(("main_full", main_clips, 1, None))
    for name, clips, stride, sub in plans:
        jobs, images, anns = plan_split(a.raw, clips, name, stride, stats)
        nbytes += write_split(out, name, jobs, images, anns, a.workers, sub)
        counts[name] = {"images": len(images), "boxes": len(anns)}
    info = {"tool": "build_coco_dataset.py v1", "script_sha256": byd.sha256_file(SCRIPT_PATH), "roles_sha256": byd.sha256_file(a.roles),
            "raw": os.path.abspath(a.raw), "train_stride": a.train_stride, "val_role": a.val_role, "val_stride": a.val_stride,
            "sampling": "khung f lay neu (f - 1) % stride == 0", "counts": counts, "bytes_copied": nbytes, "stats": dict(stats)}
    with open(os.path.join(out, "build_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != "tool"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
