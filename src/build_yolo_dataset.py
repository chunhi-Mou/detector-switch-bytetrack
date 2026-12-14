"""Dung bo du lieu dang YOLO (anh + nhan) tu SportsMOT goc theo vai tro trong roles_sportsmot.csv.
Chay: python build_yolo_dataset.py --raw <thu muc goc co train/train, val/val> --roles roles_sportsmot.csv --out <thu muc ra>
      [--train-stride 3] [--val-stride 10] [--workers 16] [--viz-n 6]
Vao: du lieu goc (chi doc), roles CSV. Ra: <out>/images/{train,val}, <out>/labels/{train,val}, data.yaml, build_info.json.

Quy tac (ke hoach thi nghiem nhat ky thi nghiem): anh duoc chep NGUYEN BYTE, khong ma hoa lai, khong doi kich thuoc. Nhan sinh tu
gt.txt: mot lop `player` (0), toa do chuan hoa theo imWidth/imHeight trong seqinfo.ini; dong conf=0 (MOT: bo qua) bi bo; hop vuot
ra ngoai anh bi cat vao khung hinh (so luong duoc dem); hop rong sau khi cat bi bo. Khung lay theo buoc: f co (f-1) % stride == 0.
Train = cac clip co role `ft_train`; val = moi clip val (role `main`), CHI de theo doi duong cong, khong de chon epoch.
"""
import argparse
import collections
import concurrent.futures as cf
import configparser
import csv
import hashlib
import json
import os
import shutil
import sys

SCRIPT_PATH = os.path.abspath(__file__)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_clip_dir(raw: str, split: str, clip: str) -> str:
    for cand in (os.path.join(raw, split, split, clip), os.path.join(raw, split, clip)):
        if os.path.isdir(cand):
            return cand
    raise FileNotFoundError(f"khong thay clip {split}/{clip} trong {raw}")


def read_seqinfo(clip_dir: str) -> dict:
    cp = configparser.ConfigParser(interpolation=None)
    cp.read(os.path.join(clip_dir, "seqinfo.ini"), encoding="utf-8")
    sec = cp["Sequence"]
    return {"width": int(sec["imWidth"]), "height": int(sec["imHeight"]), "length": int(sec["seqLength"])}


def read_gt(path: str) -> dict:
    """frame -> [(x, y, w, h, conf)] tu gt.txt (dau phay, 9 cot kieu MOT17)."""
    out = collections.defaultdict(list)
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            out[int(float(row[0]))].append((float(row[2]), float(row[3]), float(row[4]), float(row[5]), float(row[6])))
    return out


def to_yolo_lines(rows: list, width: int, height: int, stats: collections.Counter) -> list:
    lines = []
    for x, y, w, h, conf in rows:
        if conf == 0:
            stats["conf0_skipped"] += 1
            continue
        x0, y0, x1, y1 = max(0.0, x), max(0.0, y), min(float(width), x + w), min(float(height), y + h)
        if x1 <= x0 or y1 <= y0:
            stats["degenerate_boxes"] += 1       # nam hoan toan ngoai anh (hoac rong): bo, khong dem la "bi cat"
            continue
        if (x0, y0, x1, y1) != (x, y, x + w, y + h):
            stats["clipped_boxes"] += 1
        cx, cy, bw, bh = (x0 + x1) / 2 / width, (y0 + y1) / 2 / height, (x1 - x0) / width, (y1 - y0) / height
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        stats["boxes"] += 1
    return lines


def plan_split(raw: str, clips: list, split_name: str, stride: int, out: str, stats: collections.Counter) -> list:
    """Tra ve danh sach (anh nguon, anh dich, nhan dich, noi dung nhan)."""
    jobs = []
    for split, clip in clips:
        cdir = find_clip_dir(raw, split, clip)
        info = read_seqinfo(cdir)
        gt = read_gt(os.path.join(cdir, "gt", "gt.txt"))
        for f in range(1, info["length"] + 1, stride):
            src = os.path.join(cdir, "img1", f"{f:06d}.jpg")
            if not os.path.isfile(src):
                raise FileNotFoundError(src)
            base = f"{clip}__{f:06d}"
            lines = to_yolo_lines(gt.get(f, []), info["width"], info["height"], stats)
            if not lines:
                stats["empty_label_images"] += 1
            jobs.append((src, os.path.join(out, "images", split_name, base + ".jpg"),
                         os.path.join(out, "labels", split_name, base + ".txt"), "\n".join(lines) + ("\n" if lines else "")))
        stats[f"{split_name}_clips"] += 1
    return jobs


def execute(jobs: list, workers: int) -> int:
    for _, dimg, dlab, _ in jobs:
        os.makedirs(os.path.dirname(dimg), exist_ok=True)
        os.makedirs(os.path.dirname(dlab), exist_ok=True)

    def one(job):
        src, dimg, dlab, text = job
        shutil.copyfile(src, dimg)
        if os.path.getsize(src) != os.path.getsize(dimg):
            raise IOError(f"kich thuoc khac sau khi chep: {src}")
        with open(dlab, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        return os.path.getsize(dimg)

    with cf.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        return sum(ex.map(one, jobs))


def draw_viz(out: str, n: int) -> list:
    import cv2  # chi can khi ve minh hoa
    imgs = sorted(os.listdir(os.path.join(out, "images", "train")))
    if not imgs or n <= 0:
        return []
    picks = [imgs[int(i * (len(imgs) - 1) / max(1, n - 1))] for i in range(n)]
    os.makedirs(os.path.join(out, "viz"), exist_ok=True)
    done = []
    for name in picks:
        im = cv2.imread(os.path.join(out, "images", "train", name))
        h, w = im.shape[:2]
        with open(os.path.join(out, "labels", "train", name[:-4] + ".txt"), encoding="utf-8") as f:
            for ln in f:
                _, cx, cy, bw, bh = (float(v) for v in ln.split())
                cv2.rectangle(im, (int((cx - bw / 2) * w), int((cy - bh / 2) * h)),
                              (int((cx + bw / 2) * w), int((cy + bh / 2) * h)), (0, 255, 0), 2)
        p = os.path.join(out, "viz", name)
        cv2.imwrite(p, im)
        done.append(p)
    return done


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", required=True)
    ap.add_argument("--roles", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-stride", type=int, default=3)
    ap.add_argument("--val-stride", type=int, default=10)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--viz-n", type=int, default=0)
    ap.add_argument("--full-val", action="store_true",
                    help="them images/val_full (moi khung cua val) va data_full.yaml de danh gia cuoi tren toan bo val")
    a = ap.parse_args(argv)
    if a.train_stride < 1 or a.val_stride < 1:
        print("stride phai >= 1", file=sys.stderr)
        return 2
    with open(a.roles, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    train = sorted((r["split"], r["clip"]) for r in rows if r["role"] == "ft_train")
    val = sorted((r["split"], r["clip"]) for r in rows if r["role"] == "main")
    if not train or not val or any(s != "train" for s, _ in train) or any(s != "val" for s, _ in val):
        print("roles.csv khong dung: can clip ft_train o split train va clip main o split val", file=sys.stderr)
        return 2
    out = os.path.abspath(a.out)
    if os.path.exists(out) and os.listdir(out):
        print(f"thu muc ra khong rong: {out}", file=sys.stderr)
        return 2
    stats = collections.Counter()
    jobs_train = plan_split(a.raw, train, "train", a.train_stride, out, stats)
    jobs_val = plan_split(a.raw, val, "val", a.val_stride, out, stats)
    jobs_full = plan_split(a.raw, val, "val_full", 1, out, stats) if a.full_val else []
    nbytes = execute(jobs_train + jobs_val + jobs_full, a.workers)
    with open(os.path.join(out, "data.yaml"), "w", encoding="utf-8", newline="\n") as f:
        f.write(f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n  0: player\n")
    if a.full_val:
        with open(os.path.join(out, "data_full.yaml"), "w", encoding="utf-8", newline="\n") as f:
            f.write(f"path: {out}\ntrain: images/train\nval: images/val_full\nnames:\n  0: player\n")
    info = {
        "tool": "build_yolo_dataset.py v2", "script_sha256": sha256_file(SCRIPT_PATH), "roles_sha256": sha256_file(a.roles),
        "raw": os.path.abspath(a.raw), "train_stride": a.train_stride, "val_stride": a.val_stride,
        "sampling": "khung f lay neu (f - 1) % stride == 0", "train_images": len(jobs_train), "val_images": len(jobs_val),
        "val_full_images": len(jobs_full), "bytes_copied": nbytes, "stats": dict(stats),
    }
    with open(os.path.join(out, "build_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    viz = draw_viz(out, a.viz_n)
    print(json.dumps({k: v for k, v in info.items() if k not in ("tool",)}, ensure_ascii=False))
    if viz:
        print("minh hoa:", viz)
    return 0


if __name__ == "__main__":
    sys.exit(main())
