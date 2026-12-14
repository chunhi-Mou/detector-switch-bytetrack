"""Lap danh muc clip (media, nhan gt, cum) cho cac bo SportsMOT va TrackID3x3 tu cay thu muc da tai ve (Volume Modal hoac may cuc bo).
Dung: cat = build_catalog(raw_root, roles_csv)   # raw_root chua sportsmot-raw/, trackid3x3-indoor-raw/, trackid3x3-drone-raw/, trackid3x3-outdoor-raw/
Vao: thu muc goc cua cac bo (chi doc), roles_sportsmot.csv. Ra: danh sach dict {dataset, clip_id, cluster, media, media_type, gt, role}.

Quy tac ghep (chi ghep theo ten, khong bien doi tep):
- SportsMOT: clip = <split>/<split>/<clip>/img1/*.jpg, nhan gt/gt.txt; cum = video nguon; role main (val) hoac dev (train) theo roles CSV; clip ft_train khong dua vao.
- Indoor: videos/<ten>.mp4 <-> ground_truth/MOT/<ten>.txt; cum = phien S1..S6 trong ten.
- Drone: split_clips/<thu muc>/<ten>.mp4 <-> ground_truth_MOT/<thu muc>/<ten>.txt; rieng thu muc `1-1`: 1_1_6000_<a>_<b>.mp4 <-> <a>_<b>_gt.txt;
  cum = thu muc (1-1, 4-1, 5-1, 6-1).
- Outdoor: <ten>.MOV <-> ground_truth_MOT/(ground_truth_MOT/)<ten>.txt (ban giai nen co the long them mot cap); cum = video.
Tep rac `._*` bi bo qua. Neu mot clip khong co nhan hoac nhan khong co video thi bao loi, khong bo qua im lang.
"""
import csv
import os
import re

SPORTSMOT = "sportsmot-raw"
INDOOR, DRONE, OUTDOOR = "trackid3x3-indoor-raw", "trackid3x3-drone-raw", "trackid3x3-outdoor-raw"
VIDEO_EXT = (".mp4", ".mov")


def _walk(root):
    for d, ds, fs in os.walk(root):
        ds.sort()
        for f in sorted(fs):
            if not f.startswith("._"):
                yield os.path.relpath(os.path.join(d, f), root).replace(os.sep, "/")


def sportsmot_catalog(root, roles_csv):
    with open(roles_csv, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        if r["role"] not in ("main", "dev"):
            continue
        split, clip = r["split"], r["clip"]
        base = None
        for cand in (f"{split}/{split}/{clip}", f"{split}/{clip}"):
            if os.path.isdir(os.path.join(root, *cand.split("/"))):
                base = cand
                break
        if base is None:
            raise FileNotFoundError(f"khong thay clip {clip} trong {root}")
        gt = f"{base}/gt/gt.txt"
        if not os.path.isfile(os.path.join(root, *gt.split("/"))):
            raise FileNotFoundError(f"thieu nhan {gt}")
        out.append({"dataset": "sportsmot_" + r["role"], "clip_id": clip, "cluster": r["source_id"], "media": f"{base}/img1",
                    "media_type": "images", "gt": gt, "role": r["role"], "sport": r["sport"], "frames": int(r["frames"])})
    return out


def indoor_catalog(root):
    files = set(_walk(root))
    out = []
    for p in sorted(files):
        if p.startswith("videos/") and p.lower().endswith(VIDEO_EXT):
            stem = os.path.splitext(os.path.basename(p))[0]
            gt = f"ground_truth/MOT/{stem}.txt"
            m = re.search(r"_(S\d+)T\d+", stem)
            if gt not in files or not m:
                raise ValueError(f"Indoor: khong ghep duoc {p} (nhan {gt in files}, phien {bool(m)})")
            out.append({"dataset": "indoor", "clip_id": stem, "cluster": m.group(1), "media": p, "media_type": "video", "gt": gt,
                        "role": "main"})
    return out


def drone_catalog(root):
    files = set(_walk(root))
    out = []
    for p in sorted(files):
        if p.startswith("split_clips/") and p.lower().endswith(VIDEO_EXT):
            parts = p.split("/")
            folder, stem = parts[1], os.path.splitext(parts[-1])[0]
            m = re.match(r"^\d+_\d+_\d+_(\d+)_(\d+)$", stem)
            gt = f"ground_truth_MOT/{folder}/{m.group(1)}_{m.group(2)}_gt.txt" if m else f"ground_truth_MOT/{folder}/{stem}.txt"
            if gt not in files:
                raise ValueError(f"Drone: thieu nhan {gt} cho {p}")
            out.append({"dataset": "drone", "clip_id": f"{folder}/{stem}", "cluster": folder, "media": p, "media_type": "video",
                        "gt": gt, "role": "main"})
    return out


def outdoor_catalog(root):
    files = set(_walk(root))
    out = []
    for p in sorted(files):
        if "/" not in p and p.lower().endswith(VIDEO_EXT):
            stem = os.path.splitext(p)[0]
            gts = [g for g in (f"ground_truth_MOT/{stem}.txt", f"ground_truth_MOT/ground_truth_MOT/{stem}.txt") if g in files]
            if len(gts) != 1:
                raise ValueError(f"Outdoor: nhan cua {p} khong duy nhat/khong co: {gts}")
            out.append({"dataset": "outdoor", "clip_id": stem, "cluster": stem, "media": p, "media_type": "video", "gt": gts[0],
                        "role": "main"})
    return out


def build_catalog(raw_root, roles_csv, which=("sportsmot", "indoor", "drone", "outdoor")):
    cat = []
    if "sportsmot" in which:
        cat += sportsmot_catalog(os.path.join(raw_root, SPORTSMOT), roles_csv)
    if "indoor" in which:
        cat += indoor_catalog(os.path.join(raw_root, INDOOR))
    if "drone" in which:
        cat += drone_catalog(os.path.join(raw_root, DRONE))
    if "outdoor" in which:
        cat += outdoor_catalog(os.path.join(raw_root, OUTDOOR))
    ids = [(c["dataset"], c["clip_id"]) for c in cat]
    if len(ids) != len(set(ids)):
        raise ValueError("clip_id trung trong cung bo")
    return cat
