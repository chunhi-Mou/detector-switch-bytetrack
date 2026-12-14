"""Chia video nguon cua SportsMOT thanh vai tro: ft_train va dev (thi diem + hieu chinh diem) lay tu train; main = val.
Chay: python make_roles.py --summary <summary.json> --splits-dir <thu muc co train.txt, val.txt, basketball.txt, ...> --out roles_sportsmot.csv
Vao: summary.json do inventory_dataset.py tao; cac tep danh sach clip cua SportsMOT (splits_txt). Ra: CSV moi dong mot clip.

Quy tac:
- Don vi chia la VIDEO NGUON (cac clip cung video khong bao gio o hai vai tro khac nhau).
- Moi mon the thao co dung mot video nguon `dev`: trong cac video train cua mon do co so khung tu DEV_MIN den DEV_MAX,
  chon video co SHA-256 cua "SEED|source_id" nho nhat. Khong nguon nao du dieu kien thi bao loi, khong tu noi quy tac.
- Cac video train con lai la `ft_train`. Moi clip val la `main`; main khong bao gio dung de train, chon epoch hay hieu chinh.
"""
import argparse
import collections
import csv
import hashlib
import json
import os
import sys

SEED = "detswitch-roles-v1"
DEV_MIN, DEV_MAX = 1000, 3000
SPORTS = ("basketball", "football", "volleyball")


def read_list(splits_dir: str, name: str) -> list:
    path = os.path.join(splits_dir, name + ".txt")
    with open(path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def assign(clips: list, sport_of: dict, train_list: list, val_list: list) -> list:
    """clips: danh sach dict co split, name, source_id, frames. Tra ve danh sach dong CSV da gan vai tro."""
    by_split = {sp: [c for c in clips if c["split"] == sp] for sp in ("train", "val")}
    if {c["name"] for c in by_split["train"]} != set(train_list) or {c["name"] for c in by_split["val"]} != set(val_list):
        raise ValueError("danh sach clip khong khop clip co that")
    src_sport = collections.defaultdict(set)
    src_frames = collections.Counter()
    for c in by_split["train"]:
        src_sport[c["source_id"]].add(sport_of[c["name"]])
        src_frames[c["source_id"]] += c["frames"]
    if any(len(v) != 1 for v in src_sport.values()):
        raise ValueError("mot video nguon co nhieu mon the thao")
    val_sources = {c["source_id"] for c in by_split["val"]}
    if val_sources & set(src_sport):
        raise ValueError("video nguon xuat hien o ca train va val")
    dev = {}
    for sp in SPORTS:
        eligible = [s for s, v in src_sport.items() if next(iter(v)) == sp and DEV_MIN <= src_frames[s] <= DEV_MAX]
        if not eligible:
            raise ValueError(f"khong co video nguon du dieu kien dev cho mon {sp}")
        dev[sp] = min(eligible, key=lambda s: hashlib.sha256(f"{SEED}|{s}".encode("utf-8")).hexdigest())
    dev_ids = set(dev.values())
    rows = []
    for c in sorted(clips, key=lambda c: (c["split"], c["source_id"], c["name"])):
        if c["split"] == "val":
            role = "main"
        else:
            role = "dev" if c["source_id"] in dev_ids else "ft_train"
        rows.append({"split": c["split"], "source_id": c["source_id"], "clip": c["name"],
                     "sport": sport_of[c["name"]], "frames": c["frames"], "role": role})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--summary", required=True)
    ap.add_argument("--splits-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    with open(a.summary, "r", encoding="utf-8") as f:
        clips = json.load(f)["clips"]
    sport_of = {c: sp for sp in SPORTS for c in read_list(a.splits_dir, sp)}
    rows = assign(clips, sport_of, read_list(a.splits_dir, "train"), read_list(a.splits_dir, "val"))
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "source_id", "clip", "sport", "frames", "role"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    agg = collections.defaultdict(lambda: [set(), 0, 0])
    for r in rows:
        k = r["role"]
        agg[k][0].add(r["source_id"]); agg[k][1] += 1; agg[k][2] += r["frames"]
    for k in ("ft_train", "dev", "main"):
        s, n, fr = agg[k]
        print(f"{k}: {len(s)} video nguon, {n} clip, {fr} khung")
    print("dev:", sorted({r['source_id'] for r in rows if r['role'] == 'dev'}))
    with open(a.out, "rb") as f:
        print("SHA-256 cua CSV:", hashlib.sha256(f.read()).hexdigest())
    return 0


if __name__ == "__main__":
    sys.exit(main())
