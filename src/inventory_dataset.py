"""Kiem ke mot thu muc du lieu: liet ke tung tep (duong dan, kich thuoc, SHA-256) va dem clip kieu MOT.
Chay: python inventory_dataset.py --root <thu muc du lieu> --out <thu muc ket qua> [--workers 4] [--no-hash]
Vao: --root (chi doc, khong sua gi). Ra: manifest.tsv, manifest.tsv.sha256, summary.json trong --out; in tom tat gon.

Quy tac du lieu: chi kiem ke va sap xep lai de dung, khong bien doi noi dung.
Tep rac macOS `._*` van duoc ghi vao manifest (cot junk=1) de manifest phan anh dung cay thu muc; khi dem clip
va khung thi bo qua chung.
"""
import argparse
import collections
import concurrent.futures as cf
import configparser
import datetime
import hashlib
import json
import os
import re
import sys

VERSION = "inventory_dataset.py v1"
CHUNK = 1 << 20
IMG_EXT = {".jpg", ".jpeg", ".png"}
SOURCE_RE = re.compile(r"^(?P<src>.+)_c\d+$")
FRAME_RE = re.compile(r"^(?P<clip>.+)/img1/(?P<name>[^/]+)$")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(CHUNK)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def list_files(root: str) -> list:
    """Tra ve [(duong dan tuong doi dang posix, duong dan day du)] theo thu tu co dinh."""
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for fn in sorted(filenames):
            full = os.path.join(dirpath, fn)
            out.append((os.path.relpath(full, root).replace(os.sep, "/"), full))
    out.sort(key=lambda t: t[0])
    return out


def build_entries(root: str, do_hash: bool, workers: int) -> list:
    files = list_files(root)
    sizes = [os.path.getsize(full) for _, full in files]
    if do_hash:
        with cf.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            digests = []
            for i, d in enumerate(ex.map(lambda t: sha256_file(t[1]), files), 1):
                digests.append(d)
                if i % 20000 == 0:
                    print(f"  da bam {i}/{len(files)} tep", file=sys.stderr, flush=True)
    else:
        digests = ["-"] * len(files)
    entries = []
    for (rel, _), size, dig in zip(files, sizes, digests):
        entries.append({"path": rel, "size": size, "sha256": dig, "junk": int(os.path.basename(rel).startswith("._"))})
    return entries


def read_seqinfo(path: str) -> dict:
    cp = configparser.ConfigParser(interpolation=None)
    cp.read(path, encoding="utf-8")
    if not cp.has_section("Sequence"):
        return {}
    sec = cp["Sequence"]
    out = {}
    for key, name in (("framerate", "frame_rate"), ("seqlength", "seq_length"), ("imwidth", "width"), ("imheight", "height")):
        if key in sec:
            try:
                out[name] = float(sec[key]) if name == "frame_rate" else int(sec[key])
            except ValueError:
                out[name] = None
    return out


def find_clips(entries: list, root: str) -> list:
    frames = collections.Counter()
    has_gt, has_seq = set(), set()
    for e in entries:
        if e["junk"]:
            continue
        p = e["path"]
        m = FRAME_RE.match(p)
        if m and os.path.splitext(m.group("name"))[1].lower() in IMG_EXT:
            frames[m.group("clip")] += 1
        elif p.endswith("/gt/gt.txt"):
            has_gt.add(p[: -len("/gt/gt.txt")])
        elif p.endswith("/seqinfo.ini"):
            has_seq.add(p[: -len("/seqinfo.ini")])
    clips = []
    for clip in sorted(frames):
        name = clip.rsplit("/", 1)[-1]
        sm = SOURCE_RE.match(name)
        row = {
            "path": clip,
            "split": clip.split("/", 1)[0],
            "name": name,
            "source_id": sm.group("src") if sm else name,
            "frames": frames[clip],
            "has_gt": clip in has_gt,
            "has_seqinfo": clip in has_seq,
        }
        if clip in has_seq:
            row.update(read_seqinfo(os.path.join(root, *clip.split("/"), "seqinfo.ini")))
        clips.append(row)
    return clips


def build_summary(entries: list, clips: list, root: str, do_hash: bool) -> dict:
    by_top = collections.defaultdict(lambda: {"files": 0, "bytes": 0})
    by_ext = collections.defaultdict(lambda: {"files": 0, "bytes": 0})
    junk = [e["path"] for e in entries if e["junk"]]
    for e in entries:
        top = e["path"].split("/", 1)[0] if "/" in e["path"] else "(goc)"
        by_top[top]["files"] += 1
        by_top[top]["bytes"] += e["size"]
        if not e["junk"]:
            ext = os.path.splitext(e["path"])[1].lower() or "(khong co)"
            by_ext[ext]["files"] += 1
            by_ext[ext]["bytes"] += e["size"]
    by_split = {}
    for c in clips:
        s = by_split.setdefault(c["split"], {"clips": 0, "frames": 0, "missing_gt": 0, "missing_seqinfo": 0, "_sources": set()})
        s["clips"] += 1
        s["frames"] += c["frames"]
        s["missing_gt"] += 0 if c["has_gt"] else 1
        s["missing_seqinfo"] += 0 if c["has_seqinfo"] else 1
        s["_sources"].add(c["source_id"])
    for s in by_split.values():
        s["source_videos"] = len(s.pop("_sources"))
    mismatch = [c["name"] for c in clips if c.get("seq_length") is not None and c["seq_length"] != c["frames"]]
    return {
        "tool": VERSION,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "root": root,
        "hashed": do_hash,
        "files_total": len(entries),
        "bytes_total": sum(e["size"] for e in entries),
        "junk_files": len(junk),
        "junk_examples": junk[:3],
        "by_top_level": dict(sorted(by_top.items())),
        "by_extension": dict(sorted(by_ext.items())),
        "mot_clips": {
            "count": len(clips),
            "by_split": dict(sorted(by_split.items())),
            "frame_rates": sorted({c["frame_rate"] for c in clips if c.get("frame_rate") is not None}),
            "resolutions": sorted({f"{c['width']}x{c['height']}" for c in clips if c.get("width")}),
            "seq_length_mismatch": mismatch[:20],
        },
        "clips": clips,
    }


def write_outputs(entries: list, summary: dict, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    mpath = os.path.join(out_dir, "manifest.tsv")
    with open(mpath, "w", encoding="utf-8", newline="\n") as f:
        f.write("path\tsize\tsha256\tjunk\n")
        for e in entries:
            f.write(f"{e['path']}\t{e['size']}\t{e['sha256']}\t{e['junk']}\n")
    mhash = sha256_file(mpath)
    with open(mpath + ".sha256", "w", encoding="utf-8", newline="\n") as f:
        f.write(f"{mhash}  manifest.tsv\n")
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    return mhash


def print_short(summary: dict, mhash: str) -> None:
    gb = summary["bytes_total"] / 1e9
    print(f"{summary['files_total']} tep, {gb:.3f} GB, tep rac ._*: {summary['junk_files']}, hash={summary['hashed']}")
    for top, v in summary["by_top_level"].items():
        print(f"  {top}: {v['files']} tep, {v['bytes'] / 1e9:.3f} GB")
    mc = summary["mot_clips"]
    print(f"clip kieu MOT: {mc['count']}; fps={mc['frame_rates']}; do phan giai={mc['resolutions']}")
    for split, v in mc["by_split"].items():
        print(f"  {split}: {v['clips']} clip, {v['source_videos']} video nguon, {v['frames']} khung, "
              f"thieu gt: {v['missing_gt']}, thieu seqinfo: {v['missing_seqinfo']}")
    if mc["seq_length_mismatch"]:
        print(f"  seqLength khac so khung: {mc['seq_length_mismatch'][:5]} ...")
    print(f"SHA-256 cua manifest.tsv: {mhash}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-hash", action="store_true")
    a = ap.parse_args(argv)
    root = os.path.abspath(a.root)
    if not os.path.isdir(root):
        print(f"khong thay thu muc {root}", file=sys.stderr)
        return 2
    entries = build_entries(root, not a.no_hash, a.workers)
    clips = find_clips(entries, root)
    summary = build_summary(entries, clips, root, not a.no_hash)
    mhash = write_outputs(entries, summary, os.path.abspath(a.out))
    print_short(summary, mhash)
    return 0


if __name__ == "__main__":
    sys.exit(main())
