"""Lap danh muc clip (clip_catalog) tu cac bo da tai len Volume detswitch-data va bo sung so lieu cua gt; ghi catalog.json va /meta/catalog.json.
Chay: MODAL_PROFILE=<profile> modal run modal_catalog.py
Vao: Volume (/raw/<bo>, /meta/roles_sportsmot.csv). Ra: catalog.json (cuc bo va tren Volume). Chi doc du lieu; CPU, vai xu.

Moi dong catalog: dataset, clip_id, cluster, media, media_type, gt, role, (sport, frames voi SportsMOT) va fps (SportsMOT doc tu seqinfo.ini),
gt_rows, gt_max_frame, gt_delimiter (phay hoac khoang trang), gt_ids (so id).
"""
import configparser
import json
import os
import pathlib
import sys

import modal

HERE = pathlib.Path(__file__).resolve().parent
VOLUME_NAME = "detswitch-data"
app = modal.App("detswitch-catalog")
vol = modal.Volume.from_name(VOLUME_NAME)
image = modal.Image.debian_slim(python_version="3.11").add_local_file(str(HERE / "clip_catalog.py"), "/app/clip_catalog.py")

DIRS = {"sportsmot_main": "sportsmot-raw", "sportsmot_dev": "sportsmot-raw", "indoor": "trackid3x3-indoor-raw",
        "drone": "trackid3x3-drone-raw", "outdoor": "trackid3x3-outdoor-raw"}


def gt_stats(path):
    rows, maxf, ids, delim = 0, 0, set(), None
    with open(path, "r", encoding="utf-8-sig") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            if delim is None:
                delim = "," if "," in ln else " "
            parts = ln.split(",") if delim == "," else ln.split()
            rows += 1
            maxf = max(maxf, int(float(parts[0])))
            ids.add(int(float(parts[1])))
    return {"gt_rows": rows, "gt_max_frame": maxf, "gt_ids": len(ids), "gt_delimiter": "phay" if delim == "," else "khoang trang"}


@app.function(image=image, cpu=2, memory=4096, volumes={"/data": vol}, timeout=1800)
def build() -> list:
    sys.path.insert(0, "/app")
    import clip_catalog
    cat = clip_catalog.build_catalog("/data/raw", "/data/meta/roles_sportsmot.csv")
    for c in cat:
        base = os.path.join("/data/raw", DIRS[c["dataset"]])
        c.update(gt_stats(os.path.join(base, *c["gt"].split("/"))))
        if c["media_type"] == "images":
            cp = configparser.ConfigParser(interpolation=None)
            cp.read(os.path.join(base, *c["media"].split("/")[:-1], "seqinfo.ini"), encoding="utf-8")
            c["fps"] = float(cp["Sequence"]["frameRate"])
    cat.sort(key=lambda c: (c["dataset"], c["clip_id"]))
    pathlib.Path("/data/meta/catalog.json").write_text(json.dumps(cat, ensure_ascii=False, indent=1), encoding="utf-8")
    vol.commit()
    return cat


@app.local_entrypoint()
def main():
    cat = build.remote()
    out = pathlib.Path("catalog.json")
    out.write_text(json.dumps(cat, ensure_ascii=False, indent=1), encoding="utf-8")
    by = {}
    for c in cat:
        d = by.setdefault(c["dataset"], {"clips": 0, "clusters": set(), "gt_rows": 0})
        d["clips"] += 1
        d["clusters"].add(c["cluster"])
        d["gt_rows"] += c["gt_rows"]
    for k, v in sorted(by.items()):
        print(f"{k}: {v['clips']} clip, {len(v['clusters'])} cum, {v['gt_rows']} dong gt")
    print("da ghi", out)
