"""Phan chieu nhan gt cua cac clip trong catalog.json tu Volume Modal ve may cuc bo (de phat lai va phan tich bang CPU cuc bo).
Chay: python fetch_local_gt.py --catalog catalog.json --dest local/raw --profile <profile> [--workers 6]
Vao: catalog.json, Volume detswitch-data (chi doc). Ra: <dest>/<thu muc bo>/<duong dan gt> cho moi clip; bo qua tep da co dung kich thuoc.
Khong sua nhan; chi chep nguyen ban. Tep rat nho (vai trieu byte), khong phai du lieu anh.
"""
import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys

DATASET_DIR = {"sportsmot_main": "sportsmot-raw", "sportsmot_dev": "sportsmot-raw", "indoor": "trackid3x3-indoor-raw",
               "drone": "trackid3x3-drone-raw", "outdoor": "trackid3x3-outdoor-raw"}
VOLUME = "detswitch-data"


def local_path(dest, c):
    return os.path.join(dest, DATASET_DIR[c["dataset"]], *c["gt"].split("/"))


def fetch_one(args):
    c, dest, profile = args
    lp = local_path(dest, c)
    if os.path.isfile(lp) and os.path.getsize(lp) > 0:
        return "skip"
    os.makedirs(os.path.dirname(lp), exist_ok=True)
    remote = "/raw/" + DATASET_DIR[c["dataset"]] + "/" + c["gt"]
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "modal", "volume", "get", VOLUME, remote, lp, "--profile", profile],
                       capture_output=True, text=True)
    if r.returncode != 0 or not os.path.isfile(lp):
        return f"loi {c['dataset']}/{c['clip_id']}: {(r.stdout + r.stderr)[-200:]}"
    return "ok"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    with open(a.catalog, "r", encoding="utf-8") as f:
        cat = json.load(f)
    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(fetch_one, [(c, a.dest, a.profile) for c in cat]))
    ok, skip = res.count("ok"), res.count("skip")
    errs = [r for r in res if r.startswith("loi")]
    print(f"{len(cat)} clip: tai moi {ok}, da co {skip}, loi {len(errs)}")
    for e in errs[:5]:
        print(e)
    return 0 if not errs else 1


if __name__ == "__main__":
    sys.exit(main())
