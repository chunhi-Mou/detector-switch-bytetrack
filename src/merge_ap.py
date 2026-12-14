"""Gop cac tep AP (eval_all_ap.py) thanh mot bang AP chung theo thu tu: finetune chinh, doi chung COCO goc, doi chung phu.
Chay: python merge_ap.py --inputs results/ap/ap_batch1.json results/ap/ap_dfinel.json ... --out-json ap_all.json --out-md ap_all.md
Vao: cac json {detector: {bo: {AP, AP50, AP75, n_gt, n_det, n_clips}}}. Ra: ap_all.json va bang markdown (AP 0,5:0,95 / AP50 moi bo). AP la so MO TA , khong dung de chon hay loai.
"""
import argparse
import json
import sys

ORDER = ["yolo11l", "rtdetrl", "yolov8l", "yolo26l", "dfinel", "yolo11l-zs", "rtdetrl-zs", "yolov8l-zs", "yolo26l-zs", "yolo26l-nonms"]
DATASETS = ["sportsmot_main", "sportsmot_dev", "indoor", "drone", "outdoor"]
GROUP = {"yolo26l-nonms": "doi chung phu (hau xu ly)"}


def merge(paths):
    out = {}
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for det, per in json.load(f).items():
                if det in out:
                    raise ValueError(f"detector {det} xuat hien o nhieu tep AP")
                out[det] = per
    return out


def to_markdown(res):
    names = sorted(res, key=lambda d: (ORDER.index(d) if d in ORDER else len(ORDER), d))
    head = "| detector | nhom | " + " | ".join(DATASETS) + " |"
    rows = [head, "|" + "---|" * (len(DATASETS) + 2)]
    for d in names:
        grp = GROUP.get(d, "doi chung COCO goc (khong finetune)" if d.endswith("-zs") else "finetune chinh")
        cells = [f"{res[d][s]['AP']:.3f} / {res[d][s]['AP50']:.3f}" if s in res[d] else "-" for s in DATASETS]
        rows.append(f"| {d} | {grp} | " + " | ".join(cells) + " |")
    return "AP (IoU 0,5:0,95) / AP50, kieu COCO mot lop, tinh lai tu detection da luu bang eval_det.py; gop moi bo thanh mot duong cong.\n\n" + "\n".join(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    a = ap.parse_args(argv)
    res = merge(a.inputs)
    with open(a.out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    with open(a.out_md, "w", encoding="utf-8", newline="\n") as f:
        f.write(to_markdown(res) + "\n")
    print(f"{len(res)} detector")
    return 0


if __name__ == "__main__":
    sys.exit(main())
