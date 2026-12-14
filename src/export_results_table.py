"""Gop cac tep summary_*.json (run_all_pairs.py, analyze_by_sport.py) thanh MOT bang CSV dang tidy (moi dong = mot phep so sanh) va bang markdown tom tat de xem nhanh.
Chay: python export_results_table.py --input chinh=results/replay/finetuned/summary_main.json --input doichung_coco=results/replay/zeroshot/summary_main.json
      [--input nhan=duong_dan ...] --out-csv tong-hop-ket-qua.csv --out-md tong-hop-ket-qua.md
Vao: summary json co dang {"table": {bo_du_lieu: {"A|B": ket_qua}}} (bo_du_lieu co the la sportsmot_main, indoor, drone, outdoor hoac ten mon the thao). Ra: CSV cac cot
analysis, dataset, pair, A, B, n_events, n_clusters, n_objects, interaction, ci_lo, ci_hi, contrast_A_to_B, contrast_B_to_A, additivity_gap, rate_AA, rate_AB, rate_BA, rate_BB,
delta, decision, p_two_sided, p_holm; va bang markdown moi phan tich mot bang (hang = cap, cot = bo; o = tuong tac [KTC] va nhan: = tuong duong, != khac, ? = chua du bang chung).
"""
import argparse
import csv
import json
import os
import sys

COLS = ["analysis", "dataset", "pair", "A", "B", "n_events", "n_clusters", "n_objects", "interaction", "ci_lo", "ci_hi", "contrast_A_to_B", "contrast_B_to_A",
        "additivity_gap", "rate_AA", "rate_AB", "rate_BA", "rate_BB", "delta", "decision", "p_two_sided", "p_holm"]
MARK = {"tuong duong": "=", "khac": "!=", "chua du bang chung": "?"}


def flatten(path, label):
    with open(path, encoding="utf-8") as f:
        table = json.load(f)["table"]
    rows = []
    for ds, per in table.items():
        for pair, r in per.items():
            if not r.get("n_events"):
                continue
            a, b = pair.split("|")
            lo, hi = r["ci"]["interaction"]
            rows.append({"analysis": label, "dataset": ds, "pair": pair, "A": a, "B": b, "n_events": r["n_events"], "n_clusters": r["n_clusters"],
                         "n_objects": r["n_objects"], "interaction": r["interaction"], "ci_lo": lo, "ci_hi": hi, "contrast_A_to_B": r["contrast_A_to_B"],
                         "contrast_B_to_A": r["contrast_B_to_A"], "additivity_gap": r["additivity_gap"], "rate_AA": r["rate_AA"], "rate_AB": r["rate_AB"],
                         "rate_BA": r["rate_BA"], "rate_BB": r["rate_BB"], "delta": r.get("delta"), "decision": r.get("decision"),
                         "p_two_sided": r["p_two_sided"], "p_holm": r.get("p_holm")})
    return rows


def pivot_markdown(rows, label):
    order = ("sportsmot_main", "indoor", "drone", "outdoor")
    datasets = sorted({r["dataset"] for r in rows}, key=lambda d: (order.index(d) if d in order else len(order), d))
    pairs = sorted({r["pair"] for r in rows})
    by = {(r["pair"], r["dataset"]): r for r in rows}
    out = [f"### {label}", "", "| Cap | " + " | ".join(datasets) + " |", "|---|" + "---|" * len(datasets)]
    for p in pairs:
        cells = []
        for d in datasets:
            r = by.get((p, d))
            cells.append("-" if r is None else f"{r['interaction']:.2f} [{r['ci_lo']:.2f}; {r['ci_hi']:.2f}] {MARK.get(r['decision'], '')}")
        out.append(f"| {p.replace('|', ' / ')} | " + " | ".join(cells) + " |")        # dau | trong ten cap lam vo bang markdown
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", action="append", required=True, help="nhan=duong_dan_summary.json (lap lai nhieu lan)")
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--out-md")
    a = ap.parse_args(argv)
    rows, blocks = [], []
    for item in a.input:
        label, _, path = item.partition("=")
        if not path or not os.path.isfile(path):
            print(f"khong thay {path!r} cho nhan {label!r}", file=sys.stderr)
            return 2
        part = flatten(path, label)
        rows += part
        blocks.append(pivot_markdown(part, label))
    with open(a.out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    if a.out_md:
        head = ("# Tong hop tuong tac P x Q (so lan doi danh tinh them tren 100 doi tuong tiep tuc xuat hien)\n\n"
                "O = tuong tac [khoang tin cay 95% bootstrap theo cum] va nhan: `=` tuong duong (KTC nam trong [-delta, +delta]), `!=` khac (KTC khong chua 0), `?` chua du bang chung.\n\n")
        with open(a.out_md, "w", encoding="utf-8", newline="\n") as f:
            f.write(head + "\n\n".join(blocks) + "\n")
    print(f"{len(rows)} dong, {len(blocks)} phan tich")
    return 0


if __name__ == "__main__":
    sys.exit(main())
