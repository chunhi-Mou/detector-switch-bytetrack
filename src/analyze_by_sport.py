"""Phan tich phu: tach tuong tac P x Q cua SportsMOT `main` theo mon the thao (bong ro, bong da, bong chuyen), tu cac rows_main_<A>__<B>.csv da co (khong phat lai).
Chay: python analyze_by_sport.py --rows-dir results/replay/finetuned --detectors yolo11l,rtdetrl,yolov8l,yolo26l,dfinel
      --roles roles_sportsmot.csv --deltas results/replay/finetuned/deltas.json --out-dir results/replay/finetuned [--n-boot 2000]
Vao: rows_main_*.csv (run_all_pairs.py), roles_sportsmot.csv (cot source_id va sport), deltas.json (bien tuong duong tinh tren `dev`). Ra: summary_by_sport.json va .md.

Quy tac giong phan tich chinh : bootstrap theo cum (video nguon) 2000 lan, hat giong 0, p hai phia, Holm tren cac cap trong TUNG mon, nhan tuong duong / khac / chua du bang chung
voi cung delta cua cap. DAY LA PHAN TICH PHU va mo ta: moi mon chi co vai cum (video nguon) nen khoang tin cay rat rong, khong dung de ket luan chinh.
"""
import argparse
import csv
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import analyze_contrasts as ac  # noqa: E402
import run_all_pairs as rap  # noqa: E402


def sport_of_source(roles_csv):
    with open(roles_csv, "r", encoding="utf-8-sig", newline="") as f:
        return {r["source_id"]: r["sport"] for r in csv.DictReader(f)}


def analyze_by_sport(rows_dir, detectors, roles_csv, deltas, n_boot=2000, suffix=""):
    sport = sport_of_source(roles_csv)
    table = {}
    for a, b in rap.pairs_of(detectors):
        rows = [r for r in rap.read_rows(os.path.join(rows_dir, f"rows_main_{a}__{b}{suffix}.csv")) if r["dataset"] == "sportsmot_main"]
        by = {}
        for r in rows:
            by.setdefault(sport[r["cluster"]], []).append(r)
        for s, sub in by.items():
            res = ac.analyze(sub, (a, b), n_boot=n_boot, seed=0)
            if res.get("n_events"):
                res["delta"] = deltas[f"{a}|{b}"]["delta"]
                res["decision"] = ac.equivalence(res["interaction"], res["ci"]["interaction"], res["delta"])
            table.setdefault(s, {})[f"{a}|{b}"] = res
    for s, per in table.items():
        keys = [k for k, v in per.items() if v.get("n_events")]
        for k, p in zip(keys, ac.holm([per[k]["p_two_sided"] for k in keys]) if keys else []):
            per[k]["p_holm"] = p
    return table


def to_markdown(table):
    lines = ["# Tuong tac P x Q theo mon the thao (SportsMOT main; phan tich phu, diem tho)", "",
             "Don vi: so lan doi danh tinh them tren 100 doi tuong tiep tuc xuat hien; KTC 95% bootstrap theo cum (video nguon); moi mon chi vai cum nen KTC rong.", ""]
    for s in sorted(table):
        lines += [f"## {s}", "", "| Cap | Diem chuyen | Cum | Tuong tac [KTC] | Nen AA / BB | delta | p Holm | Ket luan |", "|---|---|---|---|---|---|---|---|"]
        for k, r in table[s].items():
            k = k.replace("|", " / ")                   # dau | trong ten cap lam vo bang markdown
            if not r.get("n_events"):
                lines.append(f"| {k} | 0 | - | - | - | - | - | - |")
                continue
            lo, hi = r["ci"]["interaction"]
            lines.append(f"| {k} | {r['n_events']} | {r['n_clusters']} | {r['interaction']:.2f} [{lo:.2f}; {hi:.2f}] | {r['rate_AA']:.2f} / {r['rate_BB']:.2f} | "
                         f"{r['delta']:.2f} | {r['p_holm']:.3f} | {r['decision']} |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows-dir", required=True)
    ap.add_argument("--detectors", required=True)
    ap.add_argument("--roles", required=True)
    ap.add_argument("--deltas", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--suffix", default="", help="hau to cua tep rows (vi du _cal, _w0.5)")
    a = ap.parse_args(argv)
    detectors = [d for d in a.detectors.split(",") if d]
    with open(a.deltas, encoding="utf-8") as f:
        deltas = json.load(f)
    table = analyze_by_sport(a.rows_dir, detectors, a.roles, deltas, a.n_boot, a.suffix)
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, f"summary_by_sport{a.suffix}.json"), "w", encoding="utf-8") as f:
        json.dump({"detectors": detectors, "table": table}, f, ensure_ascii=False, indent=1)
    with open(os.path.join(a.out_dir, f"summary_by_sport{a.suffix}.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(to_markdown(table))
    return 0


if __name__ == "__main__":
    sys.exit(main())
