"""Ve duong cong huan luyen cua cac lan finetune chinh thuc (mAP50-95 theo epoch) va bang chung lan RT-DETR-L hong (lr0 2e-3, NaN) so voi lan chay lai (lr0 1e-4).
Chay: python plot_training_curves.py --root results/finetune/final --out-dir results/finetune
Vao: <root>/<ten>.<profile>/results.csv (Ultralytics) hoac info.json (D-FINE, muc per_epoch); tuy chon <root>/rtdetrl.<profile>__attempt1/results.csv.
Ra: training_curves.png (mAP50-95 theo doi theo epoch cua 5 detector) va rtdetrl_attempts.png. LUU Y: Ultralytics theo doi tren `main` stride 10 (2 713 anh) con D-FINE theo doi tren `dev`
(tap chon checkpoint cua D-FINE); hai tap khac nhau nen KHONG so sanh truc tiep do cao giua hai ho, chi xem xu huong hoi tu.
"""
import argparse
import csv
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def read_ultra(path):
    with open(path, encoding="utf-8", newline="") as f:
        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
    ep = [int(float(r["epoch"])) for r in rows]
    m = []
    for r in rows:
        try:
            v = float(r["metrics/mAP50-95(B)"])
        except ValueError:
            v = float("nan")
        m.append(v)
    return ep, m


def read_dfine(path):
    with open(path, encoding="utf-8") as f:
        info = json.load(f)
    pe = info.get("per_epoch") or []
    return [int(r["epoch"]) + 1 for r in pe], [float(r["ap50_95"]) if r.get("ap50_95") is not None else float("nan") for r in pe]


def find_runs(root):
    runs = {}
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d)
        if not os.path.isdir(p) or "__attempt" in d:
            continue
        name = d.rpartition(".")[0]
        if os.path.isfile(os.path.join(p, "results.csv")):
            runs[name] = read_ultra(os.path.join(p, "results.csv"))
        elif os.path.isfile(os.path.join(p, "info.json")):
            e, m = read_dfine(os.path.join(p, "info.json"))
            if e:
                runs[name] = (e, m)
    return runs


def plot_main(runs, out):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, (e, m) in sorted(runs.items()):
        ax.plot(e, m, marker="o", ms=2.5, lw=1.4, label=name + (" (val=dev)" if name == "dfinel" else ""))
    ax.set_xlabel("epoch")
    ax.set_ylabel("mAP50-95 theo doi (do chinh framework)")
    ax.set_title("Duong cong finetune, 30 epoch\n(Ultralytics: val = main stride 10; D-FINE: val = dev)", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_attempts(root, out):
    first = next((d for d in sorted(os.listdir(root)) if d.startswith("rtdetrl.") and d.endswith("__attempt1")), None)
    second = next((d for d in sorted(os.listdir(root)) if d.startswith("rtdetrl.") and "__attempt" not in d), None)
    if not first or not second:
        return False
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for d, lab in ((first, "lan 1: lr0 2e-3 (loss NaN, loai)"), (second, "lan 2: lr0 1e-4 (dung)")):
        e, m = read_ultra(os.path.join(root, d, "results.csv"))
        ax.plot(e, m, marker="o", ms=2.5, lw=1.4, label=lab)
    ax.set_xlabel("epoch")
    ax.set_ylabel("mAP50-95 theo doi (Ultralytics, val main stride 10)")
    ax.set_title("RT-DETR-L: hai lan finetune")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    runs = find_runs(a.root)
    if not runs:
        print("khong thay lan chay nao", file=sys.stderr)
        return 1
    os.makedirs(a.out_dir, exist_ok=True)
    plot_main(runs, os.path.join(a.out_dir, "training_curves.png"))
    ok = plot_attempts(a.root, os.path.join(a.out_dir, "rtdetrl_attempts.png"))
    print(f"{len(runs)} detector; hinh lan RT-DETR-L: {'co' if ok else 'khong (thieu lan hong)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
