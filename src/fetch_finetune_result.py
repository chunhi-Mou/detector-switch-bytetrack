"""Chep trong so da finetune tu Volume Modal ve may cuc bo, kiem SHA-256 voi info.json, ghi MANIFEST.json; tuy chon dua ban da kiem len /weights/ cua Volume de suy luan.
Chay: python fetch_finetune_result.py --profile <profile> --name yolo11l [--kind final] [--put-to-volume] [--pull-info]
Vao: results/finetune/<kind>/<name>.<profile>/info.json (modal_finetune*.py ghi khi xong) va Volume detswitch-data (/results/<kind>/<name>/...).
Ra: weights/<name>/<tep trong so> (D-FINE them sportsmot_l.yml) va MANIFEST.json (profile, duong dan Volume, sha256, so byte, da kiem); voi --put-to-volume them
/weights/<name>_ft.pt|.pth|.yml va /weights/<name>_ft.manifest.json tren Volume cua cung tai khoan (sao chep PHIA MAY CHU tu /results/..., khong tai len tu may local).
Ma thoat: 0 = SHA khop moi tep; 1 = lan chay chua xong hoac loi, lech SHA, thieu tep; 2 = tep dich da co nhung khac noi dung (khong ghi de); 3 = loi khi dua len Volume; 4 = lan chay khong tren dung `NVIDIA A10`.

Ghi chu: tai ve thu muc tam `.incoming/` roi moi chuyen vao cho chinh khi da kiem, nen khong bao gio de lai ban chua kiem o vi tri chinh thuc. Lan chay ghi `gpu` khac `NVIDIA A10`
(hoac `gpu_torch` neu co) bi tu choi truoc khi tai (luat mot loai GPU). Tep trong so khong dua len git (xem .gitignore: weights/).
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys

VOLUME = "detswitch-data"
GPU_OK = "NVIDIA A10"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def plan(info, kind, name):
    """Danh sach tep can chep: moi tep co role, remote (duong dan tren Volume), local_name, sha256 va bytes mong doi (neu info.json co), volume_name (ten dich trong /weights/)."""
    base = info.get("volume_path") or f"/results/{kind}/{name}"
    if info.get("last_pt"):
        lp = info["last_pt"]
        return [{"role": "weights", "remote": f"{base}/weights/last.pt", "local_name": "last.pt",
                 "sha256": lp.get("sha256"), "bytes": lp.get("bytes"), "volume_name": f"{name}_ft.pt"}]
    if info.get("final_checkpoint"):
        ck = info["final_checkpoint"]
        ext = os.path.splitext(ck["file"])[1]
        return [{"role": "weights", "remote": f"{base}/out/{ck['file']}", "local_name": ck["file"],   # modal_finetune_dfine chep thu muc dau ra vao <run>/out/
                 "sha256": ck.get("sha256"), "bytes": ck.get("bytes"), "volume_name": f"{name}_ft{ext}"},
                {"role": "config", "remote": f"{base}/sportsmot_l.yml", "local_name": "sportsmot_l.yml",
                 "sha256": None, "bytes": None, "volume_name": f"{name}_ft.yml"}]
    raise ValueError("info.json khong co last_pt hoac final_checkpoint: lan chay chua xong hoac hong")


def run_modal(args, profile):
    env = dict(os.environ, MODAL_PROFILE=profile)
    return subprocess.run([sys.executable, "-W", "ignore", "-m", "modal", *args], env=env, capture_output=True,
                          text=True, encoding="utf-8", errors="replace")


def download(remote, incoming_dir, profile, runner):
    """Tai mot tep tu Volume vao thu muc tam, tra ve duong dan tep da tai (tim theo ten, vi CLI co the long them thu muc)."""
    os.makedirs(incoming_dir, exist_ok=True)
    p = runner(["volume", "get", VOLUME, remote, incoming_dir, "--force"], profile)
    if p.returncode != 0:
        raise RuntimeError(f"modal volume get {remote} that bai (ma {p.returncode}): {(p.stderr or p.stdout or '')[-400:]}")
    base = os.path.basename(remote)
    found = [os.path.join(d, base) for d, _, fs in os.walk(incoming_dir) if base in fs]
    if len(found) != 1:
        raise RuntimeError(f"sau khi tai {remote}, thay {len(found)} tep ten {base} trong {incoming_dir} (can dung 1)")
    return found[0]


def volume_listing(path, profile, runner):
    """{ten tep tuong doi (vd 'weights/x.pt'): kich thuoc} cua mot thu muc tren Volume; {} neu thu muc chua co."""
    p = runner(["volume", "ls", VOLUME, path, "--json"], profile)
    if p.returncode != 0:
        return {}
    try:
        return {e["filename"].lstrip("/"): e.get("size") for e in json.loads(p.stdout) if e.get("type") == "file"}
    except (ValueError, KeyError, TypeError):
        return {}


def copy_to_volume(a, files, manifest, mpath, runner):
    """Dua trong so da kiem len /weights/ cua Volume bang SAO CHEP PHIA MAY CHU (`volume cp` tu /results/...), khong tai len tu may local: duong len cua may local
    cham va de treo. Tep nguon tren Volume chinh la tep da duoc kiem SHA-256 o buoc truoc; luc suy luan
    `weights_info.sha256` trong summary.json phai bang sha256 trong MANIFEST. Khong ghi de: tep dich da co thi chi chap nhan neu cung kich thuoc. Tra ve 0 hoac 3."""
    out, rc = [], 0
    have = volume_listing("/weights", a.profile, runner)
    name = a.name
    mtarget = f"/weights/{name}_ft.manifest.json"
    if mtarget.lstrip("/") not in have:
        p = runner(["volume", "put", VOLUME, mpath, mtarget], a.profile)           # nho; tao luon thu muc /weights, luu nguon goc len Volume
        out.append({"target": mtarget, "ok": p.returncode == 0, "how": "put", "detail": "" if p.returncode == 0 else (p.stderr or p.stdout or "")[-300:]})
        rc = 3 if p.returncode != 0 else rc
    for f, rec in zip(files, manifest["files"]):
        target = f"/weights/{f['volume_name']}"
        key, size = target.lstrip("/"), rec["bytes"]
        if key in have:
            ok = have[key] == size
            out.append({"target": target, "ok": ok, "how": "da_co", "detail": "" if ok else f"dich da co nhung kich thuoc {have[key]} khac {size}; khong ghi de"})
        else:
            p = runner(["volume", "cp", VOLUME, f["remote"], target], a.profile)
            after = volume_listing("/weights", a.profile, runner) if p.returncode == 0 else {}
            ok = p.returncode == 0 and after.get(key) == size
            out.append({"target": target, "ok": ok, "how": "cp", "detail": "" if ok else f"cp ma {p.returncode}: {(p.stderr or p.stdout or '')[-200:]} | kich thuoc tren Volume {after.get(key)} khac {size}"})
        if not out[-1]["ok"]:
            print(f"dua len {target} that bai: {out[-1]['detail']}")
            rc = 3
    manifest["copy_to_volume"] = out
    return rc


PULL_FILES = ["info.json", "results.csv", "args.yaml", "gpu_util.csv", "sportsmot_l.yml", "train.log", "eval_main.log"]


def pull_info(a, rdir, runner):
    """Keo ban tom tat cua lan chay tu Volume ve thu muc ket qua cuc bo khi client da thoat truoc khi ghi (app detach van chay xong).
    Tep goc info.json tren Volume duoc giu o info.volume.json; info.json cuc bo them `volume_path` (Volume khong luu truong nay cho Ultralytics) va `pulled_from_volume`.
    Tra ve so tep keo duoc; khong co info.json tren Volume thi tra ve 0."""
    base = f"/results/{a.kind}/{a.name}"
    os.makedirs(rdir, exist_ok=True)
    inc = os.path.join(rdir, ".incoming")
    got = 0
    for fn in PULL_FILES:
        try:
            tmp = download(f"{base}/{fn}", inc, a.profile, runner)
        except RuntimeError:
            continue                                                                # tep nay khong co (vi du sportsmot_l.yml cua Ultralytics)
        if fn == "info.json":
            shutil.copy2(tmp, os.path.join(rdir, "info.volume.json"))
            with open(tmp, encoding="utf-8") as fh:
                info = json.load(fh)
            info.setdefault("volume_path", base)
            info["pulled_from_volume"] = True
            with open(os.path.join(rdir, "info.json"), "w", encoding="utf-8") as fh:
                json.dump(info, fh, ensure_ascii=False, indent=1)
            os.remove(tmp)
        else:
            shutil.move(tmp, os.path.join(rdir, fn))
        got += 1
    if os.path.isdir(inc) and not os.listdir(inc):
        os.rmdir(inc)
    return got if os.path.exists(os.path.join(rdir, "info.json")) else 0


def same_text(a, b):
    """So hai tep van ban khong phan biet CRLF/LF (tep cau hinh ghi tren Windows bi doi ky tu xuong dong)."""
    with open(a, "rb") as fa, open(b, "rb") as fb:
        return fa.read().replace(b"\r\n", b"\n") == fb.read().replace(b"\r\n", b"\n")


def main(argv=None, runner=run_modal):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--profile", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--kind", default="final")
    ap.add_argument("--results-root", default="results/finetune")
    ap.add_argument("--weights-root", default="weights")
    ap.add_argument("--put-to-volume", action="store_true")
    ap.add_argument("--pull-info", action="store_true", help="neu info.json cuc bo chua co (client chet), keo ban tom tat tu Volume")
    a = ap.parse_args(argv)

    rdir = os.path.join(a.results_root, a.kind, f"{a.name}.{a.profile}")
    ipath = os.path.join(rdir, "info.json")
    if not os.path.exists(ipath) and a.pull_info:
        n = pull_info(a, rdir, runner)
        print(f"keo {n} tep tom tat tu Volume ve {rdir}")
    if not os.path.exists(ipath):
        print(f"khong thay {ipath}: lan chay chua xong hoac chua duoc modal_finetune ghi ve may")
        return 1
    with open(ipath, encoding="utf-8") as f:
        info = json.load(f)
    if info.get("status") != "ok":
        print(f"lan chay {a.name} co status={info.get('status')!r}, khong chep trong so")
        return 1
    gpus = [info.get("gpu"), info.get("gpu_torch")]
    if info.get("gpu") != GPU_OK or any(g not in (None, GPU_OK) for g in gpus):
        print(f"LOI: lan chay {a.name} ghi GPU {gpus}, khong phai {GPU_OK!r}; loai lan chay nay va chay lai tu dau")
        return 4
    try:
        files = plan(info, a.kind, a.name)
    except ValueError as e:
        print(e)
        return 1

    wdir = os.path.join(a.weights_root, a.name)
    inc = os.path.join(wdir, ".incoming")
    os.makedirs(wdir, exist_ok=True)
    manifest = {"name": a.name, "profile": a.profile, "kind": a.kind, "volume": VOLUME, "info_path": ipath.replace("\\", "/"),
                "gpu": info.get("gpu"), "gpu_torch": info.get("gpu_torch"), "volume_path": info.get("volume_path"),
                "fetched_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "files": []}
    rc = 0
    for f in files:
        final = os.path.join(wdir, f["local_name"])
        rec = {"role": f["role"], "remote": f["remote"], "local": final.replace("\\", "/"), "expected_sha256": f["sha256"],
               "expected_bytes": f["bytes"]}
        try:
            if os.path.exists(final) and f["sha256"] and sha256_file(final) == f["sha256"]:
                rec["source"] = "da_co_va_khop"                 # chay lai: khong tai lai
                got = final
            else:
                got = download(f["remote"], inc, a.profile, runner)
                rec["source"] = "tai_moi"
                if os.path.exists(final) and not (same_text(got, final) if f["role"] == "config" else sha256_file(got) == sha256_file(final)):
                    print(f"tep dich {final} da co nhung khac noi dung tep tren Volume: khong ghi de, xem {got}")
                    rec["verified"] = False
                    rec["error"] = "dich_da_co_khac_noi_dung"
                    manifest["files"].append(rec)
                    rc = max(rc, 2)
                    continue
            sha = sha256_file(got)
            size = os.path.getsize(got)
            rec.update(sha256=sha, bytes=size)
            if f["sha256"] is not None:
                ok = sha == f["sha256"] and (f["bytes"] is None or size == f["bytes"])
                rec["verified"], rec["verified_how"] = ok, "sha256+bytes khop info.json" if ok else "LECH so voi info.json"
            else:
                rec["verified"], rec["verified_how"] = None, "info.json khong luu sha256 cho tep nay; chi ghi sha256 tep da tai"
            if rec["verified"] is False:
                print(f"LECH SHA-256: {f['remote']} tai ve {sha} khac info.json {f['sha256']}; khong dua vao {wdir}")
                rc = max(rc, 1)
            elif got != final:
                shutil.move(got, final)
        except Exception as e:  # noqa: BLE001
            rec["verified"], rec["error"] = False, repr(e)[:300]
            print(f"loi khi chep {f['remote']}: {e}")
            rc = max(rc, 1)
        manifest["files"].append(rec)

    mpath = os.path.join(wdir, "MANIFEST.json")
    with open(mpath, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=1)
    if rc == 0 and a.put_to_volume:
        rc = copy_to_volume(a, files, manifest, mpath, runner)
        with open(mpath, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, ensure_ascii=False, indent=1)
    if os.path.isdir(inc) and not os.listdir(inc):
        os.rmdir(inc)
    for rec in manifest["files"]:
        print(f"{'OK ' if rec.get('verified') else ('?? ' if rec.get('verified') is None else 'LOI')} {rec['role']:<8} {rec.get('sha256', '-')} {rec.get('bytes', '-')} {rec['local']}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
