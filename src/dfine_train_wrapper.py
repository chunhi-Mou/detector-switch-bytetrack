"""Lop bao quanh train.py cua D-FINE (commit co dinh), chay trong container Modal voi cwd=/opt/dfine.
Chay: python /app/dfine_train_wrapper.py -c <cau hinh.yml> --use-amp --seed 0 -t <checkpoint.pth>   (giong train.py cua D-FINE)
Vao/ra: nhu train.py cua D-FINE. Khac duy nhat: dat solver.obj365_ids = [] truoc khi chay.

Ly do: khi nap checkpoint COCO (80 lop) vao mo hinh 1 lop, ham anh xa trong _solver.py duoc viet cho Objects365 va, voi danh sach mac dinh,
se cho anh xa sai lop COCO hoac gay loi roi roi ve cach nap bo qua cac lop lech kich thuoc. Dat danh sach rong de dau lop
(enc_score_head, dec_score_head, denoising_class_embed) khoi tao ngau nhien, giong cach Ultralytics lam khi doi so lop (80 -> 1);
phan con lai (backbone, encoder, decoder, hoi quy hop) duoc nap tu checkpoint COCO.
"""
import argparse
import os
import sys

sys.path.insert(0, os.getcwd())

import torch  # noqa: E402,F401
from src.core import YAMLConfig, yaml_utils  # noqa: E402
from src.misc import dist_utils  # noqa: E402
from src.solver import TASKS  # noqa: E402


def main(args) -> None:
    dist_utils.setup_distributed(args.print_rank, args.print_method, seed=args.seed)
    assert not all([args.tuning, args.resume]), "Only support from_scrach or resume or tuning at one time"
    update_dict = yaml_utils.parse_cli(args.update)
    update_dict.update({k: v for k, v in args.__dict__.items() if k not in ["update"] and v is not None})
    cfg = YAMLConfig(args.config, **update_dict)
    if args.resume or args.tuning:
        if "HGNetv2" in cfg.yaml_cfg:
            cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    solver = TASKS[cfg.yaml_cfg["task"]](cfg)
    solver.obj365_ids = []          # <- khac duy nhat so voi train.py
    if args.test_only:
        solver.val()
    else:
        solver.fit()
    dist_utils.cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", type=str, required=True)
    parser.add_argument("-r", "--resume", type=str, help="resume from checkpoint")
    parser.add_argument("-t", "--tuning", type=str, help="tuning from checkpoint")
    parser.add_argument("-d", "--device", type=str, help="device")
    parser.add_argument("--seed", type=int, help="exp reproducibility")
    parser.add_argument("--use-amp", action="store_true", help="auto mixed precision training")
    parser.add_argument("--output-dir", type=str, help="output directoy")
    parser.add_argument("--summary-dir", type=str, help="tensorboard summry")
    parser.add_argument("--test-only", action="store_true", default=False)
    parser.add_argument("-u", "--update", nargs="+", help="update yaml config")
    parser.add_argument("--print-method", type=str, default="builtin", help="print method")
    parser.add_argument("--print-rank", type=int, default=0, help="print rank id")
    parser.add_argument("--local-rank", type=int, help="local rank id")
    main(parser.parse_args())
