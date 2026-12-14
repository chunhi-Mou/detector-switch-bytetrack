"""Bo chuyen doi suy luan D-FINE cho infer_worker: nap checkpoint da finetune, chay theo lo, tra ve (xyxy, diem, hinh dang goc) moi khung.
Dung: frames_of = make_adapter(job); for xyxy, conf, shape in frames_of(src): ...
Vao: job {weights: checkpoint .pth, dfine_config: cau hinh .yml luc huan luyen, predict:{conf, batch, half}}. Ra: iterator ket qua moi khung.

Tien xu ly dung nhu luc huan luyen/danh gia cua D-FINE: anh RGB -> PIL -> Resize (640, 640) (keo gian, khong giu ti le) -> ToTensor ([0, 1]).
Hau xu ly cua D-FINE (DFINEPostProcessor): top-300 truy van, diem = sigmoid, hop xyxy theo kich thuoc anh goc. Nap trong so EMA (neu co) nhu torch_inf.py.
Chi chay duoc trong container co repo D-FINE o /opt/dfine (commit co dinh trong modal_finetune_dfine.py).
"""
import os
import sys

import numpy as np

DFINE_ROOT = os.environ.get("DFINE_ROOT", "/opt/dfine")
SIZE = 640


def read_frames(src):
    """Iterator anh RGB uint8 (h, w, 3). `src` la danh sach duong dan anh hoac duong dan video."""
    import cv2
    if isinstance(src, list):
        for p in src:
            im = cv2.imread(p, cv2.IMREAD_COLOR)
            if im is None:
                raise IOError(f"khong doc duoc anh {p}")
            yield cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    else:
        cap = cv2.VideoCapture(src)
        try:
            while True:
                ok, im = cap.read()
                if not ok:
                    break
                yield cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()


def preprocess(rgb):
    """RGB uint8 (h, w, 3) -> tensor float32 (3, 640, 640) trong [0, 1], giong T.Resize((640, 640)) + T.ToTensor() cua D-FINE."""
    import torch
    from PIL import Image
    im = Image.fromarray(rgb).resize((SIZE, SIZE), Image.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def load_model(config_path, checkpoint, device="cuda"):
    import torch
    import torch.nn as nn
    if DFINE_ROOT not in sys.path:
        sys.path.insert(0, DFINE_ROOT)
    from src.core import YAMLConfig
    cfg = YAMLConfig(config_path, resume=checkpoint)
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    ck = torch.load(checkpoint, map_location="cpu")
    state = ck["ema"]["module"] if "ema" in ck else ck["model"]
    cfg.model.load_state_dict(state)

    class Deploy(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = cfg.model.deploy()
            self.postprocessor = cfg.postprocessor.deploy()

        def forward(self, images, orig_sizes):
            return self.postprocessor(self.model(images), orig_sizes)

    return Deploy().to(device).eval()


def make_adapter(job):
    import torch
    pred = job["predict"]
    conf_thr = float(pred["conf"])
    batch = max(1, int(pred.get("batch", 16)))
    half = bool(pred.get("half", True))
    model = load_model(job["dfine_config"], job["weights"])

    def frames_of(src):
        buf = []

        def flush(items):
            imgs = torch.stack([preprocess(rgb) for rgb, _ in items]).cuda()
            sizes = torch.tensor([[w, h] for _, (h, w) in items], dtype=torch.float32).cuda()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=half):
                labels, boxes, scores = model(imgs, sizes)
            boxes = boxes.float().cpu().numpy().astype(np.float64)
            scores = scores.float().cpu().numpy()
            out = []
            for i, (_, shape) in enumerate(items):
                keep = scores[i] >= conf_thr
                out.append((boxes[i][keep], scores[i][keep], tuple(shape)))
            return out

        for rgb in read_frames(src):
            buf.append((rgb, rgb.shape[:2]))
            if len(buf) == batch:
                yield from flush(buf)
                buf = []
        if buf:
            yield from flush(buf)

    return frames_of
