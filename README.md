<div align="center">

# Fine-Tuning Detectors for Player Tracking and the Cost of Switching Detectors Midstream

**Đặng Văn Chiến · Chu Tuyết Nhi · Vũ Thị Thu Duyên**

Group 06 · Machine Learning (INT14121_CLC) · Posts and Telecommunications Institute of Technology (PTIT), 2026

![Python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.12-EE4C2C?logo=pytorch&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-8.4.51-111F68)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

</div>

## Abstract

A tracking-by-detection system can change its detector while the tracker keeps running, for example when a device
falls back to a lighter model or a team ships a new one. The new detector places and scores boxes differently, while
the tracker keeps the state it built with the old one. We fine-tune five detectors on SportsMOT and measure, with a
2x2 replay design on ByteTrack, how many extra identity switches such a change causes among players who stay in
view. In domain the cost is close to zero for all ten detector pairs. Under camera shift it becomes positive, reaching
+1.10 switches per 100 players on fixed outdoor cameras and +2.35 on drone footage. Isotonic score calibration cuts the
Outdoor cost by 35–68% but does not remove it.

**Contents:** [Datasets](#datasets) · [Method](#method) · [Results](#results) · [Repository layout](#repository-layout) ·
[Setup](#setup) · [Running](#running) · [Citation](#citation)

## Datasets

The detectors are fine-tuned on SportsMOT and evaluated on its test videos and on three parts of TrackID3x3, each
filmed with a different camera setup. The table gives the evaluation sets used in the report.

<p align="center">
  <img src="https://user-images.githubusercontent.com/49837632/166649078-06cf2bbd-0bc7-4872-bf10-670ef7961e15.gif" width="85%" alt="SportsMOT samples">
  <br><sub><b>SportsMOT</b>: basketball, football and volleyball broadcast videos. Animation from the
  <a href="https://github.com/MCG-NJU/SportsMOT">official repository</a>.</sub>
</p>

<p align="center">
  <img src="docs/figures/trackid3x3.jpg" width="100%" alt="TrackID3x3 Indoor, Outdoor and Drone frames">
  <br><sub><b>TrackID3x3</b>: 3x3 basketball filmed in a sports hall, on an outdoor court and from a drone, with
  ground-truth boxes. Frames from the <a href="https://github.com/open-starlab/TrackID3x3">official demo GIFs</a>.</sub>
</p>

| Set | Source | Camera | Resolution | FPS | Labelled frames | Clusters | Switch points per pair |
|---|---|---|---|---:|---:|---|---:|
| SportsMOT | Cui et al., ICCV 2023 | broadcast | 1280×720 | 25 | 26,970 | 13 videos | 495 |
| Indoor | TrackID3x3 | fixed, sports hall | 1280×720 | 19.98 | 7,534 | 6 sessions | 123–151 |
| Drone | TrackID3x3 | drone | 4K | 30 | 64,447 | 4 folders | 1,011–1,026 |
| Outdoor | TrackID3x3 | fixed, outdoor court | 4K | ≈30 | 143,276 | 12 videos | 2,274–2,375 |

Clusters are the units resampled by the bootstrap. A switch point counts only when the set of players in view on
both sides is not empty, so the number varies slightly between pairs. Licences: SportsMOT CC BY-NC 4.0,
TrackID3x3 CC BY 4.0. No data, detections or weights are stored in this repository.

## Method

![Overview](docs/figures/overview.png)

1. Fine-tune five detectors on SportsMOT (basketball, football, volleyball): YOLOv8-L, YOLO11-L and YOLO26-L from
   the YOLO family, RT-DETR-L and D-FINE-L from the DETR family. 30 epochs at 640 px on one NVIDIA A10.
2. Evaluate on the SportsMOT test videos and on three 3x3 basketball sets from TrackID3x3 filmed with other camera
   setups (Outdoor, Drone, Indoor).
3. Replay ByteTrack four ways at each switch point (A→A, A→B, B→A, B→B). The switching cost is the interaction

   I = ½ [(AB − BB) + (BA − AA)]

   in identity switches per 100 players who stay in view for the next second. Comparing each switch with the
   detector that takes over removes the quality gap between A and B. Averaging both directions removes the effect of
   the earlier detector on the tracker state.
4. Report 95% confidence intervals from a bootstrap over source videos, with Holm correction. Each pair has an
   equivalence margin δ = max(|AA − BB|, 1.0) measured on the validation videos.
5. Map every detector's scores to a common scale with isotonic regression and replay again with the same tracker.

![2x2 design](docs/figures/design.png)

## Results

**Fine-tuning.** In-domain AP rises from 0.61–0.65 to 0.78–0.83. On the Outdoor set the three fine-tuned YOLO
models fall below their COCO-pretrained versions (AP 0.262–0.294 against 0.346–0.357), while both DETR models keep
recall of 0.988 or more.

**Switching cost.** In domain, I stays within ±0.19 for all ten pairs. On the Outdoor set, where the baseline is
about 9 switches per 100 players, five pairs have a positive cost:

| Pair A / B | I | 95% CI | δ | Label | I after calibration |
|---|---:|---|---:|---|---:|
| RT-DETR-L / D-FINE-L | +1.10 | [+0.77, +1.46] | 1.26 | different | +0.72 |
| YOLOv8-L / D-FINE-L | +0.98 | [+0.55, +1.49] | 1.00 | different | +0.53 |
| YOLO11-L / RT-DETR-L | +0.83 | [+0.47, +1.17] | 1.25 | equivalent | +0.34 |
| YOLO11-L / D-FINE-L | +0.82 | [+0.35, +1.30] | 2.56 | equivalent | +0.33 |
| YOLO26-L / D-FINE-L | +0.71 | [+0.43, +1.05] | 1.00 | different | +0.23 |

On the Drone set the cost reaches +2.35 (YOLO11-L / D-FINE-L). The cost is not about mixing families: the costliest
Outdoor pair is two DETR models, pairs of COCO-pretrained models stay near zero (−0.15 to +0.26), and turning NMS on
and off on the same YOLO26-L weights gives |I| ≤ 0.073.

![Interaction I with 95% CI](docs/figures/forest.png)

**Calibration.** Isotonic calibration cuts the Outdoor cost by 35–68% but does not remove it. It also flips the sign
of the difference between the two switch directions in 6 of the 10 costly combinations, so testing one direction
only can give the opposite conclusion.

![History effect H and interaction I before and after calibration](docs/figures/calibration.png)

Full tables are in the report.

## Repository layout

```
configs/          training settings of the five fine-tuned detectors, SportsMOT split (roles_sportsmot.csv)
infer_plan.json   the ten inference jobs: 5 fine-tuned, 4 COCO-pretrained, 1 YOLO26-L with NMS
src/              one script per step
tests/            unit tests, no data needed
docs/figures/     figures used in this README
```

Comments and docstrings in `src/` are in Vietnamese without diacritics. Each file starts with its inputs and outputs,
and scripts with a command line print their usage with `--help`.

## Setup

```
pip install -r requirements.txt
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py"
```

Fine-tuning and inference run on [Modal](https://modal.com) on an NVIDIA A10. Each `modal_*.py` file builds its own
image with pinned versions (PyTorch 2.12.1, Ultralytics 8.4.51, D-FINE at commit `956d170`). Choose the Modal
account with `MODAL_PROFILE=<profile>`.

## Data layout

Download SportsMOT and TrackID3x3 from their repositories. They go under `/raw/` on the Modal volume `detswitch-data`
and under `local/raw/` locally:

```
sportsmot-raw/          train/train/<clip>/img1/*.jpg, gt/gt.txt, seqinfo.ini   and   val/val/<clip>/...
trackid3x3-indoor-raw/  videos/<name>.mp4, ground_truth/MOT/<name>.txt
trackid3x3-drone-raw/   split_clips/<dir>/<name>.mp4, ground_truth_MOT/<dir>/<name>.txt
trackid3x3-outdoor-raw/ <name>.MOV, ground_truth_MOT/<name>.txt
```

## Running

1. Upload the data: `modal volume put detswitch-data <folder> /raw/<name>` for each set, and
   `modal volume put detswitch-data configs/roles_sportsmot.csv /meta/roles_sportsmot.csv`.
2. Split SportsMOT by source video with `src/inventory_dataset.py` and `src/make_roles.py`. The split in the report
   is `configs/roles_sportsmot.csv`.
3. Build the clip catalog: `modal run src/modal_catalog.py`, then copy labels locally with `src/fetch_local_gt.py`.
4. Fine-tune: `src/modal_finetune.py` (YOLO models, RT-DETR-L) and `src/modal_finetune_dfine.py` (D-FINE-L).
   `src/fetch_finetune_result.py` copies the weights to `/weights/` and checks SHA-256.
5. Run inference for every job in `infer_plan.json` with `src/launch_infer.py --launch`, then `--collect`.
   Settings: conf 0.01, IoU 0.7, max_det 300, FP16. Detections are stored per clip as `.npz` (`src/det_store.py`).
6. Detection quality: `src/eval_all_ap.py`, then `src/merge_ap.py`.
7. Replay and analysis on CPU: `src/run_all_pairs.py --stage dev` fits the calibration maps and margins, then
   `src/run_all_pairs.py --stage main` replays every pair and computes I with bootstrap CIs.
   `src/export_results_table.py` writes the result tables.

ByteTrack is reimplemented in NumPy in `src/bytetrack_np.py` with the MOT17 settings of the official code.

## Citation

```bibtex
@misc{group06_2026_detector_switch,
  title  = {Fine-Tuning Detectors for Player Tracking and the Cost of Switching Detectors Midstream},
  author = {Đặng Văn Chiến and Chu Tuyết Nhi and Vũ Thị Thu Duyên},
  year   = {2026},
  note   = {Machine Learning course report (INT14121\_CLC), Posts and Telecommunications Institute of Technology},
  url    = {https://github.com/chunhi-Mou/detector-switch-bytetrack}
}
```

## Acknowledgements

We thank the authors of [SportsMOT](https://github.com/MCG-NJU/SportsMOT), [TrackID3x3](https://github.com/open-starlab/TrackID3x3),
[ByteTrack](https://github.com/ifzhang/ByteTrack), [Ultralytics](https://github.com/ultralytics/ultralytics) and
[D-FINE](https://github.com/Peterande/D-FINE) for releasing their data and code.

## Licence

MIT, see `LICENSE`. The datasets keep their own licences.
