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
view. All ten detector pairs meet the equivalence criterion in domain. Under camera shift five pairs have a positive
cost, up to +1.10 ID switches per 100 player instances on fixed outdoor cameras and +2.18 on drone footage. Isotonic
score calibration cuts the Outdoor cost of these five pairs by 35–67% but does not remove it.

**Contents:** [Datasets](#datasets) · [Method](#method) · [Results](#results) · [Repository layout](#repository-layout) ·
[Setup](#setup) · [Running](#running) · [Authors](#authors)

## Datasets

The detectors are fine-tuned on SportsMOT and evaluated on its test videos and on three parts of TrackID3x3, each
filmed with a different camera setup. The table gives the evaluation sets used in the report.

<p align="center">
  <img src="docs/figures/datasets.jpg" width="100%" alt="Sample frames from the four evaluation sets">
  <br><sub>Three frames about one second apart from one basketball video per set. Frames from
  <a href="https://github.com/MCG-NJU/SportsMOT">SportsMOT</a> (CC BY-NC 4.0) and
  <a href="https://github.com/open-starlab/TrackID3x3">TrackID3x3</a> (CC BY 4.0), downscaled.</sub>
</p>

| Set | Source | Camera | Resolution | FPS | Labelled frames | Clusters | Switch points per pair |
|---|---|---|---|---:|---:|---|---:|
| SportsMOT | Cui et al., ICCV 2023 | broadcast | 1280×720 | 25 | 26,970 | 13 videos | 495 |
| Indoor | TrackID3x3 | fixed, sports hall | 1280×720 | 19.98 | 7,534 | 6 sessions | 123–151 |
| Drone | TrackID3x3 | drone | 4K | 30 | 64,494 | 4 folders | 1,010–1,026 |
| Outdoor | TrackID3x3 | fixed, outdoor court | 4K | ≈30 | 143,276 | 12 videos | 2,248–2,375 |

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

   in excess ID switches during the first second, per 100 player instances at switch points. Comparing each switch with the
   detector that takes over removes the quality gap between A and B. Averaging both directions removes the effect of
   the earlier detector on the tracker state.
4. Report 95% confidence intervals from a bootstrap over source videos, with Holm correction. Each pair has an
   equivalence margin δ = max(|AA − BB|, 1.0) measured on the validation videos.
5. Map every detector's scores to a common scale with isotonic regression and replay again with the same tracker.

![2x2 design](docs/figures/design.png)

## Results

**Fine-tuning.** On SportsMOT, AP rises from 0.605–0.654 with COCO weights to 0.782–0.830 after fine-tuning, and
D-FINE-L scores highest. Fine-tuning also improves AP for all five models on Drone. On Outdoor the three fine-tuned
YOLO models fall below their COCO versions (0.262–0.294 against 0.346–0.357), while both DETR models keep a maximum
recall of 0.988 or more.

**Switching cost.** On SportsMOT, I ranges from −0.19 to +0.18 and all ten pairs meet the equivalence criterion. On
Outdoor seven pairs meet it, and five pairs have CIs entirely above zero:

| Pair A / B | I | 95% CI | c1 (A→B) | c2 (B→A) | δ | Decision |
|---|---:|---|---:|---:|---:|---|
| RT-DETR-L / D-FINE-L | +1.10 | [+0.77, +1.46] | +0.26 | +1.94 | 1.26 | different |
| YOLOv8-L / D-FINE-L | +0.98 | [+0.54, +1.49] | −0.64 | +2.60 | 1.00 | different |
| YOLO11-L / RT-DETR-L | +0.83 | [+0.47, +1.17] | +0.43 | +1.23 | 1.25 | equivalent |
| YOLO11-L / D-FINE-L | +0.82 | [+0.35, +1.30] | −0.35 | +1.98 | 2.56 | equivalent |
| YOLO26-L / D-FINE-L | +0.71 | [+0.43, +1.05] | −0.85 | +2.26 | 1.00 | different |

On Drone the same five pairs have CIs above zero, with the largest cost of +2.18 for YOLO11-L / D-FINE-L. With only
four Drone clusters this evidence stays tentative. With COCO weights, all ten CIs include zero on Outdoor and Drone.
Switching between the NMS-based and NMS-free heads of the fine-tuned YOLO26-L gives |I| < 0.08 on all four sets.

![Switching cost I with 95% CI on the four sets](docs/figures/forest.png)

**Calibration.** On Outdoor, isotonic calibration moves I closer to zero for nine of the ten pairs and cuts the cost
of the five pairs above by 35–67%. For RT-DETR-L / D-FINE-L, I falls from +1.10 to +0.72 and stays above zero. Three
of the five pairs have CIs for the change entirely below zero. The history effect H changes sign in five of the ten
combinations on Outdoor and Drone, so the more costly switching direction can reverse.

![History effect H and switching cost I before and after calibration](docs/figures/calibration.png)

Full tables for all four sets are in the report.

## Repository layout

```
configs/          training settings of the five fine-tuned detectors, SportsMOT split (roles_sportsmot.csv)
infer_plan.json   the ten inference jobs: 5 fine-tuned, 4 with COCO weights, 1 YOLO26-L with its NMS-based head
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
   Settings: conf 0.01, NMS IoU 0.7, max_det 300, FP16. Detections are stored per clip as `.npz` (`src/det_store.py`).
   The D-FINE-L control with COCO weights was run separately and is not part of `infer_plan.json`.
6. Detection quality: `src/eval_all_ap.py`, then `src/merge_ap.py`.
7. Replay and analysis on CPU: `src/run_all_pairs.py --stage dev` fits the calibration maps and margins, then
   `src/run_all_pairs.py --stage main` replays every pair and computes I with bootstrap CIs.
   `src/export_results_table.py` writes the result tables.

ByteTrack is reimplemented in NumPy in `src/bytetrack_np.py`. All detectors share one configuration: first-stage
score threshold 0.6, second-stage threshold 0.1, new-track threshold 0.7, and lost tracks kept for one second.

## Authors

Group 06, Machine Learning (INT14121_CLC), PTIT.

| Student ID | Name |
|---|---|
| B23DCCE012 | Đặng Văn Chiến |
| B23DCCE027 | Vũ Thị Thu Duyên |
| B23DCCE075 | Chu Tuyết Nhi |

## Acknowledgements

We thank the authors of [SportsMOT](https://github.com/MCG-NJU/SportsMOT), [TrackID3x3](https://github.com/open-starlab/TrackID3x3),
[ByteTrack](https://github.com/ifzhang/ByteTrack), [Ultralytics](https://github.com/ultralytics/ultralytics) and
[D-FINE](https://github.com/Peterande/D-FINE) for releasing their data and code.

## Licence

MIT, see `LICENSE`. The datasets keep their own licences.
