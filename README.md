# Detection, tracking and counting of road users in UAV video: code and results

Code, configurations, trained detector weights and evaluation results for the manuscript
*"Benchmarking detection, tracking and counting of road users in UAV video: domain-adapted YOLO11 with modern
multi-object trackers"* (A. Albarrak and S. Faisal).

## Contents

| Path | Content |
|---|---|
| `weights/detector_yolo11n.pt`, `weights/detector_yolo11s.pt` | YOLO11n / YOLO11s fine-tuned on VisDrone2019-DET (960 px) |
| `weights/detector_yolo11s_detmot.pt` | YOLO11s adapted with VisDrone2019-DET + VisDrone2019-MOT training frames (1280 px), used in the final pipeline |
| `src/mot/cache_detections.py` | runs a detector once per VisDrone-MOT sequence and caches all boxes |
| `src/mot/run_trackers.py` | runs a tracker (Ultralytics or BoxMOT) on cached detections |
| `src/mot/eval_mot.py` | HOTA / CLEAR / Identity (TrackEval) and per-frame counting error on VisDrone-MOT |
| `src/mot/eval_det_count.py` | counting directly from detections at a confidence threshold |
| `src/mot/run_grid.py`, `src/mot/specs/*.json` | every tracker configuration evaluated in the paper |
| `src/mot/mot_to_yolo.py`, `src/mot/train_detmot.py` | VisDrone-MOT training frames in YOLO format and detector adaptation |
| `src/mot/run_field.py`, `src/mot/render_final_videos.py` | final pipeline on field videos (indicators and annotated videos) |
| `src/mot/make_drones_tables.py` | tables and figures of the paper from the saved results |
| `results/mot_eval/{val,test-dev}/*.json` | evaluation output of every run reported in the paper |

## Installation

Python 3.11, then

```
pip install -r requirements.txt
```

TrackEval still uses NumPy aliases removed in NumPy 2 (`np.float`, `np.int`, `np.bool`). With NumPy 2, replace
these aliases by `float`, `int` and `bool` in the installed `trackeval` package (this does not change any result),
or install `numpy<2`.

## Data

* VisDrone2019-MOT (val, test-dev, train) and VisDrone2019-DET from https://github.com/VisDrone/VisDrone-Dataset.
  Place them as `data/VisDrone-MOT/VisDrone2019-MOT-{val,test-dev,train}/{sequences,annotations}` and
  `data/VisDrone` (YOLO format), or set the environment variable `VISDRONE_MOT_ROOT`.
* Field videos: Pexels stock videos (Pexels License, no redistribution); set `FIELD_VIDEO_DIR` to your own videos.

## Reproducing the test-dev result of the final configuration

```
python src/mot/cache_detections.py --split test-dev --weights weights/detector_yolo11s_detmot.pt --tag detmot_yolo11s --imgsz 1280 --half
python src/mot/run_trackers.py --split test-dev --dets detmot_yolo11s_1280 --tracker ult_tracktrack --conf 0.1 --set track_high_thresh=0.5 new_track_thresh=0.6 --name tt_h0.5_n0.6
python src/mot/eval_mot.py --split test-dev --run detmot_yolo11s_1280/tt_h0.5_n0.6
```

Expected: HOTA 52.0, MOTA 50.0, IDF1 67.2 (GPU inference is not bitwise deterministic; small deviations are
possible). All other configurations are listed in `src/mot/specs/` and can be run with
`python src/mot/run_grid.py --split <val|test-dev> --spec src/mot/specs/<file>.json`.

The evaluation can be checked by scoring the ground truth as a tracker output, which gives HOTA, MOTA and IDF1 of
100 and a counting error of zero.

## Licence

The code builds on Ultralytics (AGPL-3.0) and is released under the AGPL-3.0 licence; the fine-tuned weights are
derived from Ultralytics models and are subject to the same licence. VisDrone data are subject to their own terms.
