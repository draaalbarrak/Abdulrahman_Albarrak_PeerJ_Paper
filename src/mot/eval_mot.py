"""eval_mot.py — VisDrone-MOT evaluation: tracking (HOTA / CLEAR / Identity) and per-frame counting.

Ground truth (annotations/<seq>.txt): frame,id,left,top,w,h,flag,category,truncation,occlusion.
Evaluated classes (VisDrone-MOT protocol): pedestrian(1), car(4), van(5), truck(6), bus(9).

Ignore handling, applied per frame before matching:
  * GT boxes with flag 0, category 0 (ignored region), category 11 (others) and the non-evaluated
    classes people(2), bicycle(3), tricycle(7), awning-tricycle(8), motor(10) are not scored;
  * a predicted box is removed if its intersection-over-area with a category-0 ignored region is
    > 0.5, or if its IoU with any non-scored GT box is > 0.5 (so detecting an unscored object is
    neither rewarded nor penalised).
Tracking is evaluated per class with TrackEval (IoU threshold 0.5 for CLEAR/Identity), then combined
over sequences; "combined" pools the five classes at detection level (TrackEval det-averaged) and
"class_avg" is the mean over the five classes.

Counting: for every frame, the number of scored GT boxes of the five classes is compared with the
number of tracker outputs of the same classes that survive the ignore filter (MAE, RMSE, relative
error of the per-frame count, and the same per class).

Usage:
    python src/mot/eval_mot.py --split val --run detector_yolo11s_1280/ult_bytetrack_c0.1
"""
from __future__ import annotations
import os
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MOT_ROOT = Path(os.environ.get("VISDRONE_MOT_ROOT", Path(__file__).resolve().parents[2] / "data" / "VisDrone-MOT"))
CLASSES = {1: "pedestrian", 4: "car", 5: "van", 6: "truck", 9: "bus"}
UNSCORED = {2, 3, 7, 8, 10, 11}


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between xywh boxes a (N,4) and b (M,4)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2) - np.maximum(a[:, None, 0], b[:, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2) - np.maximum(a[:, None, 1], b[:, 1]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + b[:, 2] * b[:, 3] - inter
    return inter / np.maximum(union, 1e-9)


def ioa(a: np.ndarray, region: np.ndarray) -> np.ndarray:
    """intersection / area(a) for boxes a (N,4) against regions (M,4)."""
    if len(a) == 0 or len(region) == 0:
        return np.zeros((len(a), len(region)))
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    rx2, ry2 = region[:, 0] + region[:, 2], region[:, 1] + region[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], rx2) - np.maximum(a[:, None, 0], region[:, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], ry2) - np.maximum(a[:, None, 1], region[:, 1]), 0, None)
    return iw * ih / np.maximum((a[:, 2] * a[:, 3])[:, None], 1e-9)


def load_txt(p: Path) -> np.ndarray:
    if not p.exists() or p.stat().st_size == 0:
        return np.zeros((0, 10))
    return np.loadtxt(p, delimiter=",", ndmin=2)


def sequence_data(gt: np.ndarray, tr: np.ndarray, frames: list[int]):
    """Per class: TrackEval data dicts. Also per-frame counts."""
    per_class = {c: {"gt_ids": [], "tracker_ids": [], "similarity_scores": []} for c in CLASSES}
    counts = defaultdict(lambda: np.zeros((len(frames), 2), int))   # cls -> [gt, pred] per frame
    for k, f in enumerate(frames):
        g = gt[gt[:, 0] == f]
        t = tr[tr[:, 0] == f]
        scored = (g[:, 6] == 1) & np.isin(g[:, 7], list(CLASSES))
        regions = g[g[:, 7] == 0][:, 2:6]
        unscored = g[~scored & (g[:, 7] != 0)][:, 2:6]
        gs = g[scored]
        keep = np.ones(len(t), bool)
        if len(t):
            drop = np.zeros(len(t), bool)
            if len(regions):
                drop |= ioa(t[:, 2:6], regions).max(1) > 0.5
            if len(unscored):
                drop |= iou(t[:, 2:6], unscored).max(1) > 0.5
            # a prediction that matches a scored GT box of its own class is never dropped
            if len(gs):
                same = iou(t[:, 2:6], gs[:, 2:6]) * (t[:, 7][:, None] == gs[:, 7][None, :])
                drop &= same.max(1) < 0.5
            keep = ~drop
        t = t[keep]
        for c in CLASSES:
            gc, tc = gs[gs[:, 7] == c], t[t[:, 7] == c]
            per_class[c]["gt_ids"].append(gc[:, 1].astype(int))
            per_class[c]["tracker_ids"].append(tc[:, 1].astype(int))
            per_class[c]["similarity_scores"].append(iou(gc[:, 2:6], tc[:, 2:6]))
            counts[c][k] = [len(gc), len(tc)]
    out = {}
    for c, d in per_class.items():
        gid = np.unique(np.concatenate(d["gt_ids"])) if d["gt_ids"] else np.array([], int)
        tid = np.unique(np.concatenate(d["tracker_ids"])) if d["tracker_ids"] else np.array([], int)
        gmap = {v: i for i, v in enumerate(gid)}
        tmap = {v: i for i, v in enumerate(tid)}
        out[c] = {
            "num_timesteps": len(frames), "num_gt_ids": len(gid), "num_tracker_ids": len(tid),
            "num_gt_dets": int(sum(len(x) for x in d["gt_ids"])),
            "num_tracker_dets": int(sum(len(x) for x in d["tracker_ids"])),
            "gt_ids": [np.array([gmap[v] for v in x], int) for x in d["gt_ids"]],
            "tracker_ids": [np.array([tmap[v] for v in x], int) for x in d["tracker_ids"]],
            "similarity_scores": d["similarity_scores"],
        }
    return out, counts


def evaluate(split: str, run: str) -> dict:
    import contextlib, io
    from trackeval.metrics import HOTA, CLEAR, Identity
    with contextlib.redirect_stdout(io.StringIO()):
        metrics = [HOTA(), CLEAR(), Identity()]
    ann = MOT_ROOT / f"VisDrone2019-MOT-{split}" / "annotations"
    run_dir = ROOT / "results/mot/tracks" / split / run
    res = {c: {m.get_name(): {} for m in metrics} for c in CLASSES}
    cnt_all = defaultdict(list)
    for gtf in sorted(ann.glob("*.txt")):
        gt = load_txt(gtf)
        tr = load_txt(run_dir / gtf.name)
        frames = sorted(set(gt[:, 0].astype(int)) | set(tr[:, 0].astype(int)))
        data, counts = sequence_data(gt, tr, frames)
        for c in CLASSES:
            for m in metrics:
                res[c][m.get_name()][gtf.stem] = m.eval_sequence(data[c])
            cnt_all[c].append(counts[c])
    combined_per_class = {c: {m.get_name(): m.combine_sequences(res[c][m.get_name()]) for m in metrics}
                          for c in CLASSES}
    summary = {}
    for m in metrics:
        name = m.get_name()
        per = {CLASSES[c]: combined_per_class[c][name] for c in CLASSES}
        summary[name] = {"combined": m.combine_classes_det_averaged(per),
                         "class_avg": m.combine_classes_class_averaged(per),
                         "per_class": per}

    def pick(d):
        return {"HOTA": float(np.mean(d["HOTA"]["HOTA"])) * 100, "DetA": float(np.mean(d["HOTA"]["DetA"])) * 100,
                "AssA": float(np.mean(d["HOTA"]["AssA"])) * 100, "MOTA": float(d["CLEAR"]["MOTA"]) * 100,
                "MOTP": float(d["CLEAR"]["MOTP"]) * 100, "IDF1": float(d["Identity"]["IDF1"]) * 100,
                "IDSW": int(d["CLEAR"]["IDSW"]), "FP": int(d["CLEAR"]["CLR_FP"]), "FN": int(d["CLEAR"]["CLR_FN"]),
                "Frag": int(d["CLEAR"]["Frag"])}
    out = {"run": run, "split": split,
           "combined": pick({k: summary[k]["combined"] for k in summary}),
           "class_avg": {k: v for k, v in pick({k: summary[k]["class_avg"] for k in summary}).items()
                         if k in ("HOTA", "DetA", "AssA", "MOTA", "IDF1")},
           "per_class": {CLASSES[c]: pick({k: summary[k]["per_class"][CLASSES[c]] for k in summary}) for c in CLASSES}}

    # ---- counting ----
    tot = sum(np.concatenate(cnt_all[c]) for c in CLASSES)
    err = tot[:, 1] - tot[:, 0]
    out["counting"] = {"frames": int(len(tot)), "mean_gt_per_frame": float(tot[:, 0].mean()),
                       "mean_pred_per_frame": float(tot[:, 1].mean()),
                       "MAE": float(np.abs(err).mean()), "RMSE": float(np.sqrt((err ** 2).mean())),
                       "bias": float(err.mean()),
                       "rel_error_pct": float(100 * np.abs(err).sum() / max(tot[:, 0].sum(), 1)),
                       "per_class": {}}
    for c in CLASSES:
        a = np.concatenate(cnt_all[c]); e = a[:, 1] - a[:, 0]
        out["counting"]["per_class"][CLASSES[c]] = {
            "mean_gt": float(a[:, 0].mean()), "mean_pred": float(a[:, 1].mean()),
            "MAE": float(np.abs(e).mean()), "rel_error_pct": float(100 * np.abs(e).sum() / max(a[:, 0].sum(), 1))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--run", nargs="+", required=True, help="<dets>/<run name>")
    args = ap.parse_args()
    dst = ROOT / "results/mot/eval" / args.split
    dst.mkdir(parents=True, exist_ok=True)
    for run in args.run:
        r = evaluate(args.split, run)
        (dst / (run.replace("/", "__") + ".json")).write_text(json.dumps(r, indent=2))
        c, k = r["combined"], r["counting"]
        print(f"{run:55s} HOTA {c['HOTA']:5.1f} MOTA {c['MOTA']:6.1f} IDF1 {c['IDF1']:5.1f} "
              f"IDSW {c['IDSW']:5d} | count MAE {k['MAE']:5.2f} rel {k['rel_error_pct']:5.1f}%", flush=True)


if __name__ == "__main__":
    main()
