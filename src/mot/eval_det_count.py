"""eval_det_count.py — per-frame counting directly from detections (no tracker), on VisDrone-MOT.

For each confidence threshold tau, the count in a frame is the number of cached detections of the
five evaluated classes with score >= tau, after the same ignore filter as eval_mot.py. The error is
reported against the scored ground truth (MAE, bias, relative error). tau is selected on the
validation split and then applied unchanged to test-dev.

Usage:
    python src/mot/eval_det_count.py --split val --dets detector_yolo11s_1280
    python src/mot/eval_det_count.py --split test-dev --dets <dets> --tau 0.35
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np

from eval_mot import CLASSES, MOT_ROOT, ROOT, ioa, iou, load_txt


def frame_counts(split: str, dets: str, taus: list[float]) -> tuple[np.ndarray, np.ndarray]:
    ann = MOT_ROOT / f"VisDrone2019-MOT-{split}" / "annotations"
    cache = ROOT / "results/mot/dets" / split / dets
    gt_all, pred_all = [], []
    for gtf in sorted(ann.glob("*.txt")):
        g_all = load_txt(gtf)
        z = np.load(cache / f"{gtf.stem}.npz", allow_pickle=True)
        for f, d in zip(z["frames"], z["dets"]):
            g = g_all[g_all[:, 0] == f]
            scored = (g[:, 6] == 1) & np.isin(g[:, 7], list(CLASSES))
            gs = g[scored]
            regions = g[g[:, 7] == 0][:, 2:6]
            unscored = g[~scored & (g[:, 7] != 0)][:, 2:6]
            cat = d[:, 5].astype(int) + 1
            d = d[np.isin(cat, list(CLASSES))]
            cat = d[:, 5].astype(int) + 1
            xywh = np.c_[d[:, 0], d[:, 1], d[:, 2] - d[:, 0], d[:, 3] - d[:, 1]]
            drop = np.zeros(len(d), bool)
            if len(d):
                if len(regions):
                    drop |= ioa(xywh, regions).max(1) > 0.5
                if len(unscored):
                    drop |= iou(xywh, unscored).max(1) > 0.5
                if len(gs):
                    same = iou(xywh, gs[:, 2:6]) * (cat[:, None] == gs[:, 7][None, :])
                    drop &= same.max(1) < 0.5
            s = d[~drop, 4]
            gt_all.append(len(gs))
            pred_all.append([(s >= t).sum() for t in taus])
    return np.array(gt_all), np.array(pred_all)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--dets", required=True)
    ap.add_argument("--tau", type=float, default=None, help="fixed threshold (test-dev)")
    args = ap.parse_args()
    taus = [args.tau] if args.tau is not None else [round(x, 2) for x in np.arange(0.10, 0.71, 0.05)]
    gt, pred = frame_counts(args.split, args.dets, taus)
    rows = []
    for k, t in enumerate(taus):
        e = pred[:, k] - gt
        rows.append({"tau": t, "MAE": float(np.abs(e).mean()), "bias": float(e.mean()),
                     "rel_error_pct": float(100 * np.abs(e).sum() / gt.sum()),
                     "mean_gt": float(gt.mean()), "mean_pred": float(pred[:, k].mean())})
        print(f"tau {t:.2f}: MAE {rows[-1]['MAE']:.2f} bias {rows[-1]['bias']:+.2f} rel {rows[-1]['rel_error_pct']:.1f}%")
    best = min(rows, key=lambda r: r["MAE"])
    out = ROOT / "results/mot/eval" / args.split / f"_detcount__{args.dets}.json"
    out.write_text(json.dumps({"dets": args.dets, "rows": rows, "best_by_MAE": best}, indent=2))
    print("best:", best)


if __name__ == "__main__":
    main()
