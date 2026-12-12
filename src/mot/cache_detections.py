"""cache_detections.py — run a detector once per VisDrone-MOT sequence and cache all boxes.

Every tracker is later run on exactly the same cached detections, so tracker comparisons are not
confounded by detector randomness and each tracker run costs seconds instead of minutes.

Output: <out>/<split>/<model_tag>_<imgsz>/<sequence>.npz with
    frames : (F,) frame indices (1-based, as in the VisDrone annotation files)
    dets   : list-like object array, one (N, 6) float32 array per frame: x1, y1, x2, y2, score, cls
             (cls = 0-based VisDrone-DET class index of the detector, i.e. VisDrone category - 1)
    shape  : (H, W)
A very low confidence threshold (0.01) and a high box cap (1000) are used so that every tracker
can apply its own thresholds and no frame is truncated by the detector's default cap of 300.

Usage:
    python src/mot/cache_detections.py --split val --weights weights/detector_yolo11s.pt --imgsz 1280
"""
from __future__ import annotations
import os
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MOT_ROOT = Path(os.environ.get("VISDRONE_MOT_ROOT", Path(__file__).resolve().parents[2] / "data" / "VisDrone-MOT"))
# COCO ids -> VisDrone-DET 0-based ids (only for the COCO zero-shot baseline)
COCO2VIS = {0: 0, 1: 2, 2: 3, 3: 9, 5: 8, 7: 5}


def split_dir(split: str) -> Path:
    return MOT_ROOT / f"VisDrone2019-MOT-{split}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test-dev", "train"])
    ap.add_argument("--weights", default=str(ROOT / "weights/detector_yolo11s.pt"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.01)
    ap.add_argument("--max-det", type=int, default=1000)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results/mot/dets"))
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.weights)
    coco = len(model.names) == 80
    tag = args.tag or Path(args.weights).stem
    out = Path(args.out) / args.split / f"{tag}_{args.imgsz}"
    out.mkdir(parents=True, exist_ok=True)
    seqs = sorted(p for p in (split_dir(args.split) / "sequences").iterdir() if p.is_dir())
    t_all, n_all = 0.0, 0
    for seq in seqs:
        dst = out / f"{seq.name}.npz"
        if dst.exists():
            continue
        imgs = sorted(seq.glob("*.jpg"))
        h, w = cv2.imread(str(imgs[0])).shape[:2]
        frames, dets = [], []
        t0 = time.perf_counter()
        for k in range(0, len(imgs), 8):
            batch = [str(p) for p in imgs[k:k + 8]]
            for p, r in zip(batch, model.predict(batch, imgsz=args.imgsz, conf=args.conf,
                                                 max_det=args.max_det, half=args.half, verbose=False)):
                b = r.boxes
                arr = np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None],
                                      b.cls.cpu().numpy()[:, None]], axis=1).astype(np.float32)
                if coco:
                    keep = np.isin(arr[:, 5].astype(int), list(COCO2VIS))
                    arr = arr[keep]
                    arr[:, 5] = [COCO2VIS[int(c)] for c in arr[:, 5]]
                frames.append(int(Path(p).stem))
                dets.append(arr)
        dt = time.perf_counter() - t0
        t_all += dt; n_all += len(imgs)
        obj = np.empty(len(dets), dtype=object); obj[:] = dets
        np.savez_compressed(dst, frames=np.array(frames), dets=obj, shape=np.array([h, w]))
        print(f"{seq.name}: {len(imgs)} frames, {np.mean([len(d) for d in dets]):.1f} dets/frame, "
              f"{len(imgs) / dt:.1f} FPS", flush=True)
    if n_all:
        print(f"[{tag} {args.imgsz}] detection throughput incl. image loading: {n_all / t_all:.1f} FPS")


if __name__ == "__main__":
    main()
