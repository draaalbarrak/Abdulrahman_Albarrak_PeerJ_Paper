"""mot_to_yolo.py — convert VisDrone2019-MOT sequences into a YOLO detection dataset.

Every --stride-th frame of every sequence is copied with a YOLO label file. Classes follow
VisDrone-DET (category 1..10 -> class 0..9). Boxes with flag 0, category 0 (ignored region) or
category 11 (others) are not labelled; ignored regions (category 0) are filled with the image mean
colour so the detector is not trained to treat unlabelled objects inside them as background.

Usage:
    python src/mot/mot_to_yolo.py --split train --stride 5 --out data/VisDroneMOT_yolo
"""
from __future__ import annotations
import os
import argparse
from pathlib import Path

import cv2
import numpy as np

MOT_ROOT = Path(os.environ.get("VISDRONE_MOT_ROOT", Path(__file__).resolve().parents[2] / "data" / "VisDrone-MOT"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--out", default="data/VisDroneMOT_yolo")
    args = ap.parse_args()
    src = MOT_ROOT / f"VisDrone2019-MOT-{args.split}"
    img_out = Path(args.out) / "images" / args.split
    lab_out = Path(args.out) / "labels" / args.split
    img_out.mkdir(parents=True, exist_ok=True); lab_out.mkdir(parents=True, exist_ok=True)
    n_img = n_box = 0
    for ann in sorted((src / "annotations").glob("*.txt")):
        g = np.loadtxt(ann, delimiter=",", ndmin=2)
        seq = ann.stem
        frames = sorted((src / "sequences" / seq).glob("*.jpg"))
        for p in frames[::args.stride]:
            f = int(p.stem)
            rows = g[g[:, 0] == f]
            img = cv2.imread(str(p))
            h, w = img.shape[:2]
            mean = img.reshape(-1, 3).mean(0)
            for x, y, bw, bh in rows[rows[:, 7] == 0][:, 2:6].astype(int):
                img[max(y, 0):y + bh, max(x, 0):x + bw] = mean
            keep = rows[(rows[:, 6] == 1) & (rows[:, 7] >= 1) & (rows[:, 7] <= 10)]
            lines = []
            for x, y, bw, bh, cat in keep[:, [2, 3, 4, 5, 7]]:
                x1, y1 = max(x, 0), max(y, 0)
                x2, y2 = min(x + bw, w), min(y + bh, h)
                if x2 - x1 < 1 or y2 - y1 < 1:
                    continue
                lines.append(f"{int(cat) - 1} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                             f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
            name = f"{seq}_{f:07d}"
            cv2.imwrite(str(img_out / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (lab_out / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            n_img += 1; n_box += len(lines)
    print(f"{args.split}: {n_img} images, {n_box} boxes -> {args.out}")


if __name__ == "__main__":
    main()
