"""annotate_videos.py — professional per-class annotated detection+tracking videos.

Runs the trained detector + ByteTrack on each input video and renders a clean,
publication-style overlay:
  * a distinct color per vehicle class,
  * a filled label tab showing "Class #TrackID"  (NO confidence score),
  * box thickness / font scaled to the video resolution,
  * a small legend of the classes seen.

Usage:
    python src/annotate_videos.py --weights <best.pt> --indir "E:/.../testing vidoes" --imgsz 1280
"""
from __future__ import annotations
import argparse
from pathlib import Path

import cv2
import numpy as np

VISDRONE = ["pedestrian", "people", "bicycle", "car", "van", "truck",
            "tricycle", "awning-tricycle", "bus", "motor"]

# distinct, professional qualitative palette (RGB) per class
_PALETTE_RGB = {
    0: (231, 76, 60),    # pedestrian  - red
    1: (243, 156, 18),   # people      - orange
    2: (26, 188, 156),   # bicycle     - teal
    3: (46, 204, 113),   # car         - green
    4: (52, 152, 219),   # van         - blue
    5: (155, 89, 182),   # truck       - purple
    6: (233, 30, 99),    # tricycle    - pink
    7: (241, 196, 15),   # awning-tri  - yellow
    8: (149, 117, 205),  # bus         - lavender
    9: (0, 188, 212),    # motor       - cyan
}


def _bgr(cls: int):
    r, g, b = _PALETTE_RGB.get(cls % 10, (200, 200, 200))
    return (b, g, r)


def _draw(frame, x1, y1, x2, y2, cls, tid, thick, fs):
    color = _bgr(cls)
    name = VISDRONE[cls].capitalize() if 0 <= cls < len(VISDRONE) else str(cls)
    label = f"{name} #{tid}" if tid is not None else name
    # bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
    # label tab (filled) placed above the box, or below if no room
    (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, fs, 1)
    pad = int(6 * fs) + 3
    ly2 = y1
    ly1 = y1 - th - base - pad
    if ly1 < 0:                      # not enough room above -> put below
        ly1, ly2 = y2, y2 + th + base + pad
    cv2.rectangle(frame, (x1, ly1), (x1 + tw + 2 * pad, ly2), color, -1)
    cv2.putText(frame, label, (x1 + pad, ly2 - base - pad // 2 + 1),
                cv2.FONT_HERSHEY_DUPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)


def _legend(frame, classes_seen, fs, w):
    """Class-color legend on a translucent panel in the top-left."""
    classes = sorted(classes_seen)
    box = int(16 * fs) + 5
    step = box + int(9 * fs)
    pad = 12
    pw = int(150 * fs) + box
    ph = pad * 2 + len(classes) * step
    # translucent dark panel for readability over any background
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + pw, 10 + ph), (25, 25, 25), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    for k, cls in enumerate(classes):
        y = 10 + pad + k * step
        cv2.rectangle(frame, (10 + pad, y), (10 + pad + box, y + box), _bgr(cls), -1)
        cv2.putText(frame, VISDRONE[cls].capitalize(), (10 + pad + box + 8, y + box - 3),
                    cv2.FONT_HERSHEY_DUPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)


def annotate(model, video: Path, out: Path, imgsz: int, conf: float):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    thick = max(2, round(w / 1400))
    fs = max(0.45, w / 1920 * 0.55)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    seen = set()
    n = 0
    for r in model.track(source=str(video), stream=True, tracker="bytetrack.yaml",
                         persist=True, imgsz=imgsz, conf=conf, verbose=False):
        frame = r.orig_img.copy()
        if r.boxes is not None and len(r.boxes):
            ids = (r.boxes.id.int().tolist() if r.boxes.id is not None
                   else [None] * len(r.boxes))
            for (x1, y1, x2, y2), c, tid in zip(
                    r.boxes.xyxy.int().tolist(), r.boxes.cls.int().tolist(), ids):
                seen.add(c)
                _draw(frame, x1, y1, x2, y2, c, tid, thick, fs)
        if seen:
            _legend(frame, seen, fs * 0.9, w)
        writer.write(frame)
        n += 1
    writer.release()
    print(f"  {video.name}: {n} frames -> {out.name} | classes: "
          f"{', '.join(VISDRONE[c] for c in sorted(seen))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--indir", required=True)
    ap.add_argument("--outdir", default="")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.weights)

    indir = Path(args.indir)
    outdir = Path(args.outdir) if args.outdir else indir / "results"
    outdir.mkdir(parents=True, exist_ok=True)

    vids = sorted([*indir.glob("*.mp4"), *indir.glob("*.mov"), *indir.glob("*.avi")])
    print(f"Annotating {len(vids)} videos -> {outdir}")
    for v in vids:
        annotate(model, v, outdir / f"{v.stem}_annotated.mp4", args.imgsz, args.conf)
    print("Done.")


if __name__ == "__main__":
    main()
