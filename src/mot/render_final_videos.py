"""render_final_videos.py — annotated result videos of the final pipeline for the field videos A-G.

Final configuration: YOLO11s adapted on VisDrone-DET+MOT (weights/detector_yolo11s_detmot.pt), 1280 px,
detections >= 0.1 (up to 1000 per frame), Ultralytics TrackTrack (high 0.5, new-track 0.6).
Drawn in the simple "Class #ID" style of annotate_videos.py and encoded as H.264.

Usage:
    python src/mot/render_final_videos.py --out results/final_videos
"""
from __future__ import annotations
import os
import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/mot"))
from run_trackers import make_tracker, ult_update  # noqa: E402
from annotate_videos import _draw, _legend  # noqa: E402

VIDEOS = Path(os.environ.get("FIELD_VIDEO_DIR", Path(__file__).resolve().parents[2] / "data" / "field_videos"))
CLIPS = {"A": "1", "B": "2", "C": "3", "D": "4", "E": "5", "F": "7", "G": "9"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/final_videos")
    ap.add_argument("--weights", default=str(ROOT / "weights/detector_yolo11s_detmot.pt"))
    args = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(args.weights)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    for lab, vid in CLIPS.items():
        src = VIDEOS / f"{vid}.mp4"
        cap = cv2.VideoCapture(str(src))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        thick, fs = max(2, round(w / 1400)), max(0.45, w / 1920 * 0.55)
        tracker = make_tracker("ult_tracktrack", fps, {"track_high_thresh": 0.5, "new_track_thresh": 0.6})
        enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-preset", "medium",
                                "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                                str(out / f"Video_{lab}_final.mp4")], stdin=subprocess.PIPE)
        seen, n = set(), 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            b = model.predict(frame, imgsz=1280, conf=0.1, max_det=1000, half=True, verbose=False)[0].boxes
            d = np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None],
                                b.cls.cpu().numpy()[:, None]], 1).astype(np.float32)
            d = d[(d[:, 2] > d[:, 0] + 1e-3) & (d[:, 3] > d[:, 1] + 1e-3)]
            for x1, y1, x2, y2, tid, sc, c in ult_update(tracker, d, frame, (h, w)):
                seen.add(int(c))
                _draw(frame, int(x1), int(y1), int(x2), int(y2), int(c), int(tid), thick, fs)
            if seen:
                _legend(frame, seen, fs * 0.9, w)
            enc.stdin.write(frame.tobytes())
            n += 1
        cap.release(); enc.stdin.close(); enc.wait()
        print(f"Video {lab}: {n} frames -> Video_{lab}_final.mp4", flush=True)


if __name__ == "__main__":
    main()
