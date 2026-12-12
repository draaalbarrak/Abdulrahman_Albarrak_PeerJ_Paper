"""run_field.py — apply a detector + tracker configuration to the field videos (no ground truth).

For every video: detection (conf >= --conf, up to 1000 boxes) and tracking frame by frame, then
indicators: detections per frame (mean / max), unique identities, median track length, share of
tracks shorter than 10 frames, count stability J (mean |N_t - N_{t-1}|), share of frames whose raw
detection count reaches the default cap of 300, and end-to-end throughput (decode + detect + track).
One annotated frame (2 s into the video) is saved in the simple "Class #ID" style.

Usage:
    python src/mot/run_field.py --weights <best.pt> --tracker bm_botsort --name final
"""
from __future__ import annotations
import os
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/mot"))
from run_trackers import make_tracker, ult_update, bm_update, parse_sets  # noqa: E402
from annotate_videos import _draw, _legend  # noqa: E402

VIDEOS = Path(os.environ.get("FIELD_VIDEO_DIR", Path(__file__).resolve().parents[2] / "data" / "field_videos"))
CLIPS = {"A": "1", "B": "2", "C": "3", "D": "4", "E": "5", "F": "7", "G": "9"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tracker", default="bm_botsort")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--name", default="final")
    args = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(args.weights)
    out = ROOT / "results/mot/field" / args.name
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for lab, vid in CLIPS.items():
        cap = cv2.VideoCapture(str(VIDEOS / f"{vid}.mp4"))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        tracker = make_tracker(args.tracker, fps, parse_sets(args.set))
        counts, raw_counts, lengths = [], [], Counter()
        n, t0, saved = 0, None, False
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if t0 is None:
                t0 = time.perf_counter()
            r = model.predict(frame, imgsz=args.imgsz, conf=args.conf, max_det=1000, half=True, verbose=False)[0]
            b = r.boxes
            d = np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None],
                                b.cls.cpu().numpy()[:, None]], 1).astype(np.float32)
            raw_counts.append(int((d[:, 4] >= 0.25).sum()))
            tr = ult_update(tracker, d, frame, frame.shape[:2]) if args.tracker.startswith("ult_") \
                else bm_update(tracker, d, frame)
            counts.append(len(tr))
            for row in tr:
                lengths[int(row[4])] += 1
            if not saved and n >= int(round(2 * fps)):
                img = frame.copy(); w = img.shape[1]
                thick, fs = max(2, round(w / 1400)), max(0.45, w / 1920 * 0.55)
                seen = set()
                for x1, y1, x2, y2, tid, sc, c in tr:
                    seen.add(int(c)); _draw(img, int(x1), int(y1), int(x2), int(y2), int(c), int(tid), thick, fs)
                if seen:
                    _legend(img, seen, fs * 0.9, w)
                cv2.imwrite(str(out / f"ann_{lab}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92]); saved = True
            n += 1
        dt = time.perf_counter() - t0
        cap.release()
        c = np.array(counts, float); L = np.array(list(lengths.values())) if lengths else np.array([0])
        summary[lab] = {"frames": n, "dets_mean": float(c.mean()), "dets_max": int(c.max()),
                        "ids": len(lengths), "median_len": float(np.median(L)),
                        # track length seen by a typical detection (weights each track by its length)
                        "det_weighted_median_len": float(np.median(np.repeat(L, L))) if L.sum() else 0.0,
                        "share_dets_in_tracks_ge10": float(L[L >= 10].sum() / max(L.sum(), 1)),
                        "short_share": float((L < 10).mean()), "jitter": float(np.abs(np.diff(c)).mean()),
                        "raw_at_cap_300_share": float((np.array(raw_counts) >= 300).mean()),
                        "fps_end_to_end": (n - 1) / dt}
        s = summary[lab]
        print(f"{lab}: {n} fr, {s['dets_mean']:.1f}/fr, IDs {s['ids']}, med {s['median_len']:.0f}, "
              f"short {s['short_share']:.2f}, wmed {s['det_weighted_median_len']:.0f}, dets_in_long {s['share_dets_in_tracks_ge10']:.2f}, J {s['jitter']:.2f}, cap300 {s['raw_at_cap_300_share']:.2f}, "
              f"{s['fps_end_to_end']:.1f} FPS", flush=True)
    (out / "summary.json").write_text(json.dumps({"config": vars(args), "videos": summary}, indent=2))


if __name__ == "__main__":
    main()
