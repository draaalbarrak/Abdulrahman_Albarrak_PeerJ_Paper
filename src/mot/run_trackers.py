"""run_trackers.py — run multi-object trackers on cached VisDrone-MOT detections.

Every tracker receives exactly the same cached detections (cache_detections.py). Output is one
MOT-style text file per sequence: frame,id,x,y,w,h,score,cls   (cls = VisDrone category, 1-based).

Trackers
  ult_bytetrack : Ultralytics ByteTrack, library default configuration (fuse_score=True)
  ult_bytetrack_nofuse : same, fuse_score=False (makes the low-score second stage effective)
  ult_botsort   : Ultralytics BoT-SORT, default configuration (sparse-optical-flow camera motion
                  compensation, no ReID)
  bm_bytetrack, bm_ocsort, bm_botsort, bm_boosttrack, bm_deepocsort : BoxMOT implementations
                  (bm_botsort / bm_boosttrack / bm_deepocsort use an OSNet ReID model)
Parameters can be overridden with --set key=value (applied to the tracker's configuration).

Usage:
    python src/mot/run_trackers.py --split val --dets yolo11s_1280 --tracker ult_bytetrack --conf 0.1
"""
from __future__ import annotations
import os
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MOT_ROOT = Path(os.environ.get("VISDRONE_MOT_ROOT", Path(__file__).resolve().parents[2] / "data" / "VisDrone-MOT"))
NO_IMAGE = {"ult_bytetrack", "ult_bytetrack_nofuse", "ult_fasttrack", "ult_fasttrack_nofuse",
            "bm_bytetrack", "bm_ocsort"}          # trackers that use boxes only (no camera-motion/ReID)


def parse_sets(items: list[str]) -> dict:
    out = {}
    for it in items:
        k, v = it.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def make_tracker(name: str, fps: float, sets: dict):
    if name.startswith("ult_"):
        # ult_<type>[_nofuse]: <type> is an Ultralytics tracker config (bytetrack, botsort, ocsort,
        # deepocsort, fasttrack, tracktrack) loaded with its library-default YAML
        import yaml
        import ultralytics
        from ultralytics.utils import IterableSimpleNamespace
        from ultralytics.trackers.track import TRACKER_MAP
        cfg_dir = Path(ultralytics.__file__).parent / "cfg/trackers"
        base = name[4:].replace("_nofuse", "")
        cfg = yaml.safe_load((cfg_dir / f"{base}.yaml").read_text(encoding="utf-8"))
        if name.endswith("_nofuse"):
            cfg["fuse_score"] = False
        cfg.update(sets)
        return TRACKER_MAP[cfg["tracker_type"]](args=IterableSimpleNamespace(**cfg))

    import boxmot
    from boxmot import ReIDConfig
    reid = ReIDConfig(model="osnet_x0_25_msmt17.pt", device="cuda:0", precision="fp16")
    table = {
        "bm_bytetrack": (boxmot.ByteTrack, boxmot.ByteTrackConfig, False),
        "bm_ocsort": (boxmot.OcSort, boxmot.OcSortConfig, False),
        "bm_ocsort_cmc": (boxmot.OcSort, boxmot.OcSortConfig, False),
        "bm_botsort": (boxmot.BotSort, boxmot.BotSortConfig, True),
        "bm_boosttrack": (boxmot.BoostTrack, boxmot.BoostTrackConfig, True),
        "bm_deepocsort": (boxmot.DeepOcSort, boxmot.DeepOcSortConfig, True),
    }
    cls, cfg_cls, use_reid = table[name]
    base = {"use_cmc": True} if name == "bm_ocsort_cmc" else {}
    cfg = cfg_cls(**{**base, **sets})
    return cls(cfg, reid=reid) if use_reid else cls(cfg)


def ult_update(tracker, dets: np.ndarray, img, shape):
    import torch
    from ultralytics.engine.results import Boxes
    if len(dets) == 1:
        # Ultralytics TrackTrack (8.4.87) fails on frames with exactly one detection; a zero-score
        # dummy box is below every tracker threshold, so it never starts or updates a track.
        dets = np.vstack([dets, np.array([[0, 0, 1, 1, 0.0, 0]], np.float32)])
    boxes = Boxes(torch.from_numpy(dets), tuple(shape))
    tracks = tracker.update(boxes, img)
    if len(tracks) == 0:
        return np.zeros((0, 7), np.float32)
    # ultralytics output: x1,y1,x2,y2,id,score,cls,idx
    return np.asarray(tracks, np.float32)[:, :7]


def bm_update(tracker, dets: np.ndarray, img):
    out = tracker.update(dets.copy(), img)
    out = np.asarray(out, np.float32)
    if out.size == 0:
        return np.zeros((0, 7), np.float32)
    return out[:, :7]                                # x1,y1,x2,y2,id,conf,cls


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--dets", default="detector_yolo11s_1280", help="cache folder name")
    ap.add_argument("--tracker", default="ult_bytetrack")
    ap.add_argument("--conf", type=float, default=0.1, help="detections below are dropped before tracking")
    ap.add_argument("--set", nargs="*", default=[], help="tracker config overrides key=value")
    ap.add_argument("--name", default="", help="run name (default: tracker[_conf])")
    ap.add_argument("--out", default=str(ROOT / "results/mot/tracks"))
    args = ap.parse_args()

    sets = parse_sets(args.set)
    name = args.name or f"{args.tracker}_c{args.conf}"
    cache = ROOT / "results/mot/dets" / args.split / args.dets
    out = Path(args.out) / args.split / args.dets / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "_config.json").write_text(json.dumps({"tracker": args.tracker, "conf": args.conf, "set": sets}, indent=2))
    seq_dir = MOT_ROOT / f"VisDrone2019-MOT-{args.split}" / "sequences"
    t_all = n_all = 0
    for f in sorted(cache.glob("*.npz")):
        z = np.load(f, allow_pickle=True)
        frames, all_dets, shape = z["frames"], z["dets"], z["shape"]
        tracker = make_tracker(args.tracker, 30.0, sets)
        rows = []
        t0 = time.perf_counter()
        for fr, d in zip(frames, all_dets):
            d = d[d[:, 4] >= args.conf]
            d = d[(d[:, 2] > d[:, 0] + 1e-3) & (d[:, 3] > d[:, 1] + 1e-3)]   # drop zero-area boxes
            img = np.zeros((int(shape[0]), int(shape[1]), 3), np.uint8) if args.tracker in NO_IMAGE \
                else cv2.imread(str(seq_dir / f.stem / f"{fr:07d}.jpg"))
            tr = ult_update(tracker, d, img, shape) if args.tracker.startswith("ult_") else bm_update(tracker, d, img)
            for x1, y1, x2, y2, tid, sc, c in tr:
                rows.append(f"{fr},{int(tid)},{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},{sc:.3f},{int(c) + 1}")
        t_all += time.perf_counter() - t0; n_all += len(frames)
        (out / f"{f.stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
    print(f"{name}: {n_all} frames, tracker-only speed {n_all / t_all:.1f} FPS -> {out}")
    (out / "_speed.json").write_text(json.dumps({"frames": n_all, "tracker_fps": n_all / t_all}))


if __name__ == "__main__":
    main()
