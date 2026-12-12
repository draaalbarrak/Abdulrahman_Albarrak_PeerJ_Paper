"""make_drones_tables.py — LaTeX table rows and figures for the Drones manuscript from saved MOT results.

Reads results/mot/eval/<split>/*.json (eval_mot.py) and writes, into --outdir:
  tab_trackers_val.tex     tracker comparison (detector_yolo11s_1280, library defaults)
  tab_ablation_val.tex     detector / input-resolution ablation for the top trackers
  fig_trackers_val.pdf     HOTA / MOTA / IDF1 bars per tracker
"""
from __future__ import annotations
import os
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

TRACKERS = [  # (run name, display name, library, ReID, CMC)
    ("ult_bytetrack_c0.1", "ByteTrack", "Ultralytics", "--", "--"),
    ("ult_fasttrack_c0.1", "FastTrack", "Ultralytics", "--", "--"),
    ("ult_ocsort_c0.1", "OC-SORT", "Ultralytics", "--", "--"),
    ("ult_deepocsort_c0.1", "Deep OC-SORT", "Ultralytics", "--", "--"),
    ("ult_botsort_c0.1", "BoT-SORT", "Ultralytics", "--", "yes"),
    ("ult_tracktrack_c0.1", "TrackTrack", "Ultralytics", "--", "yes"),
    ("bm_bytetrack_c0.1", "ByteTrack", "BoxMOT", "--", "--"),
    ("bm_ocsort_c0.1", "OC-SORT", "BoxMOT", "--", "--"),
    ("bm_ocsort_cmc_c0.1", "OC-SORT + CMC", "BoxMOT", "--", "yes"),
    ("bm_deepocsort_reid_c0.1", "Deep OC-SORT", "BoxMOT", "yes", "--"),
    ("bm_boosttrack_reid_c0.1", "BoostTrack", "BoxMOT", "yes", "yes"),
    ("bm_botsort_reid_c0.1", "BoT-SORT", "BoxMOT", "yes", "yes"),
]


def load(split: str, dets: str, run: str) -> dict | None:
    p = ROOT / "results/mot/eval" / split / f"{dets}__{run}.json"
    return json.loads(p.read_text()) if p.exists() else None


def speed(split: str, dets: str, run: str):
    p = ROOT / "results/mot/tracks" / split / dets / run / "_speed.json"
    return json.loads(p.read_text())["tracker_fps"] if p.exists() else float("nan")


def row(r: dict, fps=None) -> str:
    c, k = r["combined"], r["counting"]
    s = (f"{c['HOTA']:.1f} & {c['DetA']:.1f} & {c['AssA']:.1f} & {c['MOTA']:.1f} & {c['IDF1']:.1f} & "
         f"{c['IDSW']:,} & {k['rel_error_pct']:.1f}")
    return s + (f" & {fps:.0f}" if fps is not None else "")


def tab_trackers(split: str, dets: str, out: Path) -> list:
    rows, data = [], []
    best = max((load(split, dets, t[0]) or {"combined": {"HOTA": 0}})["combined"]["HOTA"] for t in TRACKERS)
    for run, name, lib, reid, cmc in TRACKERS:
        r = load(split, dets, run)
        if r is None:
            continue
        line = f"{name} & {lib} & {reid} & {cmc} & " + row(r, speed(split, dets, run)) + " \\\\"
        if abs(r["combined"]["HOTA"] - best) < 1e-9:
            line = "\\textbf{" + line.replace(" & ", "} & \\textbf{", 1) if False else line
        rows.append(line)
        data.append((f"{name}\n({lib})", r["combined"]))
    (out / "tab_trackers_val.tex").write_text("\n".join(rows) + "\n")
    return data


def tab_ablation(split: str, out: Path) -> None:
    dets_list = [("coco_yolo11s_1280", "YOLO11s COCO (no adaptation)", 1280),
                 ("detector_yolo11n_1280", "YOLO11n VisDrone-DET", 1280),
                 ("detector_yolo11s_960", "YOLO11s VisDrone-DET", 960),
                 ("detector_yolo11s_1280", "YOLO11s VisDrone-DET", 1280),
                 ("detector_yolo11s_1600", "YOLO11s VisDrone-DET", 1600),
                 ("detector_yolo11s_1920", "YOLO11s VisDrone-DET", 1920),
                 ("detmot_yolo11s_1280", "YOLO11s VisDrone-DET+MOT", 1280)]
    rows = []
    for tr_run, tr_name in (("ult_bytetrack_c0.1", "ByteTrack"), ("ult_tracktrack_c0.1", "TrackTrack"),
                            ("bm_botsort_reid_c0.1", "BoT-SORT (ReID)")):
        for d, dname, sz in dets_list:
            r = load(split, d, tr_run)
            if r is None:
                continue
            rows.append(f"{tr_name} & {dname} & {sz} & " + row(r) + " \\\\")
        rows.append("\\midrule")
    (out / "tab_ablation_val.tex").write_text("\n".join(rows[:-1]) + "\n")


def fig_trackers(data: list, out: Path) -> None:
    data = sorted(data, key=lambda t: t[1]["HOTA"])
    names = [d[0] for d in data]
    y = np.arange(len(data)); h = 0.27
    fig, ax = plt.subplots(figsize=(8, 6))
    for k, (m, col) in enumerate((("HOTA", "#0072B2"), ("MOTA", "#E69F00"), ("IDF1", "#009E73"))):
        ax.barh(y + (k - 1) * h, [d[1][m] for d in data], h, color=col, label=m)
    ax.set_yticks(y, names, fontsize=8); ax.set_xlabel("score (%)")
    ax.legend(loc="lower right", fontsize=9); ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "fig_trackers_val.pdf"); plt.close(fig)


TESTDEV = [  # (dets, run, detector label, tracker label, selected on val?)
    ("coco_yolo11s_1280", "ult_bytetrack_c0.1", "COCO (no adaptation)", "ByteTrack (default)", ""),
    ("coco_yolo11s_1280", "ult_tracktrack_c0.1", "COCO (no adaptation)", "TrackTrack (default)", ""),
    ("coco_yolo11s_1280", "bm_botsort_reid_c0.1", "COCO (no adaptation)", "BoT-SORT + ReID (default)", ""),
    ("detector_yolo11s_1280", "ult_bytetrack_c0.1", "VisDrone-DET", "ByteTrack (default)", ""),
    ("detector_yolo11s_1280", "bm_ocsort_cmc_c0.1", "VisDrone-DET", "OC-SORT + CMC (default)", ""),
    ("detector_yolo11s_1280", "ult_tracktrack_c0.1", "VisDrone-DET", "TrackTrack (default)", ""),
    ("detector_yolo11s_1280", "bm_botsort_reid_c0.1", "VisDrone-DET", "BoT-SORT + ReID (default)", ""),
    ("detector_yolo11s_1280", "bs_noemb", "VisDrone-DET", "BoT-SORT, no ReID", "$^{a}$"),
    ("detmot_yolo11s_1280", "ult_bytetrack_c0.1", "VisDrone-DET+MOT", "ByteTrack (default)", ""),
    ("detmot_yolo11s_1280", "bm_ocsort_cmc_c0.1", "VisDrone-DET+MOT", "OC-SORT + CMC (default)", ""),
    ("detmot_yolo11s_1280", "bm_botsort_reid_c0.1", "VisDrone-DET+MOT", "BoT-SORT + ReID (default)", ""),
    ("detmot_yolo11s_1280", "ult_tracktrack_c0.1", "VisDrone-DET+MOT", "TrackTrack (default)", ""),
    ("detmot_yolo11s_1280", "tt_h0.5_n0.6", "VisDrone-DET+MOT", "TrackTrack, tuned", "$^{b}$"),
]


def tab_testdev(out: Path) -> None:
    rows, prev = [], None
    for d, run, dl, tl, mark in TESTDEV:
        r = load("test-dev", d, run)
        if r is None:
            continue
        if prev is not None and d != prev:
            rows.append("\\midrule")
        prev = d
        line = f"{dl} & {tl}{mark} & " + row(r) + " \\\\"
        if mark == "$^{b}$":
            cells = line[:-3].split(" & ")
            line = " & ".join("\\textbf{" + c + "}" for c in cells) + " \\\\"
        rows.append(line)
    (out / "tab_testdev.tex").write_text("\n".join(rows) + "\n")


def fig_counting(out: Path) -> None:
    """Per-sequence mean GT vs predicted count on test-dev for the final configuration."""
    import sys
    sys.path.insert(0, str(ROOT / "src/mot"))
    from eval_mot import sequence_data, load_txt, MOT_ROOT, CLASSES
    ann = MOT_ROOT / "VisDrone2019-MOT-test-dev" / "annotations"
    run_dir = ROOT / "results/mot/tracks/test-dev/detmot_yolo11s_1280/tt_h0.5_n0.6"
    gt_m, pr_m, names = [], [], []
    for gtf in sorted(ann.glob("*.txt")):
        gt, tr = load_txt(gtf), load_txt(run_dir / gtf.name)
        frames = sorted(set(gt[:, 0].astype(int)) | set(tr[:, 0].astype(int)))
        _, counts = sequence_data(gt, tr, frames)
        tot = sum(counts[c] for c in CLASSES)
        gt_m.append(tot[:, 0].mean()); pr_m.append(tot[:, 1].mean()); names.append(gtf.stem[3:10])
    fig, ax = plt.subplots(figsize=(5, 4.6))
    m = max(max(gt_m), max(pr_m)) * 1.08
    ax.plot([0, m], [0, m], "--", color="grey", lw=1)
    ax.scatter(gt_m, pr_m, s=40, color="#0072B2", zorder=3)
    ax.set_xlabel("mean ground-truth road users per frame"); ax.set_ylabel("mean tracked road users per frame")
    ax.set_xlim(0, m); ax.set_ylim(0, m); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "fig_counting_testdev.pdf"); plt.close(fig)


def tab_field(out: Path) -> None:
    """Field videos: final configuration vs the earlier VisDrone-DET + ByteTrack pipeline."""
    final = json.loads((ROOT / "results/mot/field/final/summary.json").read_text())["videos"]
    old = {json.loads(l)["clip"]: json.loads(l) for l in (ROOT / "results/video_metrics/main.jsonl").read_text().splitlines() if l.strip()}
    clip = {"A": "1", "B": "2", "C": "3", "D": "4", "E": "5", "F": "7", "G": "9"}
    rows = []
    for lab, c in clip.items():
        f, o = final[lab], old[c]
        rows.append(f"{lab} & {o['ids']:,} & {f['ids']:,} & {o['median_len']:g} & {f['median_len']:g} & "
                    f"{100 * o['short_share']:.0f} & {100 * f['short_share']:.0f} & {o['jitter']:.2f} & "
                    f"{f['jitter']:.2f} & {100 * f['share_dets_in_tracks_ge10']:.0f} & {f['fps_end_to_end']:.1f} \\\\")
    (out / "tab_field.tex").write_text("\n".join(rows) + "\n")


def fig_field(out: Path) -> None:
    """Annotated frames of the field videos (final configuration); portrait video B tall on the right."""
    fr = ROOT / "results/mot/field/final"
    land = ["A", "C", "D", "E", "F", "G"]
    fig = plt.figure(figsize=(12, 9.4))
    gs = fig.add_gridspec(3, 3, width_ratios=[1, 1, 0.62], wspace=0.04, hspace=0.12)
    for k, lab in enumerate(land):
        a = fig.add_subplot(gs[k // 2, k % 2]); a.imshow(plt.imread(fr / f"ann_{lab}.jpg"))
        a.set_title(f"({chr(97 + k)}) Video {lab}", fontsize=10); a.axis("off")
    a = fig.add_subplot(gs[:, 2]); a.imshow(plt.imread(fr / "ann_B.jpg"))
    a.set_title(f"({chr(97 + len(land))}) Video B", fontsize=10); a.axis("off")
    fig.savefig(out / "fig_field.pdf", bbox_inches="tight", dpi=200); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="results/paper_figures")
    args = ap.parse_args()
    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    data = tab_trackers("val", "detector_yolo11s_1280", out)
    tab_ablation("val", out)
    fig_trackers(data, out)
    tab_testdev(out)
    fig_counting(out)
    if (ROOT / "results/mot/field/final/summary.json").exists():
        tab_field(out)
        fig_field(out)
    print("wrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
