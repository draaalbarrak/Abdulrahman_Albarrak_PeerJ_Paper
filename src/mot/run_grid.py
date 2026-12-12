"""run_grid.py — run a list of tracker configurations on cached detections, evaluate, and tabulate.

Each line of the spec file (JSON list) is {"dets": ..., "tracker": ..., "conf": ..., "set": {...}, "name": ...}.
Runs run_trackers.py and eval_mot.py for every entry that has not been evaluated yet, then writes
results/mot/eval/<split>/_table.csv with one row per evaluated run.

Usage:
    python src/mot/run_grid.py --split val --spec src/mot/specs/val_baseline.json
"""
from __future__ import annotations
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def run_name(e: dict) -> str:
    return e.get("name") or f"{e['tracker']}_c{e['conf']}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--spec", required=True)
    args = ap.parse_args()
    spec = json.loads(Path(args.spec).read_text())
    ev_dir = ROOT / "results/mot/eval" / args.split
    for e in spec:
        name = run_name(e)
        run = f"{e['dets']}/{name}"
        if (ev_dir / (run.replace("/", "__") + ".json")).exists():
            continue
        cmd = [sys.executable, str(ROOT / "src/mot/run_trackers.py"), "--split", args.split, "--dets", e["dets"],
               "--tracker", e["tracker"], "--conf", str(e["conf"]), "--name", name]
        if e.get("set"):
            cmd += ["--set"] + [f"{k}={json.dumps(v)}" for k, v in e["set"].items()]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            print(f"FAILED {run}\n{r.stderr[-1500:]}", flush=True)
            continue
        r = subprocess.run([sys.executable, str(ROOT / "src/mot/eval_mot.py"), "--split", args.split, "--run", run],
                           capture_output=True, text=True)
        print(r.stdout.strip() or f"EVAL FAILED {run}\n{r.stderr[-1500:]}", flush=True)

    rows = []
    for f in sorted(ev_dir.glob("*.json")):
        if f.name.startswith("_") or "__sanity" in f.name or f.name.startswith("_sanity"):
            continue
        r = json.loads(f.read_text())
        dets, name = r["run"].split("/", 1)
        sp = ROOT / "results/mot/tracks" / args.split / dets / name / "_speed.json"
        fps = json.loads(sp.read_text())["tracker_fps"] if sp.exists() else ""
        c, k, ca = r["combined"], r["counting"], r["class_avg"]
        rows.append({"dets": dets, "run": name, "HOTA": round(c["HOTA"], 2), "MOTA": round(c["MOTA"], 2),
                     "IDF1": round(c["IDF1"], 2), "DetA": round(c["DetA"], 2), "AssA": round(c["AssA"], 2),
                     "IDSW": c["IDSW"], "FP": c["FP"], "FN": c["FN"],
                     "HOTA_classavg": round(ca["HOTA"], 2), "MOTA_classavg": round(ca["MOTA"], 2),
                     "IDF1_classavg": round(ca["IDF1"], 2),
                     "count_MAE": round(k["MAE"], 3), "count_rel_err_pct": round(k["rel_error_pct"], 2),
                     "count_bias": round(k["bias"], 3), "tracker_fps": round(fps, 1) if fps != "" else ""})
    rows.sort(key=lambda x: -x["HOTA"])
    if rows:
        with open(ev_dir / "_table.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f"\n{len(rows)} runs -> {ev_dir / '_table.csv'}")
        for x in rows[:15]:
            print(f"  {x['dets']:24s} {x['run']:40s} HOTA {x['HOTA']:5.2f} MOTA {x['MOTA']:6.2f} IDF1 {x['IDF1']:5.2f} "
                  f"IDSW {x['IDSW']:5d} cntErr {x['count_rel_err_pct']:5.1f}%")


if __name__ == "__main__":
    main()
