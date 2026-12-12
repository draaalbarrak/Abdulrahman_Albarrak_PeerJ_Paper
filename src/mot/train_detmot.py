"""train_detmot.py — fine-tune the VisDrone YOLO11s detector on VisDrone-DET + VisDrone-MOT train frames.

Starts from weights/detector_yolo11s.pt (VisDrone-DET, 960 px) and trains at 1280 px, the inference
size used for tracking. Resumes automatically from last.pt if a previous run was interrupted.
VisDrone2019-MOT test-dev is not used (see configs/visdrone_det_mot.yaml).
"""
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/detect/runs/detect/results/runs/yolo11s_detmot_1280"


def main() -> None:
    last = RUN / "weights/last.pt"
    if last.exists():
        YOLO(str(last)).train(resume=True)
        return
    YOLO(str(ROOT / "weights/detector_yolo11s.pt")).train(
        data=str(ROOT / "configs/visdrone_det_mot.yaml"), epochs=30, imgsz=1280, batch=4, workers=4,
        patience=10, seed=42, deterministic=False, close_mosaic=5, cos_lr=True, lr0=0.005,
        warmup_epochs=1, project="runs/detect/results/runs", name="yolo11s_detmot_1280",
        exist_ok=True, plots=True)


if __name__ == "__main__":
    main()
