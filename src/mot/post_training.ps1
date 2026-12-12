# Everything that runs after the DET+MOT detector has been trained.
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$venv = "python"   # environment with boxmot + trackeval
$best = "runs/detect/runs/detect/results/runs/yolo11s_detmot_1280/weights/best.pt"
Copy-Item $best "weights/detector_yolo11s_detmot.pt" -Force

"== cache detections"
python src/mot/cache_detections.py --split val --weights weights/detector_yolo11s_detmot.pt --tag detmot_yolo11s --imgsz 1280 --half
python src/mot/cache_detections.py --split test-dev --weights weights/detector_yolo11s_detmot.pt --tag detmot_yolo11s --imgsz 1280 --half
python src/mot/cache_detections.py --split test-dev --weights weights/detector_yolo11s.pt --tag detector_yolo11s --imgsz 1280 --half
python src/mot/cache_detections.py --split test-dev --weights yolo11s.pt --tag coco_yolo11s --imgsz 1280 --half

"== detector validation on VisDrone-DET val (1280)"
python -c "from ultralytics import YOLO; [print(w, YOLO(w).val(data='configs/visdrone.yaml', imgsz=1280, batch=8, plots=False, verbose=False).box.map50) for w in ('weights/detector_yolo11s.pt','weights/detector_yolo11s_detmot.pt')]"

"== trackers on val with the new detector"
& $venv src/mot/run_grid.py --split val --spec src/mot/specs/val_detmot.json
"== counting from detections (val, choose tau)"
& $venv src/mot/eval_det_count.py --split val --dets detmot_yolo11s_1280
"== test-dev"
& $venv src/mot/run_grid.py --split test-dev --spec src/mot/specs/testdev.json
"== DONE"
