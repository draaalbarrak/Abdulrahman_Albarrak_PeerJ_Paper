# Cache detections for one split with every detector / input size used in the paper.
# Usage: powershell -File src/mot/cache_all.ps1 -Split val
param([string]$Split = "val")
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$runs = @(
    @("weights/detector_yolo11s.pt", "detector_yolo11s", 1280),
    @("weights/detector_yolo11s.pt", "detector_yolo11s", 960),
    @("weights/detector_yolo11s.pt", "detector_yolo11s", 1600),
    @("weights/detector_yolo11s.pt", "detector_yolo11s", 1920),
    @("weights/detector_yolo11n.pt", "detector_yolo11n", 1280),
    @("yolo11s.pt", "coco_yolo11s", 1280)
)
foreach ($r in $runs) {
    python src/mot/cache_detections.py --split $Split --weights $r[0] --tag $r[1] --imgsz $r[2] --half 2>&1 |
        Select-String -NotMatch "WARN" | Select-Object -Last 2
}
