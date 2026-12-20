import os
from pathlib import Path
from dataclasses import dataclass

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
WEIGHTS_DIR = DATA_DIR / "weights"
SAMPLES_DIR = DATA_DIR / "samples"
OUT_DIR = DATA_DIR / "out"

MIN_HITS = 3               # Khung hình tối thiểu để xác nhận xe
TRACK_TTL_FRAMES = 95       # Khung hình vắng mặt tối đa trước khi chốt xe
DET_MAX_SIDE = 1600         # Giới hạn kích thước khung hình suy luận

@dataclass
class AnalyzerOptions:
    detector: str = "vn"     # "vn" (YOLO11n VN) hoặc "coco" (YOLOv8n COCO)
    imgsz: int = 640
    conf: float = 0.25
    flow: str = "off"

def ensure_dirs():
    for d in [DATA_DIR, WEIGHTS_DIR, SAMPLES_DIR, OUT_DIR]:
        os.makedirs(d, exist_ok=True)
