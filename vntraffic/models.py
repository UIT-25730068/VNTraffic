"""
ModelHub: nơi tạo detector cho các nguồn video. Mỗi nguồn có detector riêng vì ByteTrack giữ trạng thái theo dõi.
"""
from __future__ import annotations

import threading

import torch

from . import config
from .detection import CocoDetector, VehicleDetector, VnDetector


class ModelHub:
    def __init__(self, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')   # giống cách ultralytics tự chọn
        self.infer_lock = threading.Lock()        # 1 lượt suy luận tại một thời điểm: tổng FPS chia cho số nguồn

    def detector(self, options: config.AnalyzerOptions) -> VehicleDetector:
        if options.detector == 'coco':
            return CocoDetector(str(config.BASE_DIR / 'yolov8n.pt'), conf=options.conf)
        weights = config.WEIGHTS_DIR / 'vn_vehicles.pt'
        if not weights.is_file():
            raise ValueError("Chưa có file data/weights/vn_vehicles.pt, hãy chọn model COCO")
        return VnDetector(str(weights), conf=options.conf)
