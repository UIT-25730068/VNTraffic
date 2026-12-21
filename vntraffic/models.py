"""
ModelHub: kho model dùng chung. Model nặng (đọc biển, tinh chỉnh loại xe, khử mờ, siêu phân giải) chỉ nạp 1 lần, lúc cần,
rồi chia sẻ cho mọi nguồn video. Riêng detector phải có bản riêng cho từng nguồn vì ByteTrack giữ trạng thái theo dõi.
"""
from __future__ import annotations

import threading

from .config import AnalyzerOptions
from .detection import Oiv7Refiner, VehicleDetector, get_device, make_detector
from .plates.reader import FastAlprReader, PlateReader, RapidTextReader, TextReader
from .plates.restore import (ClassicalEnhancer, GuardedRestorer, NAFNetDeblurer, PlateRestorer, RealESRGANRestorer)


class ModelHub:
    def __init__(self, device=None):
        self.device = device or get_device()
        self.infer_lock = threading.Lock()        # 1 lượt suy luận tại một thời điểm: tổng FPS chia cho số nguồn
        self._lock = threading.Lock()
        self._cache: dict[str, object] = {}

    def _get(self, key, factory):
        with self._lock:
            if key not in self._cache:
                self._cache[key] = factory()
            return self._cache[key]

    def detector(self, options: AnalyzerOptions) -> VehicleDetector:
        return make_detector(options.detector, self.device, options.imgsz, options.conf)

    def reader(self) -> PlateReader:
        return self._get('reader', FastAlprReader)

    def body_reader(self) -> TextReader | None:
        """Đọc số sơn thùng xe tải. Thiếu thư viện rapidocr-onnxruntime thì tắt tính năng này (in cảnh báo), không làm hỏng cả nguồn."""
        def make():
            try:
                return RapidTextReader()
            except ImportError:
                print("[WARN] Chưa cài rapidocr-onnxruntime: tắt đọc số sơn trên thùng xe tải (pip install rapidocr-onnxruntime)")
                return None
        return self._get('body', make)

    def refiner(self) -> Oiv7Refiner:
        return self._get('refiner', lambda: Oiv7Refiner(self.device))

    def deblurrer(self) -> GuardedRestorer:
        return self._get('deblur', lambda: GuardedRestorer(NAFNetDeblurer()))

    def superres(self) -> RealESRGANRestorer:
        return self._get('sr', lambda: RealESRGANRestorer(self.device))

    def restorer(self, options: AnalyzerOptions) -> PlateRestorer:
        return PlateRestorer(ClassicalEnhancer(),
                             deblurrer=self.deblurrer() if options.deblur else None,
                             sr=self.superres() if options.ai_sr else None)
