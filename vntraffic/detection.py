"""
Phát hiện + theo dõi xe và tinh chỉnh loại xe.

VehicleDetector (ABC)  - detect(frame) trả về list[Detection] đã có ID theo dõi
  YoloTracker          - YOLO + ByteTrack (dùng chung logic)
    CocoDetector       - yolov8n COCO gốc: xe đạp, ô tô, xe máy, xe buýt, xe tải
    VnDetector         - YOLO11n tinh chỉnh cho giao thông Việt Nam (danny2507/vn-vehicle-yolo11n): car/motorbike/bus/truck
ClassRefiner (ABC)     - nhìn kỹ ảnh cắt của 1 xe để đổi loại (tuỳ chọn)
  Oiv7Refiner          - YOLOv8s Open Images V7: taxi, xe van, xe cứu thương, limousine
"""
from __future__ import annotations

import os
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config
from .taxonomy import (REFINE_FROM, CocoMapper, LabelMapper, Oiv7Mapper, VehicleClass, VnMapper)
from .utils import ensure_file

os.environ.setdefault('ULTRALYTICS_SAFE_LOAD', '1')   # nạp .pt bằng weights_only + danh sách lớp cho phép (không chạy mã pickle tuỳ ý)


def get_device():
    import torch
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


@dataclass
class Detection:
    track_id: int
    box: tuple[int, int, int, int]
    conf: float
    vclass: VehicleClass


class VehicleDetector(ABC):
    """Giao diện chung của bộ phát hiện xe."""
    name = 'base'

    @abstractmethod
    def detect(self, frame: np.ndarray, hires: bool = False) -> list[Detection]:
        """hires=True: khung gốc rất lớn (xe ở xa rất nhỏ), dùng cỡ ảnh suy luận lớn hơn."""
        ...


class YoloTracker(VehicleDetector):
    """YOLO (ultralytics) + ByteTrack. Lớp con khai báo weights, url, mapper và cỡ ảnh/ngưỡng mặc định."""
    WEIGHTS: Path = config.COCO_WEIGHTS
    URL: str = config.COCO_URL
    SHA256: str = config.COCO_SHA256
    MAPPER: type[LabelMapper] = CocoMapper
    DEFAULT_IMGSZ, DEFAULT_CONF, HIRES_IMGSZ = 640, 0.25, 960
    TRACKER: str = 'bytetrack.yaml'

    def __init__(self, device=None, imgsz: int | None = None, conf: float | None = None):
        from ultralytics import YOLO
        self.device = device or get_device()
        self.yolo_device = 0 if self.device.type == 'cuda' else self.device.type
        self.model = YOLO(str(ensure_file(self.WEIGHTS, self.URL, self.SHA256)))
        self.mapper = self.MAPPER()
        self.class_ids = self.mapper.class_ids(self.model.names)
        self.auto_imgsz = imgsz is None                 # người dùng không ép cỡ thì được tự nâng khi khung rất lớn
        self.imgsz, self.conf = imgsz or self.DEFAULT_IMGSZ, conf or self.DEFAULT_CONF

    def detect(self, frame, hires=False):
        size = self.HIRES_IMGSZ if (hires and self.auto_imgsz) else self.imgsz
        r = self.model.track(frame, persist=True, tracker=self.TRACKER, classes=self.class_ids, imgsz=size,
                             conf=self.conf, device=self.yolo_device, agnostic_nms=True, verbose=False)[0]
        if r.boxes.id is None:
            return []
        out = []
        for box, tid, c, cf in zip(r.boxes.xyxy.cpu().numpy().astype(int), r.boxes.id.int().cpu().numpy(),
                                   r.boxes.cls.int().cpu().numpy(), r.boxes.conf.cpu().numpy()):
            vc = self.mapper.map(self.model.names[int(c)])
            if vc is not None:
                out.append(Detection(int(tid), tuple(int(v) for v in box), float(cf), vc))
        return out


class CocoDetector(YoloTracker):
    name = 'coco'


class VnDetector(YoloTracker):
    """
    Model được huấn luyện trên camera giao thông TP.HCM (mưa, đêm, sương mù): hợp xe máy dày đặc. Đo trên 3 clip: phát hiện nhiều
    gấp 1,6 đến 3,7 lần COCO 640 (1080p 141 so với 55 xe, 4K 67 so với 18, clip tối 29 so với 18), kèm ByteTrack chỉnh cho cảnh đông.
    """
    name = 'vn'
    WEIGHTS, URL, SHA256, MAPPER = config.VN_WEIGHTS, config.VN_URL, config.VN_SHA256, VnMapper
    DEFAULT_IMGSZ, DEFAULT_CONF, HIRES_IMGSZ = 960, 0.25, 1280
    TRACKER = str(config.TRACKER_DENSE)


DETECTORS: dict[str, type[YoloTracker]] = {CocoDetector.name: CocoDetector, VnDetector.name: VnDetector}


def make_detector(kind: str, device=None, imgsz=None, conf=None) -> YoloTracker:
    if kind not in DETECTORS:
        raise ValueError(f"Detector không hợp lệ: {kind} (chọn {', '.join(DETECTORS)})")
    return DETECTORS[kind](device, imgsz, conf)


class ClassRefiner(ABC):
    """Nhìn ảnh cắt của 1 xe, trả về (loại xe mịn hơn, độ tin cậy) hoặc (None, 0) nếu không chắc."""

    @abstractmethod
    def refine(self, frame: np.ndarray, box: tuple[int, int, int, int], base: VehicleClass) -> tuple[VehicleClass | None, float]:
        ...


class Oiv7Refiner(ClassRefiner):
    """Chạy YOLOv8s Open Images V7 trên ảnh cắt của xe. Chỉ cho đổi trong nhóm cho phép (REFINE_FROM)."""
    MIN_SIDE = 40

    def __init__(self, device=None, shared_lock: threading.Lock | None = None):
        from ultralytics import YOLO
        self.device = device or get_device()
        self.yolo_device = 0 if self.device.type == 'cuda' else self.device.type
        self.model = YOLO(str(ensure_file(config.OIV7_WEIGHTS, config.OIV7_URL, config.OIV7_SHA256)))
        self.mapper = Oiv7Mapper()
        self.class_ids = self.mapper.class_ids(self.model.names)
        self.lock = shared_lock or threading.Lock()

    def refine(self, frame, box, base):
        allowed = REFINE_FROM.get(base.key)
        if not allowed:
            return None, 0.0
        x1, y1, x2, y2 = box
        h, w = frame.shape[:2]
        px, py = int(0.1 * (x2 - x1)), int(0.1 * (y2 - y1))
        crop = frame[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)]
        if min(crop.shape[:2]) < self.MIN_SIDE:
            return None, 0.0
        with self.lock:
            r = self.model.predict(crop, classes=self.class_ids, imgsz=320, conf=0.25, device=self.yolo_device,
                                   verbose=False)[0]
        best, best_conf = None, 0.0
        for c, cf in zip(r.boxes.cls.int().cpu().numpy(), r.boxes.conf.cpu().numpy()):
            vc = self.mapper.map(self.model.names[int(c)])
            if vc is not None and vc.key in allowed and float(cf) > best_conf:
                best, best_conf = vc, float(cf)
        return best, best_conf
