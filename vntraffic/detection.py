# vntraffic/detection.py
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
from ultralytics import YOLO
from vntraffic.taxonomy import LabelMapper, VnMapper, CocoMapper, VehicleClass

@dataclass
class Detection:
    track_id: int
    box: Tuple[float, float, float, float]
    conf: float
    vclass: VehicleClass

class VehicleDetector(ABC):
    @abstractmethod
    def detect(self, frame: np.ndarray) -> List[Detection]:
        pass

class YoloTracker(VehicleDetector):
    def __init__(self, model_path: str, mapper: LabelMapper, conf: float = 0.25):
        self.model = YOLO(model_path)
        self.mapper = mapper
        self.conf = conf

    def detect(self, frame: np.ndarray) -> List[Detection]:
        # Gợi ý: Dùng persist=True để ByteTrack duy trì ID qua các khung hình
        results = self.model.track(
            frame, 
            persist=True, 
            tracker="bytetrack.yaml", 
            conf=self.conf, 
            verbose=False
        )
        
        detections = []
        if not results or len(results) == 0:
            return detections

        res = results[0]
        if res.boxes is None or res.boxes.id is None:
            return detections

        boxes = res.boxes.xyxy.cpu().numpy()
        track_ids = res.boxes.id.cpu().numpy().astype(int)
        clss = res.boxes.cls.cpu().numpy().astype(int)
        confs = res.boxes.conf.cpu().numpy()

        for box, tid, cls_id, conf in zip(boxes, track_ids, clss, confs):
            raw_label = res.names.get(cls_id, "")
            vclass = self.mapper.map(raw_label)
            if vclass:
                detections.append(Detection(
                    track_id=int(tid), 
                    box=tuple(box), 
                    conf=float(conf), 
                    vclass=vclass
                ))
        return detections

class VnDetector(YoloTracker):
    def __init__(self, weights_path: str = "data/weights/vn_vehicles.pt", conf: float = 0.25):
        super().__init__(weights_path, VnMapper(), conf)

class CocoDetector(YoloTracker):
    def __init__(self, weights_path: str = "yolov8n.pt", conf: float = 0.25):
        super().__init__(weights_path, CocoMapper(), conf)