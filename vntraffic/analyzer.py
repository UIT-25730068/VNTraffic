# vntraffic/analyzer.py
from typing import Dict, List
import cv2
import numpy as np
from vntraffic.detection import VehicleDetector
from vntraffic.geometry import CountingLine
from vntraffic.tracks import TrackBook


class VehicleView:
    def __init__(self, tid: int, vclass_name: str, box: tuple, is_crossing: bool = False, color: tuple = (0, 255, 0)):
        self.tid = tid
        self.vclass_name = vclass_name
        self.box = box
        self.is_crossing = is_crossing
        self.color = color


class TrafficAnalyzer:
    def __init__(self, detector: VehicleDetector, line: CountingLine):
        self.detector = detector
        self.line = line
        self.tracks = TrackBook()
        self.crossings: Dict[Tuple[str, str], int] = {}  # (Vclass, Direction) -> Count

    def process(self, frame: np.ndarray, t: float = 0.0) -> List[VehicleView]:
        views = []
        detections = self.detector.detect(frame)

        for det in detections:
            tr = self.tracks.get_or_create(det.track_id, t)

            p_prev = tr.get_bottom_center()
            tr.add_observation(det.box, det.vclass, det.conf, t)
            p_curr = tr.get_bottom_center()

            is_crossing = False
            if p_prev and p_curr:
                crossed, direction = self.line.check_cross(p_prev, p_curr)
                if crossed:
                    key = (tr.vclass.name_vn, direction)
                    self.crossings[key] = self.crossings.get(key, 0) + 1
                    is_crossing = True

            views.append(VehicleView(
                tid=tr.tid,
                vclass_name=tr.vclass.name_vn,
                box=det.box,
                is_crossing=is_crossing,
                color=det.vclass.color
            ))

        return views