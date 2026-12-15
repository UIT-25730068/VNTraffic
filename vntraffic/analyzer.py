from typing import Dict, List, Tuple
import cv2
import numpy as np
from vntraffic.config import AnalyzerOptions
from vntraffic.detection import VehicleDetector
from vntraffic.geometry import CountingLine
from vntraffic.tracks import TrackBook, VehicleTrack

class VehicleView:
    def __init__(self, tid: int, vclass_name: str, box: Tuple[float, float, float, float], is_crossing: bool = False):
        self.tid = tid
        self.vclass_name = vclass_name
        self.box = box
        self.is_crossing = is_crossing

class TrafficAnalyzer:
    """Bộ phân tích trung tâm bản Base."""
    def __init__(self, detector: VehicleDetector, line: CountingLine, options: AnalyzerOptions = None):
        self.detector = detector
        self.line = line
        self.options = options or AnalyzerOptions()
        self._tracks = TrackBook()
        self._crossings: Dict[Tuple[str, str], int] = {}
        self.frame_count = 0

    @property
    def crossings(self) -> Dict[Tuple[str, str], int]:
        return self._crossings

    def process(self, frame: np.ndarray, t: float = 0.0) -> List[VehicleView]:
        self.frame_count += 1
        views = []
        detections = self.detector.detect(frame)

        for det in detections:
            tr = self._tracks.get(det.track_id, t, self.frame_count)
            p_prev = tr.last_box_center()
            tr.add_observation(det.box, det.vclass, det.conf, self.frame_count)
            p_curr = tr.last_box_center()

            is_crossing = False
            if p_prev and p_curr and not tr.crossed:
                crossed, direction = self.line.check_cross(p_prev, p_curr)
                if crossed:
                    tr.crossed = True
                    key = (tr.vclass.name_vn, direction)
                    self._crossings[key] = self._crossings.get(key, 0) + 1
                    is_crossing = True

            views.append(VehicleView(tr.tid, tr.vclass.name_vn, det.box, is_crossing))

        self._tracks.expire(self.frame_count)
        return views

    def draw(self, frame: np.ndarray, views: List[VehicleView]):
        self.line.draw(frame)
        for v in views:
            x1, y1, x2, y2 = map(int, v.box)
            color = (0, 0, 255) if v.is_crossing else (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"#{v.tid} {v.vclass_name}"
            cv2.putText(frame, label, (x1, max(20, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
