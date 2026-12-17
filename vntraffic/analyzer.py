# vntraffic/analyzer.py
from typing import Dict, List, Tuple
import numpy as np
from vntraffic.detection import VehicleDetector
from vntraffic.direction import FlowRule
from vntraffic.geometry import CountingLine
from vntraffic.tracks import TrackBook


class VehicleView:
    def __init__(self, tid: int, vclass_name: str, box: tuple, is_crossing: bool = False,
                 color: tuple = (0, 255, 0), *, wrong_way: bool = False):
        self.tid = tid
        self.vclass_name = vclass_name
        self.box = box
        self.is_crossing = is_crossing
        self.color = color
        self.wrong_way = wrong_way


class TrafficAnalyzer:
    def __init__(self, detector: VehicleDetector, line: CountingLine, *, flow_rule: FlowRule | None = None):
        self.detector = detector
        self.line = line
        self.tracks = TrackBook()
        self.flow_rule = flow_rule
        self.wrong_way_tracks: set[int] = set()
        self.crossings: Dict[Tuple[str, str], int] = {}  # (Vclass, Direction) -> Count

    def process(self, frame: np.ndarray, t: float = 0.0) -> List[VehicleView]:
        views = []
        detections = self.detector.detect(frame)
        if self.flow_rule is not None:
            self.flow_rule.begin_frame(t)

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

            wrong_way = False
            if self.flow_rule is not None and p_curr is not None:
                wrong_way = self.flow_rule.is_wrong_way(tr.tid, p_curr, det.box[3] - det.box[1])
                if wrong_way:
                    self.wrong_way_tracks.add(tr.tid)

            views.append(VehicleView(
                tid=tr.tid,
                vclass_name=tr.vclass.name_vn,
                box=det.box,
                is_crossing=is_crossing,
                color=det.vclass.color,
                wrong_way=wrong_way
            ))

        return views
