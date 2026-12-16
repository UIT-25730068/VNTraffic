# vntraffic/tracks.py
from typing import Dict, Optional, Tuple, List
from vntraffic.taxonomy import VehicleClass

class VehicleTrack:
    def __init__(self, tid: int, first_seen_time: float = 0.0):
        self.tid = tid
        self.first_seen = first_seen_time
        self.last_seen = first_seen_time
        self.boxes: List[Tuple[float, float, float, float]] = []
        self.vclass: Optional[VehicleClass] = None
        self.conf_history: List[float] = []

    def add_observation(self, box: Tuple[float, float, float, float], vclass: VehicleClass, conf: float, t: float = 0.0):
        self.boxes.append(box)
        self.conf_history.append(conf)
        self.vclass = vclass
        self.last_seen = t

    def get_bottom_center(self) -> Optional[Tuple[float, float]]:
        """Lấy tọa độ điểm đáy giữa của bounding box (vị trí tiếp xúc mặt đường)."""
        if not self.boxes:
            return None
        x1, y1, x2, y2 = self.boxes[-1]
        return ((x1 + x2) / 2.0, y2)

    def get_prev_bottom_center(tuple) -> Optional[Tuple[float, float]]:
        if len(self.boxes) < 2:
            return None
        x1, y1, x2, y2 = self.boxes[-2]
        return ((x1 + x2) / 2.0, y2)

class TrackBook:
    def __init__(self, ttl_frames: int = 30):
        self.tracks: Dict[int, VehicleTrack] = {}
        self.ttl_frames = ttl_frames

    def get_or_create(self, tid: int, t: float = 0.0) -> VehicleTrack:
        if tid not in self.tracks:
            self.tracks[tid] = VehicleTrack(tid, t)
        return self.tracks[tid]

    def expire(self, current_frame_idx: int):
        """Dọn dẹp các vết xe không còn xuất hiện."""
        # Giữ lại các track còn active
        pass