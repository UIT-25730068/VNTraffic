from collections import Counter
from typing import Dict, List, Optional, Tuple
from vntraffic import config
from vntraffic.taxonomy import VehicleClass

class VehicleTrack:
    """Đại diện cho 1 xe đang được theo dõi."""
    def __init__(self, tid: int, t_start: float, frame_idx: int = 0):
        self.tid = tid
        self.t_start = t_start
        self.last_frame = frame_idx
        self.votes: Counter = Counter()
        self.history: List[Tuple[float, float]] = []
        self.crossed: bool = False

    def add_observation(self, box: Tuple[float, float, float, float], vclass: VehicleClass, conf: float, frame_idx: int = 0):
        self.votes[vclass] += 1
        self.last_frame = frame_idx
        cx = (box[0] + box[2]) / 2.0
        cy = (box[1] + box[3]) / 2.0
        self.history.append((cx, cy))

    def last_box_center(self) -> Optional[Tuple[float, float]]:
        if not self.history:
            return None
        return self.history[-1]

    @property
    def vclass(self) -> VehicleClass:
        if not self.votes:
            from vntraffic.taxonomy import CAR
            return CAR
        return self.votes.most_common(1)[0][0]

    @property
    def confirmed(self) -> bool:
        return sum(self.votes.values()) >= config.MIN_HITS

class TrackBook:
    """Quản lý danh sách các vết xe và giải phóng vết cũ."""
    def __init__(self, ttl_frames: int = config.TRACK_TTL_FRAMES):
        self.ttl_frames = ttl_frames
        self.tracks: Dict[int, VehicleTrack] = {}

    def get(self, tid: int, t: float = 0.0, frame_idx: int = 0) -> VehicleTrack:
        if tid not in self.tracks:
            self.tracks[tid] = VehicleTrack(tid, t, frame_idx)
        return self.tracks[tid]

    def expire(self, current_frame: int, everything: bool = False) -> List[VehicleTrack]:
        expired = []
        to_delete = []
        for tid, tr in self.tracks.items():
            if everything or (current_frame - tr.last_frame > self.ttl_frames):
                if tr.confirmed:
                    expired.append(tr)
                to_delete.append(tid)
        for tid in to_delete:
            del self.tracks[tid]
        return expired
