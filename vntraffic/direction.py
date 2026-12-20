"""Phát hiện xe đi ngược chiều từ quỹ đạo điểm đáy giữa của hộp xe."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite

Point = tuple[float, float]
FLOW_MIN_MOVE = 1.2
FLOW_JUMP = 2.0
FLOW_WRONG_COS = -0.5
FLOW_STREAK = 3


class FixedFlow:
    """Hướng hợp lệ trong ảnh: trục x sang phải, trục y xuống dưới."""

    def __init__(self, dx: float, dy: float):
        length = hypot(dx, dy)
        if not isfinite(length) or length == 0:
            raise ValueError("Hướng lưu thông phải là véc-tơ hữu hạn và khác 0")
        self.direction = (dx / length, dy / length)


class LearnedFlow:
    """Học hướng chủ đạo từ các xe đã đi đủ xa, mỗi ID góp một mẫu."""

    def __init__(self, min_tracks: int = 12, min_agreement: float = 0.6, max_tracks: int = 60):
        if not 2 <= min_tracks <= max_tracks or not 0 < min_agreement <= 1:
            raise ValueError("Số mẫu và ngưỡng đồng thuận không hợp lệ")
        self.min_tracks = min_tracks
        self.min_agreement = min_agreement
        self.max_tracks = max_tracks
        self._tracks: set[int] = set()
        self._sum = (0.0, 0.0)

    def observe(self, track_id: int, movement: Point) -> None:
        if track_id in self._tracks or len(self._tracks) >= self.max_tracks:
            return
        dx, dy = movement
        length = hypot(dx, dy)
        if not isfinite(length) or length == 0:
            return
        self._tracks.add(track_id)
        self._sum = (self._sum[0] + dx / length, self._sum[1] + dy / length)

    @property
    def direction(self) -> Point | None:
        count = len(self._tracks)
        sx, sy = self._sum
        length = hypot(sx, sy)
        if count < self.min_tracks or length < count * self.min_agreement:
            return None
        return sx / length, sy / length


@dataclass
class _Trajectory:
    start: Point
    latest: Point
    wrong_checks: int = 0


class FlowRule:
    """Theo dõi hướng xe theo từng nguồn video và chốt sau ba lần xét liên tiếp."""

    def __init__(self, flow: FixedFlow | LearnedFlow):
        self.flow = flow
        self._previous: dict[int, _Trajectory] = {}
        self._active: dict[int, _Trajectory] = {}
        self._time: float | None = None

    def begin_frame(self, time: float) -> None:
        """Bỏ quỹ đạo gián đoạn khi mất dấu xe hoặc khi phát lại video."""
        self._previous = self._active if self._time is None or time >= self._time else {}
        self._active = {}
        self._time = time

    def is_wrong_way(self, track_id: int, point: Point, box_height: float) -> bool:
        if not all(map(isfinite, (*point, box_height))) or box_height <= 0:
            return False

        trajectory = self._previous.get(track_id)
        if trajectory is None or hypot(point[0] - trajectory.latest[0],
                                       point[1] - trajectory.latest[1]) > FLOW_JUMP * box_height:
            self._active[track_id] = _Trajectory(point, point)
            return False

        self._active[track_id] = trajectory
        trajectory.latest = point
        if trajectory.wrong_checks >= FLOW_STREAK:
            return True

        dx, dy = point[0] - trajectory.start[0], point[1] - trajectory.start[1]
        length = hypot(dx, dy)
        if length < FLOW_MIN_MOVE * box_height:
            trajectory.wrong_checks = 0
            return False

        if isinstance(self.flow, LearnedFlow):
            self.flow.observe(track_id, (dx, dy))
        allowed = self.flow.direction
        wrong = allowed is not None and (dx * allowed[0] + dy * allowed[1]) / length <= FLOW_WRONG_COS
        trajectory.wrong_checks = trajectory.wrong_checks + 1 if wrong else 0
        return trajectory.wrong_checks >= FLOW_STREAK
