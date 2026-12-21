"""
Đèn tín hiệu giao thông và phát hiện xe VƯỢT ĐÈN ĐỎ.

SignalSource (ABC)  : cho biết đèn đang màu gì ở thời điểm t: 'do' | 'vang' | 'xanh' | None (chưa biết)
  VisionSignal      : nhìn màu đèn trong khung hình tại vị trí người dùng chọn (mỗi camera một vị trí khác nhau)
  ScheduleSignal    : lịch đèn đỏ do người dùng nhập theo giây của video, dùng khi camera KHÔNG thấy đèn
  ManualSignal      : người vận hành (hoặc bộ điều khiển đèn qua API) đặt đỏ/xanh trực tiếp
SignalMonitor       : ghép các nguồn theo thứ tự ưu tiên (thủ công, lịch, nhìn), chống nhấp nháy, nhớ đèn đỏ từ lúc nào
StopLine            : vạch dừng, kế thừa CountingLine, chỉ tính xe đi theo chiều TIẾN (từ phía camera vào ngã tư)
RedLightRule        : vượt đèn đỏ = xe cắt vạch dừng theo chiều tiến khi đèn đã đỏ đủ lâu

Mọi vị trí (đèn, vạch dừng) lưu theo tỉ lệ 0..1 của khung hình nên không phụ thuộc độ phân giải.
Vượt đèn VÀNG không bị tính. Rẽ phải khi đèn đỏ (được phép ở một số ngã tư) KHÔNG được phân biệt: cần người xem lại ảnh bằng chứng.
"""
from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod

import cv2
import numpy as np

from . import config
from .geometry import CountingLine

RED, YELLOW, GREEN = 'do', 'vang', 'xanh'
NAMES = {RED: 'đỏ', YELLOW: 'vàng', GREEN: 'xanh'}


def parse_point(text: str) -> tuple[float, float]:
    """'0.97,0.36' (tỉ lệ 0..1 của khung hình) thành (x, y)."""
    try:
        x, y = (float(v) for v in str(text).replace(';', ',').split(','))
    except ValueError:
        raise ValueError("Vị trí đèn phải có dạng x,y (tỉ lệ 0 đến 1 của khung hình)")
    if not (0 <= x <= 1 and 0 <= y <= 1):
        raise ValueError("Vị trí đèn phải nằm trong khung hình (0 đến 1)")
    return x, y


def parse_line(text: str) -> tuple[tuple[float, float], tuple[float, float]]:
    """'0.1,0.8,0.9,0.8' (tỉ lệ 0..1) thành ((x1, y1), (x2, y2))."""
    try:
        x1, y1, x2, y2 = (float(v) for v in str(text).replace(';', ',').split(','))
    except ValueError:
        raise ValueError("Vạch dừng phải có dạng x1,y1,x2,y2 (tỉ lệ 0 đến 1 của khung hình)")
    if not all(0 <= v <= 1 for v in (x1, y1, x2, y2)) or (x1, y1) == (x2, y2):
        raise ValueError("Vạch dừng phải nằm trong khung hình và hai đầu phải khác nhau")
    return (x1, y1), (x2, y2)


def parse_schedule(text: str) -> list[tuple[float, float]]:
    """'0-35, 60-95' (giây của video) thành [(0, 35), (60, 95)]. Giới hạn 200 khoảng."""
    out = []
    for part in re.split(r'[,;]', text or ''):
        part = part.strip()
        if not part:
            continue
        m = re.fullmatch(r'(\d+(?:\.\d+)?)\s*(?:-|den|đến)\s*(\d+(?:\.\d+)?)', part)
        if not m or float(m.group(1)) >= float(m.group(2)):
            raise ValueError(f"Lịch đèn đỏ sai ở '{part[:20]}': mỗi khoảng có dạng bắt đầu-kết thúc (giây), vd. 0-35, 60-95")
        a, b = float(m.group(1)), float(m.group(2))
        if not (math.isfinite(a) and math.isfinite(b)) or b > 1e7:
            raise ValueError(f"Lịch đèn đỏ sai ở '{part[:20]}': thời gian quá lớn")
        out.append((a, b))
    if len(out) > 200:
        raise ValueError("Lịch đèn đỏ tối đa 200 khoảng")
    return out


class SignalSource(ABC):
    hold = 0.0                       # giây: màu mới phải giữ ổn định ngần ấy lâu mới được công nhận (chống nhấp nháy)
    kind = ''

    @abstractmethod
    def state(self, frame: np.ndarray, t: float) -> str | None:
        ...

    @abstractmethod
    def describe(self) -> str:
        ...


class VisionSignal(SignalSource):
    """
    Nhìn màu đèn trong một vùng quanh điểm (fx, fy). Hộp đèn thường có 3 bóng xếp dọc nên vùng cao hơn rộng. Bóng sáng bị cháy
    thành tâm vàng trắng có quầng màu đèn, vì vậy đếm điểm ảnh sáng và có màu (S, V cao) theo dải hue: đỏ, vàng, xanh (kể cả xanh lơ).
    """
    kind = 'nhìn đèn'
    hold = 0.6
    HALF_W, HALF_H = 0.02, 0.075      # nửa bề ngang và nửa chiều cao của vùng, theo tỉ lệ khung hình
    MIN_PIXELS = 12
    MAX_GREEN_AREA = 0.3              # đèn xanh (kể cả quầng) chiếm tối đa 30% vùng; đo thực tế khoảng 10%

    def __init__(self, x: float, y: float):
        self.x, self.y = x, y

    def counts(self, frame: np.ndarray) -> dict[str, int]:
        h, w = frame.shape[:2]
        cx, cy, hx, hy = int(self.x * w), int(self.y * h), max(4, int(self.HALF_W * w)), max(6, int(self.HALF_H * h))
        roi = frame[max(0, cy - hy):cy + hy, max(0, cx - hx):cx + hx]
        if roi.size == 0:
            return {RED: 0, YELLOW: 0, GREEN: 0}
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        hue, sat, val = hsv[..., 0].astype(int), hsv[..., 1], hsv[..., 2]
        lit = (sat > 70) & (val > 140)
        green = lit & (hue >= 40) & (hue <= 100)               # xanh lá đến xanh lơ của đèn; trời xanh (hue khoảng 105) nằm ngoài dải
        if green.mean() > self.MAX_GREEN_AREA:                  # vùng xanh rộng là trời hay biển hiệu, đèn chỉ chiếm một phần nhỏ của vùng
            green = np.zeros_like(green)
        return {RED: int((lit & ((hue < 8) | (hue >= 165))).sum()), YELLOW: int((lit & (hue >= 12) & (hue <= 35)).sum()), GREEN: int(green.sum())}

    def state(self, frame, t):
        c = self.counts(frame)
        if c[YELLOW] > 2 * c[RED] and c[YELLOW] >= self.MIN_PIXELS:      # đèn đỏ có tâm vàng trắng nên vàng phải áp đảo hẳn mới là đèn vàng
            return YELLOW
        best = max((RED, GREEN), key=c.get)
        return best if c[best] >= self.MIN_PIXELS else None

    def describe(self):
        return f'{self.kind} tại ({self.x:.2f}, {self.y:.2f})'


class ScheduleSignal(SignalSource):
    kind = 'lịch'

    def __init__(self, intervals: list[tuple[float, float]]):
        self.intervals = intervals

    def state(self, frame, t):
        return RED if any(a <= t < b for a, b in self.intervals) else GREEN

    def describe(self):
        return 'lịch đỏ ' + ', '.join(f'{a:g}-{b:g}s' for a, b in self.intervals[:6]) + (' ...' if len(self.intervals) > 6 else '')


class ManualSignal(SignalSource):
    kind = 'thủ công'

    def __init__(self, color: str):
        if color not in (RED, GREEN):
            raise ValueError("Đèn thủ công phải là do hoặc xanh")
        self.color = color

    def state(self, frame, t):
        return self.color

    def describe(self):
        return f'thủ công: {NAMES[self.color]}'


class SignalMonitor:
    """Chọn nguồn đầu tiên cho kết quả (thứ tự ưu tiên), chống nhấp nháy, nhớ đèn đỏ từ lúc nào."""

    def __init__(self, sources: list[SignalSource]):
        self.sources = sources
        self.state: str | None = None
        self.since = 0.0
        self.active: SignalSource | None = None
        self._cand, self._cand_t = None, 0.0

    def update(self, frame: np.ndarray, t: float) -> str | None:
        raw, self.active = None, None
        for src in self.sources:
            raw = src.state(frame, t)
            if raw is not None:
                self.active = src
                break
        if raw is None:
            return self.state
        if raw != self._cand:
            self._cand, self._cand_t = raw, t
        hold = self.active.hold
        if raw != self.state and (t - self._cand_t >= hold or self.state is None):
            self.state, self.since = raw, self._cand_t
        return self.state

    def red_for(self, t: float) -> float:
        return t - self.since if self.state == RED else 0.0

    @property
    def red_now(self) -> bool:
        """Đang đỏ và chưa thấy màu khác xuất hiện: đèn vừa chuyển sang xanh nhưng còn trong thời gian giữ chống nhấp nháy thì KHÔNG còn tính là đỏ."""
        return self.state == RED and (self._cand is None or self._cand == RED)

    def describe(self) -> str:
        if self.state is None:
            return 'chưa nhận được đèn'
        return f'đèn {NAMES[self.state]} ({self.active.describe() if self.active else ""})'


class StopLine(CountingLine):
    """Vạch dừng: chỉ xe đi theo chiều TIẾN (hướng lên phía trên khung hình, ra xa camera) mới tính khi cắt vạch. Vạch gần dọc: chiều tiến là bên trái hướng vẽ từ điểm 1 đến điểm 2."""

    def __init__(self, a, b):
        super().__init__(a, b)
        dx, dy = b[0] - a[0], b[1] - a[1]
        n = (dx * dx + dy * dy) ** 0.5 or 1.0
        nx, ny = dy / n, -dx / n                           # pháp tuyến bên TRÁI hướng vẽ a thành b
        if abs(ny) >= 0.3 and ny > 0:                      # vạch không quá dọc: chọn pháp tuyến hướng lên trên khung hình
            nx, ny = -nx, -ny
        self.forward = (nx, ny)                            # vạch gần dọc: chiều tiến là bên trái hướng vẽ (ổn định, không lật theo vài pixel)

    def crossed_forward(self, p, q) -> bool:
        move = (q[0] - p[0]) * self.forward[0] + (q[1] - p[1]) * self.forward[1]
        return move > 0 and self.crossed(p, q)


class RedLightRule:
    """Vượt đèn đỏ: cắt vạch dừng theo chiều tiến khi đèn ĐÃ đỏ ít nhất RED_GRACE_S giây (xe đã vào ngã tư lúc đèn vừa đổi không bị tính)."""

    def __init__(self, monitor: SignalMonitor, line: StopLine):
        self.monitor, self.line = monitor, line

    def update(self, frame, t) -> None:
        self.monitor.update(frame, t)

    def violation(self, p, q, t) -> bool:
        return self.monitor.red_now and self.monitor.red_for(t) >= config.RED_GRACE_S and self.line.crossed_forward(p, q)
