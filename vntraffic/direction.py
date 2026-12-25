"""
Chiều đi của dòng xe và phát hiện xe đi NGƯỢC CHIỀU.

FlowRule (ABC)  : biết "chiều đúng" của dòng xe; wrong(vec) cho biết 1 chuyển động có ngược chiều đó không
  FixedFlow     : chiều do người dùng chọn theo khung hình (xuống, lên, trái, phải)
  LearnedFlow   : tự học chiều chủ đạo từ những xe đầu tiên; đường hai chiều (không có chiều chủ đạo) thì không kết luận

Ngược chiều = hướng đi lệch từ 120 độ so với chiều đúng. Xe chuyển làn, rẽ nhẹ (lệch khoảng 90 độ) không bị tính.
Đường vốn có hai chiều xe chạy ngược nhau là hợp lệ: chọn chế độ này chỉ khi camera nhìn đường một chiều hoặc một bên của dải phân cách.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod

from . import config

Vec = tuple[float, float]
NAMES = {(0, 1): 'xe đi xuống khung hình', (0, -1): 'xe đi lên khung hình', (-1, 0): 'xe đi sang trái', (1, 0): 'xe đi sang phải'}
CHOICES = ('off', 'auto', 'down', 'up', 'left', 'right')


class FlowRule(ABC):
    @abstractmethod
    def direction(self) -> Vec | None:
        """Vector đơn vị của chiều đúng; None khi chưa biết."""

    def observe(self, vec: Vec) -> None:
        """Học thêm 1 chuyển động (chỉ LearnedFlow dùng)."""

    def wrong(self, vec: Vec | None) -> bool | None:
        """True: ngược chiều. False: cùng chiều hoặc lệch ngang. None: chưa kết luận được."""
        d = self.direction()
        n = math.hypot(*vec) if vec else 0.0
        if d is None or n == 0:
            return None
        return (vec[0] * d[0] + vec[1] * d[1]) / n <= config.FLOW_WRONG_COS

    def describe(self) -> str:
        d = self.direction()
        if d is None:
            return self.pending
        return NAMES[max(NAMES, key=lambda k: k[0] * d[0] + k[1] * d[1])]

    pending = ''

    @staticmethod
    def parse(text: str | None) -> 'FlowRule | None':
        text = (text or 'off').strip().lower()
        if text == 'off':
            return None
        if text == 'auto':
            return LearnedFlow()
        if text in CHOICES:
            return FixedFlow(text)
        raise ValueError("Chiều đúng phải là off, auto, down, up, left hoặc right")


class FixedFlow(FlowRule):
    DIRS = {'down': (0.0, 1.0), 'up': (0.0, -1.0), 'left': (-1.0, 0.0), 'right': (1.0, 0.0)}

    def __init__(self, name: str):
        self._d = self.DIRS[name]

    def direction(self):
        return self._d


class LearnedFlow(FlowRule):
    pending = 'đang học chiều chủ đạo, hoặc đường hai chiều nên không kết luận'

    def __init__(self, need: int = config.FLOW_LEARN_N, agree: float = config.FLOW_AGREE, cap: int = config.FLOW_LEARN_MAX):
        self.need, self.agree, self.cap = need, agree, cap
        self.sx = self.sy = 0.0
        self.n = 0

    def observe(self, vec):
        norm = math.hypot(*vec)
        if self.n >= self.cap or norm == 0:
            return
        self.sx, self.sy, self.n = self.sx + vec[0] / norm, self.sy + vec[1] / norm, self.n + 1

    def direction(self):
        if self.n < self.need:
            return None
        r = math.hypot(self.sx, self.sy)
        return (self.sx / r, self.sy / r) if r > 0 and r / self.n >= self.agree else None
