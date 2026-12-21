"""Hình học vạch đếm: xe đổi phía so với vạch thì tính 1 lượt, kèm chiều đi."""
from __future__ import annotations

Point = tuple[float, float]


class CountingLine:
    """Vạch đếm ảo a-b. side(p) cho biết điểm p nằm phía nào; crossed(p, q) cho biết đoạn p-q có cắt vạch không."""

    def __init__(self, a: Point, b: Point):
        self.a, self.b = a, b

    @classmethod
    def auto(cls, width: int, height: int, frac: float = 0.6) -> 'CountingLine':
        """Đường ngang ở frac chiều cao khung hình."""
        y = int(frac * height)
        return cls((0, y), (width, y))

    @classmethod
    def parse(cls, text: str, width: int, height: int) -> 'CountingLine | None':
        """'none' thì không có vạch; 'auto' thì đường ngang 60%; hoặc 'x1,y1,x2,y2'."""
        if text == 'none':
            return None
        if text == 'auto':
            return cls.auto(width, height)
        x1, y1, x2, y2 = map(float, text.split(','))
        return cls((x1, y1), (x2, y2))

    @staticmethod
    def _side(p: Point, a: Point, b: Point) -> int:
        v = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        return 0 if abs(v) < 1e-9 else (1 if v > 0 else -1)

    def side(self, p: Point) -> int:
        """+1 / -1 là hai phía, 0 là nằm đúng trên vạch."""
        return self._side(p, self.a, self.b)

    def crossed(self, p: Point, q: Point) -> bool:
        """Đoạn p-q (xe di chuyển giữa 2 frame) có cắt ĐOẠN vạch a-b không (phần kéo dài không tính)."""
        d1, d2 = self.side(p), self.side(q)
        d3, d4 = self._side(self.a, p, q), self._side(self.b, p, q)
        return d1 * d2 < 0 and d3 * d4 <= 0

    def points(self) -> tuple[tuple[int, int], tuple[int, int]]:
        return (int(self.a[0]), int(self.a[1])), (int(self.b[0]), int(self.b[1]))
