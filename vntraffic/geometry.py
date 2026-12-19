# vntraffic/geometry.py
import cv2
import numpy as np
from typing import Tuple


class CountingLine:
    def __init__(self, pt1: Tuple[int, int], pt2: Tuple[int, int]):
        self.pt1 = np.array(pt1, dtype=float)
        self.pt2 = np.array(pt2, dtype=float)

    @classmethod
    def auto(cls, width: int, height: int, frac: float = 0.6):
        y = int(height * frac)
        return cls((0, y), (width, y))

    def _side(self, p: np.ndarray) -> float:
        """Tính vị trí tương đối của điểm p so với đường thẳng (pt1 -> pt2)."""
        v = self.pt2 - self.pt1
        w = p - self.pt1
        return v[0] * w[1] - v[1] * w[0]

    def check_cross(self, p_prev: Tuple[float, float], p_curr: Tuple[float, float]) -> Tuple[bool, str]:
        s1 = self._side(np.array(p_prev, dtype=float))
        s2 = self._side(np.array(p_curr, dtype=float))

        # Nếu đổi dấu tức là điểm đã đổi phía so với vạch -> đã cắt vạch
        if s1 * s2 < 0:
            direction = "xuôi" if s1 < 0 else "ngược"
            return True, direction
        return False, ""

    def draw(self, frame: np.ndarray):
        p1, p2 = tuple(map(int, self.pt1)), tuple(map(int, self.pt2))
        cv2.line(frame, p1, p2, (0, 255, 255), 2)
        cv2.putText(frame, "VACH DEM XE", (p1[0] + 10, p1[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)