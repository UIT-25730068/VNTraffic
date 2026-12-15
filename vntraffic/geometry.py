import cv2
import numpy as np
from typing import Tuple

class CountingLine:
    """Vạch đếm ảo và tính toán phương vị hình học."""
    def __init__(self, pt1: Tuple[int, int], pt2: Tuple[int, int]):
        self.pt1 = np.array(pt1, dtype=float)
        self.pt2 = np.array(pt2, dtype=float)

    @classmethod
    def auto(cls, width: int, height: int, frac: float = 0.6):
        y = int(height * frac)
        return cls((0, y), (width, y))

    def _side(self, p: np.ndarray) -> float:
        """Tích có hướng xác định phía của điểm p so với đường thẳng."""
        v = self.pt2 - self.pt1
        w = p - self.pt1
        return v[0] * w[1] - v[1] * w[0]

    def check_cross(self, p_prev: Tuple[float, float], p_curr: Tuple[float, float]) -> Tuple[bool, str]:
        """Kiểm tra đoạn di chuyển từ p_prev sang p_curr có cắt vạch không."""
        p1 = np.array(p_prev, dtype=float)
        p2 = np.array(p_curr, dtype=float)

        s1 = self._side(p1)
        s2 = self._side(p2)

        if s1 * s2 < 0:
            direction = "xuôi" if s1 < 0 else "ngược"
            return True, direction
        return False, ""

    def draw(self, frame: np.ndarray, color: Tuple[int, int, int] = (0, 255, 255), thickness: int = 2):
        p1 = tuple(map(int, self.pt1))
        p2 = tuple(map(int, self.pt2))
        cv2.line(frame, p1, p2, color, thickness)
        cv2.putText(frame, "VACH DEM XE", (p1[0] + 10, p1[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
