"""
Biển số Việt Nam: chuẩn hoá chuỗi OCR theo mẫu và bỏ phiếu qua nhiều lần đọc.

PlateNormalizer : '29B112345' thành '29-B1 123.45' (xe máy) hoặc '51F-123.45' (ô tô); sửa nhầm chữ/số theo vị trí.
PlateVoter      : gom các lần đọc của cùng 1 xe, chọn chuỗi có tổng độ tin cậy cao nhất.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict


class PlateNormalizer:
    """
    Ô tô  : 2 số tỉnh + 1-2 chữ + 4-5 số    thành '51F-123.45', '51LD-123.45', '30A-1234'
    Xe máy: 2 số tỉnh + 1 chữ + 1 số + 4-5 số thành '29-B1 123.45'
    Chuỗi khớp cả 2 mẫu (vd. '51D12345') thì chọn theo kiểu biển dự kiến của loại xe.
    """
    _DIGIT_FIX = str.maketrans({'O': '0', 'Q': '0', 'D': '0', 'I': '1', 'L': '1', 'Z': '2', 'S': '5', 'B': '8', 'G': '6', 'T': '7'})
    _LETTER_FIX = str.maketrans({'0': 'D', '8': 'B', '5': 'S', '2': 'Z', '6': 'G'})
    _CAR = re.compile(r'(\d{2})([A-Z]{1,2})(\d{4,5})')
    _BIKE = re.compile(r'(\d{2})([A-Z])(\d)(\d{4,5})')

    @classmethod
    def _fix(cls, text: str, kinds: str) -> str:
        """kinds: 'n' vị trí số, 'a' vị trí chữ."""
        out = []
        for ch, kind in zip(text, kinds):
            out.append(ch.translate(cls._DIGIT_FIX) if kind == 'n' else ch.translate(cls._LETTER_FIX) if kind == 'a' else ch)
        return ''.join(out)

    @staticmethod
    def _changes(a: str, b: str) -> int:
        return sum(x != y for x, y in zip(a, b))

    @staticmethod
    def _digits(d: str) -> str:
        return f"{d[:3]}.{d[3:]}" if len(d) == 5 else d

    def normalize(self, raw: str | None, style: str | None = None) -> str | None:
        """style: 'bike' | 'car' | None. Trả về None nếu không khớp mẫu nào."""
        if not raw:
            return None
        s = re.sub(r'[^A-Z0-9]', '', raw.upper())
        cands = []                                        # (số ký tự phải sửa, loại, biển đã chuẩn hoá)
        if 8 <= len(s) <= 9:
            t = self._fix(s, 'nnan' + 'n' * (len(s) - 4))
            m = self._BIKE.fullmatch(t)
            if m and 11 <= int(m.group(1)) <= 99:
                cands.append((self._changes(s, t), 'bike', f"{m.group(1)}-{m.group(2)}{m.group(3)} {self._digits(m.group(4))}"))
        for letters in (1, 2):
            if 7 <= len(s) <= 9 and 4 <= len(s) - 2 - letters <= 5:
                t = self._fix(s, 'nn' + 'a' * letters + 'n' * (len(s) - 2 - letters))
                m = self._CAR.fullmatch(t)
                if m and 11 <= int(m.group(1)) <= 99 and len(m.group(2)) == letters:
                    cands.append((self._changes(s, t), 'car', f"{m.group(1)}{m.group(2)}-{self._digits(m.group(3))}"))
        if not cands:
            return None
        want = 'bike' if style == 'bike' else 'car'
        pool = [c for c in cands if c[1] == want] or cands
        return min(pool, key=lambda c: c[0])[2]            # ít ký tự bị sửa nhất thắng: '51LD1234' thành 51LD-1234, không phải 51L-012.34


class PlateVoter:
    """Bỏ phiếu theo tổng độ tin cậy: 2 lần đọc khớp thắng 1 lần đọc lẻ dù điểm cao hơn. Chỉ giữ bộ đếm, bộ nhớ không phình."""

    def __init__(self):
        self._score: dict[str, float] = defaultdict(float)
        self._count: Counter = Counter()

    def add(self, text: str, conf: float) -> None:
        if text:
            self._score[text] += conf
            self._count[text] += 1

    def best(self) -> tuple[str | None, float, int]:
        """(biển, độ tin cậy trung bình của các lần khớp, số lần khớp)."""
        if not self._score:
            return None, 0.0, 0
        top = max(self._score, key=self._score.get)
        return top, self._score[top] / self._count[top], self._count[top]
