"""
Giải mã biển số từ MA TRẬN XÁC SUẤT của model OCR, có tra cứu kiến thức biển số Việt Nam (một "bảng tra cứu nhẹ", không phải LLM).

Vì sao: bỏ phiếu theo cả chuỗi (PlateVoter) mất thông tin. Model OCR đọc mỗi lần ra một chuỗi, và các cặp ký tự giống nhau (2 và 7, 0 và 8...)
dao động giữa các lần; chuỗi lẻ có tổng điểm cao hơn có thể thắng dù từng chữ số riêng lẻ, chữ đúng mới là đa số. Ở đây ta giữ nguyên
xác suất từng ô (10 ô x 37 ký tự), cộng dồn qua các lần đọc và các biến thể ảnh, rồi mới giải mã MỘT lần.

Kiến thức dùng khi giải mã (tra cứu, không cần huấn luyện):
  - các mẫu biển hợp lệ: ô tô (1 hoặc 2 chữ + 4 đến 5 số), xe máy (1 chữ + 1 số + 4 đến 5 số), mỗi vị trí chỉ được là số hoặc chữ;
  - mã tỉnh (2 số đầu) phải nằm trong danh sách mã đang dùng;
  - biển 5 số phổ biến hơn 4 số (biển cũ); mẫu khớp loại xe được cộng điểm nhẹ.
Độ dài biển được suy từ xác suất ký tự đệm (_) của chính model nên không cần đoán.

PlateDecoder    : giải mã 1 ma trận xác suất thành (chuỗi chữ số, loại biển, độ tin cậy)
PlateProbVoter  : cộng dồn các ma trận của cùng 1 xe (có trọng số theo độ chắc chắn của từng lần đọc) và giải mã khi cần
"""
from __future__ import annotations

import numpy as np

from .normalizer import PlateNormalizer

# Mã tỉnh/thành trên biển số xe Việt Nam (tra cứu công khai; số không có trong bảng như 10, 13, 42, 44, 45, 46, 80, 87, 91, 96 bị loại).
VN_PROVINCE_CODES = frozenset(
    '11 12 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 43 47 48 49 50 51 52 53 54 55 56 57 58 59 '
    '60 61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 81 82 83 84 85 86 88 89 90 92 93 94 95 97 98 99'.split())

# (loại, khuôn: D số, L chữ, số chữ số của phần cuối)
PATTERNS = tuple((kind, pat, digits) for digits in (4, 5)
                 for kind, pat in (('car', 'DDL' + 'D' * digits), ('car', 'DDLL' + 'D' * digits), ('bike', 'DDLD' + 'D' * digits)))
STYLE_BONUS, FIVE_DIGIT_BONUS, BAD_PROVINCE_PENALTY, EPS = 0.7, 0.8, 3.0, 1e-6


class PlateDecoder:
    def __init__(self, alphabet: str, slots: int, pad: str = '_'):
        self.alphabet, self.slots, self.pad = alphabet, slots, alphabet.index(pad)
        self.digits = [i for i, c in enumerate(alphabet) if c.isdigit()]
        self.letters = [i for i, c in enumerate(alphabet) if c.isalpha()]

    def _province(self, P: np.ndarray, code: str) -> tuple[str, float]:
        """Hai chữ số đầu phải là mã tỉnh có thật. Mã đọc ra không có trong bảng thì đổi sang mã hợp lệ có xác suất cao nhất, trừ khi mã đó
        kém hơn quá nhiều (hơn BAD_PROVINCE_PENALTY trong log) thì giữ nguyên và bị trừ điểm. Trả về (mã, phần điều chỉnh điểm mẫu)."""
        if code in VN_PROVINCE_CODES:
            return code, 0.0
        lp = np.log(P[:2] + EPS)
        pos = {self.alphabet[i]: i for i in self.digits}
        got = lp[0, pos[code[0]]] + lp[1, pos[code[1]]]
        best_code, best_lp = max(((c, lp[0, pos[c[0]]] + lp[1, pos[c[1]]]) for c in VN_PROVINCE_CODES), key=lambda t: t[1])
        delta = float(best_lp - got)
        return (best_code, delta) if delta >= -BAD_PROVINCE_PENALTY else (code, -BAD_PROVINCE_PENALTY)

    def decode(self, P: np.ndarray, style: str | None = None) -> tuple[str, str, float] | None:
        """P: (số ô, số ký tự) mỗi hàng tổng 1. Trả về (chuỗi chữ-số liền, 'car' | 'bike', độ tin cậy 0..1) hoặc None."""
        if P.shape != (self.slots, len(self.alphabet)):
            return None
        P = P / np.maximum(P.sum(axis=1, keepdims=True), EPS)      # tin cậy luôn nằm trong 0..1 kể cả khi ma trận chưa chuẩn hoá
        log_pad = np.log(P[:, self.pad] + EPS)
        best = None
        for kind, pat, digits in PATTERNS:
            n = len(pat)
            if n > self.slots:
                continue
            score, chars = 0.0, []
            for i, c in enumerate(pat):
                idx = self.digits if c == 'D' else self.letters
                chars.append(self.alphabet[idx[int(np.argmax(P[i, idx]))]])
                score += float(np.log(P[i, idx].sum() + EPS))
            score += float(log_pad[n:].sum())                       # các ô sau biển phải là ký tự đệm: đây chính là xác suất độ dài
            score += (STYLE_BONUS if kind == style else 0.0) + (FIVE_DIGIT_BONUS if digits == 5 else 0.0)
            code, delta = self._province(P, ''.join(chars[:2]))
            chars[:2] = list(code)
            score += delta
            if best is None or score > best[0]:
                best = (score, ''.join(chars), kind)
        if best is None:
            return None
        _, text, kind = best
        conf = float(np.mean([P[i, self.alphabet.index(ch)] for i, ch in enumerate(text)]))
        return text, kind, conf


class PlateProbVoter:
    """Cộng dồn ma trận xác suất của 1 xe. Mỗi lần đọc có trọng số = độ chắc chắn trung bình của chính nó (lần đọc mờ đóng góp ít hơn)."""

    def __init__(self, decoder: PlateDecoder):
        self.decoder = decoder
        self._sum: np.ndarray | None = None
        self._w = 0.0
        self.n = 0                                       # số ma trận đã cộng (cả biến thể và ảnh ghép)
        self.reads = 0                                   # số lần đọc ảnh GỐC (mỗi lần thấy biển 1 lần): dùng cho ngưỡng "đọc nhiều lần"
        self._normalizer = PlateNormalizer()
        self._cache: tuple | None = None                  # (n, style, min_conf, kết quả): view được hỏi mỗi khung, chỉ giải mã lại khi có lần đọc mới

    def add(self, P: np.ndarray, primary: bool = True) -> None:
        """primary=False cho biến thể ảnh và ảnh ghép (không tính vào số lần đọc). Bỏ qua ma trận hỏng (sai cỡ, NaN) và lần đọc RỖNG (toàn ký tự đệm);
        trọng số là độ chắc chắn trung bình trên các ô có ký tự."""
        if P.shape != (self.decoder.slots, len(self.decoder.alphabet)) or not np.isfinite(P).all():
            return
        real = P.argmax(axis=1) != self.decoder.pad
        if not real.any():
            return
        w = float(P.max(axis=1)[real].mean())
        if w <= 0:
            return
        self._sum = P * w if self._sum is None else self._sum + P * w
        self._w += w
        self.n += 1
        self.reads += int(primary)

    def best(self, style: str | None = None, min_conf: float = 0.0, many_conf: float | None = None, many_n: int = 10) -> tuple[str | None, float, int]:
        """(biển đã định dạng, độ tin cậy, số lần đọc đã cộng). Dưới min_conf thì không đưa ra biển, trừ khi đã đọc từ many_n lần trở lên và đạt many_conf
        (biển vàng chữ đen model kém chắc chắn hơn nhưng được đọc nhiều lần; biển rác thì ít lần đọc hoặc độ tin cậy rất thấp)."""
        if self._sum is None or self._w <= 0:
            return None, 0.0, 0
        key = (self.n, style, min_conf, many_conf, many_n)
        if self._cache and self._cache[0] == key:
            return self._cache[1]
        P = self._sum / self._w
        P = P / np.maximum(P.sum(axis=1, keepdims=True), EPS)
        res = self.decoder.decode(P, style)
        if res is None:
            return None, 0.0, self.reads
        text, kind, conf = res
        enough = conf >= min_conf or (many_conf is not None and self.reads >= many_n and conf >= many_conf)
        plate = self._normalizer.normalize(text, kind) if enough else None
        out = (plate, conf, self.reads)
        self._cache = (key, out)
        return out
