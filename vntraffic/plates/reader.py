"""
Phát hiện và đọc biển số.

PlateReader (ABC) : detect(frame) trả về các khung biển; ocr(img) trả về (chữ, độ tin cậy); ocr_full(img) thêm ma trận xác suất từng ký tự
  FastAlprReader  : fast-alpr (YOLOv9-t phát hiện biển + CCT-S OCR), model lưu trong data/weights/alpr, chạy ONNX
TextReader (ABC)  : read(img) trả về mọi dòng chữ tìm thấy trong ảnh (chữ, độ tin cậy, khung)
  RapidTextReader : RapidOCR (PP-OCR, ONNX), đọc số biển SƠN trên thùng xe tải mà bộ phát hiện biển bỏ sót
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import cv2
import numpy as np

from .. import config
from ..utils import ensure_file


class PlateReader(ABC):
    alphabet: str | None = None        # bảng ký tự của model; None: reader không cung cấp xác suất từng ký tự (dùng bỏ phiếu cả chuỗi)
    slots = 0                          # số ô ký tự tối đa
    pad = '_'

    def ocr_full(self, img: np.ndarray) -> tuple[str, float, np.ndarray | None]:
        """(chữ, độ tin cậy, ma trận xác suất (số ô, số ký tự) hoặc None). Mặc định: chỉ có chữ."""
        text, conf = self.ocr(img)
        return text, conf, None

    @abstractmethod
    def detect(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        ...

    @abstractmethod
    def ocr(self, img: np.ndarray) -> tuple[str, float]:
        ...


class FastAlprReader(PlateReader):
    def __init__(self, use_coreml: bool = False):
        import fast_plate_ocr.inference.hub as ocr_hub
        import open_image_models.detection.core.hub as det_hub
        det_dir = config.ALPR_DIR / 'detector' / config.ALPR_DETECTOR
        ocr_dir = config.ALPR_DIR / 'ocr' / config.ALPR_OCR
        det_url = det_hub.DETECTION_MODELS[config.ALPR_DETECTOR].url
        ensure_file(det_dir / det_url.split('/')[-1], det_url)          # đã có file thì không cần mạng
        for url in ocr_hub.AVAILABLE_ONNX_MODELS[config.ALPR_OCR]:
            ensure_file(ocr_dir / url.split('/')[-1], url)
        det_hub.MODEL_CACHE_DIR = config.ALPR_DIR / 'detector'      # để fast-alpr dùng đúng file vừa kiểm tra
        ocr_hub.MODEL_CACHE_DIR = config.ALPR_DIR / 'ocr'
        from fast_alpr import ALPR
        providers = ['CoreMLExecutionProvider', 'CPUExecutionProvider'] if use_coreml else ['CPUExecutionProvider']
        self._alpr = ALPR(detector_model=config.ALPR_DETECTOR, detector_providers=providers,
                          ocr_model=config.ALPR_OCR, ocr_device='cpu')
        self._probs = None
        self._fails = 0
        try:                                           # lấy trực tiếp ma trận xác suất (hàm nội bộ của fast-plate-ocr: lỗi thì dùng đường chữ thuần)
            import fast_plate_ocr.inference.plate_recognizer as pr
            m = self._alpr.ocr.ocr_model
            self._probs = (m, pr._load_image_from_source, pr.preprocess_image)
            self.alphabet, self.slots, self.pad = m.config.alphabet, int(m.config.max_plate_slots), m.config.pad_char
        except Exception:
            self._probs, self.alphabet = None, None

    def detect(self, frame):
        h, w = frame.shape[:2]
        out = []
        for det in self._alpr.detector.predict(frame):
            b = det.bounding_box
            out.append((max(int(b.x1), 0), max(int(b.y1), 0), min(int(b.x2), w), min(int(b.y2), h)))
        return out

    def ocr_full(self, img):
        if self._probs is not None:
            try:
                m, load, prep = self._probs
                mode = m.config.image_color_mode                  # cùng cách đổi màu với DefaultOCR.predict của thư viện (ảnh của ta là BGR)
                x = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY if mode == 'grayscale' else cv2.COLOR_BGR2RGB) if img.ndim == 3 else img
                out = m.model.run([m.plate_output_name], {'input': prep(load(x, m.config))})[0]
                P = np.asarray(out, dtype=np.float32).reshape(self.slots, len(self.alphabet))
                idx = P.argmax(axis=1)
                keep = [i for i, j in enumerate(idx) if self.alphabet[j] != self.pad]
                text = ''.join(self.alphabet[idx[i]] for i in keep)
                self._fails = 0
                return text, (float(P.max(axis=1)[keep].mean()) if keep else 0.0), P
            except Exception:
                self._fails += 1                              # lần đọc lỗi này dùng đường chữ thuần; lỗi liên tiếp 5 lần mới tắt hẳn đường xác suất
                if self._fails >= 5:
                    self._probs, self.alphabet = None, None
        return (*self._ocr_text(img), None)

    def ocr(self, img):
        return self.ocr_full(img)[:2]

    def _ocr_text(self, img):
        res = self._alpr.ocr.predict(img)
        if res is None or not res.text:
            return '', 0.0
        c = res.confidence
        return res.text, (float(np.mean(c)) if hasattr(c, '__len__') and len(c) else float(c or 0.0))


class TextReader(ABC):
    @abstractmethod
    def read(self, img: np.ndarray) -> list[tuple[str, float, tuple[int, int, int, int]]]:
        """Trả về [(chữ, độ tin cậy, (x, y, rộng, cao))] cho từng dòng chữ trong ảnh."""


class RapidTextReader(TextReader):
    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR      # model nằm sẵn trong gói pip, không tải thêm gì
        self._engine = RapidOCR()

    def read(self, img):
        res, _ = self._engine(img)
        out = []
        for box, text, conf in res or []:
            xs, ys = [int(p[0]) for p in box], [int(p[1]) for p in box]
            out.append((str(text), float(conf), (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))))
        return out
