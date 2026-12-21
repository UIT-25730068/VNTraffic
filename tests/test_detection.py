"""Kiểm thử vntraffic/detection.py và models.py bằng YOLO giả (không nạp model)."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from vntraffic import config
from vntraffic.detection import CocoDetector, VnDetector
from vntraffic.models import ModelHub
from vntraffic.taxonomy import BUS, CAR

NAMES = {0: 'person', 2: 'car', 5: 'bus'}
FRAME = np.zeros((8, 8, 3), np.uint8)


def result(rows, ids=True):
    """rows: (x1, y1, x2, y2, id, độ tin cậy, lớp)."""
    t = torch.tensor(rows, dtype=torch.float32).reshape(-1, 7)
    return SimpleNamespace(names=NAMES, boxes=SimpleNamespace(xyxy=t[:, :4], id=t[:, 4] if ids else None, conf=t[:, 5], cls=t[:, 6]))


class FakeYolo:
    results = []

    def __init__(self, path):
        self.path, self.calls = path, []

    def track(self, frame, **kwargs):
        self.calls.append(kwargs)
        return self.results


class YoloTrackerTest(unittest.TestCase):
    def detect(self, results, **kwargs):
        with patch('vntraffic.detection.YOLO', FakeYolo), patch.object(FakeYolo, 'results', results):
            self.detector = CocoDetector(**kwargs)
            return self.detector.detect(FRAME)

    def test_doi_ket_qua_yolo(self):
        out = self.detect([result([(1, 2, 3, 4, 9, 0.5, 2), (5, 6, 7, 8, 10, 0.75, 5)])])
        self.assertEqual([(d.track_id, tuple(map(float, d.box)), d.conf, d.vclass) for d in out],
                         [(9, (1, 2, 3, 4), 0.5, CAR), (10, (5, 6, 7, 8), 0.75, BUS)])
        self.assertIs(type(out[0].track_id), int)

    def test_bo_vat_the_khong_phai_xe(self):
        self.assertEqual(self.detect([result([(1, 2, 3, 4, 1, 0.9, 0)])]), [])

    def test_khong_co_ket_qua(self):
        for name, results in {'rỗng': [], 'không hộp': [SimpleNamespace(names=NAMES, boxes=None)],
                              'chưa có id': [result([(1, 2, 3, 4, 0, 0.9, 2)], ids=False)]}.items():
            with self.subTest(name):
                self.assertEqual(self.detect(results), [])

    def test_giu_trang_thai_theo_doi_va_nguong(self):
        self.detect([], conf=0.4)
        call = self.detector.model.calls[0]
        self.assertEqual((call['persist'], call['tracker'], call['conf']), (True, 'bytetrack.yaml', 0.4))


class ModelHubTest(unittest.TestCase):
    def test_moi_nguon_mot_detector(self):
        hub, options = ModelHub('cpu'), config.AnalyzerOptions(detector='coco', conf=0.3)
        with patch('vntraffic.detection.YOLO', FakeYolo):
            a, b = hub.detector(options), hub.detector(options)
        self.assertIsNot(a.model, b.model)
        self.assertEqual((a.conf, Path(a.model.path).name), (0.3, 'yolov8n.pt'))

    def test_model_viet_nam(self):
        with tempfile.TemporaryDirectory() as d, patch.object(config, 'WEIGHTS_DIR', Path(d)), \
                patch('vntraffic.detection.YOLO', FakeYolo):
            options = config.AnalyzerOptions(detector='vn')
            with self.assertRaisesRegex(ValueError, 'vn_vehicles.pt'):
                ModelHub('cpu').detector(options)
            (Path(d) / 'vn_vehicles.pt').touch()
            self.assertIsInstance(ModelHub('cpu').detector(options), VnDetector)


if __name__ == '__main__':
    unittest.main()
