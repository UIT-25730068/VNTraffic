"""Kiểm thử vntraffic/detection.py và models.py bằng YOLO giả (không nạp hay tải model)."""
import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from vntraffic.config import AnalyzerOptions
from vntraffic.detection import CocoDetector, Oiv7Refiner, VnDetector, make_detector
from vntraffic.models import ModelHub
from vntraffic.taxonomy import VEHICLES

FRAME = np.zeros((100, 100, 3), np.uint8)
CPU = torch.device('cpu')


def result(rows, ids=True):
    """rows: (x1, y1, x2, y2, id, độ tin cậy, lớp)."""
    t = torch.tensor(rows, dtype=torch.float32).reshape(-1, 7)
    return SimpleNamespace(boxes=SimpleNamespace(xyxy=t[:, :4], id=t[:, 4] if ids else None, conf=t[:, 5], cls=t[:, 6]))


class FakeYolo:
    names = {0: 'person', 2: 'car', 5: 'bus', 7: 'taxi'}
    result = result([])

    def __init__(self, path):
        self.path, self.calls = path, []

    def track(self, frame, **kwargs):
        self.calls.append(kwargs)
        return [self.result]

    predict = track


class FakeYoloCase(unittest.TestCase):
    def setUp(self):
        for p in (patch('ultralytics.YOLO', FakeYolo), patch('vntraffic.detection.ensure_file', side_effect=lambda path, *a: path)):
            p.start()
            self.addCleanup(p.stop)

    def give(self, rows, **kwargs):
        p = patch.object(FakeYolo, 'result', result(rows, **kwargs))
        p.start()
        self.addCleanup(p.stop)


class YoloTrackerTest(FakeYoloCase):
    def test_doi_ket_qua_yolo(self):
        self.give([(1, 2, 3, 4, 9, 0.5, 2), (5, 6, 7, 8, 10, 0.75, 5)])
        out = CocoDetector(CPU).detect(FRAME)
        self.assertEqual([(d.track_id, d.box, d.conf, d.vclass.key) for d in out],
                         [(9, (1, 2, 3, 4), 0.5, 'car'), (10, (5, 6, 7, 8), 0.75, 'bus')])
        self.assertIs(type(out[0].track_id), int)

    def test_bo_vat_the_khong_phai_xe(self):
        self.give([(1, 2, 3, 4, 1, 0.9, 0)])
        self.assertEqual(CocoDetector(CPU).detect(FRAME), [])

    def test_chua_co_id_theo_doi(self):
        self.give([(1, 2, 3, 4, 0, 0.9, 2)], ids=False)
        self.assertEqual(CocoDetector(CPU).detect(FRAME), [])

    def test_giu_trang_thai_theo_doi_va_nguong(self):
        d = CocoDetector(CPU, conf=0.4)
        d.detect(FRAME)
        call = d.model.calls[0]
        self.assertEqual((call['persist'], call['conf'], call['classes']), (True, 0.4, [2, 5]))

    def test_khung_lon_dung_co_anh_lon_tru_khi_nguoi_dung_ep(self):
        for forced, expected in ((None, [640, 960]), (1280, [1280, 1280])):
            with self.subTest(forced):
                d = CocoDetector(CPU, imgsz=forced)
                d.detect(FRAME)
                d.detect(FRAME, hires=True)
                self.assertEqual([c['imgsz'] for c in d.model.calls], expected)

    def test_chon_detector(self):
        self.assertIs(type(make_detector('vn', CPU)), VnDetector)
        with self.assertRaises(ValueError):
            make_detector('yolo99', CPU)


class RefinerTest(FakeYoloCase):
    BOX = (10, 10, 90, 90)

    def refine(self, base, box=BOX):
        return Oiv7Refiner(CPU).refine(FRAME, box, VEHICLES[base])

    def test_doi_o_to_thanh_taxi(self):
        self.give([(0, 0, 9, 9, 0, 0.4, 2), (0, 0, 9, 9, 0, 0.75, 7)])
        self.assertEqual(self.refine('car'), (VEHICLES['taxi'], 0.75))

    def test_khong_doi_ngoai_nhom_cho_phep(self):
        self.give([(0, 0, 9, 9, 0, 0.9, 7)])
        for base in ('truck', 'motorbike'):
            with self.subTest(base):
                self.assertEqual(self.refine(base), (None, 0.0))

    def test_anh_qua_nho(self):
        self.give([(0, 0, 9, 9, 0, 0.9, 7)])
        self.assertEqual(self.refine('car', (10, 10, 30, 30)), (None, 0.0))


class ModelHubTest(FakeYoloCase):
    def test_moi_nguon_mot_detector(self):
        hub, options = ModelHub(CPU), AnalyzerOptions(detector='coco', conf=0.3)
        a, b = hub.detector(options), hub.detector(options)
        self.assertIsNot(a.model, b.model)
        self.assertEqual(a.conf, 0.3)

    def test_bo_doc_bien_nap_mot_lan(self):
        with patch('vntraffic.models.FastAlprReader') as reader:
            hub = ModelHub(CPU)
            self.assertIs(hub.reader(), hub.reader())
        reader.assert_called_once()

    def test_thieu_rapidocr_thi_tat_tinh_nang(self):
        with patch('vntraffic.models.RapidTextReader', side_effect=ImportError), contextlib.redirect_stdout(io.StringIO()) as log:
            self.assertIsNone(ModelHub(CPU).body_reader())
        self.assertIn('rapidocr', log.getvalue())


if __name__ == '__main__':
    unittest.main()
