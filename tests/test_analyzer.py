"""Kiểm thử vntraffic/analyzer.py với detector và bộ đọc biển giả: đếm xe, ngược chiều, vượt đèn đỏ, gán biển số."""
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from vntraffic import config
from vntraffic.analyzer import TrafficAnalyzer
from vntraffic.config import AnalyzerOptions
from vntraffic.detection import Detection
from vntraffic.geometry import CountingLine
from vntraffic.taxonomy import VEHICLES

FRAME = np.zeros((100, 100, 3), np.uint8)


def det(tid, bottom, kind='car', x=10):
    return Detection(tid, (x, bottom - 10, x + 20, bottom), 0.9, VEHICLES[kind])


class ScriptedDetector:
    def __init__(self, frames):
        self.frames = iter(frames)

    def detect(self, frame, hires=False):
        self.last = (frame.shape, hires)
        return next(self.frames)


class FakeReader:
    """Luôn thấy một biển ở vị trí cho trước, không có ma trận xác suất."""
    alphabet = None

    def __init__(self, box, text='51F12345', conf=0.9):
        self.box, self.text, self.conf = box, text, conf

    def detect(self, frame):
        return [self.box]

    def ocr_full(self, crop):
        return self.text, self.conf, None


def make(frames, reader=None, line=True, **options):
    options = AnalyzerOptions(**{'enhance': 'off', 'ocr_every': 1, **options})
    return TrafficAnalyzer(options, ScriptedDetector(frames), reader=reader, line=CountingLine((0, 50), (100, 50)) if line else None)


def run(frames, frame=FRAME, step=0.1, **kwargs):
    a = make(frames, **kwargs)
    return a, [a.process(frame, i * step) for i in range(len(frames))]


class CountingTest(unittest.TestCase):
    def test_khung_trong(self):
        a, views = run([[], []])
        self.assertEqual((views, a.crossings, a.tracks), ([[], []], Counter(), {}))

    def test_dem_mot_lan_va_danh_dau_dung_khung(self):
        a, views = run([[det(1, y)] for y in (30, 45, 55, 70)])
        self.assertEqual(a.crossings, {('ô tô con', 'xuôi'): 1})
        self.assertEqual([v[0].crossed for v in views], [False, False, True, False])

    def test_tach_theo_loai_va_huong(self):
        a, _ = run([[det(1, y), det(2, 100 - y, 'motorbike'), det(3, y)] for y in (35, 45, 55)])
        self.assertEqual(a.crossings, {('ô tô con', 'xuôi'): 2, ('xe máy', 'ngược'): 1})

    def test_xuat_hien_sau_vach_thi_khong_dem(self):
        self.assertEqual(run([[det(1, y)] for y in (60, 70, 80)])[0].crossings, {})

    def test_dung_dung_tren_vach_roi_di_tiep_van_dem(self):
        self.assertEqual(sum(run([[det(1, y)] for y in (40, 50, 50, 60)])[0].crossings.values()), 1)

    def test_mat_dau_mot_khung_van_dem(self):
        self.assertEqual(sum(run([[det(1, 40)], [det(1, 45)], [], [det(1, 55)]])[0].crossings.values()), 1)

    def test_rung_quanh_vach_chi_dem_mot_lan(self):
        self.assertEqual(run([[det(1, y)] for y in (45, 55, 45, 55, 45)])[0].crossings, {('ô tô con', 'xuôi'): 1})

    def test_xe_thoang_qua_khong_dem(self):
        a, _ = run([[det(1, 45)], [det(1, 55)]])
        self.assertEqual(a.crossings, {})
        self.assertEqual(a.finished(everything=True), [])

    def test_khong_dat_vach(self):
        self.assertEqual(run([[det(1, y)] for y in (30, 45, 55)], line=False)[0].crossings, {})

    def test_so_luot_giu_nguyen_sau_khi_chot_xe(self):
        a, _ = run([[det(1, y)] for y in (30, 45, 55)] + [[]] * (config.TRACK_TTL_FRAMES + 1))
        self.assertEqual([tr.tid for tr in a.finished()], [1])
        self.assertEqual(a.tracks, {})
        self.assertEqual(a.crossings, {('ô tô con', 'xuôi'): 1})


class ScaleTest(unittest.TestCase):
    def test_khung_lon_thu_nho_khi_phat_hien_va_doi_lai_toa_do(self):
        big = np.zeros((2160, 3840, 3), np.uint8)
        a, views = run([[Detection(1, (100, 100, 200, 200), 0.9, VEHICLES['car'])]], frame=big, line=False)
        self.assertEqual(a.detector.last, ((900, 1600, 3), True))
        self.assertEqual(views[0][0].box, (240, 240, 480, 480))


class WrongWayTest(unittest.TestCase):
    def test_xe_di_nguoc_chieu_chon_truoc(self):
        a, views = run([[det(1, 90 - 6 * i), det(2, 20 + 6 * i, x=60)] for i in range(8)], flow='down')
        self.assertEqual(a.wrong_ways, {'ô tô con': 1})
        self.assertEqual([v.wrong_way for v in views[-1]], [True, False])

    def test_tat_thi_khong_xet(self):
        self.assertEqual(run([[det(1, 90 - 6 * i)] for i in range(8)])[0].wrong_ways, {})


class RedLightTest(unittest.TestCase):
    CFG = {'redlight': True, 'stop_line': '0,0.5,1,0.5'}
    UP = [[det(1, y)] for y in (80, 70, 60, 45, 35)]

    def test_vuot_den_do_va_luu_bang_chung(self):
        with tempfile.TemporaryDirectory() as d:
            a, _ = run(self.UP, step=1, light_schedule='0-100', plate_dir=Path(d), **self.CFG)
            tr = a.finished(everything=True)[0]
            self.assertEqual((a.red_runs, tr.red_t), ({'ô tô con': 1}, 3))
            for path in (tr.plate.red_scene, tr.plate.red_image):
                self.assertIsNotNone(cv2.imread(path))

    def test_den_xanh_hoac_tat_tinh_nang(self):
        self.assertEqual(run(self.UP, step=1, light_schedule='50-100', **self.CFG)[0].red_runs, {})
        self.assertEqual(run(self.UP, step=1, light_schedule='0-100', stop_line='0,0.5,1,0.5')[0].red_runs, {})

    def test_doi_cau_hinh_den_khi_dang_chay(self):
        a = make(self.UP, **self.CFG)
        for i in range(2):
            a.process(FRAME, i)
        self.assertIsNone(a.rule)
        a.configure_signal(manual='do')
        for i in range(2, 5):
            a.process(FRAME, i)
        self.assertEqual(a.red_runs, {'ô tô con': 1})

    def test_cau_hinh_sai_khong_doi_gi(self):
        a = make([], **self.CFG)
        before = dict(a.signal_cfg)
        for bad in ({'light': '2,2'}, {'line': 'x'}, {'schedule': '9-1'}, {'manual': 'vang'}):
            with self.subTest(bad), self.assertRaises(ValueError):
                a.configure_signal(**bad)
        self.assertEqual(a.signal_cfg, before)


class PlateTest(unittest.TestCase):
    def test_doc_va_bo_phieu_bien_so(self):
        frame = np.zeros((200, 200, 3), np.uint8)
        car = [Detection(1, (0, 0, 150, 150), 0.9, VEHICLES['car'])]
        with tempfile.TemporaryDirectory() as d:
            a, views = run([car] * 3, frame=frame, reader=FakeReader((20, 100, 80, 120)), plate_dir=Path(d))
            self.assertEqual(views[-1][0].plate, '51F-123.45')
            r = a.finished(everything=True)[0].record()
            self.assertEqual((r['bien_so'], r['so_lan_ocr']), ('51F-123.45', 3))
            self.assertIsNotNone(cv2.imread(r['anh_bien']))

    def test_bo_lan_doc_kem_tin_cay_va_bien_qua_nho(self):
        frame = np.zeros((200, 200, 3), np.uint8)
        car = [Detection(1, (0, 0, 150, 150), 0.9, VEHICLES['car'])]
        for name, reader in {'kém tin cậy': FakeReader((20, 100, 80, 120), conf=config.MIN_OCR_CONF - 0.1),
                             'quá nhỏ': FakeReader((20, 100, 20 + config.MIN_PLATE_W - 1, 110))}.items():
            with self.subTest(name):
                self.assertIsNone(run([car] * 3, frame=frame, reader=reader)[1][-1][0].plate)

    def test_bien_thuoc_xe_nho_nhat_chua_tron_no(self):
        big, small = Detection(1, (0, 0, 100, 100), 0.9, VEHICLES['car']), Detection(2, (40, 40, 80, 100), 0.9, VEHICLES['motorbike'])
        for box, owner in {(50, 80, 70, 90): 2, (10, 80, 30, 90): 1, (30, 80, 60, 90): 1}.items():     # biển cuối bị xe máy che một phần
            with self.subTest(box):
                self.assertEqual(list(TrafficAnalyzer._plate_owners([big, small], [{'box': box}])), [owner])
        self.assertEqual(TrafficAnalyzer._plate_owners([small], [{'box': (0, 0, 10, 10)}]), {})


class DrawTest(unittest.TestCase):
    def test_ve_vach_va_khung_xe(self):
        a, views = run([[det(1, 40)]])
        frame = a.draw(FRAME.copy(), views[0])
        self.assertEqual(frame[50, 90].tolist(), [0, 255, 255])
        self.assertEqual(frame[35, 10].tolist(), list(VEHICLES['car'].color))


if __name__ == '__main__':
    unittest.main()
