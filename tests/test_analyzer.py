"""Kiểm thử vntraffic/analyzer.py với detector giả: theo dõi và đếm xe qua vạch."""
import unittest

import numpy as np

from vntraffic.analyzer import TrafficAnalyzer
from vntraffic.detection import Detection
from vntraffic.geometry import CountingLine
from vntraffic.taxonomy import CAR, MOTORBIKE

FRAME = np.zeros((100, 100, 3), np.uint8)


def det(tid, bottom, vclass=CAR):
    return Detection(tid, (10, bottom - 10, 30, bottom), 0.9, vclass)


class ScriptedDetector:
    def __init__(self, frames):
        self.frames = iter(frames)

    def detect(self, frame):
        return next(self.frames)


def run(frames):
    analyzer = TrafficAnalyzer(ScriptedDetector(frames), CountingLine((0, 50), (100, 50)))
    return analyzer, [analyzer.process(FRAME, i / 10) for i in range(len(frames))]


class AnalyzerTest(unittest.TestCase):
    def test_khung_trong(self):
        a, views = run([[], []])
        self.assertEqual((views, a.crossings, a.tracks.tracks), ([[], []], {}, {}))

    def test_dem_mot_lan_va_danh_dau_dung_khung(self):
        a, views = run([[det(1, y)] for y in (30, 45, 55, 70)])
        self.assertEqual(a.crossings, {('Ô tô con', 'xuôi'): 1})
        self.assertEqual([v[0].is_crossing for v in views], [False, False, True, False])

    def test_tach_theo_loai_va_huong(self):
        a, _ = run([[det(1, 45), det(2, 55, MOTORBIKE), det(3, 40)], [det(1, 55), det(2, 45, MOTORBIKE), det(3, 60)]])
        self.assertEqual(a.crossings, {('Ô tô con', 'xuôi'): 2, ('Xe máy', 'ngược'): 1})

    def test_xuat_hien_sau_vach_thi_khong_dem(self):
        a, _ = run([[det(1, 60)], [det(1, 80)]])
        self.assertEqual(a.crossings, {})

    def test_hai_id_khac_nhau_hai_phia_khong_phai_qua_vach(self):
        a, _ = run([[det(1, 45)], [det(2, 55)]])
        self.assertEqual(a.crossings, {})

    def test_mat_dau_mot_khung_van_dem(self):
        a, _ = run([[det(1, 45)], [], [det(1, 55)]])
        self.assertEqual(sum(a.crossings.values()), 1)

    def test_di_qua_roi_quay_lai_dem_hai_huong(self):
        a, _ = run([[det(1, y)] for y in (45, 55, 45)])
        self.assertEqual(a.crossings, {('Ô tô con', 'xuôi'): 1, ('Ô tô con', 'ngược'): 1})

    def test_view_mang_du_thong_tin(self):
        a, views = run([[det(7, 40, MOTORBIKE)]])
        v = views[0][0]
        self.assertEqual((v.tid, v.vclass_name, v.box, v.color), (7, 'Xe máy', (10, 30, 30, 40), MOTORBIKE.color))
        self.assertFalse(v.wrong_way)

    def test_thoi_gian_dau_cuoi_cua_xe(self):
        a, _ = run([[], [det(1, 20)], [det(1, 21)]])
        tr = a.tracks.tracks[1]
        self.assertEqual((tr.first_seen, tr.last_seen, len(tr.boxes)), (0.1, 0.2, 2))


if __name__ == '__main__':
    unittest.main()
