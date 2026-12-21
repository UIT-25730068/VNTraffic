"""Kiểm thử vntraffic/geometry.py: vạch đếm ảo."""
import unittest

import numpy as np

from vntraffic.geometry import CountingLine


class AutoLineTest(unittest.TestCase):
    def test_vach_ngang_het_chieu_rong(self):
        line = CountingLine.auto(200, 100)
        self.assertEqual((line.pt1.tolist(), line.pt2.tolist()), ([0, 60], [200, 60]))

    def test_vi_tri_tuy_chon(self):
        self.assertEqual(CountingLine.auto(200, 100, 0.25).pt1.tolist(), [0, 25])


class CheckCrossTest(unittest.TestCase):
    def setUp(self):
        self.line = CountingLine((0, 50), (100, 50))

    def test_di_xuong_la_xuoi(self):
        self.assertEqual(self.line.check_cross((10, 40), (10, 60)), (True, 'xuôi'))

    def test_di_len_la_nguoc(self):
        self.assertEqual(self.line.check_cross((10, 60), (10, 40)), (True, 'ngược'))

    def test_cung_phia_thi_khong_cat(self):
        for a, b in (((10, 10), (90, 49)), ((10, 51), (90, 90))):
            with self.subTest(a=a, b=b):
                self.assertEqual(self.line.check_cross(a, b), (False, ''))

    def test_di_song_song_hoac_dung_yen(self):
        self.assertEqual(self.line.check_cross((10, 40), (90, 40)), (False, ''))
        self.assertEqual(self.line.check_cross((10, 50), (10, 50)), (False, ''))

    def test_nhay_xa_qua_vach_van_dem(self):
        self.assertTrue(self.line.check_cross((0, 0), (100, 1000))[0])

    def test_vach_doc_va_vach_cheo(self):
        self.assertTrue(CountingLine((50, 0), (50, 100)).check_cross((40, 50), (60, 50))[0])
        diagonal = CountingLine((0, 0), (100, 100))
        self.assertTrue(diagonal.check_cross((60, 40), (40, 60))[0])
        self.assertFalse(diagonal.check_cross((60, 40), (90, 80))[0])

    def test_dao_hai_dau_vach_thi_dao_huong(self):
        self.assertEqual(CountingLine((100, 50), (0, 50)).check_cross((10, 40), (10, 60)), (True, 'ngược'))

    @unittest.expectedFailure
    def test_dung_dung_tren_vach_roi_di_tiep(self):
        """LỖI ĐÃ BIẾT: điểm rơi đúng lên vạch ở một khung thì cả hai bước đều có tích bằng 0, lượt qua vạch bị mất."""
        steps = [self.line.check_cross((10, 40), (10, 50))[0], self.line.check_cross((10, 50), (10, 60))[0]]
        self.assertEqual(sum(steps), 1)


class DrawTest(unittest.TestCase):
    def test_ve_dung_vi_tri(self):
        frame = np.zeros((100, 300, 3), np.uint8)
        CountingLine.auto(300, 100).draw(frame)
        self.assertEqual(frame[60, 290].tolist(), [0, 255, 255])
        self.assertEqual(int(frame[80:].max()), 0)


if __name__ == '__main__':
    unittest.main()
