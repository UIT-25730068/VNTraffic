"""Kiểm thử vntraffic/geometry.py: vạch đếm ảo."""
import unittest

from vntraffic.geometry import CountingLine


class CreateLineTest(unittest.TestCase):
    def test_vach_ngang_het_chieu_rong(self):
        self.assertEqual(CountingLine.auto(200, 100).points(), ((0, 60), (200, 60)))

    def test_vi_tri_tuy_chon(self):
        self.assertEqual(CountingLine.auto(200, 100, 0.25).points(), ((0, 25), (200, 25)))

    def test_doc_tu_chuoi(self):
        self.assertIsNone(CountingLine.parse('none', 200, 100))
        self.assertEqual(CountingLine.parse('auto', 200, 100).points(), ((0, 60), (200, 60)))
        self.assertEqual(CountingLine.parse('1,2.5,30,40', 200, 100).points(), ((1, 2), (30, 40)))

    def test_chuoi_sai(self):
        for text in ('1,2,3', 'a,b,c,d', ''):
            with self.subTest(text), self.assertRaises(ValueError):
                CountingLine.parse(text, 200, 100)


class CrossedTest(unittest.TestCase):
    def setUp(self):
        self.line = CountingLine((0, 50), (100, 50))

    def test_hai_phia_va_dung_tren_vach(self):
        self.assertEqual([self.line.side((10, y)) for y in (60, 40, 50)], [1, -1, 0])

    def test_cat_vach_ca_hai_chieu(self):
        self.assertTrue(self.line.crossed((10, 40), (10, 60)))
        self.assertTrue(self.line.crossed((10, 60), (10, 40)))

    def test_cung_phia_thi_khong_cat(self):
        for a, b in (((10, 10), (90, 49)), ((10, 51), (90, 90))):
            with self.subTest(a=a, b=b):
                self.assertFalse(self.line.crossed(a, b))

    def test_di_song_song_hoac_dung_yen(self):
        self.assertFalse(self.line.crossed((10, 40), (90, 40)))
        self.assertFalse(self.line.crossed((10, 50), (10, 50)))

    def test_nhay_xa_qua_vach_van_cat(self):
        self.assertTrue(self.line.crossed((50, 0), (60, 1000)))

    def test_di_ngoai_hai_dau_vach_thi_khong_cat(self):
        self.assertFalse(self.line.crossed((150, 40), (150, 60)))

    def test_vach_doc_va_vach_cheo(self):
        self.assertTrue(CountingLine((50, 0), (50, 100)).crossed((40, 50), (60, 50)))
        diagonal = CountingLine((0, 0), (100, 100))
        self.assertTrue(diagonal.crossed((60, 40), (40, 60)))
        self.assertFalse(diagonal.crossed((60, 40), (90, 80)))


if __name__ == '__main__':
    unittest.main()
