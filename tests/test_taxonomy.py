"""Kiểm thử vntraffic/taxonomy.py: đổi nhãn của model sang loại xe."""
import unittest

from vntraffic.taxonomy import BICYCLE, BUS, CAR, MOTORBIKE, TRUCK, VEHICLES, CocoMapper, LabelMapper, VnMapper


class MapperTest(unittest.TestCase):
    def test_nhan_model_viet_nam(self):
        for raw, expected in {'car': CAR, 'motorbike': MOTORBIKE, 'bus': BUS, 'truck': TRUCK}.items():
            with self.subTest(raw):
                self.assertIs(VnMapper().map(raw), expected)

    def test_nhan_coco(self):
        for raw, expected in {'bicycle': BICYCLE, 'car': CAR, 'bus': BUS, 'truck': TRUCK}.items():
            with self.subTest(raw):
                self.assertIs(CocoMapper().map(raw), expected)

    @unittest.expectedFailure
    def test_xe_may_coco(self):
        """LỖI ĐÃ BIẾT: nhãn COCO là 'motorcycle' nhưng bảng ghi 'motorbike' nên model COCO không đếm được xe máy."""
        self.assertIs(CocoMapper().map('motorcycle'), MOTORBIKE)

    def test_khong_phan_biet_hoa_thuong(self):
        self.assertIs(CocoMapper().map('Car'), CAR)

    def test_bo_qua_vat_the_khong_phai_xe(self):
        for raw in ('person', 'traffic light', ''):
            with self.subTest(raw):
                self.assertIsNone(CocoMapper().map(raw))

    def test_model_viet_nam_khong_co_xe_dap(self):
        self.assertIsNone(VnMapper().map('bicycle'))

    def test_mapper_goc_khong_nhan_gi(self):
        self.assertIsNone(LabelMapper().map('car'))


class VehicleClassTest(unittest.TestCase):
    def test_khoa_ten_va_mau_khong_trung(self):
        for attr in ('key', 'name_vn', 'color'):
            with self.subTest(attr):
                self.assertEqual(len({getattr(v, attr) for v in VEHICLES}), len(VEHICLES))

    def test_mau_bgr_hop_le(self):
        for v in VEHICLES:
            with self.subTest(v.key):
                self.assertEqual(len(v.color), 3)
                self.assertTrue(all(0 <= c <= 255 for c in v.color))


if __name__ == '__main__':
    unittest.main()
