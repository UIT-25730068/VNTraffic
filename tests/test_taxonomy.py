"""Kiểm thử vntraffic/taxonomy.py: đổi nhãn của model sang loại xe."""
import unittest

from vntraffic.taxonomy import REFINE_FROM, VEHICLES, CocoMapper, LabelMapper, Oiv7Mapper, VnMapper


class MapperTest(unittest.TestCase):
    def check(self, mapper, table):
        for raw, key in table.items():
            with self.subTest(raw):
                self.assertIs(mapper.map(raw), VEHICLES[key])

    def test_nhan_model_viet_nam(self):
        self.check(VnMapper(), {'car': 'car', 'motorbike': 'motorbike', 'bus': 'bus', 'truck': 'truck'})

    def test_nhan_coco(self):
        self.check(CocoMapper(), {'bicycle': 'bicycle', 'car': 'car', 'bus': 'bus', 'truck': 'truck'})

    def test_xe_may_coco(self):
        """COCO gọi xe máy là 'motorcycle', khác nhãn 'motorbike' của model Việt Nam."""
        self.assertIs(CocoMapper().map('motorcycle'), VEHICLES['motorbike'])

    def test_nhan_open_images(self):
        self.check(Oiv7Mapper(), {'Taxi': 'taxi', 'Van': 'van', 'Ambulance': 'ambulance', 'Limousine': 'limousine'})

    def test_khong_phan_biet_hoa_thuong(self):
        self.assertIs(CocoMapper().map('Car'), VEHICLES['car'])

    def test_bo_qua_vat_the_khong_phai_xe(self):
        for raw in ('person', 'traffic light', ''):
            with self.subTest(raw):
                self.assertIsNone(CocoMapper().map(raw))

    def test_model_viet_nam_khong_co_xe_dap(self):
        self.assertIsNone(VnMapper().map('bicycle'))

    def test_mapper_goc_khong_nhan_gi(self):
        self.assertIsNone(LabelMapper().map('car'))

    def test_loc_id_lop(self):
        self.assertEqual(CocoMapper().class_ids({0: 'person', 2: 'car', 3: 'motorcycle', 9: 'traffic light'}), [2, 3])


class VehicleClassTest(unittest.TestCase):
    def test_khoa_ten_va_mau_khong_trung(self):
        for attr in ('key', 'name', 'color'):
            with self.subTest(attr):
                self.assertEqual(len({getattr(v, attr) for v in VEHICLES.values()}), len(VEHICLES))

    def test_mau_bgr_hop_le(self):
        for v in VEHICLES.values():
            with self.subTest(v.key):
                self.assertEqual(len(v.color), 3)
                self.assertTrue(all(0 <= c <= 255 for c in v.color))

    def test_kieu_bien_so(self):
        self.assertEqual({k: VEHICLES[k].plate_style for k in ('motorbike', 'car', 'truck', 'bicycle')},
                         {'motorbike': 'bike', 'car': 'car', 'truck': 'car', 'bicycle': None})

    def test_bang_tinh_chinh_chi_dung_loai_co_that(self):
        for base, allowed in REFINE_FROM.items():
            with self.subTest(base):
                self.assertIn(base, allowed)
                self.assertLessEqual(set(allowed), set(VEHICLES))


if __name__ == '__main__':
    unittest.main()
