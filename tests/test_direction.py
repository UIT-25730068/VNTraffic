"""Kiểm thử vntraffic/direction.py: chiều đúng của đường và xe đi ngược chiều."""
import unittest

from vntraffic import config
from vntraffic.direction import FixedFlow, FlowRule, LearnedFlow


class ParseTest(unittest.TestCase):
    def test_tat(self):
        for text in (None, '', 'off', ' OFF '):
            with self.subTest(text):
                self.assertIsNone(FlowRule.parse(text))

    def test_chon_che_do(self):
        self.assertIsInstance(FlowRule.parse('auto'), LearnedFlow)
        self.assertEqual({t: FlowRule.parse(t).direction() for t in ('down', 'up', 'left', 'right')},
                         {'down': (0, 1), 'up': (0, -1), 'left': (-1, 0), 'right': (1, 0)})

    def test_gia_tri_la(self):
        with self.assertRaises(ValueError):
            FlowRule.parse('diagonal')


class FixedFlowTest(unittest.TestCase):
    def setUp(self):
        self.flow = FixedFlow('down')

    def test_nguoc_cung_va_lech_ngang(self):
        for vec, wrong in {(0, -9): True, (0, 9): False, (9, 0): False, (9, -1): False, (1, -9): True}.items():
            with self.subTest(vec):
                self.assertEqual(self.flow.wrong(vec), wrong)

    def test_nguong_120_do(self):
        self.assertFalse(self.flow.wrong((0.88, -0.47)))                     # khoảng 118 độ
        self.assertTrue(self.flow.wrong((0.85, -0.53)))                      # khoảng 122 độ

    def test_khong_co_chuyen_dong_thi_khong_ket_luan(self):
        self.assertIsNone(self.flow.wrong((0, 0)))
        self.assertIsNone(self.flow.wrong(None))

    def test_mo_ta(self):
        self.assertEqual(self.flow.describe(), 'xe đi xuống khung hình')


class LearnedFlowTest(unittest.TestCase):
    def learn(self, vecs):
        flow = LearnedFlow()
        for v in vecs:
            flow.observe(v)
        return flow

    def test_can_du_so_xe(self):
        flow = self.learn([(0, 5)] * (config.FLOW_LEARN_N - 1))
        self.assertIsNone(flow.direction())
        self.assertIsNone(flow.wrong((0, -5)))
        self.assertIn('đang học', flow.describe())
        flow.observe((0, 50))
        self.assertEqual(flow.direction(), (0, 1))
        self.assertTrue(flow.wrong((0, -5)))

    def test_xe_nhanh_khong_nang_hon_xe_cham(self):
        flow = self.learn([(0, 1)] * 11 + [(0, -1000)])
        self.assertEqual(flow.direction(), (0, 1))

    def test_duong_hai_chieu_khong_ket_luan(self):
        for down, up in ((10, 10), (15, 5)):                                  # đồng hướng 0 và 0.5, đều dưới ngưỡng 0.6
            with self.subTest(down=down, up=up):
                self.assertIsNone(self.learn([(0, 1)] * down + [(0, -1)] * up).direction())

    def test_bo_qua_xe_dung_yen(self):
        self.assertEqual(self.learn([(0, 0)] * 20).n, 0)

    def test_chot_chieu_sau_khi_hoc_du(self):
        flow = self.learn([(0, 1)] * config.FLOW_LEARN_MAX + [(0, -1)] * 500)
        self.assertEqual(flow.direction(), (0, 1))


if __name__ == '__main__':
    unittest.main()
