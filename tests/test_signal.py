"""Kiểm thử vntraffic/signal.py: đèn tín hiệu và luật vượt đèn đỏ."""
import unittest

import cv2
import numpy as np

from vntraffic import config
from vntraffic.signal import (GREEN, RED, YELLOW, ManualSignal, RedLightRule, ScheduleSignal, SignalMonitor, StopLine, VisionSignal,
                              parse_line, parse_point, parse_schedule)

BGR = {RED: (0, 0, 255), YELLOW: (0, 220, 255), GREEN: (80, 230, 0)}


def scene(*lamps, background=(0, 0, 0)):
    """Khung 400x400, hộp đèn ở giữa; lamps: (màu, bán kính, độ lệch dọc)."""
    frame = np.full((400, 400, 3), background, np.uint8)
    for color, radius, dy in lamps:
        cv2.circle(frame, (200, 200 + dy), radius, BGR[color], -1)
    return frame


class Script:
    """Nguồn đèn giả: trả màu theo thời điểm."""

    def __init__(self, states, hold=0.0):
        self.states, self.hold = states, hold

    def state(self, frame, t):
        return self.states.get(t)

    def describe(self):
        return 'giả'


class ParseTest(unittest.TestCase):
    def test_vi_tri_den(self):
        self.assertEqual(parse_point('0.97; 0.36'), (0.97, 0.36))
        for text in ('', '1', '0.5,1.2', '-0.1,0.5', 'a,b', 'nan,0.5'):
            with self.subTest(text), self.assertRaises(ValueError):
                parse_point(text)

    def test_vach_dung(self):
        self.assertEqual(parse_line('0.1,0.8,0.9,0.8'), ((0.1, 0.8), (0.9, 0.8)))
        for text in ('0.1,0.8,0.9', '0.5,0.5,0.5,0.5', '0,0,2,0'):
            with self.subTest(text), self.assertRaises(ValueError):
                parse_line(text)

    def test_lich_den_do(self):
        self.assertEqual(parse_schedule('0-35, 60.5 đến 95;'), [(0, 35), (60.5, 95)])
        self.assertEqual(parse_schedule(''), [])
        for text in ('35-0', '5-5', 'abc', '0-1e9', '0-99999999'):
            with self.subTest(text), self.assertRaises(ValueError):
                parse_schedule(text)

    def test_lich_toi_da_200_khoang(self):
        parts = [f'{i}-{i + 0.5}' for i in range(201)]
        self.assertEqual(len(parse_schedule(','.join(parts[:200]))), 200)
        with self.assertRaises(ValueError):
            parse_schedule(','.join(parts))


class SourceTest(unittest.TestCase):
    def test_nhin_mau_den(self):
        for color in BGR:
            with self.subTest(color):
                self.assertEqual(VisionSignal(0.5, 0.5).state(scene((color, 5, 0)), 0), color)

    def test_den_tat_hoac_qua_nho(self):
        self.assertIsNone(VisionSignal(0.5, 0.5).state(scene(), 0))
        self.assertIsNone(VisionSignal(0.5, 0.5).state(scene((RED, 1, 0)), 0))

    def test_den_do_co_tam_vang_van_la_do(self):
        self.assertEqual(VisionSignal(0.5, 0.5).state(scene((RED, 6, 0), (YELLOW, 4, 0)), 0), RED)

    def test_nen_xanh_rong_khong_phai_den(self):
        self.assertIsNone(VisionSignal(0.5, 0.5).state(scene(background=BGR[GREEN]), 0))

    def test_den_sat_mep_khung(self):
        self.assertIsNone(VisionSignal(1.0, 0.0).state(scene(), 0))

    def test_lich(self):
        s = ScheduleSignal([(0, 35), (60, 95)])
        self.assertEqual([s.state(None, t) for t in (0, 34.9, 35, 60, 95)], [RED, RED, GREEN, RED, GREEN])

    def test_thu_cong(self):
        self.assertEqual(ManualSignal(RED).state(None, 0), RED)
        with self.assertRaises(ValueError):
            ManualSignal(YELLOW)


class MonitorTest(unittest.TestCase):
    def test_uu_tien_nguon_dau_co_ket_qua(self):
        m = SignalMonitor([Script({}), Script({0: RED}), Script({0: GREEN})])
        self.assertEqual(m.update(None, 0), RED)
        self.assertIs(m.active, m.sources[1])

    def test_chong_nhap_nhay(self):
        m = SignalMonitor([Script({0: GREEN, 1: RED, 1.25: GREEN, 2: RED, 2.25: RED, 2.5: RED}, hold=0.5)])
        states = [m.update(None, t) for t in (0, 1, 1.25, 2, 2.25, 2.5)]
        self.assertEqual(states, [GREEN, GREEN, GREEN, GREEN, GREEN, RED])
        self.assertEqual(m.red_for(3), 1)                                    # tính từ lúc bắt đầu thấy đỏ

    def test_mat_den_thi_giu_mau_cu(self):
        m = SignalMonitor([Script({0: RED})])
        m.update(None, 0)
        self.assertEqual(m.update(None, 5), RED)

    def test_dang_chuyen_sang_xanh_thi_khong_con_tinh_la_do(self):
        m = SignalMonitor([Script({0: RED, 1: GREEN}, hold=0.5)])
        m.update(None, 0)
        self.assertTrue(m.red_now)
        self.assertEqual(m.update(None, 1), RED)
        self.assertFalse(m.red_now)

    def test_mo_ta(self):
        m = SignalMonitor([ManualSignal(RED)])
        self.assertEqual(m.describe(), 'chưa nhận được đèn')
        m.update(None, 0)
        self.assertIn('đỏ', m.describe())


class StopLineTest(unittest.TestCase):
    def test_chi_tinh_chieu_ra_xa_camera(self):
        for ends in (((0, 50), (100, 50)), ((100, 50), (0, 50))):            # vẽ vạch từ đầu nào cũng như nhau
            with self.subTest(ends):
                line = StopLine(*ends)
                self.assertTrue(line.crossed_forward((50, 60), (50, 40)))
                self.assertFalse(line.crossed_forward((50, 40), (50, 60)))

    def test_vach_doc_theo_huong_ve(self):
        up = StopLine((50, 100), (50, 0))
        self.assertTrue(up.crossed_forward((60, 50), (40, 50)))
        self.assertFalse(up.crossed_forward((40, 50), (60, 50)))


class RedLightRuleTest(unittest.TestCase):
    def setUp(self):
        self.rule = RedLightRule(SignalMonitor([ScheduleSignal([(10, 20)])]), StopLine((0, 50), (100, 50)))
        self.rule.update(None, 0)

    def violation(self, t, p=(50, 60), q=(50, 40)):
        self.rule.update(None, t)
        return self.rule.violation(p, q, t)

    def test_den_xanh(self):
        self.assertFalse(self.violation(5))

    def test_khoang_an_han_khi_vua_chuyen_do(self):
        self.assertFalse(self.violation(10))
        self.assertFalse(self.violation(10 + config.RED_GRACE_S / 2))
        self.assertTrue(self.violation(10 + config.RED_GRACE_S))

    def test_dung_truoc_vach_hoac_di_nguoc_lai(self):
        self.violation(10)
        self.assertFalse(self.violation(15, (50, 60), (50, 55)))
        self.assertFalse(self.violation(15, (50, 40), (50, 60)))


if __name__ == '__main__':
    unittest.main()
