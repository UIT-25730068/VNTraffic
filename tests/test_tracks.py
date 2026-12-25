"""Kiểm thử vntraffic/tracks.py: trạng thái từng xe và sổ theo dõi."""
import unittest

from vntraffic import config
from vntraffic.taxonomy import VEHICLES
from vntraffic.tracks import CSV_FIELDS, REFINE_MIN_SCORE, PlateState, TrackBook, VehicleTrack

CAR, TRUCK, TAXI = VEHICLES['car'], VEHICLES['truck'], VEHICLES['taxi']


def track(hits=config.MIN_HITS, vclass=CAR):
    tr = VehicleTrack(1, 0.0)
    for i in range(hits):
        tr.observe(vclass, i / 10, i)
    return tr


class VehicleClassVoteTest(unittest.TestCase):
    def test_loai_xe_theo_da_so_khung(self):
        tr = track(3)
        tr.observe(TRUCK, 1.0)
        self.assertIs(tr.vclass, CAR)

    def test_can_du_so_khung_moi_tin(self):
        self.assertFalse(track(config.MIN_HITS - 1).confirmed)
        self.assertTrue(track().confirmed)

    def test_tinh_chinh_can_du_diem(self):
        tr = track()
        tr.add_refined(TAXI, REFINE_MIN_SCORE / 2)
        self.assertIs(tr.vclass, CAR)
        tr.add_refined(TAXI, REFINE_MIN_SCORE / 2)
        self.assertIs(tr.vclass, TAXI)

    def test_tinh_chinh_khong_chac_van_tinh_luot_goi(self):
        tr = track()
        tr.add_refined(None, 0.0)
        self.assertEqual((tr.refine_calls, tr.vclass), (1, CAR))


class MotionTest(unittest.TestCase):
    def test_can_di_du_xa(self):
        tr = track()
        tr.move((0, 0), 10)
        tr.move((0, 11), 10)
        self.assertIsNone(tr.motion())
        tr.move((0, 13), 10)
        self.assertEqual(tr.motion(), (0, 13))

    def test_xe_chua_tin_thi_khong_xet(self):
        tr = track(1)
        tr.move((0, 0), 10)
        tr.move((0, 19), 10)
        self.assertIsNone(tr.motion())

    def test_nhay_xa_bat_thuong_thi_tinh_lai(self):
        tr = track()
        tr.move((0, 0), 10)
        tr.wrong_streak = 2
        tr.move((0, 100), 10)
        self.assertEqual((tr.start_pt, tr.wrong_streak), ((0, 100), 0))


class RecordTest(unittest.TestCase):
    def test_khop_cot_csv(self):
        self.assertEqual(set(track().record()), set(CSV_FIELDS))

    def test_gia_tri_mac_dinh(self):
        r = track().record()
        self.assertEqual({k: r[k] for k in ('track_id', 'loai_xe', 'first_seen_s', 'last_seen_s', 'qua_vach', 'bien_so', 'nguoc_chieu',
                                            'vuot_den_do', 'thoi_diem_vuot_s')},
                         {'track_id': 1, 'loai_xe': 'ô tô con', 'first_seen_s': 0.0, 'last_seen_s': 0.2, 'qua_vach': '', 'bien_so': '',
                          'nguoc_chieu': 0, 'vuot_den_do': 0, 'thoi_diem_vuot_s': ''})

    def test_vi_pham_va_bien_so(self):
        tr = track()
        tr.crossed, tr.wrong_way, tr.red_light, tr.red_t = 'xuôi', True, True, 0.0
        tr.plate.voter.add('51F-123.45', 0.9)
        r = tr.record()
        self.assertEqual((r['qua_vach'], r['nguoc_chieu'], r['vuot_den_do'], r['bien_so']), ('xuôi', 1, 1, '51F-123.45'))
        self.assertEqual(r['thoi_diem_vuot_s'], 0.0)                         # giây 0 khác với không có


class BodyNumberTest(unittest.TestCase):
    def test_mot_lan_doc_phai_rat_tin_cay(self):
        for conf, expected in ((config.BODY_SOLO_CONF - 0.01, None), (config.BODY_SOLO_CONF, '60C-027.05')):
            with self.subTest(conf):
                ps = PlateState()
                ps.body.add('60C-027.05', conf)
                self.assertEqual(ps.body_best()[0], expected)

    def test_hai_lan_doc_khop(self):
        ps = PlateState()
        ps.body.add('60C-027.05', 0.8)
        ps.body.add('60C-027.05', 0.8)
        self.assertEqual(ps.body_best()[0], '60C-027.05')


class TrackBookTest(unittest.TestCase):
    def test_tao_mot_lan_cho_moi_id(self):
        book = TrackBook()
        first = book.get(1, 1.0)
        self.assertIs(book.get(1, 9.0), first)
        self.assertEqual(first.first, 1.0)
        self.assertIsNot(book.get(2, 0.0), first)

    def test_chi_chot_xe_vang_qua_lau(self):
        book = TrackBook(ttl_frames=5)
        old, new = book.get(1, 0.0, 1), book.get(2, 0.0, 4)
        self.assertEqual(book.expire(6), [])
        self.assertEqual(book.expire(7), [old])
        self.assertEqual(book.tracks, {2: new})

    def test_chot_tat_ca_xe_khi_het_video(self):
        book = TrackBook()
        tr = book.get(1, 0.0)
        self.assertEqual(book.expire(0, everything=True), [tr])
        self.assertEqual(book.tracks, {})


if __name__ == '__main__':
    unittest.main()
