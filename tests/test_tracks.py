"""Kiểm thử vntraffic/tracks.py: quỹ đạo từng xe và sổ theo dõi."""
import unittest

from vntraffic.taxonomy import CAR, TRUCK
from vntraffic.tracks import TrackBook, VehicleTrack


class VehicleTrackTest(unittest.TestCase):
    def test_xe_moi_chua_co_vi_tri(self):
        tr = VehicleTrack(5, 1.5)
        self.assertEqual((tr.tid, tr.first_seen, tr.last_seen), (5, 1.5, 1.5))
        self.assertIsNone(tr.get_bottom_center())
        self.assertIsNone(tr.vclass)

    def test_diem_day_giua_cua_khung_moi_nhat(self):
        tr = VehicleTrack(1)
        tr.add_observation((0, 0, 10, 20), CAR, 0.9)
        tr.add_observation((10, 10, 30, 50), CAR, 0.8)
        self.assertEqual(tr.get_bottom_center(), (20, 50))

    def test_ghi_lich_su_va_thoi_gian(self):
        tr = VehicleTrack(1, 1.0)
        tr.add_observation((0, 0, 1, 1), CAR, 0.9, 1.0)
        tr.add_observation((1, 1, 2, 2), TRUCK, 0.4, 2.0)
        self.assertEqual((tr.first_seen, tr.last_seen), (1.0, 2.0))
        self.assertEqual(tr.conf_history, [0.9, 0.4])
        self.assertEqual(len(tr.boxes), 2)
        self.assertIs(tr.vclass, TRUCK)

    @unittest.expectedFailure
    def test_diem_day_giua_cua_khung_truoc(self):
        """LỖI ĐÃ BIẾT: tham số của get_prev_bottom_center tên là 'tuple' thay vì 'self' nên gọi là lỗi NameError."""
        tr = VehicleTrack(1)
        tr.add_observation((0, 0, 10, 20), CAR, 0.9)
        tr.add_observation((10, 10, 30, 50), CAR, 0.8)
        self.assertEqual(tr.get_prev_bottom_center(), (5, 20))


class TrackBookTest(unittest.TestCase):
    def test_tao_mot_lan_cho_moi_id(self):
        book = TrackBook()
        first = book.get_or_create(1, 1.0)
        self.assertIs(book.get_or_create(1, 9.0), first)
        self.assertEqual(first.first_seen, 1.0)
        self.assertIsNot(book.get_or_create(2), first)
        self.assertEqual(set(book.tracks), {1, 2})

    def test_hai_so_doc_lap(self):
        a, b = TrackBook(), TrackBook()
        a.get_or_create(1)
        self.assertEqual(b.tracks, {})

    @unittest.expectedFailure
    def test_chot_tat_ca_xe_khi_het_video(self):
        """LỖI ĐÃ BIẾT: expire còn trống, trong khi run.py gọi expire(khung, everything=True) để lấy danh sách xe."""
        book = TrackBook()
        tr = book.get_or_create(1)
        self.assertEqual(book.expire(10, everything=True), [tr])
        self.assertEqual(book.tracks, {})


if __name__ == '__main__':
    unittest.main()
