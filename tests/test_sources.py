"""Kiểm thử vntraffic/sources.py: đọc file video, camera, kết nối lại, giới hạn độ phân giải."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from vntraffic.sources import FileReader, LiveReader, open_source


def image(value=0, h=48, w=64):
    return np.full((h, w, 3), value, np.uint8)


class FakeCapture:
    """VideoCapture giả: phát lần lượt các khung rồi báo hết."""

    def __init__(self, frames=(), fps=25.0, size=(64, 48), gap_ms=40.0, opened=True):
        self.frames, self.fps, self.size, self.gap_ms, self.opened = list(frames), fps, size, gap_ms, opened
        self.pos, self.released = 0, False

    def get(self, prop):
        return {cv2.CAP_PROP_FRAME_WIDTH: self.size[0], cv2.CAP_PROP_FRAME_HEIGHT: self.size[1], cv2.CAP_PROP_FPS: self.fps,
                cv2.CAP_PROP_POS_MSEC: self.pos * self.gap_ms}.get(prop, 0)

    def set(self, prop, value):
        self.pos = int(value)
        return True

    def read(self):
        if self.pos >= len(self.frames):
            return False, None
        self.pos += 1
        return True, self.frames[self.pos - 1]

    def isOpened(self):
        return self.opened

    def release(self):
        self.released = True


def reader_with(cls, *captures, source='x', loop=False):
    with patch('vntraffic.sources.cv2.VideoCapture', side_effect=captures):
        return cls(source, loop)


class RealFileTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'a.avi'
        writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*'MJPG'), 10, (64, 48))
        for i in range(6):
            writer.write(image(i * 40))
        writer.release()

    def open(self, loop=False):
        reader = open_source(str(self.path), loop)
        self.addCleanup(reader.stop)
        return reader

    def test_doc_du_khung_dung_thu_tu_roi_tra_none(self):
        reader = self.open()
        self.assertTrue(reader.is_opened())
        self.assertEqual((reader.width, reader.height, reader.fps), (64, 48, 10.0))
        reader.start()
        means = []
        while (frame := reader.read()) is not None:
            means.append(frame.mean())
        self.assertEqual(len(means), 6)
        self.assertEqual(means, sorted(means))

    def test_phat_lap(self):
        reader = self.open(loop=True)
        reader.start()
        self.assertTrue(all(reader.read() is not None for _ in range(15)))

    def test_dung_giua_chung(self):
        reader = self.open(loop=True)
        reader.start()
        reader.read()
        reader.stop()
        self.assertFalse(reader.is_alive())

    def test_file_khong_ton_tai(self):
        reader = open_source(str(self.path.with_name('khong_co.avi')))
        self.assertFalse(reader.is_opened())
        reader.stop()


class ChooseReaderTest(unittest.TestCase):
    def test_chon_lop_theo_nguon(self):
        for source, live, cls in (('a.mp4', None, FileReader), (0, None, LiveReader), ('rtsp://cam/1', None, LiveReader),
                                  ('http://h/a.mp4', None, FileReader), ('http://h/a.mp4', True, LiveReader)):
            with self.subTest(source=source, live=live), patch('vntraffic.sources.cv2.VideoCapture', return_value=FakeCapture()):
                self.assertIs(type(open_source(source, live=live)), cls)


class FileReaderTest(unittest.TestCase):
    def test_fps_vo_ly_thi_do_lai(self):
        cap = FakeCapture([image()] * 20, fps=600, gap_ms=40)
        self.assertAlmostEqual(reader_with(FileReader, cap).fps, 25.0)
        self.assertEqual(cap.pos, 0)                                  # đo xong phải quay về đầu video

    def test_fps_vo_ly_va_khong_do_duoc(self):
        self.assertEqual(reader_with(FileReader, FakeCapture([image()] * 20, fps=600, gap_ms=0)).fps, 25.0)

    def test_thieu_fps_cua_camera(self):
        self.assertEqual(reader_with(LiveReader, FakeCapture(fps=0)).fps, 30.0)

    def test_tu_choi_do_phan_giai_qua_lon(self):
        self.assertTrue(reader_with(FileReader, FakeCapture(size=(3840, 2160))).is_opened())
        reader = reader_with(FileReader, FakeCapture(size=(7680, 4320)))
        self.assertTrue(reader.too_big)
        self.assertFalse(reader.is_opened())

    def test_hang_doi_co_lai_theo_co_khung(self):
        small = reader_with(FileReader, FakeCapture(size=(64, 48))).q.maxsize
        large = reader_with(FileReader, FakeCapture(size=(3840, 2160))).q.maxsize
        self.assertEqual(small, 64)
        self.assertLess(large, small)
        self.assertLessEqual(large * 3840 * 2160 * 3, 256 << 20)

    def test_doi_do_phan_giai_giua_chung_thi_dung(self):
        huge = np.lib.stride_tricks.as_strided(np.zeros(1, np.uint8), (4320, 7680, 3), (0, 0, 0))     # không tốn bộ nhớ thật
        reader = reader_with(FileReader, FakeCapture([image(), huge, image()]))
        reader.run()
        self.assertTrue(reader.too_big)
        self.assertEqual(reader.q.qsize(), 1)

    def test_file_rong_phat_lap_khong_quay_vong_vo_han(self):
        reader = reader_with(FileReader, FakeCapture([]), loop=True)
        reader.run()
        self.assertTrue(reader.q.empty())


class LiveReaderTest(unittest.TestCase):
    def test_chi_giu_khung_moi_nhat(self):
        cap = FakeCapture([image(i) for i in range(5)])
        reader = reader_with(LiveReader, cap, source=0)
        reader.run()
        self.assertEqual(reader.q.qsize(), 1)
        self.assertEqual(int(reader.q.get().max()), 4)
        self.assertTrue(cap.released)

    def test_webcam_loi_thi_khong_ket_noi_lai(self):
        reader = reader_with(LiveReader, FakeCapture([]), source=0)
        reader.run()
        self.assertEqual(reader.reconnects, 0)

    def run_network(self, captures, stop_after):
        reader = reader_with(LiveReader, captures[0], source='rtsp://admin:bimat@cam/1')
        delays = []

        def wait(seconds):
            delays.append(seconds)
            return len(delays) >= stop_after
        log = io.StringIO()
        with patch.object(reader.stopped, 'wait', wait), contextlib.redirect_stdout(log), \
                patch('vntraffic.sources.cv2.VideoCapture', side_effect=captures[1:]):
            reader.run()
        return reader, delays, log.getvalue()

    def test_camera_mang_cho_lau_dan_toi_da_10_giay(self):
        reader, delays, log = self.run_network([FakeCapture() for _ in range(6)], 6)
        self.assertEqual(delays, [1, 2, 4, 8, 10, 10])
        self.assertEqual(reader.reconnects, 6)
        self.assertNotIn('bimat', log)

    def test_co_hinh_lai_thi_dem_lai_tu_dau(self):
        _, delays, _ = self.run_network([FakeCapture(), FakeCapture(), FakeCapture([image()])], 3)
        self.assertEqual(delays, [1, 2, 1])


if __name__ == '__main__':
    unittest.main()
