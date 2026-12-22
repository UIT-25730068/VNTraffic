"""Kiểm thử vntraffic/batch.py bằng video tự sinh và detector giả (không nạp model)."""
import contextlib
import csv
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from vntraffic import batch
from vntraffic.config import AnalyzerOptions
from vntraffic.detection import Detection
from vntraffic.sources import FrameReader
from vntraffic.taxonomy import VEHICLES

W, H, FPS = 160, 120, 10


class FakeDetector:
    """Xe 1 đi xuống qua vạch, xe 2 đứng yên phía trên, xe 3 chỉ thoáng hiện ở khung đầu."""

    def __init__(self):
        self.n = 0

    def detect(self, frame, hires=False):
        y = 20 + 10 * self.n
        out = [Detection(1, (10, y - 10, 30, y), 0.9, VEHICLES['car']), Detection(2, (60, 10, 80, 30), 0.9, VEHICLES['motorbike'])]
        if self.n == 0:
            out.append(Detection(3, (100, 10, 120, 30), 0.3, VEHICLES['car']))
        self.n += 1
        return out


class BrokenDetector:
    def detect(self, frame, hires=False):
        raise RuntimeError('hỏng GPU')


class FakeHub:
    def __init__(self, detector=FakeDetector):
        self.make, self.made, self.infer_lock = detector, [], threading.Lock()

    def detector(self, options):
        self.made.append(self.make())
        return self.made[-1]

    def restorer(self, options):
        return None


def make_video(path, frames=10):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), FPS, (W, H))
    for _ in range(frames):
        writer.write(np.zeros((H, W, 3), np.uint8))
    writer.release()
    return path


def read_csv(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


class BatchCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.out = self.dir / 'out'
        self.options = AnalyzerOptions(plates=False, enhance='off')
        log = contextlib.redirect_stdout(io.StringIO())
        log.__enter__()
        self.addCleanup(log.__exit__, None, None, None)

    def one(self, video, hub=None, **kwargs):
        return batch.run_one(str(video), self.options, hub or FakeHub(), self.out, **kwargs)


class FindVideosTest(BatchCase):
    def test_thu_muc_chi_lay_video_va_sap_xep(self):
        for name in ('b.MP4', 'a.avi', 'ghi_chu.txt'):
            (self.dir / name).touch()
        self.assertEqual([p.name for p in batch.find_videos([str(self.dir)])], ['a.avi', 'b.MP4'])

    def test_glob_va_bo_trung(self):
        a = self.dir / 'a.mp4'
        a.touch()
        self.assertEqual(batch.find_videos([str(a), str(self.dir / '*.mp4'), str(self.dir)]), [a])

    def test_ten_file_chua_ngoac_vuong(self):
        a = self.dir / 'cam[1].mp4'
        a.touch()
        self.assertEqual(batch.find_videos([str(a)]), [a])

    def test_duong_dan_sai_duoc_giu_de_bao_loi(self):
        self.assertEqual(batch.find_videos(['khong_co.mp4']), [Path('khong_co.mp4')])


class RunOneTest(BatchCase):
    def test_ket_qua_dem_xe(self):
        s = self.one(make_video(self.dir / 'Ngã tư.avi'))
        out = self.out / 'Nga_tu'
        self.assertEqual((s['so_frame'], s['so_xe_da_thay'], s['qua_vach']), (10, 2, {'ô tô con (xuôi)': 1}))    # xe 3 thoáng qua bị bỏ
        self.assertEqual(s['xe_theo_loai'], {'ô tô con': 1, 'xe máy': 1})
        self.assertEqual(json.loads((out / 'summary.json').read_text(encoding='utf-8')), s)
        self.assertEqual([(r['track_id'], r['qua_vach']) for r in read_csv(out / 'vehicles.csv')], [('1', 'xuôi'), ('2', '')])
        self.assertFalse((out / 'annotated.mp4').exists())

    def test_max_frames_va_khong_dat_vach(self):
        video = make_video(self.dir / 'a.avi')
        self.assertEqual(self.one(video, max_frames=4)['so_frame'], 4)
        self.assertEqual(self.one(video, line_text='none')['qua_vach'], {})

    def test_khong_ghi_de_ket_qua_cu(self):
        video = make_video(self.dir / 'a.avi')
        for _ in range(3):
            self.one(video)
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ['a', 'a_2', 'a_3'])

    def test_luu_video_da_ve(self):
        self.one(make_video(self.dir / 'a.avi'), save_video=True)
        cap = cv2.VideoCapture(str(self.out / 'a' / 'annotated.mp4'))
        self.addCleanup(cap.release)
        self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 10)
        self.assertGreater(int(cap.read()[1].max()), 100)                     # nền đen: có nét vẽ

    def test_khong_mo_duoc(self):
        self.assertIsNone(self.one(self.dir / 'khong_co.mp4'))
        self.assertFalse(self.out.exists())

    def test_loi_giua_chung_khong_de_lai_luong_doc(self):
        with self.assertRaisesRegex(RuntimeError, 'hỏng GPU'):
            self.one(make_video(self.dir / 'a.avi', 200), FakeHub(BrokenDetector))
        self.assertFalse([t for t in threading.enumerate() if isinstance(t, FrameReader)])


class RunBatchTest(BatchCase):
    def run_batch(self, videos, hub=None):
        return batch.run_batch(videos, self.options, hub or FakeHub(), self.out)

    def test_video_loi_khong_dung_ca_dot(self):
        bad = self.dir / 'hong.mp4'
        bad.write_bytes(b'khong phai video')
        self.run_batch([bad, make_video(self.dir / 'tot.avi')])
        rows = read_csv(self.out / 'batch_summary.csv')
        self.assertEqual([(r['trang_thai'], r['so_frame'], r['so_xe_qua_vach']) for r in rows], [('loi', '', ''), ('ok', '10', '1')])
        self.assertTrue(rows[0]['loi'])

    def test_loi_khi_xu_ly_duoc_ghi_lai(self):
        rows = self.run_batch([make_video(self.dir / 'a.avi')], FakeHub(BrokenDetector))
        self.assertEqual((rows[0]['trang_thai'], rows[0]['loi']), ('loi', 'hỏng GPU'))

    def test_moi_video_mot_detector_va_mot_thu_muc_anh(self):
        hub = FakeHub()
        self.run_batch([make_video(self.dir / 'a.avi'), make_video(self.dir / 'b.avi')], hub)
        self.assertEqual([d.n for d in hub.made], [10, 10])
        self.assertIsNone(self.options.plate_dir)                             # tuỳ chọn gốc không bị sửa

    def test_giu_bang_tong_hop_cu(self):
        video = make_video(self.dir / 'a.avi')
        self.run_batch([video])
        self.run_batch([video])
        self.assertTrue((self.out / 'batch_summary_2.csv').exists())


class BuildAnalyzerTest(unittest.TestCase):
    def test_chi_nap_model_can_dung(self):
        used = []

        def load(name):
            return lambda *a: used.append(name)
        hub = SimpleNamespace(**{n: load(n) for n in ('detector', 'reader', 'body_reader', 'refiner', 'restorer')})
        batch.build_analyzer(hub, AnalyzerOptions(plates=False))
        self.assertEqual(used, ['detector', 'restorer'])


class MainTest(BatchCase):
    def test_thu_muc_rong(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(batch.main([str(self.dir)]), 2)

    def test_vach_sai(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            batch.main(['a.mp4', '--line', '1,2'])
        self.assertEqual(cm.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
