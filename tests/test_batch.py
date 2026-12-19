"""Kiểm thử vntraffic/batch.py bằng video tự sinh và detector giả (không nạp model YOLO)."""
import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

try:
    import cv2
    import numpy as np

    from vntraffic import batch
    from vntraffic.detection import Detection
except ModuleNotFoundError as e:
    if e.name not in ('cv2', 'numpy', 'torch', 'ultralytics'):
        raise
    raise unittest.SkipTest(f"chưa cài {e.name} (xem requirements.txt)")

from vntraffic.taxonomy import CAR, MOTORBIKE

W, H, FPS = 160, 120, 10


class FakeDetector:
    """Xe 1 đi xuống qua vạch, xe 2 đứng yên phía trên, xe 3 chỉ thoáng hiện ở khung đầu."""

    def __init__(self):
        self.n = 0

    def detect(self, frame):
        y = 20 + 10 * self.n
        out = [Detection(1, (10, y - 10, 30, y), 0.9, CAR), Detection(2, (60, 10, 80, 30), 0.9, MOTORBIKE)]
        if self.n == 0:
            out.append(Detection(3, (100, 10, 120, 30), 0.3, CAR))
        self.n += 1
        return out


def make_video(path, frames=10):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), FPS, (W, H))
    assert writer.isOpened()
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

    def run_batch(self, videos, make_detector=FakeDetector, **options):
        with contextlib.redirect_stdout(io.StringIO()):
            return batch.run_batch(videos, make_detector, self.out, **options)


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
        video = make_video(self.dir / 'Ngã tư.avi')
        s, out_dir = batch.run_one(video, FakeDetector(), self.out)
        self.assertEqual(out_dir.name, 'Nga_tu')
        self.assertEqual((s['nguon'], s['so_frame'], s['thoi_luong_s']), ('Ngã tư.avi', 10, 1.0))
        self.assertEqual((s['so_xe_da_thay'], s['so_xe_qua_vach']), (2, 1))          # xe 3 thoáng qua bị bỏ
        self.assertEqual(sum(s['qua_vach'].values()), 1)
        self.assertEqual(json.loads((out_dir / 'summary.json').read_text(encoding='utf-8')), s)
        rows = read_csv(out_dir / 'vehicles.csv')
        self.assertEqual([(r['track_id'], r['qua_vach']) for r in rows], [('1', '1'), ('2', '0')])
        self.assertFalse((out_dir / 'annotated.mp4').exists())

    def test_max_frames(self):
        s, _ = batch.run_one(make_video(self.dir / 'a.avi'), FakeDetector(), self.out, max_frames=4)
        self.assertEqual((s['so_frame'], s['so_xe_qua_vach']), (4, 0))

    def test_khong_ghi_de_ket_qua_cu(self):
        video = make_video(self.dir / 'a.avi')
        names = [batch.run_one(video, FakeDetector(), self.out)[1].name for _ in range(3)]
        self.assertEqual(names, ['a', 'a_2', 'a_3'])

    def test_luu_video_da_ve(self):
        _, out_dir = batch.run_one(make_video(self.dir / 'a.avi'), FakeDetector(), self.out, save_video=True)
        cap = cv2.VideoCapture(str(out_dir / 'annotated.mp4'))
        self.addCleanup(cap.release)
        self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 10)
        ok, frame = cap.read()
        self.assertTrue(ok)
        self.assertEqual(frame.shape, (H, W, 3))
        self.assertGreater(int(frame.max()), 100)                                  # nền đen: có nét vẽ


class RunBatchTest(BatchCase):
    def test_video_loi_khong_dung_ca_dot(self):
        bad = self.dir / 'hong.mp4'
        bad.write_bytes(b'khong phai video')
        good = make_video(self.dir / 'tot.avi')
        rows = self.run_batch([bad, good])
        self.assertEqual([r['trang_thai'] for r in rows], ['loi', 'ok'])
        saved = read_csv(self.out / 'batch_summary.csv')
        self.assertEqual([r['trang_thai'] for r in saved], ['loi', 'ok'])
        self.assertTrue(saved[0]['loi'])
        self.assertEqual((saved[1]['so_frame'], saved[1]['thu_muc']), ('10', 'tot'))
        self.assertFalse((self.out / 'hong').exists())

    def test_moi_video_mot_detector_moi(self):
        made = []

        def make():
            made.append(FakeDetector())
            return made[-1]
        self.run_batch([make_video(self.dir / 'a.avi'), make_video(self.dir / 'b.avi')], make)
        self.assertEqual([d.n for d in made], [10, 10])

    def test_giu_bang_tong_hop_cu(self):
        video = make_video(self.dir / 'a.avi')
        self.run_batch([video])
        self.run_batch([video])
        self.assertTrue((self.out / 'batch_summary.csv').exists())
        self.assertTrue((self.out / 'batch_summary_2.csv').exists())


class MainTest(BatchCase):
    def test_thu_muc_rong(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(batch.main([str(self.dir)]), 2)

    def test_tham_so_sai(self):
        for bad in (['--line-frac', '1.5'], ['--conf', '0'], ['--max-frames', '-1']):
            with self.subTest(bad), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                batch.main(['a.mp4', *bad])
            self.assertEqual(cm.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
