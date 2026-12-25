"""Kiểm thử vntraffic/web/hub.py: quản lý nguồn và luồng xử lý, dùng detector giả."""
import csv
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from vntraffic import config
from vntraffic.config import AnalyzerOptions
from vntraffic.detection import Detection
from vntraffic.media import ResolvedSource
from vntraffic.taxonomy import VEHICLES
from vntraffic.web import hub as hub_module
from vntraffic.web.hub import Hub, TrafficWorker, class_legend, video_time


class MovingCar:
    """Một ô tô đi xuống qua vạch (khung cao 100, vạch ở 60)."""

    def __init__(self):
        self.y = 20

    def detect(self, frame, hires=False):
        self.y += 7
        return [Detection(1, (10, self.y - 10, 30, self.y), 0.9, VEHICLES['car'])]


def make_hub(detector=MovingCar, **kwargs):
    models = SimpleNamespace(detector=lambda options: detector(), restorer=lambda options: None, infer_lock=threading.Lock(), device='cpu')
    return Hub(AnalyzerOptions(detector='coco', plates=False, enhance='off'), models=models, **kwargs)


class HelperTest(unittest.TestCase):
    def test_thoi_gian_video(self):
        self.assertEqual(video_time(50, 25), 2.0)

    def test_thoi_gian_khi_phat_lap(self):
        self.assertEqual([video_time(n, 10, 20) for n in (1, 20, 21, 40)], [0.1, 2.0, 0.1, 2.0])

    def test_chu_giai_mau_css(self):
        legend = {x['key']: x for x in class_legend()}
        self.assertEqual(len(legend), len(VEHICLES))
        self.assertEqual(legend['ambulance']['color'], '#ff0000')             # BGR (0, 0, 255) là màu đỏ


class AddSourceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / 'data'
        self.data.mkdir()
        (self.data / 'a.mp4').touch()
        for p in (patch.object(config, 'BASE_DIR', self.root), patch.object(config, 'DATA_DIR', self.data),
                  patch.object(TrafficWorker, 'run')):
            p.start()
            self.addCleanup(p.stop)
        self.hub = make_hub()

    def test_file_trong_data(self):
        w = self.hub.add_source('data/a.mp4')
        self.assertEqual((w.sid, w.name, w.kind, w.live), (1, 'a.mp4', 'file', False))

    def test_webcam(self):
        w = self.hub.add_source(' 0 ', name='Cổng trước')
        self.assertEqual((w.source, w.name, w.kind, w.live), (0, 'Cổng trước', 'webcam', True))

    def test_nguon_khong_hop_le(self):
        (self.root / 'ngoai.mp4').touch()
        for value, message in {'': 'Chưa nhập', '64': 'webcam', 'data/khong_co.mp4': 'Không tìm thấy',
                               str(self.root / 'ngoai.mp4'): 'data/', 'data/../ngoai.mp4': 'data/'}.items():
            with self.subTest(value), self.assertRaisesRegex(ValueError, message):
                self.hub.add_source(value)
        self.assertEqual(self.hub.workers, {})

    def test_link_dung_ket_qua_bo_giai(self):
        self.hub.resolver = SimpleNamespace(resolve=lambda url, private: ResolvedSource('https://cdn/a.mp4', False, 'Ngã tư'))
        w = self.hub.add_source('https://youtu.be/1')
        self.assertEqual((w.source, w.name, w.kind), ('https://cdn/a.mp4', 'Ngã tư', 'link'))

    def test_gioi_han_so_nguon(self):
        for _ in range(config.MAX_SOURCES):
            self.hub.add_source('0')
        with self.assertRaisesRegex(ValueError, str(config.MAX_SOURCES)):
            self.hub.add_source('0')
        self.hub.workers[1].status = 'finished'                               # một nguồn xong thì nhường chỗ
        self.hub.add_source('0')

    def test_chi_giu_8_nguon_da_ket_thuc_gan_nhat(self):
        for _ in range(10):
            self.hub.add_source('0').status = 'finished'
        self.hub.add_source('0')
        self.assertEqual(sorted(self.hub.workers), [3, 4, 5, 6, 7, 8, 9, 10, 11])

    def test_go_nguon(self):
        w = self.hub.add_source('0')
        self.hub.remove_source(w.sid)
        self.assertTrue(w.stopped.is_set())
        with self.assertRaises(KeyError):
            self.hub.remove_source(w.sid)


class OptionsTest(unittest.TestCase):
    def test_ghi_de_khong_doi_mac_dinh(self):
        hub = make_hub()
        o = hub.options_for(conf=0.5, detector=None)
        self.assertEqual((o.conf, o.detector), (0.5, 'coco'))
        self.assertIsNone(hub.defaults.conf)

    def test_gia_tri_sai(self):
        for bad in ({'detector': 'yolo99'}, {'enhance': 'x'}, {'flow': 'diagonal'}, {'imgsz': 100}, {'light': '2,2'},
                    {'stop_line': 'x'}, {'light_schedule': '9-1'}):
            with self.subTest(bad), self.assertRaises(ValueError):
                make_hub().options_for(**bad)

    def test_co_anh_0_la_tu_chon(self):
        self.assertIsNone(make_hub().options_for(imgsz=0).imgsz)


class WorkerRunTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'a.avi'
        p = patch.object(hub_module, 'WEB_OUT', Path(tmp.name) / 'web')
        p.start()
        self.addCleanup(p.stop)
        writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*'MJPG'), 10, (1280, 100))
        for _ in range(8):
            writer.write(np.zeros((100, 1280, 3), np.uint8))
        writer.release()

    def run_worker(self, hub, source=None):
        w = TrafficWorker(hub, 1, 'thử', source or str(self.path), False, False, hub.defaults)
        hub.workers[1] = w
        w.run()
        return w

    def test_chay_het_video(self):
        hub = make_hub()
        w = self.run_worker(hub)
        info = w.info()
        self.assertEqual((info['status'], info['error'], info['frames']), ('finished', '', 8))
        self.assertEqual(info['xe_theo_loai'], {'ô tô con': 1})
        self.assertEqual(info['qua_vach'], {'ô tô con (xuôi)': 1})
        self.assertEqual(info['trong_khung'], {})
        self.assertIsNone(w.analyzer.detector)                                # đã nhả model
        with open(w.out_dir / 'vehicles.csv', encoding='utf-8-sig', newline='') as f:
            self.assertEqual([r['qua_vach'] for r in csv.DictReader(f)], ['xuôi'])
        self.assertEqual(hub.stats(), {'xe_theo_loai': {'ô tô con': 1}, 'tong_xe': 1, 'so_bien': 0, 'nguon': 1})
        jpeg = cv2.imdecode(np.frombuffer(w.jpeg, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(jpeg.shape[1], 960)                                  # ảnh cho trình duyệt được thu nhỏ

    def test_file_khong_mo_duoc(self):
        w = self.run_worker(make_hub(), str(self.path.with_name('khong_co.avi')))
        self.assertEqual(w.status, 'error')
        self.assertIn('Không mở được', w.error)

    def test_thieu_model(self):
        def missing():
            raise ValueError('Chưa có file model')
        w = self.run_worker(make_hub(missing))
        self.assertEqual(w.status, 'error')
        self.assertIn('Chưa có file model', w.error)

    def test_loi_khi_dang_xu_ly(self):
        class Broken:
            def detect(self, frame, hires=False):
                raise RuntimeError('hỏng GPU')
        w = self.run_worker(make_hub(Broken))
        self.assertEqual(w.status, 'error')
        self.assertIn('hỏng GPU', w.error)
        self.assertFalse(w.reader.is_alive())

    def test_dem_ca_xe_da_roi_khung_va_xe_dang_thay(self):
        w = TrafficWorker(make_hub(), 1, 'thử', 0, False, False, AnalyzerOptions())
        w.totals.update(['ô tô con'])
        w.analyzer = SimpleNamespace(tracks={i: SimpleNamespace(vclass=VEHICLES['car'], confirmed=ok) for i, ok in enumerate((True, False))})
        self.assertEqual(w.counts(), {'ô tô con': 2})

    def test_xe_thoang_qua_chua_tinh(self):
        class Flicker(MovingCar):
            def detect(self, frame, hires=False):
                found = super().detect(frame)
                return found if self.y <= 34 else []                          # chỉ thấy ở 2 khung đầu
        self.assertEqual(self.run_worker(make_hub(Flicker)).info()['xe_theo_loai'], {})

    def test_shutdown_dung_moi_luong(self):
        hub = make_hub()
        w = hub.add_source(str(self.path), realtime=True, loop=True, allow_any_file=True)
        hub.shutdown()
        self.assertFalse(w.is_alive())
        self.assertTrue(hub.stop_event.is_set())


if __name__ == '__main__':
    unittest.main()
