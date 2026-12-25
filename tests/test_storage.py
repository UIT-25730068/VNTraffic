"""Kiểm thử vntraffic/storage.py và vòng dọn dữ liệu của web: CSV từng xe, summary.json, xoá file cũ."""
import contextlib
import csv
import io
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from vntraffic.storage import CsvSink, cleanup_old, write_summary
from vntraffic.taxonomy import VEHICLES
from vntraffic.tracks import CSV_FIELDS, VehicleTrack
from vntraffic.web import app


def make_track(tid, kind='car'):
    tr = VehicleTrack(tid, 1.0)
    tr.observe(VEHICLES[kind], 2.5)
    return tr


def read_csv(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


class TempDirCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def touch(self, rel, days_old=0.0):
        p = self.dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('x')
        old = time.time() - days_old * 86400
        os.utime(p, (old, old))
        return p


class CsvSinkTest(TempDirCase):
    def test_chi_co_tieu_de_khi_khong_co_xe(self):
        p = self.dir / 'a' / 'b' / 'v.csv'                                    # thư mục cha được tạo tự động
        with CsvSink(p) as sink:
            sink.write([])
        self.assertEqual(p.read_text(encoding='utf-8-sig').strip().split(','), CSV_FIELDS)

    def test_ghi_tung_xe(self):
        p = self.dir / 'v.csv'
        with CsvSink(p) as sink:
            sink.write([make_track(1), make_track(2, 'motorbike')])
            sink.write([make_track(3)])
        self.assertEqual([(r['track_id'], r['loai_xe'], r['last_seen_s']) for r in read_csv(p)],
                         [('1', 'ô tô con', '2.5'), ('2', 'xe máy', '2.5'), ('3', 'ô tô con', '2.5')])

    def test_co_bom_de_excel_hien_dung_tieng_viet(self):
        p = self.dir / 'v.csv'
        with CsvSink(p):
            pass
        self.assertTrue(p.read_bytes().startswith(b'\xef\xbb\xbf'))

    def test_cot_tuy_chon_khoa_thua_va_khoa_thieu(self):
        p = self.dir / 'v.csv'
        with CsvSink(p, ['a', 'b']) as sink:
            sink.write_rows([{'a': 1, 'la': 'x'}])
        self.assertEqual(read_csv(p), [{'a': '1', 'b': ''}])

    def test_doc_duoc_ngay_khi_dang_ghi(self):
        p = self.dir / 'v.csv'
        with CsvSink(p) as sink:
            sink.write([make_track(1)])
            self.assertEqual(len(read_csv(p)), 1)

    def test_dong_file_ca_khi_loi(self):
        p = self.dir / 'v.csv'
        with self.assertRaises(ValueError), CsvSink(p) as sink:
            sink.write([make_track(1)])
            raise ValueError('lỗi giữa chừng')
        self.assertTrue(sink._f.closed)
        self.assertEqual(len(read_csv(p)), 1)


class WriteSummaryTest(TempDirCase):
    def test_giu_dau_tieng_viet_va_khong_de_lai_file_tam(self):
        p = self.dir / 'out' / 'summary.json'
        write_summary(p, {'loai': 'xe máy'})
        self.assertIn('xe máy', p.read_text(encoding='utf-8'))
        self.assertEqual(list(p.parent.iterdir()), [p])

    def test_ghi_loi_thi_giu_ban_cu(self):
        p = self.dir / 'summary.json'
        write_summary(p, {'a': 1})
        with self.assertRaises(TypeError):
            write_summary(p, {'a': object()})
        self.assertEqual(json.loads(p.read_text(encoding='utf-8')), {'a': 1})


class CleanupOldTest(TempDirCase):
    def test_chi_xoa_file_cu(self):
        old, new = self.touch('old.jpg', 31), self.touch('new.jpg', 29)
        self.assertEqual(cleanup_old([self.dir], 30), 1)
        self.assertEqual((old.exists(), new.exists()), (False, True))

    def test_giu_file_dang_dung(self):
        old = self.touch('dang_dung.mp4', 40)
        self.assertEqual(cleanup_old([self.dir], 30, keep=[str(old)]), 0)
        self.assertTrue(old.exists())

    def test_xoa_thu_muc_rong_nhung_giu_goc(self):
        self.touch('a/b/old.jpg', 40)
        self.touch('c/new.jpg')
        cleanup_old([self.dir], 30)
        self.assertEqual([p.name for p in self.dir.iterdir()], ['c'])

    def test_nhieu_thu_muc_va_thu_muc_khong_ton_tai(self):
        self.touch('r1/a.jpg', 40)
        self.touch('r2/b.jpg', 40)
        self.assertEqual(cleanup_old([self.dir / 'r1', self.dir / 'khong_co', self.dir / 'r2'], 30), 2)

    def test_0_ngay_la_tat_don_dep(self):
        for days in (0, -1):
            with self.subTest(days):
                p = self.touch('a.jpg', 400)
                self.assertEqual(cleanup_old([self.dir], days), 0)
                self.assertTrue(p.exists())

    @unittest.skipIf(os.name == 'nt', 'symlink cần quyền admin trên Windows')
    def test_link_hong(self):
        link = self.dir / 'hong.lnk'
        link.symlink_to(self.dir / 'khong_co')
        os.utime(link, (time.time() - 40 * 86400,) * 2, follow_symlinks=False)
        self.assertEqual(cleanup_old([self.dir], 30), 1)
        self.assertFalse(os.path.lexists(link))


class RetentionLoopTest(TempDirCase):
    def run_loop(self, workers=(), cleanup=cleanup_old):
        stop = threading.Event()
        stop.set()                                                            # chạy đúng một vòng
        hub = SimpleNamespace(workers=dict(enumerate(workers)), stop_event=stop)
        with patch.object(app, 'WEB_OUT', self.dir / 'web'), patch.object(app.config, 'UPLOAD_DIR', self.dir / 'up'), \
                contextlib.redirect_stdout(io.StringIO()) as log, patch.object(app, 'cleanup_old', cleanup):
            app.retention_loop(hub, 30)
        return log.getvalue()

    def test_giu_video_va_ket_qua_cua_luong_dang_chay(self):
        video, image = self.touch('up/a.mp4', 40), self.touch('web/dang_chay/x.jpg', 40)
        old_video, old_image = self.touch('up/b.mp4', 40), self.touch('web/da_xong/x.jpg', 40)
        log = self.run_loop([SimpleNamespace(source=str(video), is_alive=lambda: True, out_dir=image.parent)])
        self.assertEqual([p.exists() for p in (video, image, old_video, old_image)], [True, True, False, False])
        self.assertIn('2 file', log)

    def test_loi_khong_lam_chet_luong(self):
        def broken(*args):
            raise RuntimeError('hỏng')
        self.assertIn('hỏng', self.run_loop(cleanup=broken))


if __name__ == '__main__':
    unittest.main()
