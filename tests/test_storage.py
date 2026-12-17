"""Kiểm thử vntraffic/storage.py: CSV từng xe, summary.json, dọn dữ liệu cũ."""
import csv
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path

from vntraffic import storage
from vntraffic.storage import (BASE_FIELDS, CsvSink, build_summary, cleanup_old, crossings_text, retention_loop,
                               track_record, write_summary)
from vntraffic.taxonomy import CAR, MOTORBIKE
from vntraffic.tracks import VehicleTrack


def make_track(tid, vclass, t0=1.0, t1=2.5, n=3, crossed=None):
    tr = VehicleTrack(tid, t0)
    for i in range(n):
        tr.add_observation((0, 0, 10, 10), vclass, 0.9, t0 + (t1 - t0) * i / max(n - 1, 1))
    if crossed is not None:
        tr.crossed = crossed
    return tr


def read_csv(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def age(path, days):
    old = time.time() - days * 86400
    os.utime(path, (old, old))


class TempDirCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()


class TrackRecordTest(unittest.TestCase):
    def test_from_vehicle_track(self):
        r = track_record(make_track(7, CAR, 1.0, 2.5, crossed=True))
        self.assertEqual(r['track_id'], 7)
        self.assertEqual(r['loai_xe'], 'Ô tô con')
        self.assertEqual(r['first_seen_s'], 1.0)
        self.assertEqual(r['last_seen_s'], 2.5)
        self.assertEqual(r['so_khung'], 3)
        self.assertEqual(r['qua_vach'], 1)

    def test_track_without_crossed_attribute(self):
        self.assertEqual(track_record(make_track(1, CAR))['qua_vach'], 0)

    def test_track_without_class(self):
        self.assertEqual(track_record(VehicleTrack(2))['loai_xe'], '')

    def test_uses_record_method_when_present(self):
        class WithRecord:
            def record(self):
                return {'track_id': 99, 'bien_so': '51A-123.45'}
        self.assertEqual(track_record(WithRecord()), {'track_id': 99, 'bien_so': '51A-123.45'})

    def test_dict_is_copied(self):
        src = {'track_id': 1}
        out = track_record(src)
        out['track_id'] = 2
        self.assertEqual(src['track_id'], 1)


class CsvSinkTest(TempDirCase):
    def test_header_only_when_nothing_written(self):
        p = self.dir / 'vehicles.csv'
        with CsvSink(p, BASE_FIELDS):
            pass
        self.assertEqual(p.read_text(encoding='utf-8-sig').strip(), ','.join(BASE_FIELDS))

    def test_writes_tracks_and_counts_rows(self):
        p = self.dir / 'vehicles.csv'
        with CsvSink(p, BASE_FIELDS) as sink:
            self.assertEqual(sink.write([make_track(1, CAR), make_track(2, MOTORBIKE, crossed=True)]), 2)
            sink.write([])
            sink.write(None)
            self.assertEqual(sink.rows, 2)
        rows = read_csv(p)
        self.assertEqual([r['loai_xe'] for r in rows], ['Ô tô con', 'Xe máy'])
        self.assertEqual([r['qua_vach'] for r in rows], ['0', '1'])

    def test_creates_parent_dirs(self):
        p = self.dir / 'a' / 'b' / 'vehicles.csv'
        with CsvSink(p, BASE_FIELDS):
            pass
        self.assertTrue(p.exists())

    def test_utf8_bom_for_excel(self):
        p = self.dir / 'v.csv'
        with CsvSink(p, BASE_FIELDS):
            pass
        self.assertTrue(p.read_bytes().startswith(b'\xef\xbb\xbf'))

    def test_no_bom_option(self):
        p = self.dir / 'v.csv'
        with CsvSink(p, BASE_FIELDS, excel_bom=False):
            pass
        self.assertFalse(p.read_bytes().startswith(b'\xef\xbb\xbf'))

    def test_extra_keys_ignored_missing_keys_blank(self):
        p = self.dir / 'v.csv'
        with CsvSink(p, ['track_id', 'bien_so']) as sink:
            sink.write([{'track_id': 1, 'khong_co_cot': 'x'}])
        self.assertEqual(read_csv(p), [{'track_id': '1', 'bien_so': ''}])

    def test_rows_flushed_before_close(self):
        p = self.dir / 'v.csv'
        with CsvSink(p, BASE_FIELDS) as sink:
            sink.write([make_track(1, CAR)])
            self.assertEqual(len(read_csv(p)), 1)

    def test_file_closed_on_error(self):
        p = self.dir / 'v.csv'
        with self.assertRaises(ValueError):
            with CsvSink(p, BASE_FIELDS) as sink:
                sink.write([make_track(1, CAR)])
                raise ValueError('lỗi giữa chừng')
        self.assertIsNone(sink._f)
        self.assertEqual(len(read_csv(p)), 1)

    def test_write_before_open_raises(self):
        with self.assertRaises(RuntimeError):
            CsvSink(self.dir / 'v.csv').write([])

    def test_default_fields(self):
        from vntraffic import tracks
        expected = list(getattr(tracks, 'CSV_FIELDS', BASE_FIELDS))
        self.assertEqual(storage.default_fields(), expected)


class SummaryTest(TempDirCase):
    def test_crossings_text(self):
        self.assertEqual(crossings_text({('Xe máy', 'vào'): 3, 'khac': 1}), {'Xe máy (vào)': 3, 'khac': 1})

    def test_build_summary_counts(self):
        recs = [{'loai_xe': 'Xe máy', 'qua_vach': 1}, {'loai_xe': 'Xe máy', 'qua_vach': 0},
                {'loai_xe': 'Ô tô con', 'qua_vach': True}, {'loai_xe': ''}]
        s = build_summary(recs, {('Xe máy', 'vào'): 1}, nguon='demo.mp4', so_frame=100)
        self.assertEqual(s['nguon'], 'demo.mp4')
        self.assertEqual(s['so_frame'], 100)
        self.assertEqual(s['so_xe_da_thay'], 4)
        self.assertEqual(s['so_xe_qua_vach'], 2)
        self.assertEqual(s['xe_theo_loai'], {'Xe máy': 2, 'Ô tô con': 1, 'Không rõ': 1})
        self.assertEqual(s['qua_vach'], {'Xe máy (vào)': 1})

    def test_build_summary_empty(self):
        s = build_summary([])
        self.assertEqual((s['so_xe_da_thay'], s['xe_theo_loai'], s['qua_vach']), (0, {}, {}))

    def test_write_summary_keeps_vietnamese(self):
        p = write_summary(self.dir / 'out' / 'summary.json', {'loai': 'Xe máy'})
        text = p.read_text(encoding='utf-8')
        self.assertIn('Xe máy', text)
        self.assertEqual(json.loads(text), {'loai': 'Xe máy'})
        self.assertFalse((self.dir / 'out' / 'summary.json.tmp').exists())

    def test_write_summary_overwrites(self):
        p = self.dir / 'summary.json'
        write_summary(p, {'a': 1})
        write_summary(p, {'a': 2})
        self.assertEqual(json.loads(p.read_text(encoding='utf-8')), {'a': 2})


class CleanupOldTest(TempDirCase):
    def touch(self, rel, days_old=0):
        p = self.dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('x')
        if days_old:
            age(p, days_old)
        return p

    def test_removes_only_old_files(self):
        old, new = self.touch('old.jpg', 31), self.touch('new.jpg', 1)
        self.assertEqual(cleanup_old([self.dir], 30), 1)
        self.assertFalse(old.exists())
        self.assertTrue(new.exists())

    def test_keep_list_is_respected(self):
        old = self.touch('dang_dung.mp4', 40)
        self.assertEqual(cleanup_old([self.dir], 30, keep=[str(old)]), 0)
        self.assertTrue(old.exists())

    def test_removes_empty_subdirs_but_not_root(self):
        self.touch('a/b/old.jpg', 40)
        cleanup_old([self.dir], 30)
        self.assertFalse((self.dir / 'a').exists())
        self.assertTrue(self.dir.exists())

    def test_keeps_non_empty_subdirs(self):
        self.touch('a/old.jpg', 40)
        self.touch('a/new.jpg', 1)
        cleanup_old([self.dir], 30)
        self.assertTrue((self.dir / 'a' / 'new.jpg').exists())

    def test_missing_root_is_ignored(self):
        self.assertEqual(cleanup_old([self.dir / 'khong_ton_tai'], 30), 0)

    def test_multiple_roots(self):
        self.touch('r1/a.jpg', 40)
        self.touch('r2/b.jpg', 40)
        self.assertEqual(cleanup_old([self.dir / 'r1', self.dir / 'r2'], 30), 2)

    def test_zero_days_deletes_nothing(self):
        self.touch('old.jpg', 400)
        self.assertEqual(cleanup_old([self.dir], 0), 0)

    @unittest.skipIf(os.name == 'nt', 'symlink cần quyền admin trên Windows')
    def test_broken_symlink_does_not_crash(self):
        link = self.dir / 'hong.lnk'
        os.symlink(self.dir / 'khong_co', link)
        os.utime(link, (time.time() - 40 * 86400,) * 2, follow_symlinks=False)
        self.assertEqual(cleanup_old([self.dir], 30), 1)
        self.assertFalse(os.path.lexists(link))


class RetentionLoopTest(TempDirCase):
    def test_cleans_then_stops(self):
        p = self.dir / 'old.jpg'
        p.write_text('x')
        age(p, 40)
        stop = threading.Event()
        th = threading.Thread(target=retention_loop, args=([self.dir], 30, stop), kwargs={'interval_s': 0.05})
        th.start()
        time.sleep(0.2)
        stop.set()
        th.join(2)
        self.assertFalse(th.is_alive())
        self.assertFalse(p.exists())

    def test_keep_fn_is_called(self):
        p = self.dir / 'dang_dung.jpg'
        p.write_text('x')
        age(p, 40)
        stop = threading.Event()
        stop.set()
        retention_loop([self.dir], 30, stop, keep_fn=lambda: [str(p)])
        self.assertTrue(p.exists())

    def test_survives_errors(self):
        stop = threading.Event()
        stop.set()
        calls = []

        def bad_keep():
            calls.append(1)
            raise RuntimeError('hỏng')
        retention_loop([self.dir], 30, stop, keep_fn=bad_keep)   # không được ném lỗi ra ngoài
        self.assertEqual(calls, [1])

    def test_disabled_when_days_zero(self):
        stop = threading.Event()
        retention_loop([self.dir], 0, stop)                       # trả về ngay, không chờ
        self.assertFalse(stop.is_set())


if __name__ == '__main__':
    unittest.main()
