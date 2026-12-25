"""Kiểm thử cấu hình .env và lớp ghi database bằng kết nối giả (không đụng database thật)."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vntraffic import db
from vntraffic.envfile import load_env, set_env
from vntraffic.storage import CsvSink


class FakeConn:
    def __init__(self, log, fail=0):
        self.log, self.fail = log, fail

    def cursor(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def executemany(self, sql, rows):
        if self.fail:
            self.fail -= 1
            raise OSError('mất mạng')
        self.log.extend(rows)

    def execute(self, sql, args=()):
        self.log.append((sql, args))
        return 3

    def commit(self):
        pass

    def close(self):
        pass


class EnvTests(unittest.TestCase):
    def test_tu_tao_env_tu_file_mau_va_ghi_them_khoa(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {}, clear=True):
            path, example = Path(d) / '.env', Path(d) / '.env.example'
            example.write_text('# ghi chú\nDB_HOST=vidu\nAPP_PASSWORD=\n', encoding='utf-8')
            self.assertEqual(load_env(path, example), {'DB_HOST': 'vidu', 'APP_PASSWORD': ''})
            set_env('APP_PASSWORD', 'a=b', path)
            self.assertEqual(load_env(path, example), {'DB_HOST': 'vidu', 'APP_PASSWORD': 'a=b'})

    def test_bien_moi_truong_uu_tien_hon_file(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {'DB_HOST': 'khac'}, clear=True):
            path = Path(d) / '.env'
            path.write_text('DB_HOST=vidu\n', encoding='utf-8')
            self.assertEqual(load_env(path, path)['DB_HOST'], 'khac')


class ConnectTests(unittest.TestCase):
    ENV = {'DB_HOST': 'h', 'DB_USER': 'u', 'DB_PASSWORD': 'p', 'DB_NAME': 'n'}

    def connect(self, cipher):
        conn = mock.MagicMock()
        conn.cursor.return_value.__enter__.return_value.fetchone.return_value = ('Ssl_cipher', cipher)
        fake = mock.Mock(connect=mock.Mock(return_value=conn))
        with mock.patch.dict(sys.modules, {'pymysql': fake}):
            db.connect(self.ENV)
        return fake.connect.call_args.kwargs

    def test_gio_viet_nam(self):
        self.assertEqual(self.connect('TLS_AES_256_GCM_SHA384')['init_command'], "SET time_zone = '+07:00'")

    def test_khong_ma_hoa_thi_tu_choi(self):
        with self.assertRaises(ConnectionError):
            self.connect('')


class WriterTests(unittest.TestCase):
    RECORD = {'track_id': 7, 'loai_xe': 'xe máy', 'bien_so': '59X1-123.45', 'bien_so_conf': 0.9, 'nguoc_chieu': 0}

    def test_ghi_va_thu_lai_khi_loi(self):
        log = []
        conn = FakeConn(log, fail=1)
        w = db.DbWriter({}, connector=lambda env: conn, retry_s=0.01)
        w.add('luot-1', [self.RECORD])
        self.assertTrue(w.flush(5))
        self.assertEqual(log, [db.row_of('luot-1', self.RECORD)])
        self.assertEqual(db.INSERT.count('%s'), len(log[0]))

    def test_xoa_dong_cu_30_ngay(self):
        log = []
        w = db.DbWriter({}, connector=lambda env: FakeConn(log))
        self.assertEqual(w.purge(30), 3)
        self.assertEqual(log, [(db.PURGE, (30 * 86400,))])
        self.assertEqual(w.purge(0), 0)

    def test_csv_sink_gui_dong_sang_database(self):
        sent = []
        track = mock.Mock(record=lambda: dict(self.RECORD))
        with tempfile.TemporaryDirectory() as d, mock.patch.object(db, 'WRITER', mock.Mock(add=lambda s, r: sent.append((s, r)))):
            with CsvSink(Path(d) / 'luot' / 'vehicles.csv') as sink:
                sink.write([track])
        self.assertTrue(sent[0][0].startswith('luot-'))
        self.assertEqual(sent[0][1], [self.RECORD])

    def test_chua_bat_database_khi_import(self):
        self.assertIsNone(db.WRITER)


if __name__ == '__main__':
    unittest.main()
