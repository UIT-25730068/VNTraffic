"""Kiểm thử vntraffic/utils.py: tên file, che mật khẩu, phân loại nguồn, chặn địa chỉ nội bộ. Không dùng mạng."""
import hashlib
import os
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vntraffic import config
from vntraffic.utils import (_CheckedRedirect, check_url, download, ensure_file, final_url, is_inside, is_live_source, is_remote_file,
                             is_url, mask_url, safe_err, slug, strip_accents)


def resolves_to(*ips):
    return patch('vntraffic.utils.socket.getaddrinfo', return_value=[(0, 0, 0, '', (ip, 0)) for ip in ips])


class TextTest(unittest.TestCase):
    def test_bo_dau(self):
        self.assertEqual(strip_accents('Đường Nguyễn Huệ, xe tải'), 'Duong Nguyen Hue, xe tai')

    def test_slug(self):
        for raw, expected in {'Quầy lễ tân': 'Quay_le_tan', '../../etc/passwd': 'etc_passwd', '***': 'nguon', '': 'nguon'}.items():
            with self.subTest(raw):
                self.assertEqual(slug(raw), expected)

    def test_slug_gioi_han_do_dai(self):
        self.assertEqual(len(slug('a' * 100)), 40)


class MaskTest(unittest.TestCase):
    def test_che_mat_khau_va_tham_so(self):
        for raw, expected in {
            'rtsp://u:p@ip/s?token=x': 'rtsp://u:***@ip/s?...',
            'rtsp://u:p@ss/w@ip/s': 'rtsp://u:***@ip/s',
            'http://h/a.m3u8#khoa': 'http://h/a.m3u8?...',
            'http://h/a.mp4': 'http://h/a.mp4',
            'video.mp4': 'video.mp4',
        }.items():
            with self.subTest(raw):
                self.assertEqual(mask_url(raw), expected)

    def test_webcam_la_so(self):
        self.assertEqual(mask_url(0), '0')

    def test_loi_khong_lo_duong_dan_va_mat_khau(self):
        text = safe_err(ValueError(f"hỏng {config.BASE_DIR}/data/a.mp4 từ rtsp://u:bimat@cam/1"))
        self.assertNotIn(str(config.BASE_DIR), text)
        self.assertNotIn('bimat', text)

    def test_loi_he_dieu_hanh_khong_lo_ten_file(self):
        self.assertNotIn('bimat.txt', safe_err(FileNotFoundError(2, 'No such file', '/x/bimat.txt')))

    def test_loi_dai_bi_cat(self):
        self.assertEqual(len(safe_err(ValueError('a' * 500), 50)), 50)


class SourceKindTest(unittest.TestCase):
    def test_nhan_link(self):
        for s in ('rtsp://a', 'RTSPS://a', 'rtmp://a', 'http://a', 'https://a'):
            with self.subTest(s):
                self.assertTrue(is_url(s))
        for s in ('file:///etc/passwd', 'ftp://a', 'a.mp4', 0):
            with self.subTest(s):
                self.assertFalse(is_url(s))

    def test_file_qua_link(self):
        self.assertTrue(is_remote_file('https://h/a.MP4?x=1'))
        self.assertFalse(is_remote_file('https://h/live.m3u8'))
        self.assertFalse(is_remote_file('rtsp://h/a.mp4'))

    def test_nguon_truc_tiep(self):
        for source, live in ((0, True), ('rtsp://h/1', True), ('http://h/x.m3u8', True), ('http://h/a.mp4', False), ('a.mp4', False)):
            with self.subTest(source):
                self.assertEqual(is_live_source(source), live)


class CheckUrlTest(unittest.TestCase):
    def test_dia_chi_cong_cong(self):
        with resolves_to('8.8.8.8'):
            check_url('https://example.com/a.mp4')

    def test_mot_ip_noi_bo_trong_nhieu_ip_van_chan(self):
        with resolves_to('8.8.8.8', '10.0.0.5'), self.assertRaisesRegex(ValueError, 'nội bộ'):
            check_url('https://example.com/')

    def test_ipv4_giau_trong_ipv6(self):
        for ip in ('::ffff:169.254.169.254', '64:ff9b::a9fe:a9fe', '2002:a9fe:a9fe::'):
            with self.subTest(ip), resolves_to(ip), self.assertRaises(ValueError):
                check_url('http://example.com/', allow_private=True)

    def test_khong_phan_giai_duoc_ten(self):
        with patch('vntraffic.utils.socket.getaddrinfo', side_effect=socket.gaierror), \
                self.assertRaisesRegex(ValueError, 'Không phân giải'):
            check_url('http://khong-co.example/')

    def test_link_qua_dai(self):
        with self.assertRaises(ValueError):
            check_url('http://8.8.8.8/' + 'a' * 2048)

    def test_chuyen_huong_ve_dia_chi_noi_bo_bi_chan(self):
        with self.assertRaises(ValueError):
            _CheckedRedirect(False).redirect_request(None, None, 302, '', {}, 'http://127.0.0.1/')

    def test_rtsp_giu_nguyen(self):
        self.assertEqual(final_url('rtsp://cam/1'), 'rtsp://cam/1')


class IsInsideTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name) / 'data'
        self.base.mkdir()

    def test_trong_va_ngoai(self):
        self.assertTrue(is_inside(self.base, self.base / 'a' / 'b.mp4'))
        self.assertFalse(is_inside(self.base, self.base / '..' / 'bimat'))
        self.assertFalse(is_inside(self.base, self.base.with_name('data2') / 'a'))

    @unittest.skipIf(os.name == 'nt', 'symlink cần quyền admin trên Windows')
    def test_symlink_tro_ra_ngoai(self):
        (self.base / 'link').symlink_to(self.base.parent)
        self.assertFalse(is_inside(self.base, self.base / 'link' / 'bimat'))



class EnsureFileTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'model.pt'
        self.path.write_bytes(b'model')
        self.sha = hashlib.sha256(b'model').hexdigest()

    def test_dung_bam_thi_khong_tai_va_chi_bam_mot_lan(self):
        with patch('vntraffic.utils.download') as down:
            ensure_file(self.path, 'https://x', self.sha)
            with patch('vntraffic.utils.sha256_of') as sha:
                self.assertEqual(ensure_file(self.path, 'https://x', self.sha), self.path)
        down.assert_not_called()
        sha.assert_not_called()

    def test_sai_bam_thi_bo_va_tai_lai(self):
        self.path.write_bytes(b'bi thay')
        with patch('vntraffic.utils.download', return_value=self.path) as down:
            ensure_file(self.path, 'https://x', self.sha)
        self.assertFalse(self.path.exists())
        down.assert_called_once()

    def test_chi_tai_qua_https(self):
        with self.assertRaisesRegex(ValueError, 'https'):
            download('http://x/model.pt', self.path)


if __name__ == '__main__':
    unittest.main()
