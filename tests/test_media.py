"""Kiểm thử vntraffic/web/media.py: giải link và chuyển mã video. Không gọi mạng, yt-dlp hay ffmpeg thật."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from vntraffic.web.media import DirectResolver, LinkResolver, ResolvedSource, VideoIngest, YtDlpResolver

RUN = 'vntraffic.web.media.subprocess.run'


class ResolverTest(unittest.TestCase):
    def test_link_truc_tiep_va_trang_web(self):
        r = DirectResolver()
        for url, ok in {'rtsp://cam/1': True, 'https://h.vn/a.mp4': True, 'https://www.youtube.com/watch?v=1': False,
                        'https://youtu.be/1': False, 'https://netflix.com/': True}.items():       # netflix.com kết thúc bằng x.com
            with self.subTest(url):
                self.assertEqual(r.can_handle(url), ok)

    def test_rtsp_la_luong_truc_tiep(self):
        res = DirectResolver().resolve('rtsp://u:bimat@cam/1')
        self.assertEqual((res.source, res.live), ('rtsp://u:bimat@cam/1', True))
        self.assertNotIn('bimat', res.title)

    def ytdlp(self, info):
        with patch(RUN, return_value=SimpleNamespace(stdout=json.dumps(info))) as run:
            return YtDlpResolver('yt-dlp').resolve('https://youtu.be/1'), run.call_args.args[0]

    def test_ytdlp(self):
        res, cmd = self.ytdlp({'url': 'https://cdn/a.mp4', 'is_live': True, 'title': 't' * 100})
        self.assertEqual((res.source, res.live, len(res.title)), ('https://cdn/a.mp4', True, 60))
        self.assertEqual(cmd[-2:], ['--', 'https://youtu.be/1'])            # link không thể bị hiểu thành tuỳ chọn

    def test_ytdlp_lay_dinh_dang_dau(self):
        self.assertEqual(self.ytdlp({'requested_formats': [{'url': 'https://cdn/v.mp4'}]})[0].source, 'https://cdn/v.mp4')

    def test_ytdlp_khong_co_video(self):
        for info in ({}, {'url': 'file:///etc/passwd'}):
            with self.subTest(info), self.assertRaises(ValueError):
                self.ytdlp(info)

    def test_ytdlp_qua_thoi_gian(self):
        with patch(RUN, side_effect=subprocess.TimeoutExpired('yt-dlp', 60)), self.assertRaisesRegex(ValueError, 'yt-dlp'):
            YtDlpResolver('yt-dlp').resolve('https://youtu.be/1')

    def test_ytdlp_tra_ve_dia_chi_noi_bo_bi_chan(self):
        with patch.object(YtDlpResolver, 'resolve', return_value=ResolvedSource('http://127.0.0.1/a', False)), \
                self.assertRaisesRegex(ValueError, 'nội bộ'):
            LinkResolver([YtDlpResolver('yt-dlp')]).resolve('http://8.8.8.8/', allow_private=True)

    def test_khong_co_bo_giai(self):
        never = SimpleNamespace(can_handle=lambda url: False)
        with self.assertRaisesRegex(ValueError, 'Không có bộ giải'):
            LinkResolver([never]).resolve('http://8.8.8.8/')


class IngestTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'a.mkv'
        self.path.write_bytes(b'goc')
        self.out = self.path.with_name('a_h264.mp4')

    def ffmpeg(self, cmd, **kwargs):
        Path(cmd[-1]).write_bytes(b'moi')

    def test_doc_duoc_thi_giu_nguyen(self):
        with patch.object(VideoIngest, 'readable', return_value=True), patch(RUN) as run:
            self.assertEqual(VideoIngest('ffmpeg').ensure_readable(self.path), self.path)
        run.assert_not_called()

    def test_chuyen_ma_thanh_cong(self):
        with patch.object(VideoIngest, 'readable', side_effect=[False, True]), patch(RUN, side_effect=self.ffmpeg):
            self.assertEqual(VideoIngest('ffmpeg').ensure_readable(self.path), self.out)
        self.assertTrue(self.out.exists())
        self.assertFalse(self.path.exists())

    def test_chuyen_ma_xong_van_hong_thi_don_sach(self):
        with patch.object(VideoIngest, 'readable', return_value=False), patch(RUN, side_effect=self.ffmpeg), \
                self.assertRaises(ValueError):
            VideoIngest('ffmpeg').ensure_readable(self.path)
        self.assertEqual(list(self.path.parent.iterdir()), [])

    def test_khong_co_ffmpeg(self):
        with patch('vntraffic.web.media.shutil.which', return_value=None), self.assertRaisesRegex(ValueError, 'chưa có ffmpeg'):
            VideoIngest().ensure_readable(self.path)


if __name__ == '__main__':
    unittest.main()
