"""
Đầu vào video: link, file tải lên, định dạng lạ.

UrlResolver (ABC)  - đổi 1 link thành nguồn đọc được: resolve(url) trả về ResolvedSource
  DirectResolver   - rtsp/rtmp/http(s) trỏ thẳng tới luồng hoặc file video: dùng nguyên
  YtDlpResolver    - link trang web (YouTube, Facebook, TikTok...) bằng công cụ yt-dlp nếu máy có
VideoIngest        - kiểm tra file video đọc được; không đọc được (codec/container lạ) thì chuyển mã sang mp4 H.264 bằng ffmpeg
"""
from __future__ import annotations

import json
import shutil
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import cv2

from .utils import check_url, final_url, is_live_source, is_url, mask_url, safe_err


@dataclass
class ResolvedSource:
    source: str                 # thứ đưa cho OpenCV
    live: bool                  # luồng trực tiếp (chạy mãi) hay file hữu hạn
    title: str = ''


class UrlResolver(ABC):
    @abstractmethod
    def can_handle(self, url: str) -> bool:
        ...

    @abstractmethod
    def resolve(self, url: str, allow_private: bool = False) -> ResolvedSource:
        ...


class DirectResolver(UrlResolver):
    """Luồng camera (rtsp, rtmp, HLS .m3u8, MJPEG) và link file video trực tiếp."""
    PAGE_HINT = ('youtube.com', 'youtu.be', 'facebook.com', 'fb.watch', 'tiktok.com', 'vimeo.com', 'dailymotion.com',
                 'twitter.com', 'x.com', 'instagram.com')

    def can_handle(self, url):
        low = url.lower()
        if not low.startswith('http'):
            return True
        from urllib.parse import urlparse
        host = (urlparse(url).hostname or '').lower()
        return not any(host == h or host.endswith('.' + h) for h in self.PAGE_HINT)

    def resolve(self, url, allow_private=False):
        url = final_url(url, allow_private)          # theo chuyển hướng HTTP và kiểm tra từng hop
        return ResolvedSource(url, is_live_source(url), mask_url(url))


class YtDlpResolver(UrlResolver):
    """Gọi yt-dlp (không qua shell, link đặt sau '--') để lấy địa chỉ luồng thật của trang video."""

    def __init__(self, binary: str | None = None, timeout: int = 60):
        self.binary = binary or shutil.which('yt-dlp')
        self.timeout = timeout

    def available(self) -> bool:
        return bool(self.binary)

    def can_handle(self, url):
        return self.available() and url.lower().startswith('http')

    def resolve(self, url, allow_private=False):
        cmd = [self.binary, '--ignore-config', '--no-playlist', '--no-warnings', '-J', '-f', 'best[ext=mp4][height<=1080]/best[height<=1080]/best',
               '--', url]
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout, check=True).stdout
            info = json.loads(out)
        except (subprocess.SubprocessError, json.JSONDecodeError, OSError) as e:
            raise ValueError(f"yt-dlp không lấy được video từ link này: {safe_err(e, 120)}")
        direct = info.get('url')
        if not direct and info.get('requested_formats'):
            direct = info['requested_formats'][0].get('url')
        if not direct or not is_url(direct):
            raise ValueError("Link này không có luồng video đọc được")
        return ResolvedSource(direct, bool(info.get('is_live')), str(info.get('title') or '')[:60])


class LinkResolver:
    """Chọn bộ giải phù hợp: link trang web thì thử yt-dlp, còn lại dùng nguyên."""

    def __init__(self, resolvers: list[UrlResolver] | None = None):
        self.resolvers = resolvers or [DirectResolver(), YtDlpResolver()]

    def resolve(self, url: str, allow_private: bool = False) -> ResolvedSource:
        check_url(url, allow_private)
        for r in self.resolvers:
            if r.can_handle(url):
                res = r.resolve(url, allow_private)
                if isinstance(r, YtDlpResolver):
                    check_url(res.source, allow_private=False)  # luồng do yt-dlp trả về là CDN công cộng: không bao giờ cho địa chỉ nội bộ
                return res
        raise ValueError("Không có bộ giải nào xử lý link này (cài yt-dlp để mở link trang web)")


class VideoIngest:
    """Đảm bảo file video đọc được: thử OpenCV, nếu không được thì chuyển mã bằng ffmpeg (nếu máy có)."""

    def __init__(self, ffmpeg: str | None = None, timeout: int = 900):
        self.ffmpeg = ffmpeg or shutil.which('ffmpeg')
        self.timeout = timeout

    @staticmethod
    def readable(path: Path) -> bool:
        cap = cv2.VideoCapture(str(path))
        try:
            ok, frame = cap.read()
            return bool(ok and frame is not None)
        finally:
            cap.release()

    def ensure_readable(self, path: Path) -> Path:
        """Trả về đường dẫn đọc được (có thể là file .mp4 mới); xoá file gốc nếu thất bại. Lỗi thì ValueError."""
        path = Path(path)
        if self.readable(path):
            return path
        if self.ffmpeg:
            out = path.with_name(path.stem + '_h264.mp4')
            cmd = [self.ffmpeg, '-y', '-v', 'error', '-i', str(path), '-an', '-c:v', 'libx264', '-preset', 'veryfast',
                   '-crf', '23', '-pix_fmt', 'yuv420p', str(out)]
            try:
                subprocess.run(cmd, capture_output=True, timeout=self.timeout, check=True)
                if self.readable(out):
                    path.unlink(missing_ok=True)
                    return out
            except (subprocess.SubprocessError, OSError):
                pass
            out.unlink(missing_ok=True)
        path.unlink(missing_ok=True)
        raise ValueError("Không đọc được video này (định dạng/codec lạ" + ("" if self.ffmpeg else "; máy chưa có ffmpeg để chuyển mã") + ")")
