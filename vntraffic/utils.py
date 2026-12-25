"""Hàm tiện ích dùng chung: chữ không dấu, tên file an toàn, che mật khẩu URL, tải model, kiểm tra đường dẫn."""
from __future__ import annotations

import hashlib
import ipaddress
import re
import socket
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse


def strip_accents(text: str) -> str:
    """cv2.putText không vẽ được dấu tiếng Việt: bỏ dấu khi vẽ lên hình."""
    text = unicodedata.normalize('NFKD', text.replace('đ', 'd').replace('Đ', 'D'))
    return ''.join(ch for ch in text if not unicodedata.combining(ch))


def slug(text: str) -> str:
    """Tên an toàn cho file: 'Quầy lễ tân' thành 'Quay_le_tan'."""
    return re.sub(r'[^A-Za-z0-9_-]+', '_', strip_accents(text)).strip('_')[:40] or 'nguon'


def mask_url(source) -> str:
    """
    Che thông tin nhạy cảm trong link trước khi ghi vào tên, log, lỗi: mật khẩu (kể cả chứa '@' hoặc '/') và toàn bộ phần
    sau '?' hoặc '#' (hay chứa token, khoá). rtsp://u:p@ip/s?token=x thành rtsp://u:***@ip/s?...
    """
    s = str(source)
    m = re.match(r'^([A-Za-z][A-Za-z0-9+.-]*://)(.*)$', s, re.S)
    if not m:
        return s
    scheme, rest = m.groups()
    at = rest.rfind('@')                                  # '@' cuối cùng: mật khẩu chứa '@', '/', '?' vẫn che hết
    if at >= 0:
        rest = f"{rest[:at].split(':', 1)[0]}:***@{rest[at + 1:]}"
    return scheme + re.sub(r'[?#].*$', '?...', rest, flags=re.S)


def safe_err(e: BaseException, limit: int = 160) -> str:
    """Thông báo lỗi đưa ra web: bỏ đường dẫn tuyệt đối của máy chủ."""
    from . import config
    if isinstance(e, OSError):                      # thông báo của hệ điều hành chứa tên file và mã lỗi: không đưa ra web
        return "Lỗi đọc hoặc ghi file trên máy chủ"
    text = str(e).replace(str(config.BASE_DIR), '.').replace(str(Path.home()), '~')
    text = re.sub(r'[A-Za-z][A-Za-z0-9+.-]*://\S+', lambda m: mask_url(m.group(0)), text)   # link nằm giữa câu cũng được che
    return text[:limit]


# Định dạng video đọc được (OpenCV + FFmpeg); định dạng lạ hoặc codec lạ sẽ được chuyển mã bằng ffmpeg nếu máy có
VIDEO_EXTS = ('.mp4', '.mov', '.m4v', '.avi', '.mkv', '.webm', '.flv', '.wmv', '.ts', '.mts', '.m2ts', '.mpg', '.mpeg',
              '.3gp', '.ogv', '.asf', '.mxf')
URL_RE = re.compile(r'^(rtsps?|rtmps?|https?)://', re.I)


def is_url(source) -> bool:
    return isinstance(source, str) and bool(URL_RE.match(source))


def is_remote_file(source) -> bool:
    """Link http(s) trỏ thẳng tới 1 file video (có đuôi .mp4, .mkv...): hữu hạn như file, không phải camera."""
    return is_url(source) and source.lower().startswith('http') and urlparse(source).path.lower().endswith(VIDEO_EXTS)


def is_live_source(source) -> bool:
    """Webcam (số) hoặc luồng mạng (rtsp, rtmp, HLS .m3u8, MJPEG...) là nguồn live; file và link tới file là hữu hạn."""
    return isinstance(source, int) or (is_url(source) and not is_remote_file(source))


def _embedded_v4(ip):
    """IPv4 nhúng trong địa chỉ IPv6 (để không lách kiểm tra bằng [64:ff9b::a9fe:a9fe] hay [2002:a9fe:a9fe::])."""
    if ip.version != 6:
        return None
    if ip.ipv4_mapped:
        return ip.ipv4_mapped
    if int(ip) < (1 << 32):                                   # IPv4-compatible kiểu cũ ::a.b.c.d
        return ipaddress.IPv4Address(int(ip))
    if ip.sixtofour:
        return ip.sixtofour
    if ip.teredo:
        return ip.teredo[1]
    if ip in ipaddress.ip_network('64:ff9b::/96'):
        return ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    return None


# Địa chỉ metadata đám mây và dải chuyển đổi: không bao giờ cho phép, kể cả khi bật --allow-private-urls
ALWAYS_BLOCKED = [ipaddress.ip_network(n) for n in (
    '169.254.0.0/16', '100.100.100.200/32', '192.0.0.192/32', 'fd00:ec2::/32', '64:ff9b:1::/48')]


class _CheckedRedirect(urllib.request.HTTPRedirectHandler):
    """Mỗi lần chuyển hướng HTTP đều phải qua check_url (FFmpeg tự theo chuyển hướng nên phải biết trước đích cuối)."""

    def __init__(self, allow_private: bool):
        self.allow_private = allow_private

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl, self.allow_private)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def final_url(url: str, allow_private: bool = False, timeout: float = 10.0) -> str:
    """Đích cuối của link http(s) sau các chuyển hướng (mỗi hop đều được kiểm tra). rtsp/rtmp trả nguyên."""
    if not url.lower().startswith('http'):
        return url
    opener = urllib.request.build_opener(_CheckedRedirect(allow_private))
    req = urllib.request.Request(url, headers={'Range': 'bytes=0-0', 'User-Agent': 'vntraffic/1.0'})
    try:
        with opener.open(req, timeout=timeout) as r:                 # chỉ lấy tiêu đề, đóng ngay, không đọc thân
            return r.geturl()
    except urllib.error.HTTPError as e:
        return e.geturl()
    except ValueError:
        raise
    except OSError:
        raise ValueError("Không truy cập được link này")


def check_url(url: str, allow_private: bool = False) -> None:
    """
    Chặn SSRF khi người dùng nhập link: chỉ nhận rtsp(s)/rtmp(s)/http(s); luôn chặn địa chỉ link-local (169.254.x.x, nơi đặt
    metadata đám mây) và địa chỉ không xác định; địa chỉ nội bộ/loopback chỉ cho phép khi allow_private (camera trong mạng LAN).
    Giới hạn còn lại: DNS có thể đổi giữa lúc kiểm tra và lúc kết nối, và FFmpeg có thể theo chuyển hướng HTTP.
    """
    if len(url) > 2048 or not is_url(url):
        raise ValueError("Link không hợp lệ (chỉ nhận rtsp, rtmp, http, https)")
    host = urlparse(url).hostname
    if not host:
        raise ValueError("Link thiếu tên máy chủ")
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        raise ValueError(f"Không phân giải được tên máy chủ: {host}")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split('%')[0])
        for cand in filter(None, (ip, _embedded_v4(ip))):          # xét cả IPv4 giấu trong IPv6 (NAT64, 6to4, Teredo, ::ffff:)
            if cand.is_link_local or cand.is_unspecified or cand.is_multicast or any(cand in net for net in ALWAYS_BLOCKED):
                raise ValueError("Địa chỉ link-local/không xác định bị chặn")
            if (not cand.is_global or getattr(cand, 'is_site_local', False)) and not allow_private:   # riêng, loopback, CGNAT 100.64/10, site-local fec0::/10, dành riêng
                raise ValueError("Địa chỉ nội bộ bị chặn (thêm --allow-private-urls nếu đây là camera trong mạng LAN)")


def is_inside(base: Path, target: Path) -> bool:
    """True nếu target (sau khi giải symlink, '..') nằm trong base. Chặn path traversal."""
    try:
        return Path(target).resolve().is_relative_to(Path(base).resolve())
    except (OSError, ValueError):
        return False


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, path: Path, tries: int = 3, sha256: str | None = None) -> Path:
    """
    Tải file về path nếu chưa có hoặc tải dở (so với Content-Length). Chỉ nhận https.
    Có sha256 thì kiểm tra băm; sai băm thì xoá file và báo lỗi (chống file bị thay/hỏng).
    """
    if not url.startswith('https://'):
        raise ValueError(f"Chỉ tải qua https: {url}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for _ in range(tries):
        try:
            head = urllib.request.Request(url, method='HEAD')
            size = int(urllib.request.urlopen(head, timeout=30).headers.get('Content-Length', 0))
            if not (path.is_file() and size and path.stat().st_size == size):
                tmp = path.with_suffix(path.suffix + '.part')
                with urllib.request.urlopen(url, timeout=120) as r, open(tmp, 'wb') as f:
                    while chunk := r.read(1 << 16):
                        f.write(chunk)
                if size and tmp.stat().st_size != size:
                    raise OSError('tải thiếu dung lượng')
                tmp.replace(path)
            if sha256 and sha256_of(path) != sha256:
                path.unlink(missing_ok=True)
                raise OSError('sai mã băm SHA-256')
            return path
        except OSError as e:
            last = e
    raise RuntimeError(f"Không tải được {path.name}: {last}. Tải thủ công: curl -L -o '{path}' '{url}'")


def ensure_file(path: Path, url: str, sha256: str | None = None) -> Path:
    """
    Trả về path nếu file đã có và đúng băm; chưa có hoặc sai băm thì tải lại. Kết quả kiểm băm được nhớ trong file '.<tên>.ok'
    theo (băm, kích thước, mtime) nên chỉ băm 1 lần, lần chạy sau chỉ so 3 số.
    """
    path = Path(path)
    if path.is_file() and sha256:
        st, mark = path.stat(), path.with_name('.' + path.name + '.ok')
        want = f"{sha256} {st.st_size} {st.st_mtime_ns}"
        if not (mark.is_file() and mark.read_text() == want):
            if sha256_of(path) != sha256:
                path.unlink()                                   # file hỏng hoặc bị thay: bỏ và tải lại
            else:
                mark.write_text(want)
    return path if path.is_file() else download(url, path, sha256=sha256)
