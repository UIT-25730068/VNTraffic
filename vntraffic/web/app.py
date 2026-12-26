"""
Ứng dụng web (FastAPI) cho phân tích giao thông nhiều luồng.

Nguồn vào (tất cả thêm/xoá ngay trên web, tối đa 16 luồng cùng lúc):
  - Camera trực tiếp: RTSP / RTMP / HLS (.m3u8) / MJPEG, webcam (số 0, 1...). Rớt mạng tự kết nối lại.
  - Link video: link thẳng tới file (.mp4, .mkv...) hoặc link trang YouTube/Facebook/TikTok (cần yt-dlp).
  - Video tải lên: mp4, mov, avi, mkv, webm, flv, wmv, ts, mpg, 3gp... Định dạng/codec lạ được chuyển mã bằng ffmpeg.
  - Video mẫu trong data/samples (demo khi chưa có camera).

Bảo mật: trang đăng nhập, 1 tài khoản đặt trong .env (APP_USER / APP_PASSWORD), phiên giữ bằng cookie; chặn SSRF cho link;
chỉ mở file trong data/; giới hạn dung lượng tải lên; CSP chặt (không script nội tuyến).
"""
from __future__ import annotations

import csv
import io
import os
import secrets
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles

from .. import config, db
from ..envfile import load_env, set_env
from ..storage import cleanup_old
from urllib.parse import urlsplit

from ..utils import VIDEO_EXTS, is_inside, mask_url, safe_err, slug
from .hub import WEB_OUT, Hub, class_legend

STATIC = Path(__file__).resolve().parent / 'static'
CSP = ("default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; connect-src 'self'; "
       "frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
LOOPBACK = ('127.0.0.1', 'localhost', '::1')


def save_upload(upload: UploadFile, path: Path, max_bytes: int) -> None:
    """Ghi file tải lên theo từng khúc; quá dung lượng thì xoá và trả 413 (không đọc hết vào RAM)."""
    size = 0
    with open(path, 'wb') as f:
        while chunk := upload.file.read(1 << 20):
            size += len(chunk)
            if size > max_bytes:
                f.close()
                path.unlink(missing_ok=True)
                raise HTTPException(413, f"File lớn hơn giới hạn {max_bytes >> 20} MB")
            f.write(chunk)


def _csv_cell(v):
    """Chống CSV injection: ô bắt đầu bằng = + - @ thì thêm dấu nháy đơn để Excel không coi là công thức."""
    s = str(v)
    return "'" + s if s[:1] in ('=', '+', '-', '@', '\t', '\r') else s


class FailLimiter:
    """Chặn dò mật khẩu: quá `limit` lần sai trong `window` giây từ 1 địa chỉ thì tạm khoá địa chỉ đó."""

    MAX_KEYS = 10000                              # trần số địa chỉ được nhớ, chống phình bộ nhớ

    def __init__(self, limit: int = 10, window: float = 60.0):
        self.limit, self.window = limit, window
        self.hits: dict[str, deque] = {}

    def _trim(self, who: str) -> deque | None:
        q = self.hits.get(who)
        if q is None:
            return None
        now = time.monotonic()
        while q and now - q[0] > self.window:
            q.popleft()
        if not q:
            del self.hits[who]                    # hết hạn thì xoá hẳn khoá
            return None
        return q

    def blocked(self, who: str) -> bool:
        q = self._trim(who)
        return q is not None and len(q) >= self.limit

    def fail(self, who: str) -> None:
        q = self._trim(who)
        if q is None:
            if len(self.hits) >= self.MAX_KEYS:   # đầy thì bỏ địa chỉ cũ nhất
                self.hits.pop(next(iter(self.hits)))
            q = self.hits[who] = deque()
        q.append(time.monotonic())


SAFE_METHODS = ('GET', 'HEAD', 'OPTIONS')
PUBLIC_PATHS = ('/login', '/api/login', '/api/health')      # thêm /static/: không chứa dữ liệu
COOKIE, SESSION_S = 'vnt_session', 12 * 3600


def create_app(hub: Hub, auth: tuple[str, str] | None = None, allow_any_file: bool = False, max_upload_mb: int = 2048,
               allowed_hosts: set[str] | None = None) -> FastAPI:
    """
    allowed_hosts: tên máy chủ được phép trong tiêu đề Host (chống DNS rebinding khi chạy cục bộ); None thì không kiểm.
    Mọi yêu cầu ghi (POST, DELETE) phải kèm tiêu đề X-Traffic: 1 và cùng nguồn gốc (chống CSRF: form từ trang khác không đặt được tiêu đề này).
    """
    @asynccontextmanager
    async def lifespan(_app):
        yield
        hub.shutdown()

    app = FastAPI(title="Giao thông Việt Nam", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    max_bytes = max_upload_mb << 20
    limiter = app.state.limiter = FailLimiter()
    sessions: dict[str, float] = {}               # token -> lúc hết hạn; nằm trong bộ nhớ nên khởi động lại thì đăng nhập lại
    app.state.sessions = sessions

    def reject(status: int, text: str, headers: dict | None = None) -> Response:
        return Response(text, status_code=status, headers=headers or {})

    @app.middleware('http')
    async def guard(request, call_next):
        who = request.client.host if request.client else '?'
        host = urlsplit('//' + request.headers.get('host', '')).hostname or ''
        origin = request.headers.get('origin')
        clen = request.headers.get('content-length', '')
        path = request.scope['path']              # không dùng request.url.path: nó ghép từ tiêu đề Host do client gửi
        if allowed_hosts is not None and host not in allowed_hosts:
            resp = reject(400, 'Host không hợp lệ')
        elif (auth and path not in PUBLIC_PATHS and not path.startswith('/static/')
              and sessions.get(request.cookies.get(COOKIE, ''), 0) <= time.monotonic()):
            resp = RedirectResponse('/login', 303) if path == '/' else reject(401, 'Cần đăng nhập')
        elif request.method not in SAFE_METHODS and (
                request.headers.get('x-traffic') != '1'
                or (origin is not None and urlsplit(origin).netloc != request.headers.get('host'))
                or request.headers.get('sec-fetch-site', 'same-origin') not in ('same-origin', 'none')):
            resp = reject(403, 'Yêu cầu ghi bị từ chối (thiếu X-Traffic hoặc khác nguồn gốc)')
        elif path == '/api/upload' and not (clen.isascii() and clen.isdigit()):
            resp = reject(411, 'Tải lên phải kèm Content-Length hợp lệ (không nhận kiểu chunked)')
        elif path == '/api/upload' and int(clen) > max_bytes + (1 << 20):
            resp = reject(413, f"Tổng dung lượng mỗi lần tải lên tối đa {max_upload_mb} MB")
        else:
            resp = await call_next(request)
        resp.headers.setdefault('Cache-Control', 'no-store')              # trạng thái, ảnh biển, khung hình: không cho proxy hay trình duyệt lưu
        resp.headers['X-Content-Type-Options'] = 'nosniff'
        resp.headers['Referrer-Policy'] = 'no-referrer'
        resp.headers['Cross-Origin-Resource-Policy'] = 'same-origin'      # trang khác không nhúng được ảnh biển
        resp.headers['Content-Security-Policy'] = CSP
        return resp

    WEB_OUT.mkdir(parents=True, exist_ok=True)
    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    app.mount('/static', StaticFiles(directory=STATIC), name='static')

    @app.get('/out/{path:path}')
    def out_file(path: str):
        """Ảnh biển. Đọc trọn file vào bộ nhớ rồi mới trả (Content-Length luôn đúng dù worker đang ghi đè ảnh)."""
        kinds = {'.jpg': 'image/jpeg', '.jpeg': 'image/jpeg'}      # không phục vụ CSV: đang được ghi liên tục và chứa biển số
        base = os.path.abspath(WEB_OUT)
        full = os.path.normpath(os.path.join(base, path))          # lớp 1: chuẩn hoá chuỗi rồi so tiền tố (chặn '..', đường dẫn tuyệt đối)
        ext = os.path.splitext(full)[1].lower()
        if not full.startswith(base + os.sep) or ext not in kinds or not is_inside(WEB_OUT, full):   # lớp 2: giải symlink
            raise HTTPException(404, "Không có file này")
        try:
            data = Path(full).read_bytes()
        except (OSError, ValueError):
            raise HTTPException(404, "Không có file này")
        return Response(data, media_type=kinds[ext], headers={'Cache-Control': 'no-cache'})

    @app.get('/', response_class=HTMLResponse)
    def index():
        html = (STATIC / 'index.html').read_text(encoding='utf-8')
        return html.replace('__DEVICE__', str(hub.models.device)).replace('__MAX__', str(config.MAX_SOURCES))

    @app.get('/login', response_class=HTMLResponse)
    def login_page():
        if not auth:
            return RedirectResponse('/', 303)
        return (STATIC / 'login.html').read_text(encoding='utf-8')

    @app.post('/api/login')
    def login(request: Request, response: Response, username: str = Form(''), password: str = Form('')):
        who = request.client.host if request.client else '?'
        if limiter.blocked(who):
            raise HTTPException(429, 'Quá nhiều lần đăng nhập sai, thử lại sau 1 phút')
        ok = bool(auth)
        if auth:                                   # so sánh cả hai, thời gian không phụ thuộc chỗ sai
            ok = secrets.compare_digest(username.encode(), auth[0].encode()) & secrets.compare_digest(password.encode(), auth[1].encode())
        if not ok:
            limiter.fail(who)
            raise HTTPException(401, 'Sai tài khoản hoặc mật khẩu')
        now = time.monotonic()
        for old in [t for t, exp in list(sessions.items()) if exp <= now]:
            sessions.pop(old, None)
        token = secrets.token_urlsafe(32)
        sessions[token] = now + SESSION_S
        response.set_cookie(COOKIE, token, max_age=SESSION_S, httponly=True, samesite='strict')
        return {'ok': True}

    @app.post('/api/logout')
    def logout(request: Request, response: Response):
        sessions.pop(request.cookies.get(COOKIE, ''), None)
        response.delete_cookie(COOKIE)
        return {'ok': True}

    @app.get('/api/health')
    def health():
        ws = list(hub.workers.values())
        return {'ok': True, 'sources': len(ws), 'running': sum(w.status == 'running' for w in ws),
                'errors': sum(w.status == 'error' for w in ws)}

    @app.get('/api/classes')
    def classes():
        return class_legend()

    @app.get('/api/status')
    def status():
        return {'device': str(hub.models.device), 'sources': hub.status(), 'stats': hub.stats(),
                'samples': [Path(p).name for p in hub.demo_sources(99)]}

    def parse_options(detector, enhance, plates, refine, deblur, ai_sr, imgsz=0, flow='off', body_number=True, redlight=False):
        try:
            return hub.options_for(detector=detector, enhance=enhance, plates=plates, refine=refine,
                                   deblur=deblur, ai_sr=ai_sr, imgsz=imgsz, flow=flow, body_number=body_number, redlight=redlight)
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.post('/api/sources')
    def add_sources(value: str = Form(...), name: str = Form(''), realtime: bool = Form(False), loop: bool = Form(False),
                    detector: str = Form('vn'), enhance: str = Form('auto'), plates: bool = Form(True),
                    refine: bool = Form(False), deblur: bool = Form(False), ai_sr: bool = Form(False), imgsz: int = Form(0),
                    flow: str = Form('off'), body_number: bool = Form(True), redlight: bool = Form(False)):
        """Mỗi dòng 1 nguồn: số webcam, đường dẫn file trong data/, link rtsp/http(s)/trang video."""
        lines = [v.strip() for v in value.splitlines() if v.strip()]
        if not lines:
            raise HTTPException(400, "Chưa nhập nguồn")
        added, errors = [], []
        for v in lines[:config.MAX_SOURCES]:
            try:
                o = parse_options(detector, enhance, plates, refine, deblur, ai_sr, imgsz, flow, body_number, redlight)
                added.append(hub.add_source(v, name if len(lines) == 1 else '', realtime, loop, o, allow_any_file).info())
            except ValueError as e:
                errors.append({'nguon': mask_url(v)[:80], 'loi': safe_err(e)})
        return {'added': added, 'errors': errors}

    @app.post('/api/upload')
    def upload(files: list[UploadFile] = File(...), realtime: bool = Form(False), loop: bool = Form(False),
               detector: str = Form('vn'), enhance: str = Form('auto'), plates: bool = Form(True),
               refine: bool = Form(False), deblur: bool = Form(False), ai_sr: bool = Form(False), imgsz: int = Form(0),
                    flow: str = Form('off'), body_number: bool = Form(True), redlight: bool = Form(False)):
        added, errors, too_big = [], [], False
        for f in files[:config.MAX_SOURCES]:
            fname = f.filename or 'video'
            ext = os.path.splitext(fname)[1].lower()
            if ext not in VIDEO_EXTS:
                errors.append({'nguon': fname[:80], 'loi': f"Định dạng không hỗ trợ. Nhận: {' '.join(VIDEO_EXTS)}"})
                continue
            path = config.UPLOAD_DIR / f"{int(time.time() * 1000)}_{slug(os.path.splitext(fname)[0])}{ext}"
            try:
                save_upload(f, path, max_bytes)
                path = hub.ingest.ensure_readable(path)
                o = parse_options(detector, enhance, plates, refine, deblur, ai_sr, imgsz, flow, body_number, redlight)
                added.append(hub.add_source(str(path), fname, realtime, loop, o, True).info())
            except HTTPException as e:
                path.unlink(missing_ok=True)
                errors.append({'nguon': fname[:80], 'loi': str(e.detail)})
                too_big = e.status_code == 413
            except (ValueError, OSError) as e:
                path.unlink(missing_ok=True)                  # nguồn không thêm được (vượt giới hạn, file hỏng, lỗi đĩa...): không để file rác
                errors.append({'nguon': fname[:80], 'loi': safe_err(e)})
        if not added and errors and too_big:
            raise HTTPException(413, errors[0]['loi'])
        return {'added': added, 'errors': errors}

    @app.post('/api/demo')
    def demo(n: int = Form(4), realtime: bool = Form(True), loop: bool = Form(False), detector: str = Form('vn'), enhance: str = Form('auto'),
             plates: bool = Form(True), refine: bool = Form(False), deblur: bool = Form(False), ai_sr: bool = Form(False), imgsz: int = Form(0),
                    flow: str = Form('off'), body_number: bool = Form(True), redlight: bool = Form(False)):
        """Thêm video mẫu (khi chưa có camera). Chỉ phát lặp khi người dùng tích "Phát lặp", giống tab Tải video lên."""
        added, errors = [], []
        for p in hub.demo_sources(max(1, min(n, config.MAX_SOURCES))):
            try:
                o = parse_options(detector, enhance, plates, refine, deblur, ai_sr, imgsz, flow, body_number, redlight)
                added.append(hub.add_source(p, '', realtime, loop, o, allow_any_file).info())
            except ValueError as e:
                errors.append({'nguon': Path(p).name, 'loi': str(e)})
        return {'added': added, 'errors': errors}

    @app.post('/api/sources/{sid}/signal')
    def set_signal(sid: int, light: str | None = Form(None, max_length=60), line: str | None = Form(None, max_length=120),
                   schedule: str | None = Form(None, max_length=4000), manual: str | None = Form(None, max_length=10)):
        """Đặt đèn tín hiệu và vạch dừng cho 1 nguồn đang chạy: vị trí đèn x,y và vạch x1,y1,x2,y2 (tỉ lệ 0..1), lịch đỏ '0-35,60-95'
        (giây), hoặc manual = do | xanh. Gửi "-" để XOÁ cấu hình đó; không gửi trường thì giữ nguyên (FastAPI đổi chuỗi rỗng thành "không gửi")."""
        light, line, schedule, manual = ('' if v == '-' else v for v in (light, line, schedule, manual))
        with hub.lock:
            w = hub.workers.get(sid)
        if w is None:
            raise HTTPException(404, "Không có nguồn này")
        a = getattr(w, 'analyzer', None)
        if a is None:
            raise HTTPException(409, "Nguồn chưa sẵn sàng, thử lại sau vài giây")
        if not w.options.redlight:
            raise HTTPException(400, "Nguồn này chưa bật bắt xe vượt đèn đỏ")
        try:
            a.configure_signal(light, line, schedule, manual)
        except ValueError as e:
            raise HTTPException(400, str(e))
        return {'ok': True, 'cau_hinh': dict(a.signal_cfg)}

    @app.delete('/api/sources/{sid}')
    def remove(sid: int):
        try:
            hub.remove_source(sid)
        except KeyError:
            raise HTTPException(404, "Không có nguồn này")
        return {'ok': True}

    @app.get('/frame/{sid}')
    def frame(sid: int):
        w = hub.workers.get(sid)
        if w is None:
            raise HTTPException(404, "Không có nguồn này")
        if w.jpeg is None:
            return Response(status_code=204)
        return Response(w.jpeg, media_type='image/jpeg', headers={'Cache-Control': 'no-store'})

    @app.get('/api/plates')
    def plates_list(page: int = Query(1, ge=1, le=100000), per_page: int = Query(12, ge=1, le=48), sid: int = Query(0, ge=0)):
        return hub.plate_page(page, per_page, sid)

    @app.get('/api/plates.csv')
    def plates_csv():
        with hub.lock:
            rows = [dict(p) for p in hub.plates.values()]
        cols = ['time', 'source', 'track_id', 'loai', 'bien_so', 'conf', 'ocr_tho', 'rong_px', 'so_lan_thay', 'fused_n', 'bien_thung', 'bien_thung_conf', 'nguoc_chieu', 'vuot_den_do', 'thoi_diem_vuot_s']
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(cols)
        for r in rows:
            w.writerow([_csv_cell(r.get(c, '')) for c in cols])
        return Response('﻿' + buf.getvalue(), media_type='text/csv; charset=utf-8',
                        headers={'Content-Disposition': 'attachment; filename="bien_so.csv"'})

    return app


def retention_loop(hub: Hub, days: float) -> None:
    """Chạy nền: xoá ảnh biển số, video tải lên và dòng database cũ hơn `days` ngày, lúc khởi động và mỗi giờ."""
    while True:
        try:
            keep = [w.source for w in list(hub.workers.values()) if isinstance(w.source, str)]
            keep += [str(p) for w in list(hub.workers.values()) if w.is_alive() and getattr(w, 'out_dir', None)
                     for p in Path(w.out_dir).rglob('*') if p.is_file()]          # ảnh biển của luồng đang chạy
            n = cleanup_old([WEB_OUT, config.UPLOAD_DIR], days, keep)
            if n:
                print(f"[INFO] Đã xoá {n} file cũ hơn {days:g} ngày", flush=True)
        except Exception as e:                                                      # luồng dọn dữ liệu không được phép chết
            print(f"[WARNING] Dọn dữ liệu cũ lỗi: {safe_err(e)}", flush=True)
        try:
            if db.WRITER and (n := db.WRITER.purge(days)):
                print(f"[INFO] Đã xoá {n} dòng database cũ hơn {days:g} ngày", flush=True)
        except Exception as e:
            print(f"[WARNING] Dọn database lỗi: {safe_err(e)}", flush=True)
        if hub.stop_event.wait(3600):
            return


def serve(args, defaults) -> int:
    import uvicorn
    env = load_env()
    user = os.environ.get('TRAFFIC_USER') or env.get('APP_USER') or 'admin'
    password = os.environ.get('TRAFFIC_PASSWORD') or env.get('APP_PASSWORD')
    if not password:
        password = secrets.token_urlsafe(12)
        set_env('APP_PASSWORD', password)
        print(f"[INFO] Đã tạo mật khẩu đăng nhập, ghi trong .env: tài khoản {user}, mật khẩu {password}", flush=True)
    loopback = args.host in LOOPBACK
    hub = Hub(defaults, allow_private_urls=args.allow_private_urls or loopback)
    threading.Thread(target=retention_loop, args=(hub, args.retention_days), daemon=True).start()
    extra = set(args.allowed_host or [])
    hosts = ({'127.0.0.1', 'localhost', '::1'} | extra) if loopback else (extra or None)
    app = create_app(hub, (user, password), args.allow_any_file, args.max_upload_mb, hosts)
    print(f"[INFO] Mở http://{'127.0.0.1' if loopback else args.host}:{args.port}  (thiết bị tính toán: {hub.models.device})", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level='warning')
    return 0
