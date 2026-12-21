"""
Hub (trạng thái chung) và các luồng xử lý.

BaseWorker (Thread)   - 1 nguồn = 1 luồng: trạng thái, FPS, ảnh JPEG mới nhất cho trình duyệt
  TrafficWorker       - đọc nguồn, phân tích từng frame (TrafficAnalyzer), ghi CSV, đẩy thẻ biển số lên bảng
Hub                   - các nguồn đang chạy, bảng biển số, kho model dùng chung
"""
from __future__ import annotations

import dataclasses
import datetime
import os
import threading
import time
from collections import Counter, OrderedDict
from pathlib import Path
from urllib.parse import urlparse

import cv2

from .. import config
from ..batch import build_analyzer
from ..config import AnalyzerOptions
from ..direction import FlowRule
from ..signal import parse_line, parse_point, parse_schedule
from ..geometry import CountingLine
from ..media import LinkResolver, VideoIngest
from ..models import ModelHub
from ..sources import open_source
from ..storage import CsvSink
from ..taxonomy import VEHICLES
from ..utils import is_inside, is_live_source, is_url, mask_url, safe_err, slug

WEB_OUT = config.OUT_DIR / 'web'


def video_time(frames: int, fps: float, loop_frames: int = 0) -> float:
    """Giây trong video của khung thứ `frames`; phát lặp (loop_frames là số khung của 1 vòng) thì quay về 0 mỗi vòng để lịch đèn đỏ vẫn khớp."""
    return ((frames - 1) % loop_frames + 1) / fps if loop_frames > 0 else frames / fps


class BaseWorker(threading.Thread):
    kind_mode = 'base'

    def __init__(self, hub: 'Hub', sid: int, name: str, source, realtime: bool, loop: bool, live: bool | None = None,
                 from_link: bool = False):
        super().__init__(daemon=True)
        self.hub, self.sid, self.name, self.source = hub, sid, name, source
        self.realtime, self.loop = realtime, loop
        self.live = is_live_source(source) if live is None else live
        # webcam | camera (luồng trực tiếp) | link (file/video qua link) | file (trên máy hoặc tải lên)
        self.kind = 'webcam' if isinstance(source, int) else ('camera' if self.live else ('link' if from_link else 'file'))
        self.jpeg: bytes | None = None
        self.status, self.error, self.fps, self.frames, self.skipped = 'starting', '', 0.0, 0, 0
        self.stopped = threading.Event()
        self.reader = None

    def stop(self) -> None:
        self.stopped.set()
        if self.reader is not None:
            self.reader.stopped.set()            # bộ đọc đang chờ/kết nối lại camera cũng phải dừng ngay

    def base_info(self) -> dict:
        return {'sid': self.sid, 'name': self.name, 'kind': self.kind, 'status': self.status, 'error': self.error,
                'fps': round(self.fps, 1), 'frames': self.frames, 'bo_khung': self.skipped, 'realtime': self.realtime, 'loop': self.loop,
                'reconnects': self.reader.reconnects if self.reader else 0}


class TrafficWorker(BaseWorker):
    """1 nguồn giao thông: đếm/phân loại xe, chụp và đọc biển số."""

    def __init__(self, hub, sid, name, source, realtime, loop, options: AnalyzerOptions, live=None, from_link=False):
        super().__init__(hub, sid, name, source, realtime, loop, live, from_link)
        self.options = options
        self.analyzer = None
        self.totals: Counter = Counter()        # tên loại thành số xe ĐÃ rời khung
        self.in_frame: Counter = Counter()
        self.captured, self.read_ok = set(), set()
        self.last_plate = ''
        self.out_dir = WEB_OUT / f"{slug(name)}_{datetime.datetime.now():%Y%m%d_%H%M%S}_{sid}"

    def counts(self) -> Counter:
        """Số xe theo loại = đã rời khung + còn trong sổ theo dõi (bộ nhớ không phình khi chạy 24/7)."""
        c = Counter(self.totals)
        if self.analyzer:
            c.update(tr.vclass.name for tr in list(self.analyzer.tracks.values()) if tr.confirmed)
        return c

    def info(self) -> dict:
        a = self.analyzer
        o = self.options
        d = self.base_info()
        d.update({'mode': 'traffic', 'xe_theo_loai': dict(self.counts()), 'trong_khung': dict(self.in_frame),
                  'qua_vach': {f"{k[0]} ({k[1]})": v for k, v in (a.crossings.items() if a else [])},
                  'nguoc_chieu': dict(a.wrong_ways) if a else {}, 'chieu_dung': a.flow.describe() if a and a.flow else '',
                  'vuot_den_do': dict(a.red_runs) if a else {}, 'den': self._signal_text(),
                  'den_cau_hinh': dict(a.signal_cfg) if a else {},
                  'so_bien': len(self.read_ok), 'so_bien_chup': len(self.captured), 'bien_gan_nhat': self.last_plate,
                  'tang_net': getattr(getattr(a, 'frame_enhancer', None), 'last_report', None) or {},
                  'tuy_chon': {'detector': o.detector, 'imgsz': o.imgsz, 'refine': o.refine, 'plates': o.plates, 'enhance': o.enhance,
                               'deblur': o.deblur, 'ai_sr': o.ai_sr, 'body_number': o.body_number, 'flow': o.flow, 'redlight': o.redlight}})
        return d

    def _signal_text(self) -> str:
        r = self.analyzer.rule if self.analyzer else None          # đọc 1 lần: luật có thể bị luồng khác đổi giữa hai lần đọc
        return r.monitor.describe() if r is not None else ''

    def _url(self, path, ver):
        return f"/out/{Path(path).resolve().relative_to(WEB_OUT.resolve()).as_posix()}?v={ver}" if path else None

    def run(self):
        try:
            reader = self.reader = open_source(self.source, self.loop, self.live)
        except BaseException as e:               # vd. số webcam không hợp lệ làm OpenCV ném lỗi
            self.status, self.error = 'error', f"Không mở được nguồn: {safe_err(e)}"
            return
        if not reader.is_opened():
            self.status = 'error'
            self.error = ("Độ phân giải quá lớn (tối đa 3840x2160)" if reader.too_big
                          else f"Không mở được nguồn {mask_url(self.source)}")
            reader.cap.release()
            return
        try:
            self.options.plate_dir = self.out_dir / 'plates'
            self.analyzer = build_analyzer(self.hub.models, self.options)
        except BaseException as e:               # thiếu model / không tải được
            self.status, self.error = 'error', f"Lỗi khởi tạo mô hình: {safe_err(e)}"
            reader.cap.release()
            return
        try:
            reader.start()
            self.status = 'running'
            self._process(reader)
            if reader.too_big:
                raise RuntimeError("Nguồn có độ phân giải quá lớn (tối đa 3840x2160)")
            if self.status == 'running':
                self.status = 'stopped' if self.stopped.is_set() else 'finished'
        except BaseException as e:               # lỗi bất ngờ khi xử lý: báo rõ thay vì chết lặng với trạng thái "running"
            self.status, self.error = 'error', f"Lỗi khi xử lý: {safe_err(e)}"
        finally:
            reader.stop()
            a = self.analyzer                    # nguồn đã dừng: nhả model nặng, chỉ giữ số liệu để hiển thị
            a.detector = a.reader = a.refiner = None

    def _process(self, reader) -> None:
        a, live = self.analyzer, self.live
        n_frames = int(reader.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        with CsvSink(self.out_dir / 'vehicles.csv') as sink:
            t0, prev = time.monotonic(), time.time()
            while not self.stopped.is_set():
                frame = reader.read()
                if frame is None:
                    break
                self.frames += 1                              # chỉ số khung NGUỒN (kể cả khung đã bỏ qua)
                t = (time.monotonic() - t0) if live else video_time(self.frames, reader.fps, n_frames if self.loop else 0)
                if self.realtime and not live:
                    delay = t0 + t - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                if a.line is None:
                    h, w = frame.shape[:2]
                    a.line = CountingLine.auto(w, h)
                with self.hub.models.infer_lock:
                    views = a.process(frame, t)
                self.in_frame = Counter(v.vclass.name for v in views)
                for v in views:
                    ps = v.track.plate
                    if not ps.version or not v.track.confirmed:      # xe chỉ thấy 1-2 khung chưa tính, chưa lên bảng
                        continue
                    self.captured.add(v.track_id)
                    shown = v.plate or v.body_plate
                    if shown:
                        self.read_ok.add(v.track_id)
                        self.last_plate = f"{shown} ({v.vclass.name})"
                    self.hub.upsert_plate(f"{self.sid}:{v.track_id}", {
                        'sid': self.sid, 'source': self.name, 'track_id': v.track_id, 'loai': v.vclass.name,
                        'bien_so': v.plate or '', 'conf': round(v.plate_conf, 2), 'ocr_tho': v.plate_raw,
                        'rong_px': v.plate_w, 'so_lan_thay': v.plate_seen, 'ver': ps.version,
                        'time': time.strftime('%H:%M:%S'), 'video_time_s': round(t, 1), 'fused_n': v.fused_n,
                        'image': self._url(ps.image, ps.version), 'image_raw': self._url(ps.image_raw, ps.version),
                        'image_car': self._url(ps.vehicle_image, ps.version), 'image_ai': self._url(ps.image_ai, ps.version),
                        'bien_thung': v.body_plate or '', 'bien_thung_conf': round(ps.body_best()[1], 2),
                        'image_thung': self._url(ps.body_image, ps.version), 'nguoc_chieu': v.wrong_way,
                        'vuot_den_do': v.red_light, 'thoi_diem_vuot_s': round(v.track.red_t, 1) if v.track.red_t is not None else None,
                        'image_den_do_canh': self._url(ps.red_scene, ps.version), 'image_den_do_xe': self._url(ps.red_image, ps.version)})
                fin = a.finished()
                self.totals.update(tr.vclass.name for tr in fin)
                sink.write(fin)
                a.draw(frame, views)
                now = time.time()
                inst = 1.0 / max(now - prev, 1e-6)
                self.fps = inst if self.fps == 0 else 0.9 * self.fps + 0.1 * inst
                prev = now
                h, w = frame.shape[:2]
                if w > 960:
                    frame = cv2.resize(frame, (960, int(h * 960 / w)))
                ok, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    self.jpeg = buf.tobytes()
                if self.realtime and not live:                # phát tốc độ thật mà máy không theo kịp: bỏ bớt khung để video chạy đúng tốc độ
                    lag = (time.monotonic() - t0) - t
                    for _ in range(min(int(lag * reader.fps), config.MAX_SKIP)):
                        if reader.read() is None:
                            break
                        self.frames += 1
                        self.skipped += 1
            fin = a.finished(everything=True)
            self.in_frame = Counter()                     # nguồn đã hết: không còn xe nào trong khung
            self.totals.update(tr.vclass.name for tr in fin)
            sink.write(fin)


class Hub:
    """Trạng thái chung của web: nguồn đang chạy, bảng biển số, kho model."""

    def __init__(self, defaults: AnalyzerOptions | None = None, models: ModelHub | None = None,
                 resolver: LinkResolver | None = None, ingest: VideoIngest | None = None, allow_private_urls: bool = False):
        self.defaults = defaults or AnalyzerOptions()
        self.models = models or ModelHub()
        self.resolver, self.ingest = resolver or LinkResolver(), ingest or VideoIngest()
        self.allow_private_urls = allow_private_urls
        self.lock = threading.RLock()
        self.workers: dict[int, BaseWorker] = {}
        self.plates: OrderedDict[str, dict] = OrderedDict()
        self.next_sid = 1
        self.stop_event = threading.Event()

    def options_for(self, **over) -> AnalyzerOptions:
        o = dataclasses.replace(self.defaults, plate_dir=None, extra={})
        for k, v in over.items():
            if v is not None:
                setattr(o, k, v)
        if o.detector not in ('coco', 'vn'):
            raise ValueError("Detector phải là coco hoặc vn")
        if o.enhance not in ('off', 'auto', 'on'):
            raise ValueError("Tăng nét phải là off, auto hoặc on")
        o.flow = (o.flow or 'off').strip().lower()
        FlowRule.parse(o.flow)                       # ném ValueError khi giá trị lạ
        if o.light:
            parse_point(o.light)
        if o.stop_line:
            parse_line(o.stop_line)
        parse_schedule(o.light_schedule)
        if o.imgsz in (0, ''):
            o.imgsz = None
        if o.imgsz not in (None, 640, 960, 1280):
            raise ValueError("Cỡ ảnh suy luận phải là 640, 960 hoặc 1280")
        return o

    def add_source(self, value: str, name: str = '', realtime: bool = False, loop: bool = False,
                   options: AnalyzerOptions | None = None, allow_any_file: bool = False) -> TrafficWorker:
        value = value.strip()
        if not value:
            raise ValueError("Chưa nhập nguồn")
        source, live, title, from_link = (int(value) if value.isdigit() and len(value) <= 3 else value), None, '', False
        if isinstance(source, int) and source >= 64:
            raise ValueError("Số webcam không hợp lệ (0 đến 63)")
        if is_url(value):                                   # camera RTSP/HLS/MJPEG, link file video, link trang web
            res = self.resolver.resolve(value, self.allow_private_urls)
            source, live, title, from_link = res.source, res.live, res.title, True
        elif not isinstance(source, int):
            p = Path(value)
            p = p if p.is_absolute() else config.BASE_DIR / p
            if not allow_any_file:
                inside = os.path.normpath(p).startswith(os.path.abspath(config.DATA_DIR) + os.sep)   # lớp 1: so tiền tố sau khi chuẩn hoá
                if not (inside and is_inside(config.DATA_DIR, p)):                                    # lớp 2: giải symlink
                    raise ValueError("Chỉ mở được file video nằm trong thư mục data/ (hoặc tải video lên)")
            if not p.is_file():
                raise ValueError(f"Không tìm thấy file video: {mask_url(value)}")
            source = str(p)
        with self.lock:
            # Đếm theo trạng thái (không theo is_alive: luồng vừa tạo chưa start sẽ lọt khe và vượt giới hạn)
            if sum(w.status in ('starting', 'running') for w in self.workers.values()) >= config.MAX_SOURCES:
                raise ValueError(f"Tối đa {config.MAX_SOURCES} nguồn cùng lúc")
            self._prune_dead()
            sid = self.next_sid
            self.next_sid += 1
            if isinstance(source, int):
                default = f"Webcam {source}"
            elif from_link:
                u = urlparse(value)
                default = title or f"{'Camera' if live else 'Link'} {u.hostname or ''}{u.path if u.path not in ('', '/') else ''}"[:60]
            else:
                default = Path(source).name
            w = TrafficWorker(self, sid, name.strip()[:60] or default, source, realtime, loop, options or self.options_for(),
                              live, from_link)
            self.workers[sid] = w
        w.start()
        return w

    def _prune_dead(self, keep: int = 8) -> None:
        """Nguồn đã kết thúc/lỗi/dừng chỉ giữ lại `keep` cái gần nhất để người dùng xem; còn lại bỏ để không phình bộ nhớ."""
        dead = sorted(sid for sid, w in self.workers.items() if w.status in ('finished', 'stopped', 'error'))
        for sid in dead[:-keep] if keep else dead:
            self.workers.pop(sid, None)

    def plate_page(self, page: int, per_page: int, sid: int = 0) -> dict:
        """Một trang thẻ biển số (mới nhất trước); sid khác 0 thì chỉ lấy thẻ của luồng đó. Số trang được kẹp về đúng khoảng."""
        with self.lock:
            items = [dict(p) for p in self.plates.values() if not sid or p['sid'] == sid]
        pages = max(1, -(-len(items) // per_page))
        page = min(max(page, 1), pages)
        return {'items': items[(page - 1) * per_page: page * per_page], 'total': len(items), 'page': page, 'pages': pages}

    def remove_source(self, sid: int) -> None:
        with self.lock:
            w = self.workers.pop(sid, None)
            for k in [k for k, p in self.plates.items() if p['sid'] == sid]:     # gỡ luồng thì gỡ luôn thẻ biển của nó
                del self.plates[k]
        if w is None:
            raise KeyError(sid)
        w.stop()

    def upsert_plate(self, key: str, entry: dict, limit: int = 200) -> None:
        """Thêm/cập nhật thẻ biển số của 1 xe. Xe mới lên đầu; xe cũ giữ vị trí khi ảnh được làm mới."""
        with self.lock:
            if entry.get('sid') not in self.workers:       # luồng đã bị gỡ trong lúc đang xử lý dở khung: không ghi lại thẻ mồ côi
                return
            if key in self.plates:
                self.plates[key].update(entry)
                return
            self.plates[key] = entry
            self.plates.move_to_end(key, last=False)
            while len(self.plates) > limit:
                self.plates.popitem(last=True)

    def status(self) -> list[dict]:
        with self.lock:
            ws = list(self.workers.values())
        return [w.info() for w in ws]

    def stats(self) -> dict:
        """Tổng hợp mọi nguồn: số xe theo loại, số biển."""
        total, plates = Counter(), 0
        for s in self.status():
            total.update(s['xe_theo_loai'])
            plates += s['so_bien']
        return {'xe_theo_loai': dict(total), 'tong_xe': sum(total.values()), 'so_bien': plates,
                'nguon': len(self.workers)}

    def demo_sources(self, n: int = 4) -> list[str]:
        return [str(p) for p in sorted(config.SAMPLES_DIR.glob('*.mp4'))][:n]

    def shutdown(self) -> None:
        self.stop_event.set()
        with self.lock:
            ws = list(self.workers.values())
        for w in ws:
            w.stop()
        for w in ws:
            w.join(timeout=2.0)


def class_legend() -> list[dict]:
    """Bảng chú giải: tên loại và màu CSS (đổi từ BGR)."""
    return [{'key': v.key, 'name': v.name, 'color': '#%02x%02x%02x' % (v.color[2], v.color[1], v.color[0])}
            for v in VEHICLES.values()]
