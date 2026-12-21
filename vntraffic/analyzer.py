"""
TrafficAnalyzer: ghép các thành phần thành 1 bộ phân tích cho MỘT nguồn video.

  process(frame, t)  trả về list[VehicleView] cho các xe đang thấy
  finished()         các xe đã rời khung (chốt kết quả để ghi CSV)
  draw(frame, views) vẽ khung, nhãn, vạch đếm

Luồng mỗi frame:
  [làm rõ khung] thành detector (YOLO + ByteTrack, gán ID) thành [tinh chỉnh loại xe] thành vạch đếm
  cứ ocr_every frame: phát hiện biển thành chụp (kể cả biển nhỏ) thành OCR ảnh gốc + ảnh GHÉP nhiều khung
  thành gán biển cho xe có khung chứa tâm biển thành chuẩn hoá theo mẫu Việt Nam thành bỏ phiếu qua nhiều frame.
Xe tải: thêm bước đọc số biển SƠN trên thùng (body_reader). Mọi xe: theo dõi quãng đường để bắt xe đi ngược chiều (flow)
và xe cắt vạch dừng khi đèn đỏ (RedLightRule, xem signal.py).
Mọi thành phần được TIÊM vào qua hàm khởi tạo (detector, reader, refiner, restorer) nên thay/giả lập dễ dàng khi kiểm thử.
"""
from __future__ import annotations

import math
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import config
from .config import AnalyzerOptions
from .detection import ClassRefiner, Detection, VehicleDetector
from .direction import FlowRule
from .geometry import CountingLine
from .plates.decoder import PlateDecoder, PlateProbVoter
from .plates.normalizer import PlateNormalizer
from .plates.reader import PlateReader, TextReader
from .plates.restore import AdaptiveFrameEnhancer, FrameEnhancer, PlateRestorer
from .signal import (RED, ManualSignal, RedLightRule, ScheduleSignal, SignalMonitor, StopLine, VisionSignal, parse_line, parse_point,
                     parse_schedule)
from .taxonomy import VehicleClass
from .tracks import TrackBook, VehicleTrack
from .utils import strip_accents

REFINE_EVERY = 5      # cứ ngần ấy frame (so le theo ID) tinh chỉnh loại xe 1 lần


def write_jpeg(path: str, img, quality: int = 95) -> None:
    """Ghi nguyên tử (ghi file tạm rồi đổi tên): trình duyệt đang tải không bao giờ gặp file ghi dở hoặc đổi cỡ giữa chừng."""
    tmp = path[:-4] + '.tmp.jpg'
    cv2.imwrite(tmp, img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    os.replace(tmp, path)


@dataclass
class VehicleView:
    """Ảnh chụp trạng thái của 1 xe tại 1 frame (để vẽ và đưa lên web)."""
    track_id: int
    vclass: VehicleClass
    box: tuple
    conf: float
    plate: str | None
    plate_conf: float
    crossed: bool
    track: VehicleTrack = field(repr=False, default=None)

    @property
    def red_light(self): return self.track.red_light
    @property
    def body_plate(self): return self.track.plate.body_best()[0]
    @property
    def wrong_way(self): return self.track.wrong_way
    @property
    def plate_ver(self): return self.track.plate.version
    @property
    def plate_seen(self): return self.track.plate.seen
    @property
    def plate_w(self): return self.track.plate.width
    @property
    def fused_n(self): return self.track.plate.fused_n
    @property
    def plate_raw(self): return self.track.plate.raw_reads[-1][0] if self.track.plate.raw_reads else ''


class TrafficAnalyzer:
    def __init__(self, options: AnalyzerOptions, detector: VehicleDetector, reader: PlateReader | None = None,
                 refiner: ClassRefiner | None = None, restorer: PlateRestorer | None = None,
                 line: CountingLine | None = None, body_reader: TextReader | None = None, flow: FlowRule | None = None):
        self.opt, self.detector, self.reader, self.refiner = options, detector, reader, refiner
        self.body_reader = body_reader
        self.decoder = PlateDecoder(reader.alphabet, reader.slots, reader.pad) if reader is not None and reader.alphabet else None
        self.flow = flow if flow is not None else FlowRule.parse(options.flow)
        self.restorer = restorer or PlateRestorer()
        self.line = line
        self.normalizer = PlateNormalizer()
        # Chỉ ảnh đưa vào PHÁT HIỆN được tăng nét; ảnh cắt biển để OCR/hiển thị luôn lấy từ khung gốc
        self.frame_enhancer = {'auto': AdaptiveFrameEnhancer, 'on': FrameEnhancer}.get(options.enhance, lambda: None)()
        self.book = TrackBook()
        self.frame_idx = 0
        self._cross_done: Counter = Counter()    # lượt qua vạch của các xe đã chốt, khoá (tên loại cuối cùng, chiều)
        self._wrong_done: Counter = Counter()    # xe đi ngược chiều đã chốt, khoá tên loại cuối cùng
        self._red_done: Counter = Counter()      # xe vượt đèn đỏ đã chốt
        self.signal_cfg = {'light': options.light, 'line': options.stop_line, 'schedule': options.light_schedule, 'manual': ''}
        self.rule: RedLightRule | None = None
        self._rule_key = None                    # (rộng, cao, phiên bản cấu hình) của luật đang dùng
        self._cfg_ver = 0
        self.stats: Counter = Counter()          # số lần OCR, số biển đọc được...

    @property
    def tracks(self):
        return self.book.tracks

    @property
    def crossings(self) -> Counter:
        """(tên loại, chiều) thành số xe. Tính theo loại HIỆN TẠI của xe (loại có thể được tinh chỉnh sau lúc qua vạch)."""
        c = Counter(dict.copy(self._cross_done))
        for tr in list(self.book.tracks.values()):
            if tr.crossed and tr.confirmed:
                c[(tr.vclass.name, tr.crossed)] += 1
        return c

    @property
    def red_runs(self) -> Counter:
        """Tên loại thành số xe vượt đèn đỏ (đã chốt + còn trong sổ theo dõi)."""
        c = Counter(dict.copy(self._red_done))
        for tr in list(self.book.tracks.values()):
            if tr.red_light and tr.confirmed:
                c[tr.vclass.name] += 1
        return c

    def configure_signal(self, light: str | None = None, line: str | None = None, schedule: str | None = None, manual: str | None = None) -> None:
        """Đặt (hoặc xoá, bằng chuỗi rỗng) vị trí đèn, vạch dừng, lịch đèn đỏ, đèn thủ công. Chuỗi sai thì ném ValueError và không đổi gì."""
        cfg = dict(self.signal_cfg)
        for key, val in (('light', light), ('line', line), ('schedule', schedule), ('manual', manual)):
            if val is not None:
                cfg[key] = val.strip()
        if cfg['light']:
            parse_point(cfg['light'])
        if cfg['line']:
            parse_line(cfg['line'])
        parse_schedule(cfg['schedule'])
        if cfg['manual'] not in ('', RED, 'xanh'):
            raise ValueError("Đèn thủ công phải là do, xanh hoặc để trống")
        self.signal_cfg = cfg
        self._cfg_ver += 1                                   # luật dựng lại ở khung kế tiếp; so phiên bản (không so cỡ khung) nên không mất cấu hình mới khi đua luồng

    def _build_rule(self, w: int, h: int, cfg: dict) -> RedLightRule | None:
        sources = []
        if cfg['manual']:
            sources.append(ManualSignal(cfg['manual']))
        if cfg['schedule']:
            sources.append(ScheduleSignal(parse_schedule(cfg['schedule'])))
        if cfg['light']:
            sources.append(VisionSignal(*parse_point(cfg['light'])))
        if not cfg['line'] or not sources:
            return None
        (x1, y1), (x2, y2) = parse_line(cfg['line'])
        return RedLightRule(SignalMonitor(sources), StopLine((x1 * w, y1 * h), (x2 * w, y2 * h)))

    @property
    def wrong_ways(self) -> Counter:
        """Tên loại thành số xe đi ngược chiều (đã chốt + còn trong sổ theo dõi)."""
        c = Counter(dict.copy(self._wrong_done))      # dict.copy là 1 thao tác nguyên tử: luồng web đọc khi luồng xử lý đang ghi không bị RuntimeError
        for tr in list(self.book.tracks.values()):
            if tr.wrong_way and tr.confirmed:
                c[tr.vclass.name] += 1
        return c

    # ---------- mỗi frame ----------
    def process(self, frame: np.ndarray, t: float) -> list[VehicleView]:
        self.frame_idx += 1
        h, w = frame.shape[:2]
        if self.opt.redlight:
            key = (w, h, self._cfg_ver)                       # đọc phiên bản TRƯỚC cấu hình: cấu hình mới hơn phiên bản thì khung sau tự dựng lại
            if self._rule_key != key:
                self.rule, self._rule_key = self._build_rule(w, h, dict(self.signal_cfg)), key
            if self.rule is not None:
                self.rule.update(frame, t)
        s = min(1.0, config.DET_MAX_SIDE / max(h, w))
        small = cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else frame
        seen = self.frame_enhancer.restore(small) if self.frame_enhancer else small      # tăng nét trên bản thu nhỏ: nhanh hơn nhiều ở 4K
        dets = self.detector.detect(seen, hires=max(h, w) >= config.HIRES_SIDE)
        if s < 1:                                                                       # đưa khung xe về toạ độ khung gốc
            dets = [Detection(d.track_id, (min(int(d.box[0] / s), w), min(int(d.box[1] / s), h), min(int(d.box[2] / s), w),
                                           min(int(d.box[3] / s), h)), d.conf, d.vclass) for d in dets]
        if not dets:
            return []
        plate_src = seen if s >= 1 else frame            # khung đã thu nhỏ thì tìm biển trên khung gốc (biển nhỏ cần độ phân giải)
        plates = self._read_plates(plate_src, frame) if self.reader is not None and self.frame_idx % self.opt.ocr_every == 0 else []
        views = []
        owners = self._plate_owners(dets, plates)
        for d in dets:
            tr = self.book.get(d.track_id, t, self.frame_idx)
            tr.observe(d.vclass, t, self.frame_idx)
            if self.refiner is not None and tr.refine_calls < 6 and (self.frame_idx + d.track_id) % REFINE_EVERY == 0:
                tr.add_refined(*self.refiner.refine(frame, d.box, d.vclass))
            crossed = self._count(tr, d.box)
            tr.move(((d.box[0] + d.box[2]) / 2, d.box[3]), d.box[3] - d.box[1])
            self._judge_flow(tr, frame, d.box)
            self._judge_red(tr, frame, d.box, t)
            self._assign_plates(frame, tr, d.box, owners.get(d.track_id, []))
            self._read_body(frame, tr, d.box)
            best, conf, _ = tr.plate.best(tr.vclass.plate_style)
            views.append(VehicleView(d.track_id, tr.vclass, d.box, d.conf, best, conf, crossed, tr))
        return views

    def _count(self, tr: VehicleTrack, box) -> bool:
        if self.line is None:
            return False
        x1, y1, x2, y2 = box
        pt = ((x1 + x2) / 2, y2)                       # tâm cạnh dưới (bánh xe chạm đường)
        side = self.line.side(pt)
        if side == 0:                                   # nằm đúng trên vạch: chờ frame sau (nếu không sẽ đếm sót)
            return False
        crossed = False
        if tr.prev_pt is not None and tr.crossed is None and self.line.crossed(tr.prev_pt, pt):
            tr.crossed = 'xuôi' if side > 0 else 'ngược'
            crossed = True
        tr.prev_pt = pt
        return crossed

    # ---------- chiều đi ----------
    def _judge_flow(self, tr: VehicleTrack, frame, box) -> None:
        """Xét xe đi ngược chiều: phải kết luận ngược liên tiếp FLOW_STREAK lần mới chốt (và lúc đó luôn có khung để lưu ảnh bằng chứng)."""
        vec = tr.motion() if self.flow is not None and not tr.wrong_way else None
        if vec is None:
            return
        if not tr.flow_seen:                          # mỗi xe chỉ góp 1 mẫu cho bộ học chiều chủ đạo
            tr.flow_seen = True
            self.flow.observe(vec)
        verdict = self.flow.wrong(vec)
        if verdict is None:
            return
        tr.wrong_streak = tr.wrong_streak + 1 if verdict else 0
        if tr.wrong_streak >= config.FLOW_STREAK:
            tr.wrong_way = True
            self.stats['xe_nguoc_chieu'] += 1
            if self.opt.plate_dir and not tr.plate.vehicle_image:
                self._save_vehicle(frame, tr, box)          # lưu ảnh xe làm bằng chứng, kể cả khi chưa đọc được biển

    # ---------- vượt đèn đỏ ----------
    def _judge_red(self, tr: VehicleTrack, frame, box, t: float) -> None:
        """Xe cắt vạch dừng theo chiều tiến khi đèn đã đỏ đủ lâu thì CHỤP: ảnh toàn cảnh (có vạch, đèn, khung xe) và ảnh xe."""
        pt = ((box[0] + box[2]) / 2, box[3])
        if self.rule is not None and self.rule.line.side(pt) == 0:
            return                                          # nằm đúng trên vạch: giữ điểm trước, chờ khung sau (nếu không sẽ đếm sót)
        prev, tr.stop_pt = tr.stop_pt, pt
        if prev is not None and math.hypot(pt[0] - prev[0], pt[1] - prev[1]) > config.FLOW_JUMP * max(box[3] - box[1], 1):
            return                                          # nhảy xa bất thường: tracker đã gán ID này cho xe khác, không nối quãng đường
        if self.rule is None or prev is None or tr.red_light or not tr.confirmed:
            return
        if self.rule.violation(prev, pt, t):
            tr.red_light, tr.red_t = True, t
            self.stats['vuot_den_do'] += 1
            if self.opt.plate_dir:
                self._save_red_evidence(frame, tr, box, t)

    def _save_red_evidence(self, frame, tr, box, t: float) -> None:
        os.makedirs(self.opt.plate_dir, exist_ok=True)
        scene = frame.copy()
        (ax, ay), (bx, by) = self.rule.line.points()
        cv2.line(scene, (ax, ay), (bx, by), (0, 0, 255), max(2, frame.shape[1] // 400))
        cv2.rectangle(scene, (box[0], box[1]), (box[2], box[3]), (255, 0, 255), max(3, frame.shape[1] // 300))
        cv2.putText(scene, f"VUOT DEN DO  t={t:.1f}s  ID {tr.tid}", (10, 30 + frame.shape[1] // 100), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.7, frame.shape[1] / 1600), (255, 0, 255), 2)
        s = min(1.0, 1280 / scene.shape[1])
        if s < 1:
            scene = cv2.resize(scene, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        ps = tr.plate
        ps.red_scene = os.path.join(self.opt.plate_dir, f"id{tr.tid}_dendo_canh.jpg")
        write_jpeg(ps.red_scene, scene, 88)
        car = self._vehicle_crop(frame, box)
        if car.size:
            ps.red_image = os.path.join(self.opt.plate_dir, f"id{tr.tid}_dendo_xe.jpg")
            write_jpeg(ps.red_image, car, 90)
        ps.version += 1

    # ---------- số sơn trên thùng xe tải ----------
    def _read_body(self, frame, tr: VehicleTrack, box) -> None:
        """Xe tải: tìm chữ sơn trên thùng (vd. 60C-027.05), lọc bằng mẫu biển Việt Nam rồi bỏ phiếu. Thưa khung vì RapidOCR tốn CPU."""
        ps = tr.plate
        w = box[2] - box[0]
        if (self.body_reader is None or tr.vclass.group != 'truck' or ps.body_calls >= config.BODY_MAX_CALLS or w < config.MIN_BODY_W
                or (self.frame_idx + tr.tid) % config.BODY_EVERY):
            return
        ps.body_calls += 1
        crop = frame[box[1]:box[3], box[0]:box[2]]
        if crop.size == 0:
            return
        s = min(640 / crop.shape[1], 1280 / crop.shape[0])   # tối đa 640 x 1280: khung xe quá dài không biến thành ảnh khổng lồ làm treo OCR
        up = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
        for text, conf, (x, y, bw, bh) in self.body_reader.read(up):
            raw = re.sub(r'[^A-Z0-9]', '', text.upper())
            norm = self.normalizer.normalize(text, 'car')
            # biển thật luôn có CHỮ ở vị trí thứ 3 của chuỗi gốc: chặn số điện thoại (vd. 1900 6065) bị chuẩn hoá sửa số 0 thành chữ D
            if norm is None or conf < config.MIN_BODY_CONF or len(raw) < 3 or not raw[2].isalpha():
                continue
            self.stats['so_thung_hop_le'] += 1
            ps.body.add(norm, conf)
            if self.opt.plate_dir and norm == ps.body.best()[0] and (norm != ps.body_text or conf > ps.body_q + 0.01):
                p = max(4, int(bh * 0.3))
                line = up[max(0, y - p):y + bh + p, max(0, x - p):x + bw + p]
                if line.size:
                    os.makedirs(self.opt.plate_dir, exist_ok=True)
                    path = os.path.join(self.opt.plate_dir, f"id{tr.tid}_thung.jpg")
                    write_jpeg(path, line)
                    ps.body_image, ps.body_q, ps.body_text = path, conf, norm
                    ps.version += 1

    # ---------- biển số ----------
    @staticmethod
    def _plate_owners(dets, plates) -> dict[int, list]:
        """
        Mỗi biển thuộc về MỘT xe: ưu tiên xe nhỏ nhất có khung chứa gần TRỌN biển (xe máy chạy đè phía trước ô tô chỉ che 1 phần
        biển nên không cướp biển của ô tô); không xe nào chứa trọn thì xét xe chứa tâm biển.
        """
        out = defaultdict(list)
        for p in plates:
            px1, py1, px2, py2 = p['box']
            cx, cy = (px1 + px2) / 2, (py1 + py2) / 2
            area = max((px2 - px1) * (py2 - py1), 1)

            def covered(d):
                w, h = min(px2, d.box[2]) - max(px1, d.box[0]), min(py2, d.box[3]) - max(py1, d.box[1])
                return max(w, 0) * max(h, 0) / area

            inside = [d for d in dets if covered(d) >= 0.9] or [d for d in dets if d.box[0] <= cx <= d.box[2] and d.box[1] <= cy <= d.box[3]]
            if inside:
                owner = min(inside, key=lambda d: (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]))
                out[owner.track_id].append(p)
        return out

    def _read_plates(self, seen, frame) -> list[dict]:
        """Phát hiện biển trên ảnh đã tăng nét (seen), cắt và OCR từ khung GỐC. Biển nhỏ hơn MIN_PLATE_W vẫn được chụp."""
        out = []
        for x1, y1, x2, y2 in self.reader.detect(seen):
            w = x2 - x1
            self.stats['bien_phat_hien'] += 1
            if w < config.MIN_CAPTURE_W or y2 <= y1:
                continue
            crop = frame[y1:y2, x1:x2].copy()
            text, conf, probs = '', 0.0, None
            if w >= config.MIN_PLATE_W:
                self.stats['bien_da_ocr'] += 1
                text, conf, probs = self.reader.ocr_full(crop)        # OCR ảnh GỐC: làm nét 1 khung làm OCR đọc sai nhiều hơn
            else:
                self.stats['bien_qua_nho'] += 1
            out.append({'box': (x1, y1, x2, y2), 'w': w, 'text': text, 'conf': conf, 'crop': crop, 'probs': probs})
        return out

    def _assign_plates(self, frame, tr: VehicleTrack, vbox, plates) -> None:
        """
        Nhận các biển đã gán cho xe này (xem _plate_owners); chuẩn hoá và lưu lần đọc để bỏ phiếu. Ảnh biển được ghi đè mỗi khi thấy
        biển RÕ HƠN (to hơn, đọc tin cậy hơn, ghép nhiều khung hơn); tên file cố định theo ID; plate.version tăng mỗi lần ghi.
        """
        x1, y1, x2, y2 = vbox
        ps, style = tr.plate, tr.vclass.plate_style
        for p in plates:
            ps.seen += 1
            ps.crops = (ps.crops + [p['crop']])[-self.opt.fuse_n:]
            valid_conf = 0.0
            if p['text']:
                ps.ocr_count += 1
                ps.raw_reads = (ps.raw_reads + [(p['text'], round(p['conf'], 3))])[-50:]
                norm = self.normalizer.normalize(p['text'], style)
                if norm is not None and p['conf'] >= config.MIN_OCR_CONF:
                    self.stats['bien_hop_le'] += 1
                    valid_conf = p['conf']
                    if p.get('probs') is None or self.decoder is None:
                        ps.voter.add(norm, p['conf'])         # reader không có xác suất: bỏ phiếu cả chuỗi
            if p.get('probs') is not None and self.decoder is not None and valid_conf > 0:      # cùng cổng chặn lần đọc rác như đường chữ: độ tin cậy lần đọc từ MIN_OCR_CONF và khớp mẫu biển
                self._add_probs(ps, style, p['probs'], p['crop'], p['w'])
            quality = p['w'] * (1.0 + valid_conf)
            fused, n_used = None, 1
            same = [c for c in ps.crops if 0.7 <= c.shape[1] / max(p['w'], 1) <= 1.3]   # chỉ ghép ảnh cùng cỡ (± 30%)
            if len(same) >= 3 and (ps.fused_n == 0 or ps.seen - ps.fuse_at >= 3):      # ghép cách 3 lần thấy: ECC là bước tốn CPU nhất
                ps.fuse_at = ps.seen
                fused, n_used = self.restorer.fuse(same)
                if n_used >= 3:
                    quality *= 1.0 + 0.1 * min(n_used, 8)
                    if p['w'] >= config.MIN_PLATE_W:
                        text, conf, probs = self.reader.ocr_full(fused)
                        if probs is not None and self.decoder is not None:
                            if conf >= config.MIN_OCR_CONF and self.normalizer.normalize(text, style) is not None:
                                self._add_probs(ps, style, probs, fused, p['w'], primary=False)
                                self.stats['doc_tu_anh_ghep'] += 1
                        else:
                            norm = self.normalizer.normalize(text, style)
                            if norm is not None and conf >= config.MIN_OCR_CONF:
                                ps.voter.add(norm, conf)
                                self.stats['doc_tu_anh_ghep'] += 1
                else:
                    fused, n_used = None, 1
            if self.opt.plate_dir and (ps.version == 0 or quality > ps.best_q * 1.05):    # chỉ ghi lại khi rõ hơn đáng kể (ít NLM, ít ghi đĩa)
                self._save_plate(frame, tr, vbox, p, fused, n_used, quality)

    @staticmethod
    def _clahe(img):
        """Biến thể ảnh để đọc thêm: tăng tương phản cục bộ trên kênh sáng (đo: cộng với lần đọc gốc là đủ đúng 25/26 biển thử)."""
        clahe = cv2.createCLAHE(2.0, (4, 4))
        if img.ndim == 2 or img.shape[2] == 1:
            return clahe.apply(img.reshape(img.shape[:2]))
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        lab[..., 0] = clahe.apply(lab[..., 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def _add_probs(self, ps, style, probs, img, width: int, primary: bool = True) -> None:
        """Cộng ma trận xác suất của lần đọc vào xe; đọc thêm biến thể CLAHE cho tới khi đủ chắc (TTA_SKIP_*), tối đa TTA_MAX lần mỗi xe."""
        if ps.probs is None:
            ps.probs = PlateProbVoter(self.decoder)
        ps.probs.add(probs, primary=primary)
        if (self.opt.plate_tta and width >= config.MIN_PLATE_W and ps.tta_n < config.TTA_MAX
                and not (ps.probs.reads >= config.TTA_SKIP_N
                         and ps.probs.best(style, config.MIN_DECODE_CONF, config.MIN_DECODE_CONF_MANY, config.MANY_READS)[1] >= config.TTA_SKIP_CONF)):
            ps.tta_n += 1
            et, ec, extra = self.reader.ocr_full(self._clahe(img))
            if extra is not None and ec >= config.MIN_OCR_CONF and self.normalizer.normalize(et, style) is not None:
                ps.probs.add(extra, primary=False)

    @staticmethod
    def _vehicle_crop(frame, vbox):
        x1, y1, x2, y2 = vbox
        pad_x, pad_y = (x2 - x1) // 10, (y2 - y1) // 10
        return frame[max(0, y1 - pad_y):y2 + pad_y, max(0, x1 - pad_x):x2 + pad_x]

    def _save_vehicle(self, frame, tr, vbox) -> None:
        car = self._vehicle_crop(frame, vbox)
        if car.size:
            os.makedirs(self.opt.plate_dir, exist_ok=True)
            tr.plate.vehicle_image = os.path.join(self.opt.plate_dir, f"id{tr.tid}_xe.jpg")
            write_jpeg(tr.plate.vehicle_image, car, 90)
            tr.plate.version += 1

    def _save_plate(self, frame, tr, vbox, p, fused, n_used, quality) -> None:
        ps = tr.plate
        os.makedirs(self.opt.plate_dir, exist_ok=True)
        base = os.path.join(self.opt.plate_dir, f"id{tr.tid}")
        car = self._vehicle_crop(frame, vbox)
        src = fused if fused is not None else p['crop']
        write_jpeg(base + '_bien.jpg', self.restorer.view(src))
        ai = self.restorer.ai_view(src)
        if ai is not None:
            write_jpeg(base + '_bien_ai.jpg', ai)
            ps.image_ai = base + '_bien_ai.jpg'
        write_jpeg(base + '_bien_goc.jpg', p['crop'])
        if car.size:
            write_jpeg(base + '_xe.jpg', car, 90)
            ps.vehicle_image = base + '_xe.jpg'
        ps.image, ps.image_raw = base + '_bien.jpg', base + '_bien_goc.jpg'
        ps.best_q, ps.width, ps.fused_n = quality, p['w'], n_used if fused is not None else 1
        ps.version += 1

    # ---------- kết quả ----------
    def finished(self, everything: bool = False) -> list[VehicleTrack]:
        done = [tr for tr in self.book.expire(self.frame_idx, everything) if tr.confirmed]      # bỏ xe chỉ thấy 1-2 khung (phát hiện nhấp nháy)
        for tr in done:
            if tr.crossed:
                self._cross_done[(tr.vclass.name, tr.crossed)] += 1
            if tr.wrong_way:
                self._wrong_done[tr.vclass.name] += 1
            if tr.red_light:
                self._red_done[tr.vclass.name] += 1
        return done

    def draw(self, frame: np.ndarray, views: list[VehicleView]) -> np.ndarray:
        if self.line:
            cv2.line(frame, *self.line.points(), (0, 255, 255), 2)
        if self.rule is not None:
            red = self.rule.monitor.state == RED
            cv2.line(frame, *self.rule.line.points(), (0, 0, 255) if red else (0, 200, 0), max(2, frame.shape[1] // 400))
            for src in self.rule.monitor.sources:
                if isinstance(src, VisionSignal):
                    fh, fw = frame.shape[:2]
                    cv2.rectangle(frame, (int((src.x - src.HALF_W) * fw), int((src.y - src.HALF_H) * fh)), (int((src.x + src.HALF_W) * fw), int((src.y + src.HALF_H) * fh)), (255, 255, 255), 1)
            cv2.putText(frame, 'DEN: ' + ('DO' if red else {'xanh': 'XANH', 'vang': 'VANG'}.get(self.rule.monitor.state, '?')), (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, max(0.7, frame.shape[1] / 1600), (0, 0, 255) if red else (0, 200, 0), 2)
        for v in views:
            x1, y1, x2, y2 = v.box
            color = (255, 0, 255) if v.red_light else (0, 0, 255) if v.wrong_way else v.vclass.color
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 4 if (v.wrong_way or v.red_light) else 2)
            label = (f"{v.track_id} {strip_accents(v.vclass.name)}" + (f" {v.plate or v.body_plate}" if (v.plate or v.body_plate) else '')
                     + (' NGUOC CHIEU' if v.wrong_way else '') + (' VUOT DEN DO' if v.red_light else ''))
            cv2.putText(frame, label, (x1, max(12, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        return frame
