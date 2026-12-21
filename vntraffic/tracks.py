"""
Trạng thái của từng xe đang được theo dõi.

PlateState   : mọi thứ về biển số của 1 xe (phiếu bầu, ảnh cắt gần nhất, ảnh tốt nhất đã lưu)
VehicleTrack : 1 xe (loại xe theo đa số khung, qua vạch chưa, biển số)
TrackBook    : sổ theo dõi, tự chốt các xe đã rời khung quá TRACK_TTL_FRAMES khung xử lý
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

from . import config
from .plates.decoder import PlateProbVoter
from .plates.normalizer import PlateVoter
from .taxonomy import VEHICLES, VehicleClass

REFINE_MIN_SCORE = 0.8      # tổng độ tin cậy các lần model tinh chỉnh đồng ý tối thiểu mới đổi loại xe (vd. 2 lần x 0.4)
REFINE_MAX_CALLS = 6        # mỗi xe chỉ tinh chỉnh tối đa ngần ấy lần (tiết kiệm thời gian)

CSV_FIELDS = ['track_id', 'loai_xe', 'first_seen_s', 'last_seen_s', 'qua_vach', 'bien_so', 'bien_so_conf',
              'so_lan_doc_khop', 'so_lan_ocr', 'ocr_tho', 'so_lan_thay_bien', 'rong_bien_px',
              'so_khung_ghep', 'anh_bien', 'anh_bien_goc', 'anh_bien_ai', 'anh_xe', 'bien_thung', 'bien_thung_conf', 'anh_thung', 'nguoc_chieu',
              'vuot_den_do', 'thoi_diem_vuot_s', 'anh_vuot_den_do', 'anh_xe_vuot_den_do']


@dataclass
class PlateState:
    voter: PlateVoter = field(default_factory=PlateVoter)
    probs: PlateProbVoter | None = None                    # cộng dồn xác suất từng ký tự (đường chính khi reader có xác suất)
    tta_n: int = 0                                         # số lần đọc biến thể ảnh đã dùng
    raw_reads: list = field(default_factory=list)          # (chữ OCR thô, độ tin cậy), chỉ giữ 50 lần gần nhất
    ocr_count: int = 0                                     # tổng số lần OCR
    crops: list = field(default_factory=list)              # các ảnh cắt gần nhất để ghép nhiều khung
    best_q: float = 0.0
    seen: int = 0                                          # số lần thấy biển
    width: int = 0                                         # bề ngang (px) của ảnh biển tốt nhất
    fused_n: int = 0
    fuse_at: int = 0                                       # số lần thấy biển lúc ghép nhiều khung gần nhất (giãn cách, tiết kiệm CPU)
    version: int = 0                                       # tăng mỗi lần ghi ảnh mới (web dùng để tải lại)
    image: str | None = None                               # ảnh đã làm nét
    image_raw: str | None = None
    image_ai: str | None = None
    vehicle_image: str | None = None
    body: PlateVoter = field(default_factory=PlateVoter)   # phiếu bầu cho số sơn trên thùng xe tải
    body_calls: int = 0
    body_q: float = 0.0                                    # độ tin cậy của lần đọc số thùng có ảnh đã lưu
    body_image: str | None = None
    red_scene: str | None = None                           # ảnh toàn cảnh lúc xe vượt đèn đỏ
    red_image: str | None = None                           # ảnh xe lúc vượt đèn đỏ
    body_text: str | None = None                           # số thùng của ảnh đã lưu (ảnh luôn khớp số đang hiển thị)

    def best(self, style: str | None) -> tuple[str | None, float, int]:
        """(biển, độ tin cậy, số lần đọc): từ bộ cộng xác suất nếu có, không thì từ bỏ phiếu chuỗi."""
        if self.probs is not None and self.probs.n:
            res = self.probs.best(style, config.MIN_DECODE_CONF, config.MIN_DECODE_CONF_MANY, config.MANY_READS)
            if res[0] is not None:
                return res
        return self.voter.best()

    def body_best(self) -> tuple[str | None, float]:
        """(số thùng, độ tin cậy) khi đủ tin: 2 lần đọc khớp, hoặc 1 lần đọc rất tin cậy."""
        text, conf, n = self.body.best()
        return (text, conf) if text and (n >= 2 or conf >= config.BODY_SOLO_CONF) else (None, 0.0)


class VehicleTrack:
    def __init__(self, tid: int, t: float, frame: int = 0):
        self.tid, self.first, self.last, self.last_frame = tid, t, t, frame
        self.classes: Counter = Counter()                  # khoá loại xe (từ detector)
        self.refined: Counter = Counter()                  # khoá loại xe (từ model tinh chỉnh, cộng độ tin cậy)
        self.refine_calls = 0
        self.hits = 0                                      # số khung đã thấy xe này
        self.prev_pt = None                                # điểm gần nhất nằm RÕ 1 phía vạch
        self.crossed: str | None = None
        self.plate = PlateState()
        self.start_pt = self.end_pt = None                 # điểm bánh xe lúc đầu và hiện tại (để xét chiều đi)
        self.box_h = 0                                     # chiều cao khung xe lớn nhất (thước đo quãng đường xe đã đi)
        self.flow_seen = False                             # đã đưa vào bộ học chiều chủ đạo chưa
        self.wrong_streak = 0
        self.wrong_way = False
        self.stop_pt = None                                # điểm bánh xe ở khung trước (xét cắt vạch dừng)
        self.red_light = False                             # đã vượt đèn đỏ
        self.red_t: float | None = None                    # thời điểm (giây) lúc cắt vạch dừng

    def observe(self, vclass: VehicleClass, t: float, frame: int = 0) -> None:
        self.last, self.last_frame = t, frame
        self.hits += 1
        self.classes[vclass.key] += 1

    def move(self, pt, box_h: int) -> None:
        jumped = self.end_pt is not None and math.hypot(pt[0] - self.end_pt[0], pt[1] - self.end_pt[1]) > config.FLOW_JUMP * max(box_h, 1)
        if self.start_pt is None or jumped:                # nhảy xa bất thường: ByteTrack đã gán ID này cho xe khác, không nối quãng đường
            self.start_pt, self.box_h, self.wrong_streak = pt, 0, 0
        self.end_pt, self.box_h = pt, max(self.box_h, box_h)

    def motion(self) -> tuple[float, float] | None:
        """Vector chuyển động từ lúc thấy xe đến giờ; None nếu xe chưa đi đủ xa (đứng yên, nhấp nháy)."""
        if self.start_pt is None or not self.confirmed:
            return None
        v = (self.end_pt[0] - self.start_pt[0], self.end_pt[1] - self.start_pt[1])
        return v if math.hypot(*v) >= config.FLOW_MIN_MOVE * self.box_h else None

    def add_refined(self, vclass: VehicleClass | None, conf: float) -> None:
        self.refine_calls += 1
        if vclass is not None:
            self.refined[vclass.key] += conf

    @property
    def confirmed(self) -> bool:
        """Đủ số khung để tin là xe thật (không phải phát hiện nhấp nháy 1-2 khung)."""
        return self.hits >= config.MIN_HITS

    @property
    def vclass(self) -> VehicleClass:
        base = self.classes.most_common(1)[0][0]
        if self.refined:
            key, score = self.refined.most_common(1)[0]
            if key != base and score >= REFINE_MIN_SCORE:
                return VEHICLES[key]
        return VEHICLES[base]

    def record(self) -> dict:
        """Kết quả chốt của xe (1 dòng CSV)."""
        p = self.plate
        best, conf, n = p.best(self.vclass.plate_style)
        body, body_conf = p.body_best()
        return {'track_id': self.tid, 'loai_xe': self.vclass.name, 'first_seen_s': round(self.first, 2),
                'last_seen_s': round(self.last, 2), 'qua_vach': self.crossed or '', 'bien_so': best or '',
                'bien_so_conf': round(conf, 3), 'so_lan_doc_khop': n, 'so_lan_ocr': p.ocr_count,
                'ocr_tho': ';'.join(f"{x}:{c}" for x, c in p.raw_reads[-5:]), 'so_lan_thay_bien': p.seen,
                'rong_bien_px': p.width, 'so_khung_ghep': p.fused_n, 'anh_bien': p.image or '',
                'anh_bien_goc': p.image_raw or '', 'anh_bien_ai': p.image_ai or '', 'anh_xe': p.vehicle_image or '',
                'bien_thung': body or '', 'bien_thung_conf': round(body_conf, 3), 'anh_thung': p.body_image or '',
                'nguoc_chieu': 1 if self.wrong_way else 0, 'vuot_den_do': 1 if self.red_light else 0,
                'thoi_diem_vuot_s': round(self.red_t, 2) if self.red_t is not None else '', 'anh_vuot_den_do': p.red_scene or '',
                'anh_xe_vuot_den_do': p.red_image or ''}


class TrackBook:
    def __init__(self, ttl_frames: int = config.TRACK_TTL_FRAMES):
        self.ttl_frames = ttl_frames
        self.tracks: dict[int, VehicleTrack] = {}

    def get(self, tid: int, t: float, frame: int = 0) -> VehicleTrack:
        tr = self.tracks.get(tid)
        if tr is None:
            tr = self.tracks[tid] = VehicleTrack(tid, t, frame)
        return tr

    def expire(self, frame: int, everything: bool = False) -> list[VehicleTrack]:
        """Lấy (và xoá khỏi sổ) các xe vắng mặt quá ttl_frames khung xử lý, hoặc tất cả khi kết thúc."""
        done = [tid for tid, tr in self.tracks.items() if everything or frame - tr.last_frame > self.ttl_frames]
        return [self.tracks.pop(tid) for tid in done]
