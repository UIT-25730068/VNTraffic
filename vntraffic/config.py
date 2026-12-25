"""
Cấu hình trung tâm của gói vntraffic: đường dẫn, ngưỡng, địa chỉ tải model.
Mọi thứ nằm trong thư mục traffic/ (model, video mẫu, kết quả); dự án chạy độc lập, không import hay đọc gì từ nơi khác.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent          # .../final/traffic
DATA_DIR = BASE_DIR / 'data'
WEIGHTS_DIR = DATA_DIR / 'weights'
SAMPLES_DIR = DATA_DIR / 'samples'
OUT_DIR = DATA_DIR / 'out'
UPLOAD_DIR = DATA_DIR / 'uploads'

# Model phát hiện xe (tự tải lần đầu nếu thiếu; kiểm tra dung lượng và mã băm SHA-256, link HuggingFace ghim theo commit)
COCO_WEIGHTS = WEIGHTS_DIR / 'vehicle' / 'coco_yolov8n.pt'
COCO_URL = 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt'
COCO_SHA256 = 'f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36'
VN_WEIGHTS = WEIGHTS_DIR / 'vehicle' / 'vn_yolo11n_v2.pt'
VN_URL = 'https://huggingface.co/danny2507/vn-vehicle-yolo11n/resolve/abf432d21919e23c4b158dceaf28fe5005401305/yolo11n_vn_v2_deploy.pt'   # ghim commit
VN_SHA256 = 'abd6f9ca1d0c24e652b9ea5c80d1488b3a11a0d6dcb62b95e09dcfa3006542cf'
OIV7_WEIGHTS = WEIGHTS_DIR / 'vehicle' / 'oiv7_yolov8s.pt'
OIV7_URL = 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-oiv7.pt'
OIV7_SHA256 = '4663086e1b8edbc4202a9ec589b03195ed149ef8aa8beeb4b503e0e35ff1731a'

# Model làm nét ảnh biển số
NAFNET_WEIGHTS = WEIGHTS_DIR / 'restore' / 'nafnet_gopro_width64.onnx'
NAFNET_URL = 'https://huggingface.co/kurzemnieks/nafnet-gopro-onnx/resolve/9ddf8caa4837053be3fe86a5c282d64f12aaaab0/nafnet_gopro_width64.onnx'   # ghim commit
NAFNET_SHA256 = '86d9f6a652d1172c7930bd94c90e9dd43bb12aa8d65fbb38cd722443e69532fb'
ESRGAN_WEIGHTS = WEIGHTS_DIR / 'restore' / 'realesr-general-x4v3.pth'
ESRGAN_URL = 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth'
ESRGAN_SHA256 = '8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292'

# Model đọc biển (fast-alpr)
ALPR_DETECTOR = 'yolo-v9-t-640-license-plate-end2end'
ALPR_OCR = 'cct-s-v2-global-model'
ALPR_DIR = WEIGHTS_DIR / 'alpr'
TRACKER_DENSE = BASE_DIR / 'vntraffic' / 'trackers' / 'dense.yaml'   # ByteTrack cho cảnh xe máy đông

# Ngưỡng xử lý biển số
TRACK_TTL_FRAMES = 95      # khung xử lý: xe vắng mặt lâu hơn thì chốt kết quả; phải lớn hơn track_buffer (90) của tracker để ID cũ không sống lại thành dòng CSV thứ hai
MIN_PLATE_W = 30           # px: biển nhỏ hơn thì bỏ qua OCR nhưng vẫn chụp lại
MIN_CAPTURE_W = 12         # px: nhỏ hơn nữa thì không chụp
PLATE_VIEW_W = 320         # px: bề ngang ảnh biển sau khi làm nét
MIN_DECODE_CONF_MANY = 0.38  # ngưỡng thấp hơn, áp dụng khi đã đọc từ MANY_READS lần (biển vàng)
MANY_READS = 10
MIN_DECODE_CONF = 0.45     # độ tin cậy giải mã tối thiểu để hiện biển (đo: biển thật từ 0,49, biển rác 0,08 đến 0,31)
TTA_MAX = 12               # mỗi xe đọc thêm biến thể ảnh (CLAHE) tối đa ngần ấy lần
TTA_SKIP_N = 6             # đã cộng từng ấy lần đọc và đạt độ tin cậy dưới đây thì thôi đọc thêm biến thể (tiết kiệm CPU ở cảnh đông xe)
TTA_SKIP_CONF = 0.9
MIN_OCR_CONF = 0.6         # độ tin cậy OCR tối thiểu để được bỏ phiếu
DET_MAX_SIDE = 1600        # px: khung lớn hơn được thu nhỏ 1 lần (tăng nét + phát hiện trên bản thu nhỏ): nhanh hơn nhiều, không mất độ chính xác
HIRES_SIDE = 2500          # px: khung lớn hơn mức này dùng cỡ ảnh suy luận lớn hơn cho xe nhỏ ở xa
MIN_HITS = 3               # xe phải được thấy ít nhất ngần ấy khung mới được tính (lọc phát hiện nhấp nháy)
MAX_SKIP = 4               # tối đa ngần ấy khung bỏ qua mỗi lần khi phát tốc độ thật mà máy không theo kịp
MIN_BODY_W = 140           # px: xe tải có khung rộng hơn mức này mới tìm số sơn trên thùng (chữ sơn cần đủ to)
BODY_EVERY = 5             # khung xử lý: cứ ngần ấy khung đọc số thùng 1 lần cho mỗi xe tải (so le theo ID)
BODY_MAX_CALLS = 8         # mỗi xe tải đọc tối đa ngần ấy lần (RapidOCR tốn khoảng 0,15 giây mỗi lần trên CPU)
MIN_BODY_CONF = 0.8        # độ tin cậy tối thiểu của 1 lần đọc số thùng để được bỏ phiếu
BODY_SOLO_CONF = 0.95      # 1 lần đọc lẻ phải đạt mức này mới được hiển thị; thấp hơn thì cần 2 lần đọc khớp
FLOW_MIN_MOVE = 1.2        # xe phải đi được ít nhất ngần ấy lần chiều cao khung xe mới xét chiều đi (xe đứng yên không kết luận)
FLOW_WRONG_COS = -0.5      # cos góc giữa hướng xe và chiều đúng <= mức này (lệch từ 120 độ) mới tính ngược chiều; xe chuyển làn (lệch 90 độ) không bị tính
FLOW_JUMP = 2.0            # điểm xe nhảy xa hơn ngần ấy lần chiều cao khung giữa 2 khung liền nhau: tracker đã gán ID cũ cho xe khác, tính quãng đường lại từ đầu
FLOW_STREAK = 3            # số lần xét liên tiếp cùng kết luận ngược chiều mới chốt (tránh nhiễu 1 khung)
FLOW_LEARN_N = 12          # chế độ tự học: cần ít nhất ngần ấy xe đã đi đủ xa mới có chiều chủ đạo
FLOW_LEARN_MAX = 60        # học tối đa ngần ấy xe rồi chốt chiều
FLOW_AGREE = 0.6           # độ đồng hướng tối thiểu (0 là 2 chiều cân bằng, 1 là cùng 1 chiều); thấp hơn là đường hai chiều, không kết luận
RED_GRACE_S = 1.0          # giây: đèn phải đỏ ít nhất ngần ấy lâu thì xe cắt vạch dừng mới bị tính vượt đèn đỏ (xe đã vào ngã tư lúc đèn vừa đổi)
MAX_SOURCES = 16           # số nguồn chạy cùng lúc trên web
RETENTION_DAYS = 30        # ảnh biển là dữ liệu cá nhân: tự xoá sau số ngày này


@dataclass
class AnalyzerOptions:
    """Tuỳ chọn cho 1 bộ phân tích giao thông (mỗi nguồn video có bản riêng)."""
    detector: str = 'vn'            # 'vn' (model tinh chỉnh cho giao thông Việt Nam, mặc định) hoặc 'coco' (5 lớp COCO gốc)
    refine: bool = False            # tinh chỉnh loại xe bằng model Open Images (taxi, xe van, xe cứu thương...)
    plates: bool = True             # đọc/chụp biển số
    plate_tta: bool = False         # đọc thêm biến thể ảnh biển (tăng tương phản CLAHE) rồi cộng xác suất; đo trên 26 biển thật không thêm biển nào đúng nên mặc định tắt (tốn thêm OCR)
    body_number: bool = True        # đọc số biển sơn trên thùng xe tải (cần plates bật)
    redlight: bool = False          # bắt xe vượt đèn đỏ (cần vạch dừng và một nguồn tín hiệu đèn)
    light: str = ''                 # vị trí đèn x,y (tỉ lệ 0..1 của khung hình), để nhìn màu đèn
    stop_line: str = ''             # vạch dừng x1,y1,x2,y2 (tỉ lệ 0..1)
    light_schedule: str = ''        # lịch đèn đỏ theo giây của video, vd. '0-35,60-95' (camera không thấy đèn)
    flow: str = 'off'               # chiều đúng của đường để bắt xe đi ngược: off | auto (tự học) | down | up | left | right
    enhance: str = 'auto'           # tăng nét khung hình trước khi nhận dạng: off | auto (tự đo, chỉ sửa khi cần) | on (luôn bật)
    deblur: bool = False            # khử mờ chuyển động bằng NAFNet (kèm kiểm tra an toàn)
    ai_sr: bool = False             # ảnh phụ Real-ESRGAN (có thể vẽ sai chữ, chỉ tham khảo)
    ocr_every: int = 4              # cứ N frame đọc biển 1 lần (phát hiện biển trên cả khung là bước tốn CPU)
    imgsz: int | None = None        # cỡ ảnh suy luận 640 (nhanh) / 960 / 1280 (chính xác nhất, chậm); None thì mặc định của detector
    conf: float | None = None
    fuse_n: int = 8                 # số ảnh biển gần nhất của 1 xe dùng để ghép nhiều khung
    plate_dir: Path | None = None
    extra: dict = field(default_factory=dict)


def ensure_dirs() -> None:
    for d in (WEIGHTS_DIR, SAMPLES_DIR, OUT_DIR, UPLOAD_DIR):
        os.makedirs(d, exist_ok=True)
