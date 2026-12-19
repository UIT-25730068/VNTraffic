"""
LÀM NÉT ẢNH BIỂN SỐ (và cả khung hình). Thiết kế theo kế thừa:

ImageRestorer (ABC)        - restore(img) trả về ảnh BGR mới
  ClassicalEnhancer        - phóng to Lanczos, khử nhiễu NLM, gamma khi tối, CLAHE, unsharp. Chạy CPU vài ms.
  FrameEnhancer            - làm rõ cả khung hình (camera đêm / ngược sáng), luôn bật
    AdaptiveFrameEnhancer  - TỰ ĐO độ nét/độ sáng/tương phản từng khung và chỉ sửa khi cần (gamma, CLAHE, unsharp)
  NAFNetDeblurer           - khử mờ chuyển động bằng NAFNet-GoPro (megvii-research/NAFNet, bản ONNX). Xe chạy nhanh thì mờ vệt.
  RealESRGANRestorer       - siêu phân giải x4 Real-ESRGAN (xinntao/Real-ESRGAN). CÓ THỂ VẼ SAI CHỮ: chỉ để tham khảo.
  GuardedRestorer          - bọc 1 restorer khác, loại bỏ kết quả "ảo" (lệch quá xa ảnh gốc) và trả lại ảnh gốc
FrameFuser (ABC)           - fuse(list ảnh) trả về (ảnh, số ảnh dùng được)
  EccMedianFuser           - căn chỉnh ECC rồi lấy trung vị: nhiễu/nhoè ngẫu nhiên triệt tiêu, chi tiết THẬT hiện rõ hơn
PlateRestorer              - mặt tiền: ghép khung, rồi phóng to, rồi khử mờ (tuỳ chọn), rồi làm nét để người xem

NGUYÊN TẮC: ảnh làm nét CHỈ ĐỂ NGƯỜI XEM. OCR đọc ảnh gốc hoặc ảnh ghép nhiều khung (đã đo: làm nét 1 khung làm OCR tệ hơn).
Biển quá nhỏ (dưới khoảng 25 px) thì không thuật toán nào tạo ra được chữ thật; mô hình học sâu chỉ "đoán".
"""
from __future__ import annotations

import threading
from abc import ABC, abstractmethod

import cv2
import numpy as np

from .. import config
from ..utils import ensure_file


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse < 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


def sharpness(img: np.ndarray) -> float:
    """Phương sai Laplacian của ảnh xám: càng lớn càng nét."""
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


class ImageRestorer(ABC):
    name = 'base'

    @abstractmethod
    def restore(self, img: np.ndarray) -> np.ndarray:
        ...


class ClassicalEnhancer(ImageRestorer):
    name = 'classic'

    def __init__(self, target_w: int = config.PLATE_VIEW_W):
        self.target_w = target_w

    def upscale(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        scale = float(np.clip(self.target_w / max(w, 1), 1.0, 8.0))
        if scale <= 1:
            return img.copy()
        return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_LANCZOS4)

    @staticmethod
    def _gamma_if_dark(img: np.ndarray) -> np.ndarray:
        mean = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
        if mean >= 90:
            return img
        g = max(0.45, mean / 90.0)
        return cv2.LUT(img, (np.linspace(0, 1, 256) ** g * 255).astype(np.uint8))

    @staticmethod
    def _clahe_l(img: np.ndarray, clip: float, tile: int) -> np.ndarray:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def finish(self, up: np.ndarray, orig_w: int | None = None) -> np.ndarray:
        """Khử nhiễu, gamma, CLAHE, unsharp trên ảnh đã phóng to."""
        up = cv2.fastNlMeansDenoisingColored(up, None, 5, 5, 7, 21)
        up = self._clahe_l(self._gamma_if_dark(up), 2.0, 4)
        scale = up.shape[1] / max(orig_w or up.shape[1], 1)
        sigma = max(1.0, scale * 0.6)                 # phóng càng to thì nét càng dày: làm nét bán kính lớn hơn
        return cv2.addWeighted(up, 1.7, cv2.GaussianBlur(up, (0, 0), sigma), -0.7, 0)

    def restore(self, img):
        if img is None or img.size == 0:
            return img
        return self.finish(self.upscale(img), img.shape[1])


class FrameEnhancer(ImageRestorer):
    name = 'frame'

    def restore(self, frame):
        out = ClassicalEnhancer._gamma_if_dark(frame)
        out = ClassicalEnhancer._clahe_l(out, 2.0, 8)
        return cv2.addWeighted(out, 1.4, cv2.GaussianBlur(out, (0, 0), 1.2), -0.4, 0)


class AdaptiveFrameEnhancer(FrameEnhancer):
    """
    Tự tăng độ nét khi quét video. Mỗi khung đo 3 số trên ảnh xám thu về 480 px (để không phụ thuộc độ phân giải):
      độ nét (phương sai Laplacian), độ sáng trung bình, độ tương phản (độ lệch chuẩn).
    Các số được làm mượt theo thời gian (EMA) để hình không nhấp nháy, rồi chỉ áp bước nào thật sự cần:
      tối thì nâng gamma, tương phản thấp thì CLAHE, mờ thì unsharp với cường độ tỉ lệ mức mờ.
    Khung đã nét/sáng đủ thì trả nguyên khung (không tốn thời gian). last_report cho web hiển thị.
    """
    name = 'auto'

    def __init__(self, sharp_ok: float = 60.0, dark_below: float = 80.0, flat_below: float = 20.0, alpha: float = 0.2):
        self.sharp_ok, self.dark_below, self.flat_below, self.alpha = sharp_ok, dark_below, flat_below, alpha
        self.ema: dict[str, float] = {}
        self.last_report: dict = {'applied': []}

    def measure(self, frame: np.ndarray) -> dict[str, float]:
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if g.shape[1] > 480:
            g = cv2.resize(g, (480, max(1, round(g.shape[0] * 480 / g.shape[1]))), interpolation=cv2.INTER_AREA)
        return {'sharp': float(cv2.Laplacian(g, cv2.CV_64F).var()), 'mean': float(g.mean()), 'std': float(g.std())}

    def restore(self, frame):
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:     # khung xám/4 kênh/rỗng: không xử lý
            return frame
        m = self.measure(frame)
        for k, v in m.items():
            self.ema[k] = v if k not in self.ema else (1 - self.alpha) * self.ema[k] + self.alpha * v
        e, applied, out = self.ema, [], frame
        if e['mean'] < self.dark_below:
            out = ClassicalEnhancer._gamma_if_dark(out)
            applied.append('sáng')
        if e['std'] < self.flat_below:
            out = ClassicalEnhancer._clahe_l(out, 2.0, 8)
            applied.append('tương phản')
        if e['sharp'] < self.sharp_ok:
            amount = float(np.clip(0.6 + 1.2 * (1 - e['sharp'] / self.sharp_ok), 0.6, 1.8))     # mờ càng nặng càng mạnh tay
            out = cv2.addWeighted(out, 1 + amount, cv2.GaussianBlur(out, (0, 0), 1.2), -amount, 0)
            applied.append('nét')
        self.last_report = {'do_net': round(e['sharp'], 1), 'do_sang': round(e['mean'], 1), 'tuong_phan': round(e['std'], 1),
                            'applied': applied}
        return out


class NAFNetDeblurer(ImageRestorer):
    """NAFNet-GoPro width64 (ONNX, kích thước vào động). Ảnh vào BGR uint8, ra cùng cỡ."""
    name = 'nafnet'
    MIN_W = 96

    def __init__(self, path=config.NAFNET_WEIGHTS, threads: int = 2):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(ensure_file(path, config.NAFNET_URL, config.NAFNET_SHA256)), opts,
                                            providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name

    def restore(self, img):
        h, w = img.shape[:2]
        if w < self.MIN_W:
            return img
        pad = 16
        x = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
        ph, pw = (-x.shape[0]) % 32, (-x.shape[1]) % 32
        x = cv2.copyMakeBorder(x, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
        x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        y = self.session.run(None, {self.input_name: x.transpose(2, 0, 1)[None]})[0][0]
        y = (np.clip(y.transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)
        return cv2.cvtColor(y, cv2.COLOR_RGB2BGR)[pad:pad + h, pad:pad + w]


class RealESRGANRestorer(ImageRestorer):
    """Real-ESRGAN realesr-general-x4v3 (mạng gọn SRVGGNetCompact). Phóng to x4. Thread-safe."""
    name = 'realesrgan'

    def __init__(self, device=None, path=config.ESRGAN_WEIGHTS, max_side: int = 256):
        import torch
        import torch.nn.functional as F
        from torch import nn
        from .. import detection

        class SRVGGNetCompact(nn.Module):
            def __init__(self, num_feat=64, num_conv=32, upscale=4):
                super().__init__()
                self.upscale = upscale
                body = [nn.Conv2d(3, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
                for _ in range(num_conv):
                    body += [nn.Conv2d(num_feat, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
                body.append(nn.Conv2d(num_feat, 3 * upscale * upscale, 3, 1, 1))
                self.body = nn.ModuleList(body)
                self.up = nn.PixelShuffle(upscale)

            def forward(self, x):
                out = x
                for layer in self.body:
                    out = layer(out)
                return self.up(out) + F.interpolate(x, scale_factor=self.upscale, mode='nearest')

        self._torch = torch
        self.device = device or detection.get_device()
        self.max_side = max_side
        self.net = SRVGGNetCompact()
        state = torch.load(ensure_file(path, config.ESRGAN_URL, config.ESRGAN_SHA256), map_location='cpu', weights_only=True)
        self.net.load_state_dict(state.get('params', state))
        self.net.eval().to(self.device)
        self.lock = threading.Lock()

    def restore(self, img):
        torch = self._torch
        h, w = img.shape[:2]
        if max(h, w) > self.max_side:
            s = self.max_side / max(h, w)
            img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).float().div(255).permute(2, 0, 1)[None]
        with self.lock, torch.no_grad():
            y = self.net(x.to(self.device)).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
        return cv2.cvtColor((y * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)


class GuardedRestorer(ImageRestorer):
    """
    Bọc 1 restorer: nếu kết quả lệch quá xa ảnh vào (PSNR thấp = có vùng rác / sai màu) hoặc "nét" bất thường
    (phương sai Laplacian tăng quá nhiều lần = nhiễu hạt) thì bỏ kết quả, trả ảnh vào. Đếm số lần bị loại.
    Đã đo: NAFNet trên biển rất nhỏ thỉnh thoảng sinh vùng rác (PSNR 4 dB so với ảnh vào) nên bắt buộc có lớp này.
    Khử mờ THẬT sự làm ảnh đổi nhiều (biển mờ 15 px: PSNR so với ảnh vào còn 23 dB nhưng so với ảnh gốc tăng 6 dB), nên ngưỡng
    đặt thấp (16 dB toàn ảnh, 12 dB từng khối) chỉ để loại rác.
    """

    def __init__(self, inner: ImageRestorer, min_psnr: float = 16.0, min_block_psnr: float = 12.0,
                 max_sharp_ratio: float = 6.0):
        self.inner, self.min_psnr, self.min_block_psnr, self.max_sharp_ratio = inner, min_psnr, min_block_psnr, max_sharp_ratio
        self.name = f"guarded-{inner.name}"
        self.accepted = self.rejected = 0

    @staticmethod
    def _worst_block(out: np.ndarray, img: np.ndarray, rows: int = 2, cols: int = 4) -> float:
        """PSNR của khối tệ nhất (lưới rows x cols): bắt trường hợp 1 góc ảnh bị sinh rác trong khi tổng thể vẫn ổn."""
        h, w = img.shape[:2]
        return min(psnr(out[i * h // rows:(i + 1) * h // rows, j * w // cols:(j + 1) * w // cols],
                        img[i * h // rows:(i + 1) * h // rows, j * w // cols:(j + 1) * w // cols])
                   for i in range(rows) for j in range(cols))

    def restore(self, img):
        try:
            out = self.inner.restore(img)
        except Exception:
            self.rejected += 1
            return img
        ok = (out is not None and out.shape == img.shape and np.isfinite(out).all()
              and psnr(out, img) >= self.min_psnr and self._worst_block(out, img) >= self.min_block_psnr
              and sharpness(out) <= self.max_sharp_ratio * max(sharpness(img), 1.0))
        if ok:
            self.accepted += 1
            return out
        self.rejected += 1
        return img


class FrameFuser(ABC):
    @abstractmethod
    def fuse(self, crops: list[np.ndarray]) -> tuple[np.ndarray | None, int]:
        ...


class EccMedianFuser(FrameFuser):
    """
    Ghép nhiều ảnh cắt của CÙNG một biển (các frame khác nhau): phóng đến khoảng target_w px, căn chỉnh affine bằng ECC theo ảnh nét nhất,
    trung vị từng điểm ảnh. Ảnh căn không được (độ tương quan thấp) bị loại. Trả về (ảnh BGR đã phóng to, số ảnh dùng).
    """

    def __init__(self, target_w: int = 192, max_scale: int = 4, min_cc: float = 0.6):
        self.target_w, self.max_scale, self.min_cc = target_w, max_scale, min_cc   # phóng đến ~target_w px: biển lớn không phải phóng thêm (nhanh hơn nhiều)

    def fuse(self, crops):
        if not crops:
            return None, 0
        ref_idx = int(np.argmax([sharpness(c) for c in crops]))
        h, w = crops[ref_idx].shape[:2]
        scale = int(np.clip(round(self.target_w / max(w, 1)), 1, self.max_scale))
        H, W = h * scale, w * scale
        ups = [cv2.resize(c, (W, H), interpolation=cv2.INTER_CUBIC) for c in crops]
        ref_g = cv2.GaussianBlur(cv2.cvtColor(ups[ref_idx], cv2.COLOR_BGR2GRAY), (0, 0), 1.0).astype(np.float32)
        stack = [ups[ref_idx].astype(np.float32)]
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4)
        for i, u in enumerate(ups):
            if i == ref_idx:
                continue
            g = cv2.GaussianBlur(cv2.cvtColor(u, cv2.COLOR_BGR2GRAY), (0, 0), 1.0).astype(np.float32)
            warp = np.eye(2, 3, dtype=np.float32)
            try:
                cc, warp = cv2.findTransformECC(ref_g, g, warp, cv2.MOTION_AFFINE, crit, None, 5)
            except cv2.error:
                continue
            if cc < self.min_cc:
                continue
            stack.append(cv2.warpAffine(u, warp, (W, H), flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP,
                                        borderMode=cv2.BORDER_REPLICATE).astype(np.float32))
        return np.median(np.stack(stack), axis=0).astype(np.uint8), len(stack)


class PlateRestorer:
    """
    Mặt tiền cho phần biển số:
      fuse(crops) thành (ảnh ghép, n)         - dùng để OCR và để hiển thị
      view(img)  thành ảnh cho người xem       - phóng to, khử mờ chuyển động (nếu bật, có bảo vệ), làm nét
      ai_view(img) thành ảnh Real-ESRGAN hoặc None (nếu bật) - chỉ tham khảo
    """

    def __init__(self, enhancer: ClassicalEnhancer | None = None, fuser: FrameFuser | None = None,
                 deblurrer: ImageRestorer | None = None, sr: ImageRestorer | None = None):
        self.enhancer = enhancer or ClassicalEnhancer()
        self.fuser = fuser or EccMedianFuser()
        self.deblurrer, self.sr = deblurrer, sr

    def fuse(self, crops):
        return self.fuser.fuse(crops)

    def view(self, img):
        x = self.enhancer.upscale(img)
        if self.deblurrer is not None:
            x = self.deblurrer.restore(x)
        return self.enhancer.finish(x, img.shape[1])

    def ai_view(self, img):
        return self.sr.restore(img) if self.sr is not None else None
