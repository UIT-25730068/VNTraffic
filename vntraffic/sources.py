"""
Đọc frame bất đồng bộ (1 luồng riêng cho mỗi nguồn) để mô hình không phải chờ camera.

FrameReader (ABC, Thread)
  FileReader  - file video: hàng đợi nhiều chỗ, đầy thì chờ (không bỏ sót frame); loop=True thì phát lặp như camera
  LiveReader  - webcam / RTSP / HTTP: hàng đợi 1 chỗ, frame cũ bị thay bằng frame mới (luôn "thời gian thực");
                luồng mạng rớt thì tự kết nối lại không giới hạn (chờ 1, 2, 4... tối đa 10 giây)
open_source(source, loop) chọn đúng lớp theo loại nguồn.
Chống "bom độ phân giải": nguồn lớn hơn 3840x2160 bị từ chối; hàng đợi file tự co lại theo cỡ khung (tối đa khoảng 256 MB).
"""
from __future__ import annotations

import os
import queue
import threading
from abc import ABC

import cv2

from .web.utils import is_live_source, mask_url

os.environ.setdefault('OPENCV_FFMPEG_CAPTURE_OPTIONS', 'rtsp_transport;tcp')   # RTSP qua TCP: ít vỡ hình hơn UDP
MAX_PIXELS = 3840 * 2160
QUEUE_BYTES = 256 << 20


class FrameReader(threading.Thread, ABC):
    QUEUE_SIZE = 1
    live = False

    def __init__(self, source, loop: bool = False):
        super().__init__(daemon=True)
        self.source, self.loop = source, loop
        self.reconnects = 0
        self.cap = cv2.VideoCapture(source)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        self.too_big = self.width * self.height > MAX_PIXELS
        self.fps = self._fps()
        self.q: queue.Queue = queue.Queue(maxsize=self._queue_size())
        self.stopped = threading.Event()

    def _queue_size(self) -> int:
        return self.QUEUE_SIZE

    def _fps(self) -> float:
        return self.cap.get(cv2.CAP_PROP_FPS) or 30.0

    def is_opened(self) -> bool:
        return self.cap.isOpened() and not self.too_big

    def read(self):
        """Frame tiếp theo, hoặc None khi nguồn đã hết / đã dừng."""
        while True:
            try:
                return self.q.get(timeout=0.5)
            except queue.Empty:
                if not self.is_alive() or self.stopped.is_set():
                    return None

    def stop(self) -> None:
        self.stopped.set()
        if self.is_alive():
            self.join(timeout=2.0)
        self.cap.release()


class FileReader(FrameReader):
    def _queue_size(self) -> int:
        frame_bytes = max(self.width * self.height * 3, 1)
        return int(max(2, min(64, QUEUE_BYTES // frame_bytes)))

    def _fps(self) -> float:
        """Header một số file ghi FPS vô lý (600 thay vì 25): đo lại từ mốc thời gian các frame đầu."""
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 0.0
        if 1.0 <= fps <= 120.0 or not self.cap.isOpened() or self.too_big:
            return fps or 30.0
        stamps = []
        for _ in range(15):
            ok, _ = self.cap.read()
            if not ok:
                break
            stamps.append(self.cap.get(cv2.CAP_PROP_POS_MSEC))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        gaps = [b - a for a, b in zip(stamps, stamps[1:]) if b > a]
        measured = 1000.0 / (sum(gaps) / len(gaps)) if gaps else 0.0
        return measured if 1.0 <= measured <= 120.0 else 25.0

    def run(self):
        got = False                                   # vòng phát hiện tại đã đọc được frame nào chưa
        while not self.stopped.is_set():
            ok, frame = self.cap.read()
            if not ok:
                if self.loop and got and self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0):
                    got = False
                    continue
                break                                 # hết video, hoặc file hỏng không đọc được frame nào (không quay vòng rỗng)
            if frame.shape[0] * frame.shape[1] > MAX_PIXELS:      # nguồn đổi độ phân giải giữa chừng
                self.too_big = True
                break
            got = True
            while not self.stopped.is_set():
                try:
                    self.q.put(frame, timeout=0.1)
                    break
                except queue.Full:
                    continue


class LiveReader(FrameReader):
    live = True

    def run(self):
        retries = 0
        network = isinstance(self.source, str) and self.source.startswith(('rtsp', 'rtmp', 'http'))
        try:
            while not self.stopped.is_set():
                ok, frame = self.cap.read()
                if not ok:
                    if not network:
                        break                         # webcam lỗi
                    retries += 1
                    self.reconnects += 1
                    print(f"[WARNING] Mất tín hiệu camera {mask_url(self.source)}, kết nối lại lần {retries}...", flush=True)
                    self.cap.release()
                    if self.stopped.wait(min(2 ** (retries - 1), 10)):
                        break                         # đã dừng trong lúc chờ: không mở thêm kết nối mới
                    self.cap = cv2.VideoCapture(self.source)
                    continue
                retries = 0
                if frame.shape[0] * frame.shape[1] > MAX_PIXELS:
                    self.too_big = True
                    break
                try:
                    self.q.get_nowait()               # bỏ frame cũ chưa xử lý
                except queue.Empty:
                    pass
                self.q.put(frame)
        finally:
            self.cap.release()


def open_source(source, loop: bool = False, live: bool | None = None) -> FrameReader:
    """live=None thì tự đoán theo kiểu nguồn; truyền live khi đã biết (vd. link phân giải bằng yt-dlp)."""
    live = is_live_source(source) if live is None else live
    return (LiveReader if live else FileReader)(source, loop)
