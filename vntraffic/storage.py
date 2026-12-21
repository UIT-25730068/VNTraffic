"""Ghi kết quả ra đĩa: CSV từng xe, dọn dữ liệu cũ (ảnh biển số là dữ liệu cá nhân)."""
from __future__ import annotations

import csv
import os
import time
from pathlib import Path

from .tracks import CSV_FIELDS, VehicleTrack


class CsvSink:
    """with CsvSink(path) as sink: sink.write(tracks). Ghi ngay từng dòng, đóng file đúng cả khi lỗi."""

    def __init__(self, path):
        self.path = Path(path)

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, 'w', newline='', encoding='utf-8')
        self._w = csv.DictWriter(self._f, fieldnames=CSV_FIELDS)
        self._w.writeheader()
        return self

    def write(self, tracks: list[VehicleTrack]) -> None:
        self._w.writerows(t.record() for t in tracks)
        self._f.flush()

    def __exit__(self, *exc):
        self._f.close()


def cleanup_old(roots, days: float, keep=()) -> int:
    """Xoá file trong roots cũ hơn `days` ngày (trừ file đang dùng), rồi xoá thư mục rỗng. Trả về số file đã xoá."""
    cutoff, keep, n = time.time() - days * 86400, {os.path.abspath(k) for k in keep}, 0
    for root in map(str, roots):
        if not os.path.isdir(root):
            continue
        for d, _, files in os.walk(root, topdown=False):
            for fn in files:
                fp = os.path.join(d, fn)
                try:
                    if os.path.abspath(fp) not in keep and os.lstat(fp).st_mtime < cutoff:   # lstat: link hỏng không làm dừng
                        os.remove(fp)
                        n += 1
                except OSError:
                    continue                                                                 # file biến mất giữa chừng: bỏ qua
            try:
                if d != root and not os.listdir(d):
                    os.rmdir(d)
            except OSError:
                pass
    return n
