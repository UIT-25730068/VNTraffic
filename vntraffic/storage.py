"""Ghi kết quả ra đĩa: CSV từng xe, summary.json, dọn dữ liệu cũ (ảnh biển số là dữ liệu cá nhân)."""
from __future__ import annotations

import csv
import json
import os
import secrets
import time
from pathlib import Path

from . import db
from .tracks import CSV_FIELDS, VehicleTrack


class CsvSink:
    """with CsvSink(path) as sink: sink.write(tracks). Ghi ngay từng dòng, đóng file đúng cả khi lỗi.
    fields: tên cột (mặc định là các cột của VehicleTrack.record()). write_rows nhận thẳng dict: khoá thừa bị bỏ, khoá thiếu để trống."""

    def __init__(self, path, fields: list[str] | None = None):
        self.path = Path(path)
        self.fields = fields or CSV_FIELDS
        self.session = f'{self.path.parent.name}-{secrets.token_hex(4)}'[-190:]     # khoá của lượt chạy trong database

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, 'w', newline='', encoding='utf-8-sig')     # có BOM: Excel hiện đúng tiếng Việt
        self._w = csv.DictWriter(self._f, fieldnames=self.fields, extrasaction='ignore')
        self._w.writeheader()
        return self

    def write(self, tracks: list[VehicleTrack]) -> None:
        records = [t.record() for t in tracks]
        self.write_rows(records)
        if db.WRITER:
            db.WRITER.add(self.session, records)

    def write_rows(self, rows) -> None:
        self._w.writerows(rows)
        self._f.flush()

    def __exit__(self, *exc):
        self._f.close()


def write_summary(path, summary: dict) -> None:
    """Ghi JSON giữ nguyên dấu tiếng Việt, qua file tạm nên dừng giữa chừng cũng không để lại file hỏng."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def cleanup_old(roots, days: float, keep=()) -> int:
    """Xoá file trong roots cũ hơn `days` ngày (trừ file đang dùng), rồi xoá thư mục rỗng. Trả về số file đã xoá.
    days <= 0 nghĩa là tắt dọn dẹp (không phải xoá tất cả)."""
    if days <= 0:
        return 0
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
