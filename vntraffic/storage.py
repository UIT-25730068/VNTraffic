"""Ghi kết quả ra đĩa: CSV từng xe, summary.json, dọn dữ liệu cũ (ảnh biển số là dữ liệu cá nhân)."""
from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

# Bộ cột tối thiểu mà lõi hiện tại cung cấp được. Khi tracks.py có CSV_FIELDS (biển số, vi phạm...)
# thì CsvSink tự dùng bộ cột đó.
BASE_FIELDS = ['track_id', 'loai_xe', 'first_seen_s', 'last_seen_s', 'so_khung', 'qua_vach']


def default_fields() -> list[str]:
    """Cột CSV: lấy tracks.CSV_FIELDS nếu lõi đã có, không thì BASE_FIELDS."""
    try:
        from .tracks import CSV_FIELDS  # type: ignore[attr-defined]
        return list(CSV_FIELDS)
    except ImportError:
        return list(BASE_FIELDS)


def track_record(track: Any) -> dict:
    """1 xe thành 1 dòng CSV. Dùng track.record() nếu có, không thì đọc các thuộc tính cơ bản."""
    if isinstance(track, Mapping):
        return dict(track)
    if callable(getattr(track, 'record', None)):
        return track.record()
    vclass = getattr(track, 'vclass', None)
    return {
        'track_id': getattr(track, 'tid', ''),
        'loai_xe': getattr(vclass, 'name_vn', '') if vclass else '',
        'first_seen_s': round(float(getattr(track, 'first_seen', 0.0)), 2),
        'last_seen_s': round(float(getattr(track, 'last_seen', 0.0)), 2),
        'so_khung': len(getattr(track, 'boxes', []) or []),
        'qua_vach': int(bool(getattr(track, 'crossed', False))),
    }


class CsvSink:
    """with CsvSink(path) as sink: sink.write(tracks). Ghi ngay từng dòng, đóng file đúng cả khi lỗi.

    tracks có thể là VehicleTrack (có hoặc chưa có .record()) hoặc dict. Khoá thừa bị bỏ qua, khoá thiếu để trống.
    """

    def __init__(self, path, fields: list[str] | None = None, excel_bom: bool = True):
        self.path = Path(path)
        self.fields = list(fields) if fields else default_fields()
        self.excel_bom = excel_bom          # BOM UTF-8 để Excel hiển thị đúng tiếng Việt
        self.rows = 0
        self._f = None
        self._w = None

    def __enter__(self) -> 'CsvSink':
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, 'w', newline='', encoding='utf-8-sig' if self.excel_bom else 'utf-8')
        self._w = csv.DictWriter(self._f, fieldnames=self.fields, extrasaction='ignore', restval='')
        self._w.writeheader()
        return self

    def write(self, tracks: Iterable[Any] | None) -> int:
        """Ghi các xe đã chốt, trả về số dòng vừa ghi."""
        if self._w is None:
            raise RuntimeError('CsvSink chưa được mở: dùng "with CsvSink(path) as sink"')
        rows = [track_record(t) for t in (tracks or [])]
        self._w.writerows(rows)
        self._f.flush()
        self.rows += len(rows)
        return len(rows)

    def __exit__(self, *exc) -> None:
        if self._f:
            self._f.close()
            self._f = self._w = None


def crossings_text(crossings: Mapping[tuple, int]) -> dict[str, int]:
    """{('Xe máy', 'vào'): 3} thành {'Xe máy (vào)': 3} để ghi JSON được."""
    return {f"{k[0]} ({k[1]})" if isinstance(k, tuple) else str(k): int(v) for k, v in crossings.items()}


def build_summary(records: list[Mapping], crossings: Mapping[tuple, int] | None = None, **meta) -> dict:
    """Tổng hợp 1 lần chạy: meta (nguồn, số frame, fps...) + số xe theo loại + lượt qua vạch."""
    by_class: dict[str, int] = {}
    for r in records:
        name = r.get('loai_xe') or 'Không rõ'
        by_class[name] = by_class.get(name, 0) + 1
    summary = dict(meta)
    summary.update({
        'so_xe_da_thay': len(records),
        'so_xe_qua_vach': sum(1 for r in records if str(r.get('qua_vach', '')) not in ('', '0', 'False')),
        'xe_theo_loai': by_class,
        'qua_vach': crossings_text(crossings or {}),
    })
    return summary


def write_summary(path, summary: Mapping) -> Path:
    """Ghi summary.json (UTF-8, giữ nguyên dấu tiếng Việt). Ghi qua file tạm để không bao giờ để lại file hỏng."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, path)
    return path


def cleanup_old(roots, days: float, keep=()) -> int:
    """Xoá file trong roots cũ hơn `days` ngày (trừ file đang dùng), rồi xoá thư mục rỗng. Trả về số file đã xoá."""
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


def retention_loop(roots, days: float, stop_event, keep_fn=None, interval_s: float = 3600) -> None:
    """Chạy nền: dọn file cũ hơn `days` ngày lúc khởi động và mỗi `interval_s` giây, đến khi stop_event được set.

    keep_fn() trả về danh sách file đang dùng (không được xoá). Luồng này không được phép chết vì 1 lỗi.
    """
    while days > 0:
        try:
            n = cleanup_old(roots, days, keep_fn() if keep_fn else ())
            if n:
                print(f"[INFO] Đã xoá {n} file cũ hơn {days:g} ngày", flush=True)
        except Exception as e:
            print(f"[WARNING] Dọn dữ liệu cũ lỗi: {type(e).__name__}: {str(e)[:160]}", flush=True)
        if stop_event.wait(interval_s):
            return
