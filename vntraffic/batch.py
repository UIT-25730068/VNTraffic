"""Phân tích hàng loạt file video từ dòng lệnh, không mở cửa sổ hiển thị.

    python -m vntraffic.batch data/samples                  # mọi video trong thư mục
    python -m vntraffic.batch "clips/*.mp4" a.mov --save-video

Kết quả trong data/out/: mỗi video một thư mục <tên>/{vehicles.csv, summary.json[, annotated.mp4]}
và một file batch_summary.csv cho cả đợt. Không ghi đè kết quả cũ: trùng tên thì thêm _2, _3...
"""
from __future__ import annotations

import argparse
import glob
import sys
import time
from pathlib import Path
from typing import Callable, Iterable

import cv2

from . import config
from .analyzer import TrafficAnalyzer
from .geometry import CountingLine
from .sources import open_source
from .storage import CsvSink, build_summary, track_record, write_summary
from .web.utils import VIDEO_EXTS, slug, strip_accents

BATCH_FIELDS = ['video', 'trang_thai', 'so_frame', 'thoi_luong_s', 'fps_xu_ly', 'so_xe_da_thay', 'so_xe_qua_vach',
                'thu_muc', 'loi']


def find_videos(inputs: Iterable[str]) -> list[Path]:
    """File, thư mục (không đệ quy) hoặc mẫu glob thành danh sách file, bỏ trùng. Đường dẫn sai vẫn giữ để báo lỗi."""
    found: dict[Path, Path] = {}
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            paths = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in VIDEO_EXTS)
        elif p.exists():                                  # kiểm tra trước glob: tên file thật có thể chứa [ ]
            paths = [p]
        else:
            paths = [Path(m) for m in sorted(glob.glob(item)) if Path(m).is_file()] or [p]
        for f in paths:
            found.setdefault(f.resolve(), f)
    return list(found.values())


def unique_path(path: Path) -> Path:
    """path nếu chưa tồn tại, không thì thêm _2, _3... trước đuôi file."""
    candidate, n = path, 1
    while candidate.exists():
        n += 1
        candidate = path.with_name(f"{path.stem}_{n}{path.suffix}")
    return candidate


def draw(frame, analyzer: TrafficAnalyzer, views) -> None:
    analyzer.line.draw(frame)
    for v in views:
        x1, y1, x2, y2 = map(int, v.box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), v.color, 3 if v.is_crossing else 2)
        cv2.putText(frame, f"{strip_accents(v.vclass_name)} #{v.tid}", (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, v.color, 1, cv2.LINE_AA)


def open_writer(path: Path, fps: float, frame):
    h, w = frame.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError("Không tạo được annotated.mp4")
    return writer


def run_one(video: Path, detector, out_root: Path, line_frac: float = 0.6, max_frames: int = 0,
            save_video: bool = False) -> tuple[dict, Path]:
    """Phân tích 1 video, trả về (summary, thư mục kết quả). detector phải mới cho mỗi video vì nó giữ trạng thái theo dõi."""
    reader = open_source(str(video))
    writer = None
    try:
        if not reader.is_opened():
            raise ValueError("Độ phân giải lớn hơn 3840x2160" if reader.too_big else "Không mở được video")
        reader.start()
        frame = reader.read()
        if frame is None:
            raise ValueError("Video không có khung hình nào đọc được")

        out_dir = unique_path(Path(out_root) / slug(video.stem))
        out_dir.mkdir(parents=True)
        h, w = frame.shape[:2]
        analyzer = TrafficAnalyzer(detector, CountingLine.auto(w, h, line_frac))
        crossed: set[int] = set()
        frames, started = 0, time.perf_counter()
        while frame is not None:
            frames += 1
            views = analyzer.process(frame, frames / reader.fps)
            crossed.update(v.tid for v in views if v.is_crossing)
            if save_video:
                writer = writer or open_writer(out_dir / 'annotated.mp4', reader.fps, frame)
                draw(frame, analyzer, views)
                writer.write(frame)
            if max_frames and frames >= max_frames:
                break
            frame = reader.read()
        elapsed = time.perf_counter() - started
        if reader.too_big:
            raise ValueError("Video đổi sang độ phân giải lớn hơn 3840x2160 giữa chừng")

        records = []
        for tr in analyzer.tracks.tracks.values():
            tr.crossed = tr.tid in crossed
            if tr.crossed or len(tr.boxes) >= config.MIN_HITS:      # bỏ vết thoáng qua, trừ khi đã tính vào lượt qua vạch
                records.append(track_record(tr))
        with CsvSink(out_dir / 'vehicles.csv') as sink:
            sink.write(records)
        summary = build_summary(records, analyzer.crossings, nguon=video.name, so_frame=frames,
                                fps_video=round(reader.fps, 2), thoi_luong_s=round(frames / reader.fps, 2),
                                fps_xu_ly=round(frames / max(elapsed, 1e-9), 2))
        write_summary(out_dir / 'summary.json', summary)
        return summary, out_dir
    finally:
        reader.stop()
        if writer is not None:
            writer.release()


def run_batch(videos: list[Path], make_detector: Callable[[], object], out_root: Path, **options) -> list[dict]:
    """Chạy lần lượt từng video. Một video lỗi không dừng cả đợt. Bảng tổng hợp được ghi ngay sau mỗi video."""
    out_root = Path(out_root)
    rows = []
    with CsvSink(unique_path(out_root / 'batch_summary.csv'), BATCH_FIELDS) as sink:
        for i, video in enumerate(videos, 1):
            print(f"[{i}/{len(videos)}] {video}", flush=True)
            try:
                summary, out_dir = run_one(video, make_detector(), out_root, **options)
                row = {**summary, 'video': str(video), 'trang_thai': 'ok', 'thu_muc': out_dir.name}
                print(f"    {row['so_frame']} khung, {row['so_xe_da_thay']} xe, {row['so_xe_qua_vach']} xe qua vạch"
                      f" -> {out_dir}", flush=True)
            except Exception as e:
                row = {'video': str(video), 'trang_thai': 'loi', 'loi': str(e) or type(e).__name__}
                print(f"    [LỖI] {row['loi']}", flush=True)
            sink.write([row])
            rows.append(row)
    print(f"Xong {sum(r['trang_thai'] == 'ok' for r in rows)}/{len(rows)} video. Tổng hợp: {sink.path}", flush=True)
    return rows


def _fraction(text: str) -> float:
    value = float(text)
    if not 0 < value < 1:
        raise argparse.ArgumentTypeError("phải lớn hơn 0 và nhỏ hơn 1")
    return value


def _non_negative(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("không được âm")
    return value


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog='python -m vntraffic.batch', description="VNTraffic - đếm xe hàng loạt video")
    p.add_argument('inputs', nargs='+', help="file video, thư mục hoặc mẫu glob")
    p.add_argument('--model', choices=['coco', 'vn'], default='coco')
    p.add_argument('--conf', type=_fraction, default=0.25, help="ngưỡng tin cậy")
    p.add_argument('--out', type=Path, default=config.OUT_DIR, help="thư mục kết quả")
    p.add_argument('--line-frac', type=_fraction, default=0.6, help="vị trí vạch đếm theo chiều cao khung hình")
    p.add_argument('--max-frames', type=_non_negative, default=0, help="chỉ xử lý N khung đầu (0: cả video)")
    p.add_argument('--save-video', action='store_true', help="lưu thêm annotated.mp4")
    args = p.parse_args(argv)

    videos = find_videos(args.inputs)
    if not videos:
        print("[LỖI] Không tìm thấy video nào", file=sys.stderr)
        return 2
    from .models import ModelHub                          # nạp torch sau khi tham số đã hợp lệ
    hub, options = ModelHub(), config.AnalyzerOptions(detector=args.model, conf=args.conf)
    rows = run_batch(videos, lambda: hub.detector(options), args.out, line_frac=args.line_frac,
                     max_frames=args.max_frames, save_video=args.save_video)
    return 0 if all(r['trang_thai'] == 'ok' for r in rows) else 1


if __name__ == '__main__':
    raise SystemExit(main())
