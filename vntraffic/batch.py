"""
Phân tích video/nguồn từ dòng lệnh (không cần web).

run_one   : 1 nguồn. Kết quả: data/out/<tên>/{vehicles.csv, summary.json, plates/, annotated.mp4}.
run_batch : nhiều file video. Một video lỗi không dừng cả đợt; bảng tổng hợp ghi vào data/out/batch_summary.csv sau mỗi video.

  python -m vntraffic.batch data/samples                          # mọi video trong thư mục
  python -m vntraffic.batch "clips/*.mp4" a.mov --detector coco --no-plates
"""
from __future__ import annotations

import argparse
import dataclasses
import glob
import sys
import time
from collections import Counter
from pathlib import Path

import cv2

from . import config
from .analyzer import TrafficAnalyzer
from .config import AnalyzerOptions
from .geometry import CountingLine
from .models import ModelHub
from .sources import open_source
from .storage import CsvSink, write_summary
from .utils import VIDEO_EXTS, is_live_source, mask_url, safe_err, slug

BATCH_FIELDS = ['video', 'trang_thai', 'so_frame', 'fps_xu_ly', 'so_xe_da_thay', 'so_xe_qua_vach', 'so_bien_doc_duoc', 'loi']


def build_analyzer(models: ModelHub, options: AnalyzerOptions, line: CountingLine | None = None) -> TrafficAnalyzer:
    """Lắp 1 bộ phân tích từ kho model (chỉ nạp model mà tuỳ chọn cần)."""
    return TrafficAnalyzer(options, models.detector(options),
                           reader=models.reader() if options.plates else None,
                           body_reader=models.body_reader() if options.plates and options.body_number else None,
                           refiner=models.refiner() if options.refine else None,
                           restorer=models.restorer(options), line=line)


def unique_path(path: Path) -> Path:
    """path nếu chưa có, không thì thêm _2, _3... trước đuôi file: không ghi đè kết quả cũ."""
    candidate, n = path, 1
    while candidate.exists():
        n += 1
        candidate = path.with_name(f"{path.stem}_{n}{path.suffix}")
    return candidate


def run_one(source, options: AnalyzerOptions, models: ModelHub, out_root: Path = config.OUT_DIR, line_text: str = 'auto',
            max_frames: int = 0, save_video: bool = False, loop: bool = False) -> dict | None:
    reader = open_source(source, loop)
    if not reader.is_opened():
        reader.stop()
        print(f"[ERROR] Không mở được {mask_url(source)}")
        return None
    live = is_live_source(source)
    name = 'webcam' if isinstance(source, int) else slug(Path(str(source)).stem)
    out_dir = unique_path(Path(out_root) / name)
    options.plate_dir = out_dir / 'plates'
    analyzer, writer, n, proc = None, None, 0, 0.0
    recs = []
    try:
        reader.start()
        t0 = time.monotonic()
        with CsvSink(out_dir / 'vehicles.csv') as sink:
            while not (max_frames and n >= max_frames):
                frame = reader.read()
                if frame is None:
                    break
                n += 1
                t = (time.monotonic() - t0) if live else n / reader.fps
                if analyzer is None:
                    h, w = frame.shape[:2]
                    analyzer = build_analyzer(models, options, CountingLine.parse(line_text, w, h))
                s = time.perf_counter()
                with models.infer_lock:
                    views = analyzer.process(frame, t)
                proc += time.perf_counter() - s
                fin = analyzer.finished()
                recs += [x.record() for x in fin]
                sink.write(fin)
                if save_video:
                    analyzer.draw(frame, views)
                    if writer is None:
                        writer = cv2.VideoWriter(str(out_dir / 'annotated.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), reader.fps,
                                                 (frame.shape[1], frame.shape[0]))
                    writer.write(frame)
            done = analyzer.finished(everything=True) if analyzer else []
            sink.write(done)
            recs += [x.record() for x in done]
    finally:                                              # lỗi giữa chừng: không để lại luồng đọc và file video đang mở
        reader.stop()
        if writer:
            writer.release()
    summary = {'nguon': mask_url(source), 'so_frame': n, 'fps_xu_ly': round(n / proc, 2) if proc else 0,
               'so_xe_da_thay': len(recs), 'thong_ke': dict(analyzer.stats) if analyzer else {},
               'qua_vach': {f"{k[0]} ({k[1]})": v for k, v in (analyzer.crossings.items() if analyzer else [])},
               'xe_theo_loai': dict(Counter(r['loai_xe'] for r in recs)),
               'so_bien_doc_duoc': sum(1 for r in recs if r['bien_so']),
               'so_bien_thung_doc_duoc': sum(1 for r in recs if r['bien_thung']),
               'nguoc_chieu': dict(analyzer.wrong_ways) if analyzer else {},
               'vuot_den_do': dict(analyzer.red_runs) if analyzer else {}}
    write_summary(out_dir / 'summary.json', summary)
    return summary


def find_videos(inputs) -> list[Path]:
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


def run_batch(videos: list[Path], options: AnalyzerOptions, models: ModelHub, out_root: Path = config.OUT_DIR, **kwargs) -> list[dict]:
    """Chạy lần lượt từng video (kwargs chuyển cho run_one), trả về các dòng của bảng tổng hợp."""
    rows = []
    with CsvSink(unique_path(Path(out_root) / 'batch_summary.csv'), BATCH_FIELDS) as sink:
        for i, video in enumerate(videos, 1):
            print(f"[{i}/{len(videos)}] {video}", flush=True)
            row = {'video': str(video), 'trang_thai': 'loi'}
            try:
                summary = run_one(str(video), dataclasses.replace(options), models, out_root, **kwargs)
                if summary is None:
                    row['loi'] = 'Không mở được video'
                elif not summary['so_frame']:
                    row['loi'] = 'Video không có khung hình nào đọc được'
                else:
                    row.update({k: summary[k] for k in BATCH_FIELDS if k in summary}, trang_thai='ok',
                               so_xe_qua_vach=sum(summary['qua_vach'].values()))
            except Exception as e:
                row['loi'] = safe_err(e)
            if row['trang_thai'] == 'ok':
                print(f"    {row['so_frame']} khung, {row['so_xe_da_thay']} xe, {row['so_xe_qua_vach']} xe qua vạch", flush=True)
            else:
                print(f"    [ERROR] {row['loi']}", flush=True)
            sink.write_rows([row])
            rows.append(row)
    print(f"Xong {sum(r['trang_thai'] == 'ok' for r in rows)}/{len(rows)} video. Tổng hợp: {sink.path}", flush=True)
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog='python -m vntraffic.batch', description="Phân tích hàng loạt file video")
    p.add_argument('inputs', nargs='+', help="file video, thư mục hoặc mẫu glob")
    p.add_argument('--detector', choices=['vn', 'coco'], default='vn')
    p.add_argument('--no-plates', action='store_true', help="chỉ đếm/phân loại xe, không đọc biển")
    p.add_argument('--line', default='auto', help="vạch đếm: auto | none | x1,y1,x2,y2")
    p.add_argument('--max-frames', type=int, default=0, help="chỉ xử lý N khung đầu (0: cả video)")
    p.add_argument('--save-video', action='store_true')
    p.add_argument('--out', type=Path, default=config.OUT_DIR)
    a = p.parse_args(argv)
    try:
        CountingLine.parse(a.line, 1, 1)
    except ValueError:
        p.error("--line phải là auto, none hoặc x1,y1,x2,y2")
    videos = find_videos(a.inputs)
    if not videos:
        print("[ERROR] Không tìm thấy video nào", file=sys.stderr)
        return 2
    rows = run_batch(videos, AnalyzerOptions(detector=a.detector, plates=not a.no_plates), ModelHub(), a.out,
                     line_text=a.line, max_frames=a.max_frames, save_video=a.save_video)
    return 0 if all(r['trang_thai'] == 'ok' for r in rows) else 1


if __name__ == '__main__':
    from . import db
    db.start()
    raise SystemExit(main())
