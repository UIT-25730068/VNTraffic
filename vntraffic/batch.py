"""Chạy phân tích 1 video/nguồn từ dòng lệnh (không cần web). Kết quả: data/out/<tên>/{vehicles.csv, summary.json, plates/, annotated.mp4}."""
from __future__ import annotations

import json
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
from .storage import CsvSink
from .utils import is_live_source, mask_url, slug


def build_analyzer(models: ModelHub, options: AnalyzerOptions, line: CountingLine | None = None) -> TrafficAnalyzer:
    """Lắp 1 bộ phân tích từ kho model (chỉ nạp model mà tuỳ chọn cần)."""
    return TrafficAnalyzer(options, models.detector(options),
                           reader=models.reader() if options.plates else None,
                           body_reader=models.body_reader() if options.plates and options.body_number else None,
                           refiner=models.refiner() if options.refine else None,
                           restorer=models.restorer(options), line=line)


def run_one(source, options: AnalyzerOptions, models: ModelHub, out_root: Path = config.OUT_DIR, line_text: str = 'auto',
            max_frames: int = 0, save_video: bool = False, loop: bool = False) -> dict | None:
    reader = open_source(source, loop)
    if not reader.is_opened():
        print(f"[ERROR] Không mở được {mask_url(source)}")
        return None
    live = is_live_source(source)
    name = 'webcam' if isinstance(source, int) else slug(Path(str(source)).stem)
    out_dir = Path(out_root) / name
    n = 1
    while out_dir.exists():                               # trùng tên: không ghi đè kết quả cũ
        n += 1
        out_dir = Path(out_root) / f"{name}_{n}"
    options.plate_dir = out_dir / 'plates'
    reader.start()
    analyzer, writer, n, proc = None, None, 0, 0.0
    t0 = time.monotonic()
    recs = []
    with CsvSink(out_dir / 'vehicles.csv') as sink:
        while True:
            frame = reader.read()
            if frame is None or (max_frames and n >= max_frames):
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
        reader.stop()
        done = analyzer.finished(everything=True) if analyzer else []
        sink.write(done)
        recs += [x.record() for x in done]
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
    (out_dir).mkdir(parents=True, exist_ok=True)
    (out_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return summary
