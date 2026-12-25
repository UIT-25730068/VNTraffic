"""
Điểm vào duy nhất của dự án traffic.

  python run.py web                                      # giao diện web http://127.0.0.1:8100
  python run.py analyze --source data/samples/12h.30.9.22.mp4 --save-video
  python run.py analyze --source rtsp://user:pass@ip/stream --detector vn --refine --deblur

Chạy từ thư mục traffic/, trong môi trường Python đã cài requirements.txt.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def add_options(p: argparse.ArgumentParser) -> None:
    p.add_argument('--detector', choices=['coco', 'vn'], default='vn', help="vn: model giao thông Việt Nam (mặc định, phát hiện xe máy tốt hơn nhiều) | coco: 5 lớp COCO")
    p.add_argument('--refine', action='store_true', help="tinh chỉnh loại xe (taxi, xe van, xe cứu thương) bằng Open Images")
    p.add_argument('--no-plates', action='store_true', help="chỉ đếm/phân loại xe, không đọc biển")
    p.add_argument('--enhance', choices=['off', 'auto', 'on'], default='auto',
                   help="tăng nét khung hình trước khi nhận dạng: auto (tự đo, chỉ sửa khi cần) | on | off")
    p.add_argument('--deblur', action='store_true', help="khử mờ chuyển động ảnh biển bằng NAFNet (có kiểm tra an toàn)")
    p.add_argument('--ai-sr', action='store_true', help="thêm ảnh biển Real-ESRGAN (chỉ tham khảo, có thể vẽ sai chữ)")
    p.add_argument('--ocr-every', type=int, default=4)
    p.add_argument('--plate-tta', action='store_true', help="đọc thêm biến thể ảnh biển (CLAHE) rồi cộng xác suất; chậm hơn, đo chưa thấy lợi trên mẫu thử")
    p.add_argument('--no-body-number', action='store_true', help="không đọc số biển sơn trên thùng xe tải")
    p.add_argument('--redlight', action='store_true', help="bắt xe vượt đèn đỏ: cần --stopline và --light hoặc --red-schedule")
    p.add_argument('--light', default='', help="vị trí đèn tín hiệu x,y theo tỉ lệ 0..1 của khung hình (để nhìn màu đèn)")
    p.add_argument('--stopline', default='', help="vạch dừng x1,y1,x2,y2 theo tỉ lệ 0..1 của khung hình")
    p.add_argument('--red-schedule', default='', help="lịch đèn đỏ theo giây của video, vd. 0-35,60-95 (khi camera không thấy đèn)")
    p.add_argument('--flow', choices=['off', 'auto', 'down', 'up', 'left', 'right'], default='off',
                   help="chiều đúng của đường để bắt xe đi ngược: auto (tự học chiều chủ đạo) | down | up | left | right (theo khung hình) | off")
    p.add_argument('--imgsz', type=int, choices=[640, 960, 1280], default=None, help="cỡ ảnh suy luận: 640 nhanh, 1280 chính xác nhất (mặc định tự chọn theo model)")


def options_from(a):
    from vntraffic.config import AnalyzerOptions
    return AnalyzerOptions(detector=a.detector, refine=a.refine, plates=not a.no_plates, enhance=a.enhance,
                           deblur=a.deblur, ai_sr=a.ai_sr, ocr_every=max(1, a.ocr_every), imgsz=a.imgsz,
                           body_number=not a.no_body_number, plate_tta=a.plate_tta, flow=a.flow,
                           redlight=a.redlight, light=a.light, stop_line=a.stopline, light_schedule=a.red_schedule)


def check_redlight(ap, a) -> None:
    """Báo lỗi ngay lúc đọc tham số (trước khi nạp model): vị trí sai, hoặc bật --redlight mà thiếu vạch dừng hoặc nguồn đèn."""
    from vntraffic.signal import parse_line, parse_point, parse_schedule
    try:
        if a.light:
            parse_point(a.light)
        if a.stopline:
            parse_line(a.stopline)
        parse_schedule(a.red_schedule)
    except ValueError as e:
        ap.error(str(e))
    if a.redlight and not (a.stopline and (a.light or a.red_schedule)):
        ap.error("--redlight cần --stopline và (--light hoặc --red-schedule)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    w = sub.add_parser('web', help="chạy giao diện web nhiều luồng")
    w.add_argument('--host', default=os.environ.get('TRAFFIC_HOST', '127.0.0.1'))
    w.add_argument('--port', type=int, default=int(os.environ.get('TRAFFIC_PORT', '8100')))
    w.add_argument('--retention-days', type=float, default=30)
    w.add_argument('--max-upload-mb', type=int, default=2048)
    w.add_argument('--allow-private-urls', action='store_true',
                   help="cho phép link tới địa chỉ nội bộ/LAN (camera RTSP trong mạng). Mặc định: chỉ khi server nghe 127.0.0.1")
    w.add_argument('--allowed-host', action='append', default=[],
                   help="tên máy chủ được phép trong tiêu đề Host (lặp lại được); mặc định cục bộ chỉ 127.0.0.1/localhost")
    w.add_argument('--allow-any-file', action='store_true', help="cho phép mở file video ngoài thư mục data/ (mặc định chặn)")
    a = sub.add_parser('analyze', help="phân tích 1 hoặc nhiều video/nguồn rồi ghi kết quả")
    a.add_argument('--source', nargs='+', required=True)
    a.add_argument('--line', default='auto', help="vạch đếm: auto | none | x1,y1,x2,y2")
    a.add_argument('--save-video', action='store_true')
    a.add_argument('--max-frames', type=int, default=0)
    a.add_argument('--out', default=None)
    add_options(a)
    add_options(w)
    args = ap.parse_args(argv)
    if args.cmd == 'analyze':
        check_redlight(ap, args)
    if args.cmd == 'web':
        from vntraffic.web.app import serve
        return serve(args, options_from(args))
    import glob
    import json

    from vntraffic import config
    from vntraffic.batch import run_one
    from vntraffic.models import ModelHub
    models = ModelHub()
    srcs = [s for pat in args.source for s in (sorted(glob.glob(pat)) or [pat])]
    for s in srcs:
        print(f"== {s}")
        res = run_one(int(s) if s.isdigit() else s, options_from(args), models, args.out or config.OUT_DIR,
                      args.line, args.max_frames, args.save_video)
        if res:
            print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    from vntraffic import db
    db.start()
    raise SystemExit(main())
