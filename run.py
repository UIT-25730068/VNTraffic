import argparse
import cv2
from pathlib import Path
from vntraffic.config import ensure_dirs, OUT_DIR
from vntraffic.detection import VnDetector, CocoDetector
from vntraffic.geometry import CountingLine
from vntraffic.analyzer import TrafficAnalyzer
from vntraffic.storage import CsvSink

def main():
    parser = argparse.ArgumentParser(description="VNTraffic Base Code - Vehicle Counting MVP")
    parser.add_argument("--source", type=str, default="data/samples/demo.mp4", help="Đường dẫn file video")
    parser.add_argument("--model", type=str, choices=["vn", "coco"], default="coco", help="Loại detector (coco hoặc vn)")
    args = parser.parse_args()

    ensure_dirs()

    if args.model == "vn":
        detector = VnDetector()
    else:
        detector = CocoDetector()

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        print(f"[!] Không thể mở video: {args.source}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    line = CountingLine.auto(width=width, height=height, frac=0.6)
    analyzer = TrafficAnalyzer(detector=detector, line=line)

    csv_path = OUT_DIR / "vehicles_summary.csv"

    print(f"[*] Đang chạy phân tích video: {args.source} (Cỡ ảnh: {width}x{height}, FPS: {fps:.1f})")

    with CsvSink(csv_path) as sink:
        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            t = frame_idx / fps

            views = analyzer.process(frame, t=t)
            analyzer.draw(frame, views)

            cv2.imshow("VNTraffic Base Code", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        expired_tracks = analyzer._tracks.expire(frame_idx, everything=True)
        sink.write(expired_tracks)

    cap.release()
    cv2.destroyAllWindows()

    print("
[+] KẾT QUẢ ĐẾM XE:")
    for (vclass, direction), count in analyzer.crossings.items():
        print(f" - {vclass} (Chiều {direction}): {count} lượt")
    print(f"[+] Báo cáo đã lưu tại: {csv_path}")

if __name__ == "__main__":
    main()
