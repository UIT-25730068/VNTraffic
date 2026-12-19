"""Chạy máy chủ web: python -m vntraffic.web [--port 8100]"""
import argparse
import sys

from ..config import AnalyzerOptions, ensure_dirs
from .app import serve

p = argparse.ArgumentParser(description="VNTraffic - máy chủ web đếm xe nhiều luồng")
p.add_argument('--host', default='127.0.0.1')
p.add_argument('--port', type=int, default=8100)
p.add_argument('--max-upload-mb', type=int, default=2048)
p.add_argument('--retention-days', type=float, default=30)
p.add_argument('--allowed-host', action='append', help="tên máy chủ được phép trong tiêu đề Host")
p.add_argument('--allow-private-urls', action='store_true', help="cho mở camera trong mạng LAN")
p.add_argument('--allow-any-file', action='store_true', help="cho mở file ngoài thư mục data/")
ensure_dirs()
sys.exit(serve(p.parse_args(), AnalyzerOptions(detector='coco')))
