import csv
from pathlib import Path
from typing import List
from vntraffic.tracks import VehicleTrack

class CsvSink:
    """Ghi kết quả đếm xe ra file CSV."""
    def __init__(self, path: Path):
        self.path = path
        self.file = None
        self.writer = None

    def __enter__(self):
        self.file = open(self.path, mode="w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        self.writer.writerow(["TrackID", "VehicleClass", "TotalFrames", "Crossed"])
        return self

    def write(self, tracks: List[VehicleTrack]):
        if not self.writer:
            return
        for tr in tracks:
            self.writer.writerow([tr.tid, tr.vclass.name_vn, sum(tr.votes.values()), tr.crossed])
        self.file.flush()

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.file:
            self.file.close()
