"""
Danh mục loại xe lưu thông ở Việt Nam và bảng ánh xạ nhãn của từng model về danh mục đó.

VehicleClass     : 1 loại xe (tên tiếng Việt, nhóm, màu vẽ, kiểu biển số).
LabelMapper      : lớp cha, đổi tên nhãn thô của model thành VehicleClass.
  CocoMapper     : model COCO gốc (5 lớp xe).
  VnMapper       : model tinh chỉnh cho giao thông Việt Nam (car, motorbike, bus, truck).
  Oiv7Mapper     : model Open Images V7 (thêm taxi, xe van, xe cứu thương, limousine) - dùng để tinh chỉnh.
Muốn thêm loại xe (xe ba gác, xe container...): thêm 1 dòng vào VEHICLES và vào bảng của mapper tương ứng,
hoặc tự gán nhãn rồi fine-tune YOLO (xem README mục "Thêm loại xe").
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VehicleClass:
    key: str
    name: str                 # tên hiển thị (tiếng Việt)
    group: str                # bicycle | two_wheel | car | truck | bus | special
    color: tuple              # BGR, màu khung khi vẽ

    @property
    def plate_style(self) -> str | None:
        """Kiểu biển số dự kiến: 'bike' (xe máy, 2 dòng), 'car' (ô tô), None (xe đạp không có biển)."""
        return {'two_wheel': 'bike', 'bicycle': None}.get(self.group, 'car')


VEHICLES: dict[str, VehicleClass] = {v.key: v for v in (
    VehicleClass('bicycle', 'xe đạp', 'bicycle', (60, 200, 60)),
    VehicleClass('motorbike', 'xe máy', 'two_wheel', (0, 200, 255)),
    VehicleClass('car', 'ô tô con', 'car', (255, 160, 0)),
    VehicleClass('taxi', 'taxi', 'car', (0, 220, 220)),
    VehicleClass('van', 'xe van / tải nhẹ', 'car', (200, 120, 255)),
    VehicleClass('limousine', 'xe limousine', 'car', (255, 120, 180)),
    VehicleClass('truck', 'xe tải', 'truck', (40, 80, 255)),
    VehicleClass('bus', 'xe khách / buýt', 'bus', (255, 255, 0)),
    VehicleClass('ambulance', 'xe cứu thương', 'special', (0, 0, 255)),
)}

# Loại xe được phép "tinh chỉnh" từ loại gốc (model chính nói là car thì chỉ được đổi thành các loại ô tô...)
REFINE_FROM: dict[str, tuple[str, ...]] = {
    'car': ('car', 'taxi', 'van', 'limousine', 'ambulance'),
    'truck': ('truck', 'van', 'ambulance'),
    'bus': ('bus', 'ambulance'),
}


class LabelMapper:
    """Đổi nhãn thô (chữ thường) của model thành VehicleClass. Lớp con chỉ cần khai báo TABLE."""
    TABLE: dict[str, str] = {}

    def map(self, raw_name: str) -> VehicleClass | None:
        key = self.TABLE.get(str(raw_name).lower())
        return VEHICLES[key] if key else None

    def class_ids(self, model_names: dict[int, str]) -> list[int]:
        """Các id lớp của model được giữ lại (bỏ người, đèn giao thông...)."""
        return [i for i, n in model_names.items() if str(n).lower() in self.TABLE]


class CocoMapper(LabelMapper):
    TABLE = {'bicycle': 'bicycle', 'car': 'car', 'motorcycle': 'motorbike', 'bus': 'bus', 'truck': 'truck'}


class VnMapper(LabelMapper):
    TABLE = {'car': 'car', 'motorbike': 'motorbike', 'bus': 'bus', 'truck': 'truck'}


class Oiv7Mapper(LabelMapper):
    TABLE = {'bicycle': 'bicycle', 'car': 'car', 'motorcycle': 'motorbike', 'bus': 'bus', 'truck': 'truck',
             'van': 'van', 'taxi': 'taxi', 'ambulance': 'ambulance', 'limousine': 'limousine'}
