from dataclasses import dataclass
from typing import Optional, Dict

@dataclass(frozen=True)
class VehicleClass:
    key: str
    name_vn: str
    group: str
    color: tuple  # BGR

# 4 lớp xe cơ bản của model Việt Nam + 1 xe đạp từ COCO
CAR = VehicleClass("car", "Ô tô con", "car", (0, 255, 0))
MOTORBIKE = VehicleClass("motorbike", "Xe máy", "bike", (255, 165, 0))
BUS = VehicleClass("bus", "Xe khách/Buýt", "heavy", (0, 255, 255))
TRUCK = VehicleClass("truck", "Xe tải", "heavy", (0, 0, 255))
BICYCLE = VehicleClass("bicycle", "Xe đạp", "bike", (255, 255, 0))

VEHICLES = [CAR, MOTORBIKE, BUS, TRUCK, BICYCLE]

class LabelMapper:
    TABLE: Dict[str, VehicleClass] = {}
    
    def map(self, raw_name: str) -> Optional[VehicleClass]:
        return self.TABLE.get(raw_name.lower())

class VnMapper(LabelMapper):
    TABLE = {
        "car": CAR,
        "motorbike": MOTORBIKE,
        "bus": BUS,
        "truck": TRUCK,
    }

class CocoMapper(LabelMapper):
    TABLE = {
        "car": CAR,
        "motorbike": MOTORBIKE,
        "bus": BUS,
        "truck": TRUCK,
        "bicycle": BICYCLE,
    }
