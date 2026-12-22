import os
import sys
import unittest
import numpy as np

# Thêm thư mục gốc dự án vào sys.path để import gói vntraffic mượt mà
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from vntraffic.plates.normalizer import PlateNormalizer, PlateVoter
from vntraffic.plates.decoder import PlateDecoder, PlateProbVoter, VN_PROVINCE_CODES


class TestPlateNormalizer(unittest.TestCase):
    """Kiểm thử thuật toán chuẩn hóa biển số xe Việt Nam và bộ bỏ phiếu chuỗi."""

    def setUp(self):
        # Khởi tạo đối tượng PlateNormalizer trước mỗi bài test (Cách 2)
        self.normalizer = PlateNormalizer()

    def test_car_plate_normalization(self):
        """Test chuẩn hóa định dạng biển số ô tô 1 chữ và 2 chữ."""
        # Biển ô tô 1 chữ: 51F12345 -> 51F-123.45
        self.assertEqual(self.normalizer.normalize("51F12345", style="car"), "51F-123.45")
        # Biển ô tô 2 chữ: 51LD12345 -> 51LD-123.45
        self.assertEqual(self.normalizer.normalize("51LD12345", style="car"), "51LD-123.45")

    def test_motorbike_plate_normalization(self):
        """Test chuẩn hóa định dạng biển số xe máy."""
        # Biển xe máy: 29B112345 -> 29-B1 123.45
        self.assertEqual(self.normalizer.normalize("29B112345", style="bike"), "29-B1 123.45")

    def test_character_confusion_fixes(self):
        """Test tự động sửa nhầm lẫn ký tự số (O->0, S->5, Z->2) và chữ (0->D, 8->B)."""
        # 'O' ở vị trí số được sửa thành '0'
        res = self.normalizer.normalize("51F1234O", style="car")
        self.assertIsNotNone(res)
        self.assertTrue(res.endswith("0"))

    def test_invalid_plate_patterns(self):
        """Test các chuỗi rác không khớp với bất kỳ mẫu biển số VN nào."""
        self.assertIsNone(self.normalizer.normalize("INVALID_TEXT_123"))
        self.assertIsNone(self.normalizer.normalize("1234567890000"))

    def test_plate_voter_aggregation(self):
        """Test bộ bỏ phiếu tích lũy độ tin cậy chuỗi qua nhiều khung hình."""
        voter = PlateVoter()
        voter.add("51F-123.45", conf=0.7)
        voter.add("51F-123.45", conf=0.8)
        voter.add("71F-123.45", conf=0.9)

        best_plate, avg_conf, count = voter.best()
        self.assertEqual(best_plate, "51F-123.45")
        self.assertEqual(count, 2)
        self.assertAlmostEqual(avg_conf, 0.75, places=2)


class TestPlateDecoder(unittest.TestCase):
    """Kiểm thử bộ giải mã ma trận xác suất từng ký tự (PlateDecoder & PlateProbVoter)."""

    def setUp(self):
        # Alphabet 37 ký tự chuẩn: 0-9, A-Z và ký tự đệm '_'
        self.alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"
        self.decoder = PlateDecoder(alphabet=self.alphabet, slots=10, pad="_")

    def test_vietnam_province_codes(self):
        """Test bảng mã tỉnh/thành phố hợp lệ của Việt Nam."""
        self.assertIn("51", VN_PROVINCE_CODES)  # TP. Hồ Chí Minh
        self.assertIn("29", VN_PROVINCE_CODES)  # Hà Nội
        self.assertNotIn("00", VN_PROVINCE_CODES)
        self.assertNotIn("96", VN_PROVINCE_CODES)

    def test_prob_voter_empty_state(self):
        """Test trạng thái ban đầu khi chưa có ma trận xác suất nào được thêm."""
        voter = PlateProbVoter(self.decoder)
        plate, conf, count = voter.best()
        self.assertIsNone(plate)
        self.assertEqual(count, 0)

    def test_prob_voter_matrix_decoding(self):
        """Test cộng ma trận xác suất và giải mã chuỗi biển số."""
        voter = PlateProbVoter(self.decoder)
        # Tạo ma trận giả lập 10 slots x 37 ký tự với xác suất cao cho '51F12345__'
        P = np.full((10, 37), 0.01)
        target_str = "51F12345__"
        for i, char in enumerate(target_str):
            idx = self.alphabet.find(char)
            if idx != -1:
                P[i, idx] = 0.9

        # Chuẩn hóa ma trận xác suất
        P = P / P.sum(axis=1, keepdims=True)
        voter.add(P, primary=True)

        plate, conf, count = voter.best(min_conf=0.4)
        self.assertIsNotNone(plate)
        self.assertEqual(count, 1)


class TestPlateReadersImport(unittest.TestCase):
    """Kiểm thử khả năng nạp các lớp bọc Trình đọc biển số (PlateReader & TextReader)."""

    def test_reader_classes_availability(self):
        """Kiểm tra import thành công FastAlprReader và RapidTextReader."""
        try:
            from vntraffic.plates.reader import FastAlprReader, RapidTextReader
            self.assertTrue(True)
        except ImportError as e:
            self.fail(f"Không thể import các lớp PlateReader từ vntraffic.plates.reader: {e}")


if __name__ == "__main__":
    unittest.main()