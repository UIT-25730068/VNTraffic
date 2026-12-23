# VNTraffic Base Code (MVP)

Bộ mã nguồn nền tảng tinh gọn cho đồ án **VNTraffic**, tập trung vào chức năng cốt lõi: **Phát hiện, Theo dõi và Đếm xe qua vạch ảo**.

## 🚀 Hướng dẫn nhanh

### 1. Cài đặt môi trường


### 2. Chạy thử nghiệm

Chạy `python run.py web` và mở `http://127.0.0.1:8100`.

- Trước khi thêm video, chọn **Chiều đi đúng của đường** theo hướng chuyển động trên ảnh. Chỉ bật kiểm tra ngược chiều đối với đường một chiều hoặc nguồn chỉ nhìn một chiều xe chạy.
- Mỗi nguồn hiển thị số xe đi ngược chiều và đánh dấu xe bằng khung đỏ. Khi có cảnh báo, chọn **Xem ảnh gần nhất** để mở ảnh đã lưu.
- Ảnh là khung hình đã đánh dấu từ chính video đang chạy, lưu một lần cho mỗi ID theo dõi trong `data/out/web/wrong-way/`.

Chạy kiểm thử tính năng bằng `python tests/run_tests.py direction`.

### 3. Cấu hình database và tài khoản

- Lần chạy đầu, `python run.py web` tự tạo file `.env` từ `.env.example`. File `.env` không được đưa lên git.
- Điền `DB_HOST`, `DB_NAME`, `DB_USER`, `DB_PASSWORD` (xin giá trị từ nhóm). Để trống thì chỉ ghi CSV.
- Đăng nhập web: tài khoản `APP_USER` (mặc định `admin`). Nếu `APP_PASSWORD` để trống, chương trình tự sinh, in ra màn hình một lần và ghi vào `.env`. Phiên đăng nhập hết hạn sau 12 giờ.
- Mỗi xe được ghi vào bảng `vehicle_events` (tự tạo), song song với `vehicles.csv`. Kết nối database bắt buộc có TLS.
- Dòng quá 30 ngày (`--retention-days`) tự xoá khi web đang chạy.
