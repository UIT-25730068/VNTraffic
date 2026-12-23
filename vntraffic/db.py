"""Lưu kết quả từng xe vào MySQL (ngoài file CSV). Cấu hình trong .env; thiếu cấu hình thì chỉ ghi CSV.

Ghi bằng luồng nền nên database chậm hoặc mất mạng không làm đứng video. Chỉ bật khi chương trình gọi start()
(run.py, vntraffic.batch), vì vậy chạy test không bao giờ đụng database thật.
"""
from __future__ import annotations

import atexit
import queue
import ssl
import threading
import time

from .envfile import load_env
from .utils import safe_err

TIME_ZONE = '+07:00'       # giờ Việt Nam: created_at (DATETIME) hiện đúng giờ ở mọi công cụ xem database
SCHEMA = """CREATE TABLE IF NOT EXISTS vehicle_events (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  session VARCHAR(190) NOT NULL,
  track_id INT NOT NULL,
  vclass VARCHAR(64),
  plate VARCHAR(32),
  plate_conf FLOAT,
  crossed VARCHAR(16),
  wrong_way BOOLEAN,
  first_seen_s DOUBLE,
  last_seen_s DOUBLE,
  plate_image VARCHAR(500),
  vehicle_image VARCHAR(500),
  UNIQUE KEY uq_session_track (session, track_id),
  KEY ix_created (created_at)
) CHARACTER SET utf8mb4"""
# cột trong bảng -> khoá trong VehicleTrack.record()
FIELDS = {'track_id': 'track_id', 'vclass': 'loai_xe', 'plate': 'bien_so', 'plate_conf': 'bien_so_conf', 'crossed': 'qua_vach',
          'wrong_way': 'nguoc_chieu', 'first_seen_s': 'first_seen_s', 'last_seen_s': 'last_seen_s', 'plate_image': 'anh_bien',
          'vehicle_image': 'anh_xe'}
INSERT = (f"INSERT INTO vehicle_events (session, {', '.join(FIELDS)}) VALUES ({', '.join(['%s'] * (len(FIELDS) + 1))}) "
          f"ON DUPLICATE KEY UPDATE {', '.join(f'{c} = VALUES({c})' for c in FIELDS if c != 'track_id')}")
PURGE = 'DELETE FROM vehicle_events WHERE created_at < NOW() - INTERVAL %s SECOND'

WRITER: 'DbWriter | None' = None


def row_of(session: str, record: dict) -> tuple:
    return (session, *(record.get(k) for k in FIELDS.values()))


def connect(env: dict):
    import pymysql
    ctx = ssl.create_default_context()           # mã hoá đường truyền; máy chủ dùng chứng chỉ tự ký nên không kiểm chứng chỉ
    ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE
    conn = pymysql.connect(host=env['DB_HOST'], port=int(env.get('DB_PORT') or 3306), user=env['DB_USER'],
                           password=env['DB_PASSWORD'], database=env['DB_NAME'], charset='utf8mb4', ssl=ctx,
                           connect_timeout=10, read_timeout=30, write_timeout=30, init_command=f"SET time_zone = '{TIME_ZONE}'")
    with conn.cursor() as cur:
        cur.execute("SHOW SESSION STATUS LIKE 'Ssl_cipher'")
        if not (cur.fetchone() or ('', ''))[1]:
            conn.close()
            raise ConnectionError('máy chủ database không mã hoá kết nối (TLS)')
        cur.execute(SCHEMA)
    return conn


class DbWriter:
    BATCH = 200

    def __init__(self, env: dict, connector=connect, retry_s: float = 5.0):
        self.env, self.connector, self.retry_s = env, connector, retry_s
        self.q: queue.Queue = queue.Queue(maxsize=20000)
        threading.Thread(target=self._run, daemon=True).start()

    def add(self, session: str, records) -> None:
        for record in records:
            try:
                self.q.put_nowait(row_of(session, record))
            except queue.Full:
                print('[WARNING] Hàng đợi database đầy, bỏ 1 dòng (CSV vẫn còn)', flush=True)

    def _run(self) -> None:
        conn = None
        while True:
            batch = [self.q.get()]
            while len(batch) < self.BATCH and not self.q.empty():
                batch.append(self.q.get_nowait())
            while True:                          # giữ lô này tới khi ghi được
                try:
                    conn = conn or self.connector(self.env)
                    with conn.cursor() as cur:
                        cur.executemany(INSERT, batch)
                    conn.commit()
                    break
                except Exception as e:
                    print(f'[WARNING] Ghi database lỗi, thử lại sau {self.retry_s:g}s: {safe_err(e)}', flush=True)
                    conn = None
                    time.sleep(self.retry_s)
            for _ in batch:
                self.q.task_done()

    def flush(self, timeout: float = 15.0) -> bool:
        """Đợi ghi hết hàng đợi (gọi lúc thoát). False nếu hết giờ mà còn dòng chưa ghi."""
        end = time.monotonic() + timeout
        while self.q.unfinished_tasks and time.monotonic() < end:
            time.sleep(0.05)
        return not self.q.unfinished_tasks

    def purge(self, days: float) -> int:
        """Xoá dòng cũ hơn `days` ngày. days <= 0 nghĩa là tắt dọn dẹp."""
        if days <= 0:
            return 0
        conn = self.connector(self.env)          # kết nối riêng: pymysql không dùng chung giữa các luồng
        try:
            with conn.cursor() as cur:
                n = cur.execute(PURGE, (int(days * 86400),))
            conn.commit()
            return n
        finally:
            conn.close()


def _flush_at_exit(writer: DbWriter) -> None:
    if not writer.flush():
        print(f'[WARNING] Còn {writer.q.unfinished_tasks} dòng chưa ghi được vào database (vẫn có trong CSV)', flush=True)


def start() -> 'DbWriter | None':
    global WRITER
    env = load_env()
    missing = [k for k in ('DB_HOST', 'DB_NAME', 'DB_USER', 'DB_PASSWORD') if not env.get(k)]
    if missing:
        print(f"[INFO] Chưa cấu hình database (thiếu {', '.join(missing)} trong .env): chỉ ghi CSV", flush=True)
        return None
    WRITER = DbWriter(env)
    atexit.register(_flush_at_exit, WRITER)
    print(f"[INFO] Ghi kết quả vào database {env['DB_NAME']}", flush=True)
    return WRITER
