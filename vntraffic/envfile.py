"""Cấu hình cục bộ trong file .env (KEY=value). Lần chạy đầu tự tạo .env từ .env.example. Biến môi trường thật được ưu tiên."""
from __future__ import annotations

import os
import shutil

from . import config

ENV_FILE = config.BASE_DIR / '.env'
EXAMPLE_FILE = config.BASE_DIR / '.env.example'


def load_env(path=ENV_FILE, example=EXAMPLE_FILE) -> dict[str, str]:
    if not path.exists() and example.exists():
        shutil.copyfile(example, path)
        os.chmod(path, 0o600)
        print(f"[INFO] Đã tạo {path.name} từ {example.name}", flush=True)
    values: dict[str, str] = {}
    if path.is_file():
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            key, sep, val = line.strip().partition('=')
            if sep and not key.startswith('#'):
                values[key.strip()] = val.strip().strip('"\'')
    return {**values, **{k: v for k, v in os.environ.items() if k in values or k.startswith(('DB_', 'APP_'))}}


def set_env(key: str, value: str, path=ENV_FILE) -> None:
    """Ghi 1 khoá vào .env, giữ nguyên các dòng khác."""
    lines = path.read_text(encoding='utf-8-sig').splitlines() if path.is_file() else []
    lines = [line for line in lines if line.partition('=')[0].strip() != key] + [f'{key}={value}']
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    os.chmod(path, 0o600)
