"""Chạy toàn bộ kiểm thử: python tests/run_tests.py [-v] [mẫu_tên_file]

Không cần model YOLO hay video mẫu. Test nào thiếu thư viện trong requirements.txt (vd. OpenCV) thì được bỏ qua.
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str]) -> int:
    sys.path.insert(0, str(ROOT))
    verbosity = 2 if '-v' in argv else 1
    names = [a for a in argv if not a.startswith('-')]
    pattern = f"test_{names[0]}*.py" if names else 'test_*.py'
    suite = unittest.defaultTestLoader.discover(str(ROOT / 'tests'), pattern=pattern, top_level_dir=str(ROOT))
    result = unittest.TextTestRunner(verbosity=verbosity).run(suite)
    print(f"Tổng: {result.testsRun} test, {len(result.failures)} sai, {len(result.errors)} lỗi, {len(result.skipped)} bỏ qua, "
          f"{len(result.expectedFailures)} lỗi đã biết chờ sửa, {len(result.unexpectedSuccesses)} lỗi đã biết nay đã hết (bỏ expectedFailure)")
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
