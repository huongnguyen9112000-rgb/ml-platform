"""Cấu hình web giới thiệu. Dịch vụ này không có tài khoản và không có cơ sở dữ liệu."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = Path(os.getenv("CONFIG_DIR", str(ROOT / "config")))
SSO_URL = os.getenv("SSO_URL", "").rstrip("/")
STATUS_TTL = int(os.getenv("STATUS_TTL", "60"))
# Nút "Mở ứng dụng" đi qua /sso/login?silent=1: nếu đã đăng nhập ở SSO thì vào thẳng, chưa thì vẫn xem bình thường.
SSO_LINK = os.getenv("SSO_LINK", "1") == "1"


def load_json(name: str):
    return json.loads((CONFIG_DIR / name).read_text(encoding="utf-8"))
