"""Cấu hình dịch vụ SSO, đọc từ biến môi trường và thư mục config/."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = Path(os.getenv("CONFIG_DIR", str(ROOT / "config")))


def load_json(name: str):
    return json.loads((CONFIG_DIR / name).read_text(encoding="utf-8"))


def normalize_db_url(url: str) -> str:
    if url.startswith("postgres://"):
        return url.replace("postgres://", "postgresql+psycopg://", 1)
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+psycopg://", 1)
    return url


DATABASE_URL = normalize_db_url(os.getenv("DATABASE_URL", f"sqlite:///{ROOT / 'data' / 'sso.db'}"))
PUBLIC_URL = os.getenv("PUBLIC_URL", "").rstrip("/")
PORTAL_URL = os.getenv("PORTAL_URL", "").rstrip("/")          # địa chỉ web giới thiệu (tùy chọn)

SESSION_DAYS = int(os.getenv("SESSION_DAYS", "14"))
TOKEN_TTL = int(os.getenv("SSO_TOKEN_TTL", "1800"))           # token người dùng (giây)
CODE_TTL = 60                                                  # mã đổi token sống 60 giây
API_TOKEN_TTL = int(os.getenv("API_TOKEN_TTL", "600"))         # token cho bên thứ 3 (giây)
API_DAILY_TOKENS = int(os.getenv("API_DAILY_TOKENS", "2000"))  # hạn mức số token cấp mỗi ngày cho một API key
MAX_API_KEYS = int(os.getenv("MAX_API_KEYS", "5"))             # số API key tối đa mỗi người dùng
COOKIE = "sso_session"
