"""Lớp cơ sở dữ liệu của hub: SQLAlchemy Core, chạy cả SQLite (dev) và PostgreSQL (Neon/Supabase)."""
import time

from sqlalchemy import (Column, Integer, MetaData, PrimaryKeyConstraint, String, Table, Text,
                        create_engine, delete)

from sso_app.config import DATABASE_URL

md = MetaData()

users = Table(
    "users", md,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("username", String(40), nullable=False, unique=True),   # luôn chữ thường
    Column("display_name", String(60), nullable=False),
    Column("password_hash", String(300), nullable=False),
    Column("created_at", Integer, nullable=False),
)
sessions = Table(
    "sessions", md,
    Column("token_hash", String(64), primary_key=True),
    Column("user_id", Integer, nullable=False, index=True),
    Column("expires_at", Integer, nullable=False),
)
auth_codes = Table(
    "auth_codes", md,
    Column("code_hash", String(64), primary_key=True),
    Column("user_id", Integer, nullable=False),
    Column("client_id", String(64), nullable=False),
    Column("redirect_uri", Text, nullable=False),
    Column("challenge", String(128)),
    Column("expires_at", Integer, nullable=False),
    Column("used", Integer, nullable=False, default=0),
)
grants = Table(
    "grants", md,
    Column("user_id", Integer, nullable=False),
    Column("client_id", String(64), nullable=False),
    Column("last_login", Integer, nullable=False),
    PrimaryKeyConstraint("user_id", "client_id"),
)
keys = Table(
    "keys", md,
    Column("kid", String(32), primary_key=True),
    Column("private_pem", Text, nullable=False),
    Column("created_at", Integer, nullable=False),
)

api_clients = Table(
    "api_clients", md,
    Column("client_id", String(40), primary_key=True),
    Column("user_id", Integer, nullable=False, index=True),
    Column("name", String(60), nullable=False),
    Column("secret_hash", String(64), nullable=False),
    Column("scopes", Text, nullable=False),          # các scope cách nhau bằng dấu cách
    Column("created_at", Integer, nullable=False),
    Column("last_used", Integer),
    Column("revoked", Integer, nullable=False, default=0),
)
api_usage = Table(
    "api_usage", md,
    Column("client_id", String(40), nullable=False),
    Column("day", String(10), nullable=False),       # YYYY-MM-DD (UTC)
    Column("count", Integer, nullable=False, default=0),
    PrimaryKeyConstraint("client_id", "day"),
)

_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=_args, pool_pre_ping=True, pool_recycle=300,
                       **({} if DATABASE_URL.startswith("sqlite") else {"pool_size": 3, "max_overflow": 1}))


def init_db() -> None:
    md.create_all(engine)


def cleanup() -> None:
    """Xóa phiên và mã hết hạn. Gọi thưa (mỗi lần đăng nhập) để không tốn truy vấn nền."""
    now = int(time.time())
    with engine.begin() as c:
        c.execute(delete(sessions).where(sessions.c.expires_at < now))
        c.execute(delete(auth_codes).where(auth_codes.c.expires_at < now))
