"""Băm mật khẩu, giới hạn thử, khóa ký RS256 và phát hành token."""
import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import time
import unicodedata
from collections import defaultdict, deque

import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from sqlalchemy import insert, select

from sso_app import config
from sso_app.db import engine, keys

USERNAME_RE = re.compile(r"^[A-Za-z0-9_.]{3,30}$")


# ---------- mật khẩu ----------
def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return f"scrypt${base64.b64encode(salt).decode()}${base64.b64encode(dk).decode()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, salt_b64, dk_b64 = stored.split("$")
        if scheme != "scrypt":
            return False
        dk = hashlib.scrypt(password.encode(), salt=base64.b64decode(salt_b64), n=2**14, r=8, p=1, dklen=32)
        return hmac.compare_digest(dk, base64.b64decode(dk_b64))
    except (ValueError, TypeError):
        return False


DUMMY_HASH = hash_password("dummy-password-for-timing")   # cân bằng thời gian khi tên không tồn tại


def validate_registration(username: str, password: str, confirm: str) -> str:
    if not USERNAME_RE.match(username):
        return "Tên đăng nhập gồm 3–30 ký tự: chữ không dấu, số, dấu _ hoặc dấu chấm."
    if len(password) < 8:
        return "Mật khẩu cần ít nhất 8 ký tự."
    if len(password) > 128:
        return "Mật khẩu tối đa 128 ký tự."
    if password.lower() == username.lower():
        return "Mật khẩu không được trùng tên đăng nhập."
    if password != confirm:
        return "Hai mật khẩu không giống nhau."
    return ""


def clean_display_name(name: str) -> str:
    name = "".join(c for c in name if unicodedata.category(c)[0] != "C")
    name = " ".join(name.split())
    return name if 1 <= len(name) <= 40 else ""


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def safe_next(target: str) -> str:
    """Chỉ cho phép chuyển hướng tới đường dẫn nội bộ của hub."""
    if target.startswith("/") and not target.startswith("//") and "\\" not in target:
        return target
    return "/"


# ---------- giới hạn số lần thử ----------
_HITS: dict[str, deque] = defaultdict(deque)


def rate_limited(key: str, limit: int, window: int = 300, record: bool = True) -> bool:
    now, q = time.time(), _HITS[key]
    while q and q[0] < now - window:
        q.popleft()
    if len(q) >= limit:
        return True
    if record:
        q.append(now)
    if len(_HITS) > 20000:
        _HITS.clear()
    return False


def clear_hits(key: str) -> None:
    _HITS.pop(key, None)


# ---------- khóa ký RS256 ----------
_KEY = None   # (kid, private_pem, public_jwk)


def _load_or_create_key():
    pem = os.getenv("SSO_PRIVATE_KEY", "").replace("\\n", "\n").strip()
    if pem:
        kid = hashlib.sha256(pem.encode()).hexdigest()[:16]
        return kid, pem
    with engine.begin() as c:
        row = c.execute(select(keys.c.kid, keys.c.private_pem).order_by(keys.c.created_at.desc())).first()
        if row:
            return row.kid, row.private_pem
        private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        pem = private.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                    serialization.NoEncryption()).decode()
        kid = secrets.token_hex(8)
        c.execute(insert(keys).values(kid=kid, private_pem=pem, created_at=int(time.time())))
        return kid, pem


def signing_key():
    global _KEY
    if _KEY is None:
        kid, pem = _load_or_create_key()
        public = serialization.load_pem_private_key(pem.encode(), password=None).public_key()
        jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(public))
        jwk.update({"kid": kid, "use": "sig", "alg": "RS256"})
        _KEY = (kid, pem, jwk)
    return _KEY


def jwks() -> dict:
    return {"keys": [signing_key()[2]]}


def issue_token(issuer: str, user: dict, client_id: str) -> tuple[str, int]:
    kid, pem, _ = signing_key()
    now = int(time.time())
    payload = {
        "iss": issuer, "sub": str(user["id"]), "aud": client_id,
        "name": user["display_name"], "preferred_username": user["username"],
        "iat": now, "exp": now + config.TOKEN_TTL, "jti": secrets.token_hex(8),
    }
    return jwt.encode(payload, pem, algorithm="RS256", headers={"kid": kid}), config.TOKEN_TTL


def new_api_credentials() -> tuple[str, str, str]:
    """(client_id, secret, secret_hash). Khóa dài và ngẫu nhiên nên băm SHA-256 là đủ, không cần scrypt."""
    secret = "sk_" + secrets.token_urlsafe(32)
    return "ak_" + secrets.token_hex(8), secret, token_hash(secret)


def issue_api_token(issuer: str, client: dict, audience: str, scopes: list[str]) -> tuple[str, int]:
    kid, pem, _ = signing_key()
    now = int(time.time())
    payload = {
        "iss": issuer, "sub": "client:" + client["client_id"], "aud": audience, "scope": " ".join(scopes),
        "name": client["name"], "preferred_username": client["client_id"],
        "iat": now, "exp": now + config.API_TOKEN_TTL, "jti": secrets.token_hex(8),
    }
    return jwt.encode(payload, pem, algorithm="RS256", headers={"kid": kid}), config.API_TOKEN_TTL
