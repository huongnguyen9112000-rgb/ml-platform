"""Máy chủ định danh và cổng API.

1) Người dùng đăng nhập vào ứng dụng: authorization code + PKCE, token RS256 (aud = tên dự án).
2) Bên thứ ba gọi API mô hình: client_credentials bằng API key, token có scope và aud = dự án, tuổi thọ ngắn, có hạn mức.
Dịch vụ nhận token kiểm chữ ký bằng JWKS, không cần gọi lại SSO ở mỗi request.
"""
import base64
import datetime
import hashlib
import hmac
import os
import secrets
import time
from urllib.parse import urlencode

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse
from sqlalchemy import insert, select, update
from sqlalchemy.exc import IntegrityError

from sso_app import config, security
from sso_app.db import api_clients, api_usage, auth_codes, engine, grants, sessions, users

router = APIRouter()
CLIENTS = {c["client_id"]: c for c in config.load_json("clients.json")}
SCOPES = {s["scope"]: s for s in config.load_json("scopes.json")}


def issuer(request: Request) -> str:
    if config.PUBLIC_URL:
        return config.PUBLIC_URL
    proto = request.headers.get("x-forwarded-proto", request.url.scheme).split(",")[0].strip()
    return f"{proto}://{request.headers.get('host', request.url.netloc)}"


def client_secret_for(client_id: str) -> str:
    if client_id not in CLIENTS:
        return ""
    return os.getenv("SSO_SECRET_" + client_id.upper().replace("-", "_"), "")


def need_client(client_id: str, redirect_uri: str) -> dict:
    client = CLIENTS.get(client_id)
    if not client or redirect_uri not in client["redirect_uris"]:
        # Không chuyển hướng về địa chỉ chưa đăng ký: chặn open redirect.
        raise HTTPException(status_code=400, detail="client_id hoặc redirect_uri chưa được đăng ký.")
    return client


def sso_user(request: Request):
    """Người dùng đang đăng nhập ở SSO (cookie phiên) hoặc None."""
    token = request.cookies.get(config.COOKIE)
    if not token:
        return None
    with engine.connect() as c:
        row = c.execute(
            select(users.c.id, users.c.username, users.c.display_name)
            .select_from(sessions.join(users, users.c.id == sessions.c.user_id))
            .where(sessions.c.token_hash == security.token_hash(token), sessions.c.expires_at > int(time.time()))
        ).first()
    return dict(row._mapping) if row else None


@router.get("/.well-known/jwks.json")
def jwks():
    return JSONResponse(security.jwks(), headers={"Cache-Control": "public, max-age=3600"})


@router.get("/.well-known/openid-configuration")
def discovery(request: Request):
    base = issuer(request)
    return JSONResponse({
        "issuer": base, "authorization_endpoint": f"{base}/sso/authorize", "token_endpoint": f"{base}/sso/token",
        "jwks_uri": f"{base}/.well-known/jwks.json", "end_session_endpoint": f"{base}/sso/logout",
        "response_types_supported": ["code"], "grant_types_supported": ["authorization_code", "client_credentials"],
        "id_token_signing_alg_values_supported": ["RS256"], "code_challenge_methods_supported": ["S256"],
        "scopes_supported": list(SCOPES),
    }, headers={"Cache-Control": "public, max-age=3600"})


@router.get("/sso/authorize")
def authorize(request: Request, client_id: str = "", redirect_uri: str = "", state: str = "",
              code_challenge: str = "", code_challenge_method: str = "S256", prompt: str = ""):
    need_client(client_id, redirect_uri)
    if code_challenge and code_challenge_method != "S256":
        raise HTTPException(status_code=400, detail="Chỉ hỗ trợ PKCE S256.")
    user = sso_user(request)
    sep = "&" if "?" in redirect_uri else "?"
    if not user and prompt == "none":
        # xin token âm thầm: chưa đăng nhập ở SSO thì báo lại dịch vụ, không hiện trang đăng nhập
        return RedirectResponse(redirect_uri + sep + urlencode({"error": "login_required", "state": state}), status_code=303)
    if not user:
        return RedirectResponse("/login?" + urlencode({"next": request.url.path + "?" + request.url.query}), status_code=303)
    code = secrets.token_urlsafe(32)
    now = int(time.time())
    with engine.begin() as c:
        c.execute(insert(auth_codes).values(
            code_hash=security.token_hash(code), user_id=user["id"], client_id=client_id, redirect_uri=redirect_uri,
            challenge=code_challenge or None, expires_at=now + config.CODE_TTL, used=0))
        updated = c.execute(update(grants).where(grants.c.user_id == user["id"], grants.c.client_id == client_id)
                            .values(last_login=now)).rowcount
        if not updated:
            c.execute(insert(grants).values(user_id=user["id"], client_id=client_id, last_login=now))
    return RedirectResponse(redirect_uri + sep + urlencode({"code": code, "state": state}), status_code=303)


def _error(code: str, status: int = 400):
    return JSONResponse({"error": code}, status_code=status, headers={"Cache-Control": "no-store"})


@router.post("/sso/token")
def token(request: Request, grant_type: str = Form(""), code: str = Form(""), client_id: str = Form(""),
          client_secret: str = Form(""), redirect_uri: str = Form(""), code_verifier: str = Form(""),
          scope: str = Form(""), audience: str = Form("")):
    if grant_type == "client_credentials":
        return _client_credentials(request, client_id, client_secret, scope, audience)
    if grant_type != "authorization_code":
        return _error("unsupported_grant_type")
    if security.rate_limited("token:" + client_id, 120, 60):
        return _error("rate_limited", 429)
    expected = client_secret_for(client_id)
    if not expected or not hmac.compare_digest(expected, client_secret):
        return _error("invalid_client", 401)
    now = int(time.time())
    h = security.token_hash(code)
    with engine.begin() as c:
        # đánh dấu đã dùng bằng một câu lệnh nguyên tử: mã chỉ đổi được một lần
        claimed = c.execute(update(auth_codes).where(
            auth_codes.c.code_hash == h, auth_codes.c.used == 0, auth_codes.c.expires_at > now,
            auth_codes.c.client_id == client_id, auth_codes.c.redirect_uri == redirect_uri).values(used=1)).rowcount
        row = c.execute(select(auth_codes.c.user_id, auth_codes.c.challenge).where(auth_codes.c.code_hash == h)).first()
        if not claimed or not row:
            return _error("invalid_grant")
        if row.challenge:
            digest = base64.urlsafe_b64encode(hashlib.sha256(code_verifier.encode()).digest()).rstrip(b"=").decode()
            if not hmac.compare_digest(digest, row.challenge):
                return _error("invalid_grant")
        user = c.execute(select(users.c.id, users.c.username, users.c.display_name).where(users.c.id == row.user_id)).first()
    if not user:
        return _error("invalid_grant")
    access, ttl = security.issue_token(issuer(request), dict(user._mapping), client_id)
    return JSONResponse({"access_token": access, "token_type": "Bearer", "expires_in": ttl},
                        headers={"Cache-Control": "no-store"})


def _client_credentials(request: Request, client_id: str, client_secret: str, scope: str, audience: str):
    """Cổng API: đổi API key lấy token ngắn hạn có scope, trừ vào hạn mức ngày."""
    if security.rate_limited("cc:" + client_id, 60, 60) or security.rate_limited("cc-ip:" + _ip(request), 300, 60):
        return _error("rate_limited", 429)
    with engine.connect() as c:
        row = c.execute(select(api_clients).where(api_clients.c.client_id == client_id)).first()
    given = security.token_hash(client_secret)
    if not row or row.revoked or not hmac.compare_digest(row.secret_hash, given):
        return _error("invalid_client", 401)
    owned = row.scopes.split()
    wanted = scope.split() or owned
    if not wanted or any(s not in owned or s not in SCOPES for s in wanted):
        return _error("invalid_scope")
    audiences = {SCOPES[s]["audience"] for s in wanted}
    if audience:
        audiences &= {audience}
    if len(audiences) != 1:
        return _error("invalid_scope")        # một token chỉ dùng cho đúng một dự án
    today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    if not _spend_quota(client_id, today):
        return JSONResponse({"error": "quota_exceeded", "daily_limit": config.API_DAILY_TOKENS}, status_code=429,
                            headers={"Cache-Control": "no-store", "Retry-After": "3600"})
    with engine.begin() as c:
        c.execute(update(api_clients).where(api_clients.c.client_id == client_id).values(last_used=int(time.time())))
    access, ttl = security.issue_api_token(issuer(request), {"client_id": row.client_id, "name": row.name},
                                           audiences.pop(), sorted(wanted))
    return JSONResponse({"access_token": access, "token_type": "Bearer", "expires_in": ttl, "scope": " ".join(sorted(wanted))},
                        headers={"Cache-Control": "no-store"})


def _spend_quota(client_id: str, day: str) -> bool:
    """Tăng bộ đếm ngày nếu còn hạn mức. Câu UPDATE có điều kiện nên không vượt hạn mức khi gọi đồng thời."""
    for _ in range(2):
        with engine.begin() as c:
            changed = c.execute(update(api_usage).where(
                api_usage.c.client_id == client_id, api_usage.c.day == day,
                api_usage.c.count < config.API_DAILY_TOKENS).values(count=api_usage.c.count + 1)).rowcount
            if changed:
                return True
            exists = c.execute(select(api_usage.c.count).where(api_usage.c.client_id == client_id,
                                                               api_usage.c.day == day)).first()
            if exists:
                return False                    # có dòng nhưng đã hết hạn mức
            try:
                c.execute(insert(api_usage).values(client_id=client_id, day=day, count=1))
                return True
            except IntegrityError:               # hai yêu cầu cùng tạo dòng đầu tiên: thử lại bằng UPDATE
                continue
    return False


def _ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    return fwd.split(",")[-1].strip() if fwd else (request.client.host if request.client else "?")


@router.get("/sso/logout")
def sso_logout(request: Request, client_id: str = "", redirect_uri: str = ""):
    """Đăng xuất toàn hệ thống: xóa phiên ở SSO rồi quay về dự án (nếu địa chỉ đã đăng ký)."""
    from sso_app.main import end_session
    client = CLIENTS.get(client_id)
    target = redirect_uri if client and redirect_uri in client["redirect_uris"] + client.get("logout_uris", []) else "/"
    response = RedirectResponse(target, status_code=303)
    end_session(request, response)
    return response
