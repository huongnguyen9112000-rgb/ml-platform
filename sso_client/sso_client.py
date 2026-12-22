"""sso_client.py: gắn đăng nhập tập trung (dịch vụ SSO) vào một dịch vụ FastAPI, trong MỘT file.

Cài thêm vào requirements.txt của dự án:  PyJWT[crypto]   (chỉ vậy thôi)

Biến môi trường của dự án:
    SSO_URL            địa chỉ dịch vụ SSO, ví dụ https://ml-sso.onrender.com   (không có dấu / cuối; HUB_URL vẫn được chấp nhận)
    SSO_CLIENT_ID      da1 | da2 | da3 | da4
    SSO_CLIENT_SECRET  chuỗi bí mật, trùng với biến SSO_SECRET_<ID> đặt ở dịch vụ SSO
    SSO_PROTECT_API    đặt 1 để đóng các API mô hình: chỉ nhận phiên đăng nhập hợp lệ hoặc Bearer token có scope (xem protect_api)

Hai chế độ:
  1) Không truyền on_login (dịch vụ mới, ví dụ da3): token RS256 của SSO được lưu trong cookie httponly.
     request.state.sso_user có dữ liệu khi token còn hạn. Đăng xuất ở SSO có hiệu lực sau tối đa SSO_TOKEN_TTL.
  Chịu lỗi: khóa công khai (JWKS) được nhớ tới 7 ngày. SSO ngừng chạy thì token đã cấp vẫn kiểm được tới khi hết hạn,
  người dùng đang dùng không bị đá ra. Chỉ việc đăng nhập mới cần SSO.

  2) Truyền on_login (dự án đã có bảng người dùng và phiên riêng, ví dụ da1, da2, da4): sau khi SSO xác nhận,
     hook ánh xạ tài khoản SSO sang tài khoản cục bộ rồi cấp phiên sẵn có của dự án. Phần còn lại của dự án
     (danh sách yêu thích, vườn cây, ...) chạy nguyên như cũ.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable, Optional

import jwt
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, RedirectResponse, Response

TX_COOKIE = "sso_tx"
COOKIE_DAYS = 14   # cookie sống lâu hơn token: token hết hạn thì xin lại âm thầm, không bắt đăng nhập lại


class _Jwks:
    """Bộ nhớ đệm JWKS có chịu lỗi (stale-if-error). Không gọi SSO ở mỗi request."""
    REFRESH = 3600        # làm mới định kỳ (giây)
    MIN_GAP = 30          # tối thiểu giữa hai lần thử khi gặp kid lạ hoặc khi SSO đang lỗi
    MAX_STALE = 7 * 86400  # tối đa dùng khóa cũ khi không liên lạc được SSO

    def __init__(self, url: str):
        self.url, self.keys, self.ok_at, self.try_at = url, {}, 0.0, 0.0
        self.lock = threading.Lock()

    def _fetch(self) -> None:
        self.try_at = time.time()
        with urllib.request.urlopen(self.url, timeout=5) as r:
            data = json.load(r)
        keys = {k["kid"]: jwt.PyJWK(k).key for k in data.get("keys", []) if k.get("kid")}
        if keys:
            self.keys, self.ok_at = keys, time.time()

    def key_for(self, token: str):
        kid = jwt.get_unverified_header(token).get("kid")
        now = time.time()
        with self.lock:
            need = (not self.keys or now - self.ok_at > self.REFRESH or kid not in self.keys)
            if need and now - self.try_at >= (0 if not self.keys else self.MIN_GAP):
                try:
                    self._fetch()
                except (urllib.error.URLError, ValueError, OSError, jwt.PyJWTError):
                    pass          # giữ khóa cũ
            if self.keys and now - self.ok_at > self.MAX_STALE:
                self.keys = {}
            return self.keys.get(kid)


class SSOClient:
    def __init__(self, hub_url: str | None = None, client_id: str | None = None, client_secret: str | None = None,
                 public_url: str | None = None, cookie: str = "hub_sso",
                 on_login: Optional[Callable[[Request, dict, Response], Response]] = None,
                 on_logout: Optional[Callable[[Request, Response], Response]] = None):
        self.hub_url = (hub_url or os.getenv("SSO_URL") or os.getenv("HUB_URL", "")).rstrip("/")
        self.client_id = client_id or os.getenv("SSO_CLIENT_ID", "")
        self.client_secret = client_secret or os.getenv("SSO_CLIENT_SECRET", "")
        self.public_url = (public_url or os.getenv("PUBLIC_URL", "")).rstrip("/")
        self.cookie = cookie
        self.on_login, self.on_logout = on_login, on_logout
        self._jwks = _Jwks(self.hub_url + "/.well-known/jwks.json") if self.hub_url else None

    @property
    def enabled(self) -> bool:
        return bool(self.hub_url and self.client_id and self.client_secret)

    # ---------- tiện ích ----------
    def base(self, request: Request) -> str:
        if self.public_url:
            return self.public_url
        proto = request.headers.get("x-forwarded-proto", request.url.scheme).split(",")[0].strip()
        return f"{proto}://{request.headers.get('host', request.url.netloc)}"

    @staticmethod
    def _https(request: Request) -> bool:
        return request.headers.get("x-forwarded-proto", request.url.scheme).split(",")[0].strip() == "https"

    @staticmethod
    def safe_next(target: str) -> str:
        return target if target.startswith("/") and not target.startswith("//") and "\\" not in target else "/"

    def verify(self, token: str | None) -> dict | None:
        """Kiểm chữ ký RS256 bằng JWKS của SSO, kiểm iss, aud, exp. Trả về claims hoặc None."""
        if not token or not self._jwks:
            return None
        try:
            key = self._jwks.key_for(token)
            if key is None:
                return None
            return jwt.decode(token, key, algorithms=["RS256"], audience=self.client_id,
                              issuer=self.hub_url, options={"require": ["exp", "iat", "sub", "aud", "iss"]})
        except (jwt.PyJWTError, OSError, ValueError):
            return None

    @staticmethod
    def identity(claims: dict) -> dict:
        return {"sub": claims["sub"], "name": claims.get("name") or claims.get("preferred_username", ""),
                "username": claims.get("preferred_username", ""), "exp": claims["exp"]}

    def user(self, request: Request) -> dict | None:
        """Người dùng từ cookie token (chế độ 1). Chế độ 2 dùng phiên cục bộ của dự án."""
        return getattr(request.state, "sso_user", None)

    def require_user(self, request: Request) -> dict:
        user = self.user(request)
        if not user:
            raise HTTPException(status_code=401, detail={"code": "unauthorized", "login_url": "/sso/login"})
        return user

    # ---------- cổng API: đóng các API mô hình ----------
    def api_principal(self, request: Request, scope: str) -> dict | None:
        """Bên thứ ba gọi bằng 'Authorization: Bearer <token>' lấy từ SSO (client_credentials).
        Token phải đúng dự án (aud) và có scope. Trả về {"client": ..., "scope": ...} hoặc None."""
        header = request.headers.get("authorization", "")
        if not header.lower().startswith("bearer "):
            return None
        claims = self.verify(header[7:].strip())
        if not claims or scope not in str(claims.get("scope", "")).split():
            return None
        return {"client": claims["sub"], "scope": scope, "name": claims.get("name", "")}

    def protect_api(self, app: FastAPI, patterns: list[str], scope: str,
                    session_ok: Optional[Callable[[Request], bool]] = None) -> "SSOClient":
        """Đóng các đường dẫn khớp patterns (regex). Cho qua khi: có Bearer token đúng scope, hoặc session_ok(request) đúng
        (người dùng đã đăng nhập vào chính ứng dụng web). Tắt mặc định, bật bằng SSO_PROTECT_API=1 để triển khai từng bước."""
        if os.getenv("SSO_PROTECT_API", "") != "1" or not self.enabled:
            return self
        rules = [re.compile(p) for p in patterns]
        client = self

        @app.middleware("http")
        async def api_guard(request: Request, call_next):
            if request.method != "OPTIONS" and any(r.search(request.url.path) for r in rules):
                principal = client.api_principal(request, scope)
                if principal:
                    request.state.api_client = principal
                elif not (session_ok and session_ok(request)):
                    return JSONResponse(
                        {"detail": "API này cần đăng nhập hoặc token. Lấy API key tại " + client.hub_url + "/developer",
                         "code": "unauthorized", "login_url": "/sso/login"},
                        status_code=401, headers={"WWW-Authenticate": "Bearer"})
            return await call_next(request)

        return self

    # ---------- gắn vào ứng dụng ----------
    def install(self, app: FastAPI) -> "SSOClient":
        client = self

        @app.middleware("http")
        async def sso_middleware(request: Request, call_next):
            request.state.sso_user = None
            token = request.cookies.get(client.cookie) if client.enabled else None
            if token:
                claims = client.verify(token)
                if claims:
                    request.state.sso_user = client.identity(claims)
                elif (request.method == "GET" and "text/html" in request.headers.get("accept", "")
                      and not request.url.path.startswith(("/sso", "/static"))):
                    # token hết hạn: xin token mới. Nếu SSO còn phiên thì quay lại ngay, người dùng không thấy gì.
                    target = request.url.path + (("?" + request.url.query) if request.url.query else "")
                    return RedirectResponse("/sso/login?" + urllib.parse.urlencode({"next": target, "silent": 1}),
                                            status_code=303)
            return await call_next(request)

        @app.get("/sso/login", include_in_schema=False)
        def sso_login(request: Request, next: str = "/", silent: int = 0):
            if not client.enabled:
                return PlainTextResponse("Chưa cấu hình SSO_URL, SSO_CLIENT_ID, SSO_CLIENT_SECRET.", status_code=503)
            state, verifier = secrets.token_urlsafe(24), secrets.token_urlsafe(48)
            challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
            query = urllib.parse.urlencode({
                "client_id": client.client_id, "redirect_uri": client.base(request) + "/sso/callback",
                "state": state, "code_challenge": challenge, "code_challenge_method": "S256",
                **({"prompt": "none"} if silent else {})})
            response = RedirectResponse(f"{client.hub_url}/sso/authorize?{query}", status_code=303)
            tx = base64.urlsafe_b64encode(json.dumps({"s": state, "v": verifier, "n": client.safe_next(next)}).encode()).decode()
            response.set_cookie(TX_COOKIE, tx, max_age=600, httponly=True, samesite="lax",
                                secure=client._https(request), path="/sso")
            return response

        @app.get("/sso/callback", include_in_schema=False)
        def sso_callback(request: Request, code: str = "", state: str = "", error: str = ""):
            try:
                tx = json.loads(base64.urlsafe_b64decode(request.cookies.get(TX_COOKIE, "")))
            except ValueError:
                tx = {}
            if not state or not secrets.compare_digest(state, str(tx.get("s", ""))):
                return PlainTextResponse("Phiên đăng nhập không hợp lệ hoặc đã hết hạn. Hãy thử lại.", status_code=400)
            if error == "login_required":      # xin token âm thầm nhưng SSO không còn phiên: coi như đã đăng xuất
                response = RedirectResponse(client.safe_next(str(tx.get("n", "/"))), status_code=303)
                response.delete_cookie(client.cookie, path="/")
                response.delete_cookie(TX_COOKIE, path="/sso")
                return response
            if error or not code:
                return PlainTextResponse("Phiên đăng nhập không hợp lệ hoặc đã hết hạn. Hãy thử lại.", status_code=400)
            body = urllib.parse.urlencode({
                "grant_type": "authorization_code", "code": code, "client_id": client.client_id,
                "client_secret": client.client_secret, "redirect_uri": client.base(request) + "/sso/callback",
                "code_verifier": tx.get("v", "")}).encode()
            try:
                with urllib.request.urlopen(urllib.request.Request(client.hub_url + "/sso/token", data=body), timeout=20) as r:
                    payload = json.load(r)
            except (urllib.error.URLError, ValueError, OSError):
                return PlainTextResponse("Không liên lạc được với dịch vụ SSO. Bạn vẫn dùng được tài khoản riêng của ứng dụng. Hãy thử lại SSO sau ít phút.", status_code=502)
            claims = client.verify(payload.get("access_token"))
            if not claims:
                return PlainTextResponse("Token từ SSO không hợp lệ.", status_code=502)
            response: Response = RedirectResponse(client.safe_next(str(tx.get("n", "/"))), status_code=303)
            if client.on_login:
                response = client.on_login(request, client.identity(claims), response)
            else:
                response.set_cookie(client.cookie, payload["access_token"], max_age=COOKIE_DAYS * 86400,
                                    httponly=True, samesite="lax", secure=client._https(request), path="/")
            response.delete_cookie(TX_COOKIE, path="/sso")
            return response

        @app.get("/sso/logout", include_in_schema=False)
        def sso_logout(request: Request):
            """Xóa phiên cục bộ rồi gọi SSO để đăng xuất toàn hệ thống."""
            back = client.base(request) + "/"
            response: Response = RedirectResponse(
                f"{client.hub_url}/sso/logout?" + urllib.parse.urlencode({"client_id": client.client_id, "redirect_uri": back}),
                status_code=303) if client.enabled else RedirectResponse("/", status_code=303)
            response.delete_cookie(client.cookie, path="/")
            if client.on_logout:
                response = client.on_logout(request, response)
            return response

        @app.get("/sso/me", include_in_schema=False)
        def sso_me(request: Request):
            return JSONResponse({"enabled": client.enabled, "user": client.user(request)}, headers={"Cache-Control": "no-store"})

        return self
