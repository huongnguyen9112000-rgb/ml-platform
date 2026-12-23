"""Dịch vụ SSO độc lập: đăng ký, đăng nhập, token, API key cho bên thứ ba. Không chứa trang giới thiệu."""
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from fastapi import FastAPI, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import delete, func, insert, select, update
from sqlalchemy.exc import IntegrityError

from sso_app import config, oidc, security
from sso_app.db import api_clients, api_usage, cleanup, engine, grants, init_db, sessions, users

BASE = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=BASE / "templates")
templates.env.globals["PORTAL_URL"] = config.PORTAL_URL


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    security.signing_key()      # tạo hoặc nạp khóa ký ngay khi khởi động, không đợi request đầu
    yield


app = FastAPI(title="SSO", description="Đăng nhập tập trung và cổng API cho các dự án học máy.", version="2.0.0",
              lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=800)
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")
app.include_router(oidc.router)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    if request.method in ("POST", "PUT", "DELETE") and not request.url.path.startswith("/sso/token"):
        origin = request.headers.get("origin")
        if origin and origin.split("://", 1)[-1] != request.headers.get("host", ""):
            return JSONResponse({"detail": "Yêu cầu không hợp lệ."}, status_code=403)
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "same-origin")
    response.headers.setdefault("X-Frame-Options", "DENY")
    if request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "public, max-age=86400"
    return response


# ---------- phiên ở SSO ----------
def is_https(request: Request) -> bool:
    return request.headers.get("x-forwarded-proto", request.url.scheme).split(",")[0].strip() == "https"


def start_session(response: Response, request: Request, user_id: int) -> None:
    token = security_token()
    with engine.begin() as c:
        c.execute(insert(sessions).values(token_hash=security.token_hash(token), user_id=user_id,
                                          expires_at=int(time.time()) + config.SESSION_DAYS * 86400))
    response.set_cookie(config.COOKIE, token, max_age=config.SESSION_DAYS * 86400, httponly=True,
                        samesite="lax", secure=is_https(request), path="/")


def security_token() -> str:
    import secrets
    return secrets.token_urlsafe(32)


def end_session(request: Request, response: Response) -> None:
    token = request.cookies.get(config.COOKIE)
    if token:
        with engine.begin() as c:
            c.execute(delete(sessions).where(sessions.c.token_hash == security.token_hash(token)))
    response.delete_cookie(config.COOKIE, path="/")


async def form_of(request: Request) -> dict:
    parsed = parse_qs((await request.body()).decode("utf-8", "replace"), keep_blank_values=True, max_num_fields=40)
    return {k: v[0] for k, v in parsed.items()}


def render(request: Request, name: str, user=None, **ctx):
    ctx.update({"user": user, "error": ctx.get("error", ""), "msg": ctx.get("msg", "")})
    return templates.TemplateResponse(request=request, name=name, context=ctx, headers={"Cache-Control": "no-store"})


def guest_app_url(target: str) -> str | None:
    """Chỉ cho phép bỏ qua đăng nhập tới trang chủ của ứng dụng SSO đã đăng ký."""
    target = security.safe_next(target)
    parsed = urlsplit(target)
    if parsed.path != "/sso/authorize":
        return None
    params = parse_qs(parsed.query)
    client_id = params.get("client_id", [""])[0]
    redirect_uri = params.get("redirect_uri", [""])[0]
    client = oidc.CLIENTS.get(client_id)
    if not client or redirect_uri not in client.get("redirect_uris", []):
        return None
    app_url = client.get("app_url", "").rstrip("/")
    if not app_url.startswith("https://"):
        return None
    return app_url + "/"


def auth_page(request: Request, name: str, **ctx):
    ctx.setdefault("username", "")
    ctx.setdefault("display_name", "")
    ctx.setdefault("next", security.safe_next(request.query_params.get("next", "")))
    ctx.setdefault("guest_available", bool(guest_app_url(ctx["next"])))
    return render(request, name, None, **ctx)


def client_ip(request: Request) -> str:
    return oidc._ip(request)


# ---------- trang ----------
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home(request: Request):
    user = oidc.sso_user(request)
    apps = [{"name": c["name"], "id": c["client_id"], "url": c["app_url"] + "/sso/login?next=/"}
            for c in oidc.CLIENTS.values()]
    return render(request, "home.html", user, apps=apps)


@app.get("/login", response_class=HTMLResponse, include_in_schema=False)
def login_form(request: Request):
    if oidc.sso_user(request):
        return RedirectResponse(security.safe_next(request.query_params.get("next", "")), status_code=303)
    return auth_page(request, "login.html")


@app.post("/login", response_class=HTMLResponse, include_in_schema=False)
async def login_submit(request: Request):
    form = await form_of(request)
    username = form.get("username", "").strip().lower()
    password = form.get("password", "")[:128]
    target = security.safe_next(form.get("next", ""))
    key = f"login:{client_ip(request)}:{username}"
    if security.rate_limited(key, 6, 300, record=False) or security.rate_limited("ip:" + client_ip(request), 40, 300):
        return auth_page(request, "login.html", error="Sai quá nhiều lần. Hãy thử lại sau vài phút.", username=username, next=target)
    with engine.connect() as c:
        row = c.execute(select(users).where(users.c.username == username)).first()
    ok = security.verify_password(password, row.password_hash if row else security.DUMMY_HASH)
    if not row or not ok:
        security.rate_limited(key, 6, 300)
        return auth_page(request, "login.html", error="Tên đăng nhập hoặc mật khẩu không đúng.", username=username, next=target)
    security.clear_hits(key)
    cleanup()
    response = RedirectResponse(target, status_code=303)
    start_session(response, request, row.id)
    return response


@app.get("/guest", include_in_schema=False)
def guest_access(next: str = ""):
    """Mở trang chủ của DA đã đăng ký mà không tạo phiên SSO."""
    target = guest_app_url(next)
    if not target:
        return RedirectResponse("/login", status_code=303)
    return RedirectResponse(target, status_code=303)


@app.get("/register", response_class=HTMLResponse, include_in_schema=False)
def register_form(request: Request):
    if oidc.sso_user(request):
        return RedirectResponse(security.safe_next(request.query_params.get("next", "")), status_code=303)
    return auth_page(request, "register.html")


@app.post("/register", response_class=HTMLResponse, include_in_schema=False)
async def register_submit(request: Request):
    form = await form_of(request)
    username = form.get("username", "").strip()
    display = security.clean_display_name(form.get("display_name", "")) or username
    password, confirm = form.get("password", ""), form.get("confirm", "")
    target = security.safe_next(form.get("next", ""))
    if security.rate_limited("reg:" + client_ip(request), 10, 3600):
        error = "Bạn tạo tài khoản quá nhiều lần. Hãy thử lại sau."
    else:
        error = security.validate_registration(username, password, confirm)
    if not error:
        try:
            with engine.begin() as c:
                uid = c.execute(insert(users).values(
                    username=username.lower(), display_name=display,
                    password_hash=security.hash_password(password), created_at=int(time.time()))).inserted_primary_key[0]
            response = RedirectResponse(target, status_code=303)
            start_session(response, request, uid)
            return response
        except IntegrityError:
            error = "Tên đăng nhập này đã có người dùng."
    return auth_page(request, "register.html", error=error, username=username, display_name=display, next=target)


@app.post("/logout", include_in_schema=False)
def logout(request: Request):
    response = RedirectResponse("/", status_code=303)
    end_session(request, response)
    return response


@app.get("/account", response_class=HTMLResponse, include_in_schema=False)
def account(request: Request, msg: str = ""):
    user = oidc.sso_user(request)
    if not user:
        return RedirectResponse("/login?next=/account", status_code=303)
    with engine.connect() as c:
        rows = c.execute(select(grants.c.client_id, grants.c.last_login).where(grants.c.user_id == user["id"])
                         .order_by(grants.c.last_login.desc())).all()
    used = [{"name": oidc.CLIENTS[r.client_id]["name"], "last_login": time.strftime("%d/%m/%Y %H:%M", time.localtime(r.last_login))}
            for r in rows if r.client_id in oidc.CLIENTS]
    return render(request, "account.html", user, apps=used, msg=msg)


@app.post("/account/name", include_in_schema=False)
async def account_name(request: Request):
    user = oidc.sso_user(request)
    if not user:
        return RedirectResponse("/login?next=/account", status_code=303)
    name = security.clean_display_name((await form_of(request)).get("display_name", ""))
    if not name:
        return RedirectResponse("/account?msg=Tên hiển thị gồm 1–40 ký tự.", status_code=303)
    with engine.begin() as c:
        c.execute(update(users).where(users.c.id == user["id"]).values(display_name=name))
    return RedirectResponse("/account?msg=Đã đổi tên hiển thị. Các ứng dụng cập nhật khi bạn đăng nhập lại.", status_code=303)


@app.post("/account/password", include_in_schema=False)
async def account_password(request: Request):
    user = oidc.sso_user(request)
    if not user:
        return RedirectResponse("/login?next=/account", status_code=303)
    form = await form_of(request)
    with engine.connect() as c:
        row = c.execute(select(users.c.password_hash).where(users.c.id == user["id"])).first()
    if security.rate_limited(f"pw:{user['id']}", 5, 300):
        msg = "Thử quá nhiều lần, hãy đợi vài phút."
    elif not security.verify_password(form.get("current", "")[:128], row.password_hash):
        msg = "Mật khẩu hiện tại không đúng."
    else:
        msg = security.validate_registration(user["username"], form.get("password", ""), form.get("confirm", ""))
    if msg:
        return RedirectResponse("/account?msg=" + msg, status_code=303)
    keep = security.token_hash(request.cookies.get(config.COOKIE, ""))
    with engine.begin() as c:
        c.execute(update(users).where(users.c.id == user["id"]).values(password_hash=security.hash_password(form["password"])))
        c.execute(delete(sessions).where(sessions.c.user_id == user["id"], sessions.c.token_hash != keep))
    return RedirectResponse("/account?msg=Đã đổi mật khẩu.", status_code=303)


# ---------- cổng API: khóa cho bên thứ ba ----------
def _keys_of(user_id: int) -> list[dict]:
    today = time.strftime("%Y-%m-%d", time.gmtime())
    with engine.connect() as c:
        rows = c.execute(select(api_clients).where(api_clients.c.user_id == user_id, api_clients.c.revoked == 0)
                         .order_by(api_clients.c.created_at.desc())).all()
        used = dict(c.execute(select(api_usage.c.client_id, api_usage.c.count).where(api_usage.c.day == today)).all())
    return [{"client_id": r.client_id, "name": r.name, "scopes": r.scopes.split(),
             "created": time.strftime("%d/%m/%Y", time.localtime(r.created_at)),
             "last_used": time.strftime("%d/%m/%Y %H:%M", time.localtime(r.last_used)) if r.last_used else "chưa dùng",
             "today": used.get(r.client_id, 0)} for r in rows]


def _developer_page(request: Request, user: dict, **extra):
    return render(request, "developer.html", user, keys=_keys_of(user["id"]), scopes=list(oidc.SCOPES.values()),
                  limit=config.API_DAILY_TOKENS, max_keys=config.MAX_API_KEYS, ttl=config.API_TOKEN_TTL,
                  sso_url=oidc.issuer(request), **extra)


@app.get("/developer", response_class=HTMLResponse, include_in_schema=False)
def developer(request: Request):
    user = oidc.sso_user(request)
    if not user:
        return RedirectResponse("/login?next=/developer", status_code=303)
    return _developer_page(request, user)


@app.post("/developer/keys", response_class=HTMLResponse, include_in_schema=False)
async def developer_create(request: Request):
    user = oidc.sso_user(request)
    if not user:
        return RedirectResponse("/login?next=/developer", status_code=303)
    form = await form_of(request)
    from urllib.parse import parse_qsl
    chosen = [v for k, v in parse_qsl((await request.body()).decode(), max_num_fields=40) if k == "scope" and v in oidc.SCOPES]
    name = security.clean_display_name(form.get("name", ""))[:60]
    with engine.connect() as c:
        count = c.execute(select(func.count()).select_from(api_clients).where(
            api_clients.c.user_id == user["id"], api_clients.c.revoked == 0)).scalar()
    if not name or not chosen:
        return _developer_page(request, user, error="Cần đặt tên và chọn ít nhất một quyền.")
    if count >= config.MAX_API_KEYS:
        return _developer_page(request, user, error=f"Mỗi tài khoản có tối đa {config.MAX_API_KEYS} API key. Hãy thu hồi key không dùng.")
    client_id, secret, secret_hash = security.new_api_credentials()
    with engine.begin() as c:
        c.execute(insert(api_clients).values(client_id=client_id, user_id=user["id"], name=name, secret_hash=secret_hash,
                                             scopes=" ".join(sorted(set(chosen))), created_at=int(time.time()), revoked=0))
    return _developer_page(request, user, new_key={"client_id": client_id, "secret": secret, "name": name})


@app.post("/developer/revoke", include_in_schema=False)
async def developer_revoke(request: Request):
    user = oidc.sso_user(request)
    if not user:
        return RedirectResponse("/login?next=/developer", status_code=303)
    client_id = (await form_of(request)).get("client_id", "")
    with engine.begin() as c:
        c.execute(update(api_clients).where(api_clients.c.client_id == client_id, api_clients.c.user_id == user["id"])
                  .values(revoked=1))
    return RedirectResponse("/developer", status_code=303)


# ---------- máy ----------
@app.get("/api/me", tags=["SSO"])
def api_me(request: Request):
    user = oidc.sso_user(request)
    return JSONResponse({"user": {"name": user["display_name"], "username": user["username"]} if user else None},
                        headers={"Cache-Control": "no-store"})


@app.get("/health", tags=["SSO"])
def health():
    with engine.connect() as c:
        c.execute(select(1))
    return {"status": "ok", "database": "connected"}
