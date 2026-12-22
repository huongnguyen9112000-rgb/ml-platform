"""Kiểm thử đầu-cuối bằng máy chủ thật: dịch vụ SSO + web giới thiệu + dịch vụ mẫu chế độ token (da3) và hook (da4)."""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

ROOT = Path(__file__).resolve().parent.parent
PORTAL = "http://127.0.0.1:18100"
HUB = "http://127.0.0.1:18000"
DA3 = "http://127.0.0.1:8003"
DA4 = "http://127.0.0.1:8004"
SECRET = {"SSO_SECRET_DA3": "s3cret-three", "SSO_SECRET_DA4": "s3cret-four"}
SSO_PROC: list = []


def wait(url):
    for _ in range(80):
        try:
            if httpx.get(url, timeout=1).status_code < 500:
                return
        except httpx.HTTPError:
            time.sleep(0.25)
    raise RuntimeError("không khởi động được " + url)


@pytest.fixture(scope="module")
def stack():
    tmp = tempfile.mkdtemp()
    env = {**os.environ, **SECRET, "DATABASE_URL": f"sqlite:///{tmp}/sso.db", "PUBLIC_URL": HUB, "SSO_TOKEN_TTL": "4",
           "API_DAILY_TOKENS": "3"}
    sso = subprocess.Popen([sys.executable, "-m", "uvicorn", "sso_app.main:app", "--port", "18000", "--log-level", "warning"],
                           cwd=ROOT / "sso", env=env)
    SSO_PROC.append(sso)
    procs = [sso, subprocess.Popen([sys.executable, "-m", "uvicorn", "portal_app.main:app", "--port", "18100", "--log-level", "warning"],
                                   cwd=ROOT / "portal", env={**os.environ, "SSO_URL": HUB})]
    for port, cid, mode, secret in ((8003, "da3", "token", "s3cret-three"), (8004, "da4", "hook", "s3cret-four")):
        e = {**os.environ, "SSO_URL": HUB, "SSO_CLIENT_ID": cid, "SSO_CLIENT_SECRET": secret, "SSO_PROTECT_API": "1"}
        procs.append(subprocess.Popen([sys.executable, "tests/demo_service.py", str(port), cid, mode], cwd=ROOT, env=e))
    try:
        wait(HUB + "/health"); wait(PORTAL + "/health"); wait(DA3 + "/"); wait(DA4 + "/")
        yield
    finally:
        for p in procs:
            p.terminate()


def follow(client, url, max_hops=8):
    """Đi theo chuyển hướng thủ công (các domain khác nhau, cookie tách riêng) và trả về phản hồi cuối."""
    for _ in range(max_hops):
        r = client.get(url, headers={"accept": "text/html"})
        if r.status_code not in (301, 302, 303, 307):
            return r
        url = r.headers["location"]
        if url.startswith("/"):
            url = str(r.url.copy_with(path=url.split("?")[0], query=(url.split("?", 1)[1] if "?" in url else "").encode()))
    raise AssertionError("quá nhiều chuyển hướng")


def jar(base):
    return httpx.Client(base_url=base, follow_redirects=False, timeout=10)


def register(hub, username="lan.tran", next_="/"):
    return hub.post("/register", data={"username": username, "display_name": "Lan Trần", "password": "matkhau-dai-123",
                                         "confirm": "matkhau-dai-123", "next": next_}, headers={"origin": HUB})


def test_portal_is_separate_and_needs_no_login(stack):
    with jar(PORTAL) as portal:
        home = portal.get("/")
        assert home.status_code == 200 and "Iris" in home.text and "airqualityforecastplatform.onrender.com" in home.text
        assert "/sso/login?silent=1" in home.text            # nút mở ứng dụng đi qua SSO âm thầm
        assert HUB + "/register" in home.text
        assert portal.get("/", headers={"if-none-match": home.headers["etag"]}).status_code == 304
        assert len(portal.get("/api/projects").json()["projects"]) == 4
        assert portal.get("/login").status_code == 404        # portal không có đăng nhập
    with jar(HUB) as hub:
        assert hub.get("/.well-known/jwks.json").json()["keys"][0]["alg"] == "RS256"
        assert "Tài khoản chung" in hub.get("/").text


def test_full_login_flow_token_mode(stack):
    hub, da3 = jar(HUB), jar(DA3)
    # chưa đăng nhập: API trả 401 kèm địa chỉ đăng nhập
    r = da3.get("/api/private")
    assert r.status_code == 401 and r.json()["detail"]["login_url"] == "/sso/login"
    # bắt đầu đăng nhập -> hub -> trang đăng nhập (chưa có phiên hub)
    r = da3.get("/sso/login?next=/dashboard")
    assert r.status_code == 303 and r.headers["location"].startswith(HUB + "/sso/authorize?")
    authorize = r.headers["location"]
    r = hub.get(authorize.replace(HUB, ""))
    assert r.status_code == 303 and r.headers["location"].startswith("/login?next=")
    nxt = parse_qs(urlparse(r.headers["location"]).query)["next"][0]
    # đăng ký ở hub, quay lại authorize rồi về dịch vụ kèm mã
    r = register(hub, next_=nxt)
    assert r.status_code == 303
    r = hub.get(r.headers["location"])
    assert r.status_code == 303 and r.headers["location"].startswith(DA3 + "/sso/callback?code=")
    r = da3.get(r.headers["location"].replace(DA3, ""))
    assert r.status_code == 303 and r.headers["location"] == "/dashboard"
    me = da3.get("/api/private")
    assert me.status_code == 200 and me.json()["hello"] == "Lan Trần"


def test_code_is_single_use_and_bound(stack):
    hub = jar(HUB)
    assert hub.post("/login", data={"username": "lan.tran", "password": "matkhau-dai-123", "next": "/"},
                    headers={"origin": HUB}).status_code == 303
    r = hub.get("/sso/authorize", params={"client_id": "da3", "redirect_uri": DA3 + "/sso/callback", "state": "x"})
    code = parse_qs(urlparse(r.headers["location"]).query)["code"][0]
    form = {"grant_type": "authorization_code", "code": code, "client_id": "da3",
            "client_secret": SECRET["SSO_SECRET_DA3"], "redirect_uri": DA3 + "/sso/callback"}
    assert hub.post("/sso/token", data={**form, "client_secret": "sai"}).status_code == 401      # sai secret
    ok = hub.post("/sso/token", data=form)
    assert ok.status_code == 200 and ok.json()["token_type"] == "Bearer"
    assert hub.post("/sso/token", data=form).status_code == 400                                  # dùng lại mã
    # redirect_uri chưa đăng ký bị chặn, không chuyển hướng
    bad = hub.get("/sso/authorize", params={"client_id": "da3", "redirect_uri": "https://evil.example/cb", "state": "x"})
    assert bad.status_code == 400
    # mã của da3 không đổi được bằng client da4
    r = hub.get("/sso/authorize", params={"client_id": "da3", "redirect_uri": DA3 + "/sso/callback", "state": "x"})
    code2 = parse_qs(urlparse(r.headers["location"]).query)["code"][0]
    assert hub.post("/sso/token", data={**form, "code": code2, "client_id": "da4",
                                        "client_secret": SECRET["SSO_SECRET_DA4"]}).status_code == 400


def test_token_audience_is_per_project(stack):
    sys.path.insert(0, str(ROOT / "sso_client"))
    from sso_client import SSOClient
    hub = jar(HUB)
    hub.post("/login", data={"username": "lan.tran", "password": "matkhau-dai-123"}, headers={"origin": HUB})
    r = hub.get("/sso/authorize", params={"client_id": "da3", "redirect_uri": DA3 + "/sso/callback", "state": "x"})
    code = parse_qs(urlparse(r.headers["location"]).query)["code"][0]
    token = hub.post("/sso/token", data={"grant_type": "authorization_code", "code": code, "client_id": "da3",
                                         "client_secret": SECRET["SSO_SECRET_DA3"], "redirect_uri": DA3 + "/sso/callback"}).json()["access_token"]
    assert SSOClient(HUB, "da3", "x").verify(token)["name"] == "Lan Trần"
    assert SSOClient(HUB, "da4", "x").verify(token) is None          # token của da3 vô dụng ở da4
    assert SSOClient(HUB, "da3", "x").verify(token + "x") is None    # chữ ký sai


def test_silent_renewal_and_logout(stack):
    hub, da3 = jar(HUB), jar(DA3)
    r = hub.post("/login", data={"username": "lan.tran", "password": "matkhau-dai-123", "next": "/"}, headers={"origin": HUB})
    assert r.status_code == 303
    # đăng nhập vào da3 (hub đã có phiên: đi thẳng, không hỏi mật khẩu)
    loc = da3.get("/sso/login").headers["location"]
    loc = hub.get(loc.replace(HUB, "")).headers["location"]
    da3.get(loc.replace(DA3, ""))
    assert da3.get("/api/private").status_code == 200
    time.sleep(5)                                                   # token (TTL 4 giây) hết hạn
    assert da3.get("/api/private").status_code == 401
    r = da3.get("/dash?x=1", headers={"accept": "text/html"})       # điều hướng trang: tự xin token mới
    assert r.status_code == 303 and r.headers["location"].startswith("/sso/login")
    loc = da3.get(r.headers["location"]).headers["location"]
    loc = hub.get(loc.replace(HUB, "")).headers["location"]
    assert loc.startswith(DA3 + "/sso/callback")
    back = da3.get(loc.replace(DA3, ""))
    assert back.headers["location"] == "/dash?x=1" and da3.get("/api/private").status_code == 200
    # đăng xuất toàn hệ thống
    out = da3.get("/sso/logout")
    assert out.status_code == 303 and out.headers["location"].startswith(HUB + "/sso/logout")
    end = hub.get(out.headers["location"].replace(HUB, ""))
    assert end.status_code == 303
    again = hub.get("/sso/authorize", params={"client_id": "da3", "redirect_uri": DA3 + "/sso/callback", "state": "z"})
    assert again.headers["location"].startswith("/login?next=")     # hub không còn phiên


def test_silent_renewal_without_hub_session_does_not_force_login(stack):
    hub, da3 = jar(HUB), jar(DA3)
    hub.post("/login", data={"username": "lan.tran", "password": "matkhau-dai-123"}, headers={"origin": HUB})
    loc = hub.get(da3.get("/sso/login").headers["location"].replace(HUB, "")).headers["location"]
    da3.get(loc.replace(DA3, ""))
    assert da3.get("/api/private").status_code == 200
    hub.post("/logout", headers={"origin": HUB})                    # đăng xuất ở hub
    time.sleep(5)                                                   # token hết hạn
    r = da3.get("/trang-cong-khai", headers={"accept": "text/html"})
    assert r.status_code == 303 and "silent=1" in r.headers["location"]
    r = hub.get(da3.get(r.headers["location"]).headers["location"].replace(HUB, ""))
    assert "error=login_required" in r.headers["location"]          # hub không hiện trang đăng nhập
    back = da3.get(r.headers["location"].replace(DA3, ""))
    assert back.headers["location"] == "/trang-cong-khai"
    assert da3.get("/api/private").status_code == 401


def test_hook_mode_issues_local_session(stack):
    hub, da4 = jar(HUB), jar(DA4)
    hub.post("/login", data={"username": "lan.tran", "password": "matkhau-dai-123"}, headers={"origin": HUB})
    loc = da4.get("/sso/login").headers["location"]
    loc = hub.get(loc.replace(HUB, "")).headers["location"]
    r = da4.get(loc.replace(DA4, ""))
    assert r.status_code == 303 and "local_session" in r.headers.get("set-cookie", "")
    assert da4.get("/api/private").json()["local"].startswith("user-")


def test_wrong_password_is_rate_limited(stack):
    hub = jar(HUB)
    for _ in range(6):
        r = hub.post("/login", data={"username": "nguoi.la", "password": "sai-sai-sai"}, headers={"origin": HUB})
        assert r.status_code == 200 and "không đúng" in r.text
    assert "quá nhiều" in hub.post("/login", data={"username": "nguoi.la", "password": "x"}, headers={"origin": HUB}).text
    assert hub.post("/login", data={"username": "a", "password": "b"}, headers={"origin": "https://evil.example"}).status_code == 403


def make_key(hub, scopes, name="khoa-thu"):
    r = hub.post("/developer/keys", data={"name": name, "scope": scopes}, headers={"origin": HUB})
    assert r.status_code == 200, r.text
    import re
    return re.search(r"(ak_[0-9a-f]+)", r.text).group(1), re.search(r"(sk_[A-Za-z0-9_-]+)", r.text).group(1)


def api_token(cid, secret, scope):
    return httpx.post(HUB + "/sso/token", data={"grant_type": "client_credentials", "client_id": cid,
                                                "client_secret": secret, "scope": scope})


def test_api_is_closed_and_opens_with_key(stack):
    hub = jar(HUB)
    hub.post("/login", data={"username": "lan.tran", "password": "matkhau-dai-123"}, headers={"origin": HUB})
    # API mô hình đóng với người lạ
    for base in (DA3, DA4):
        r = httpx.get(base + "/api/model")
        assert r.status_code == 401 and "developer" in r.json()["detail"]
    cid, secret = make_key(hub, ["da4:recommend"])
    assert api_token(cid, "sai", "da4:recommend").status_code == 401
    assert api_token(cid, secret, "da3:forecast").status_code == 400        # key không có quyền da3
    tok = api_token(cid, secret, "da4:recommend")
    assert tok.status_code == 200
    bearer = {"authorization": "Bearer " + tok.json()["access_token"]}
    assert httpx.get(DA4 + "/api/model", headers=bearer).json() == {"prediction": "ok"}
    # đúng aud, sai scope của da3
    assert httpx.get(DA3 + "/api/model", headers=bearer).status_code == 401
    assert httpx.get(DA4 + "/api/model", headers={"authorization": "Bearer abc.def.ghi"}).status_code == 401
    # thu hồi key
    assert hub.post("/developer/revoke", data={"client_id": cid}, headers={"origin": HUB}).status_code == 303
    assert api_token(cid, secret, "da4:recommend").status_code == 401


def test_api_quota_per_key(stack):
    hub = jar(HUB)
    hub.post("/login", data={"username": "lan.tran", "password": "matkhau-dai-123"}, headers={"origin": HUB})
    cid, secret = make_key(hub, ["da4:recommend"], "han-muc")
    codes = [api_token(cid, secret, "da4:recommend").status_code for _ in range(5)]
    assert codes == [200, 200, 200, 429, 429]                               # API_DAILY_TOKENS=3


def test_logged_in_user_still_uses_web_api(stack):
    hub, da4 = jar(HUB), jar(DA4)
    hub.post("/login", data={"username": "lan.tran", "password": "matkhau-dai-123"}, headers={"origin": HUB})
    loc = hub.get(da4.get("/sso/login").headers["location"].replace(HUB, "")).headers["location"]
    da4.get(loc.replace(DA4, ""))
    assert da4.get("/api/model").status_code == 200                         # phiên của chính ứng dụng web


def test_token_still_verifies_when_sso_is_down(stack):
    """Chịu lỗi: SSO ngừng chạy, dự án vẫn kiểm được token đã cấp nhờ JWKS lưu trong bộ nhớ đệm."""
    sys.path.insert(0, str(ROOT / "sso_client"))
    from sso_client import SSOClient
    hub = jar(HUB)
    hub.post("/login", data={"username": "lan.tran", "password": "matkhau-dai-123"}, headers={"origin": HUB})
    cid, secret = make_key(hub, ["da4:recommend"], "chiu-loi")
    token = api_token(cid, secret, "da4:recommend").json()["access_token"]
    client = SSOClient(HUB, "da4", "x")
    assert client.verify(token) is not None                                 # nạp JWKS lần đầu
    SSO_PROC[0].terminate(); SSO_PROC[0].wait(10)
    assert client.verify(token) is not None                                 # SSO chết vẫn kiểm được
    assert httpx.get(PORTAL + "/").status_code == 200                       # web giới thiệu vẫn hiển thị
