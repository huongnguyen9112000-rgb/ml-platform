"""Chạy thật dịch vụ SSO + da1 (Iris) + da2 (OncoCare) + da3 (Air Quality) đã gắn đăng nhập chung và cổng API.
Dùng: python tests/check_integrations.py <thư mục chứa các repo>   (có iris/, oncocare-svm-app/, airqualityforecastplatform/)"""
import os, re, subprocess, sys, tempfile, time
from pathlib import Path
import httpx

ROOT = Path(__file__).resolve().parent.parent
REPOS = Path(sys.argv[1])
SSO = "http://127.0.0.1:18000"
tmp, procs = tempfile.mkdtemp(), []
SECRETS = {"da1": "sec-one", "da2": "sec-two", "da3": "sec-three"}
PORTS = {"da1": 8001, "da2": 8002, "da3": 8003}
APPS = {"da1": ("iris", "app:app"), "da2": ("oncocare-svm-app", "main:app"), "da3": ("airqualityforecastplatform", "forecast_app.main:app")}


def start(cmd, cwd, env):
    procs.append(subprocess.Popen(cmd, cwd=cwd, env={**os.environ, **env}))


def wait(url):
    for _ in range(240):
        try:
            if httpx.get(url, timeout=1).status_code < 500:
                return
        except httpx.HTTPError:
            time.sleep(0.5)
    raise SystemExit("không khởi động được " + url)


def sign_in(base, sso_cookies, path="/sso/login"):
    app = httpx.Client(base_url=base, follow_redirects=False, timeout=15)
    sso = httpx.Client(base_url=SSO, follow_redirects=False, timeout=15, cookies=sso_cookies)
    loc = app.get(path).headers["location"]
    loc = sso.get(loc.replace(SSO, "")).headers["location"]
    assert loc.startswith(base + "/sso/callback"), loc
    r = app.get(loc.replace(base, ""))
    assert r.status_code == 303, (r.status_code, r.text)
    return app, r


try:
    start([sys.executable, "-m", "uvicorn", "sso_app.main:app", "--port", "18000", "--log-level", "warning"], ROOT / "sso",
          {"DATABASE_URL": f"sqlite:///{tmp}/sso.db", "PUBLIC_URL": SSO,
           **{f"SSO_SECRET_{k.upper()}": v for k, v in SECRETS.items()}})
    extra = {"da1": {"DB_PATH": f"{tmp}/iris.db"}, "da2": {"DATA_DIR": f"{tmp}/onco"}, "da3": {"REQUEST_TIMEOUT_SECONDS": "2", "AUTH_DB_PATH": f"{tmp}/pm25users.db"}}
    for k, (folder, target) in APPS.items():
        start([sys.executable, "-m", "uvicorn", target, "--port", str(PORTS[k]), "--log-level", "warning"], REPOS / folder,
              {"SSO_URL": SSO, "SSO_CLIENT_ID": k, "SSO_CLIENT_SECRET": SECRETS[k], "SSO_PROTECT_API": "1", **extra[k]})
    wait(SSO + "/health")
    for k in PORTS:
        wait(f"http://127.0.0.1:{PORTS[k]}/health")
    B = {k: f"http://127.0.0.1:{p}" for k, p in PORTS.items()}

    s = httpx.Client(base_url=SSO, timeout=10)
    r = s.post("/register", data={"username": "minh.le", "display_name": "Minh Lê", "password": "matkhau-dai-123",
                                  "confirm": "matkhau-dai-123", "next": "/"}, headers={"origin": SSO})
    assert r.status_code in (200, 303), r.status_code
    cookies = dict(s.cookies)
    assert "sso_session" in cookies

    # API đóng với người lạ
    assert httpx.post(B["da1"] + "/predict", json={}).status_code == 401
    assert httpx.get(B["da2"] + "/kernels").status_code == 401
    assert httpx.get(B["da3"] + "/api/v1/forecasts/latest").status_code == 401
    print("API đóng với người lạ: OK")

    # đăng nhập một lần ở SSO rồi vào từng ứng dụng, kể cả đường dẫn "silent" mà web giới thiệu dùng
    app, r = sign_in(B["da1"], cookies, "/sso/login?silent=1&next=/")
    assert "iris_session" in r.headers["set-cookie"]
    me = app.get("/api/auth/me").json()
    assert me["user"]["name"] == "Minh Lê", me
    assert app.get("/api/garden").status_code == 200
    assert app.post("/predict", json={}).status_code != 401            # đã đăng nhập thì qua cổng (422 vì body rỗng)
    app2, _ = sign_in(B["da1"], cookies)
    assert app2.get("/api/auth/me").json()["user"]["id"] == me["user"]["id"]
    print("da1 Iris: OK")

    app, r = sign_in(B["da2"], cookies, "/sso/login?silent=1&next=/")
    assert "onco_session" in r.headers["set-cookie"]
    assert app.get("/auth/me").json()["user"]["full_name"] == "Minh Lê"
    assert app.get("/kernels").status_code == 200
    print("da2 OncoCare: OK")

    app, r = sign_in(B["da3"], cookies, "/sso/login?silent=1&next=/")
    got = app.get("/api/v1/auth/me"); assert got.json().get("user", {}) and got.json()["user"]["username"] == "minh.le", (got.status_code, got.text, r.headers.get("set-cookie"))
    assert app.get("/api/v1/forecasts/latest").status_code == 200
    assert app.post("/observations/poll-now").status_code == 200
    print("da3 Air Quality: OK")

    # bên thứ ba: API key -> token ngắn hạn theo dự án -> gọi API
    page = s.post("/developer/keys", data={"name": "ben-thu-3", "scope": ["da2:predict", "da3:forecast"]}, headers={"origin": SSO})
    cid, secret = re.search(r"(ak_[0-9a-f]+)", page.text).group(1), re.search(r"(sk_[A-Za-z0-9_-]+)", page.text).group(1)

    def bearer(scope):
        t = httpx.post(SSO + "/sso/token", data={"grant_type": "client_credentials", "client_id": cid,
                                                  "client_secret": secret, "scope": scope}).json()["access_token"]
        return {"authorization": "Bearer " + t}
    assert httpx.get(B["da2"] + "/kernels", headers=bearer("da2:predict")).status_code == 200
    assert httpx.get(B["da3"] + "/api/v1/forecasts/latest", headers=bearer("da3:forecast")).status_code == 200
    assert httpx.get(B["da3"] + "/api/v1/forecasts/latest", headers=bearer("da2:predict")).status_code == 401   # sai dự án
    assert httpx.get(B["da2"] + "/kernels", headers=bearer("da3:forecast")).status_code == 401                  # sai dự án
    print("API key cho bên thứ ba: OK")
    print("TẤT CẢ ĐẠT")
finally:
    for p in procs:
        p.terminate()
