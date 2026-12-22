"""Dịch vụ mẫu dùng để kiểm thử sso_client ở cả hai chế độ. Chạy: python tests/demo_service.py <port> <client_id> <mode>"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sso_client"))

import uvicorn
from fastapi import Depends, FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

from sso_client import SSOClient

port, client_id, mode = int(sys.argv[1]), sys.argv[2], sys.argv[3]
app = FastAPI()

if mode == "hook":
    def on_login(request, ident, response):          # chế độ dự án có phiên riêng
        response.set_cookie("local_session", f"user-{ident['sub']}", httponly=True)
        return response
    sso = SSOClient(on_login=on_login).install(app)

    @app.get("/api/private")
    def private(request: Request):
        v = request.cookies.get("local_session")
        return JSONResponse({"local": v}, status_code=200 if v else 401)
else:
    sso = SSOClient().install(app)

    @app.get("/api/private")
    def private(user: dict = Depends(sso.require_user)):
        return {"hello": user["name"], "sub": user["sub"]}


# API mô hình giả, đóng bằng cổng API (bật bởi SSO_PROTECT_API=1)
sso.protect_api(app, [r"^/api/model"], {"da3": "da3:forecast", "da4": "da4:recommend"}[client_id],
                session_ok=(lambda r: bool(r.cookies.get("local_session"))) if mode == "hook"
                else (lambda r: sso.verify(r.cookies.get("hub_sso")) is not None))


@app.get("/api/model")
def model():
    return {"prediction": "ok"}


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return "<h1>demo</h1>"


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
