"""Web giới thiệu: trang tĩnh dựng sẵn + bảng trạng thái. Không đăng nhập, không DB, không phụ thuộc SSO để hiển thị."""
import asyncio
import hashlib
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from portal_app import config, status

BASE = Path(__file__).resolve().parent
PROFILE = config.load_json("profile.json")
PROJECTS = config.load_json("projects.json")
MODELS = config.load_json("models.json")
# SSO cũng được theo dõi như một dịch vụ độc lập, hiển thị cùng các dự án
SERVICES = ([{"id": "sso", "name": "SSO", "app_url": config.SSO_URL, "health_path": "/health"}]
            if config.SSO_URL else [])
templates = Jinja2Templates(directory=BASE / "templates")
_HOME = {"html": "", "etag": ""}
_MODEL_LIVE_CACHE = {"items": [], "expires_at": 0.0}


def app_link(p: dict) -> str:
    if config.SSO_URL and config.SSO_LINK:
        return p["app_url"].rstrip("/") + "/sso/login?silent=1&next=/"
    return p["app_url"]


def render_home() -> None:
    html = templates.get_template("home.html").render(
        profile=PROFILE, projects=PROJECTS, sso_url=config.SSO_URL, services=PROJECTS + SERVICES, models=MODELS,
        links={p["id"]: app_link(p) for p in PROJECTS})
    _HOME["html"] = html
    _HOME["etag"] = '"' + hashlib.sha256(html.encode()).hexdigest()[:16] + '"'


@asynccontextmanager
async def lifespan(app: FastAPI):
    render_home()
    yield
    if status._CLIENT:
        await status._CLIENT.aclose()


app = FastAPI(title="Web giới thiệu", description="Giới thiệu bản thân và bốn dự án học máy.",
              version="2.0.0", lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=800)
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")


@app.middleware("http")
async def headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "same-origin")
    response.headers.setdefault("X-Frame-Options", "DENY")
    if request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "public, max-age=86400"
    return response


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home(request: Request):
    if request.headers.get("if-none-match") == _HOME["etag"]:
        return Response(status_code=304, headers={"ETag": _HOME["etag"]})
    return HTMLResponse(_HOME["html"], headers={"ETag": _HOME["etag"], "Cache-Control": "public, max-age=60"})


@app.get("/api/projects", tags=["Portal"])
def projects():
    return {"profile": PROFILE, "projects": PROJECTS}


@app.get("/api/status", tags=["Portal"])
async def api_status():
    return {"projects": await status.get_status(PROJECTS + SERVICES)}


@app.get("/api/models", tags=["Platform"])
def model_catalog():
    """Danh mục metadata mô hình; không giả vờ là kho artifact/version registry."""
    return {"models": MODELS, "source": "portal/config/models.json",
            "note": "Metadata tập trung; artifact, phiên bản triển khai và metrics chi tiết do từng dịch vụ quản lý."}


async def _probe_model_metadata(model: dict) -> dict:
    started = time.perf_counter()
    project = next((item for item in PROJECTS if item["id"] == model["id"]), None)
    if project is None:
        return {"id": model["id"], "state": "unconfigured", "metadata": None}
    url = project["app_url"].rstrip("/") + model["metadata_path"]
    try:
        response = await status.client().get(url, timeout=4.0)
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        if response.status_code >= 400:
            return {"id": model["id"], "state": "unavailable", "http": response.status_code,
                    "latency_ms": latency_ms, "metadata": None}
        try:
            metadata = response.json()
        except ValueError:
            metadata = None
        return {"id": model["id"], "state": "available", "http": response.status_code,
                "latency_ms": latency_ms, "metadata": metadata}
    except Exception as exc:  # noqa: BLE001 - một mô hình lỗi không được làm hỏng registry
        return {"id": model["id"], "state": "unreachable",
                "error": type(exc).__name__, "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                "metadata": None}


@app.get("/api/models/live", tags=["Platform"])
async def live_model_registry():
    """Registry hợp nhất metadata thực tế của 4 mô hình; cache ngắn để tránh gọi dồn các dịch vụ."""
    now = time.time()
    if now < _MODEL_LIVE_CACHE["expires_at"]:
        return {"models": _MODEL_LIVE_CACHE["items"], "cached": True}
    probes = await asyncio.gather(*[_probe_model_metadata(model) for model in MODELS])
    by_id = {item["id"]: item for item in probes}
    items = [{**model, "live": by_id[model["id"]]} for model in MODELS]
    _MODEL_LIVE_CACHE["items"] = items
    _MODEL_LIVE_CACHE["expires_at"] = now + 30
    return {"models": items, "cached": False}


@app.get("/api/system", tags=["Platform"])
async def system_overview():
    """Tổng hợp trạng thái dịch vụ và số liệu probe thực tế, giữ nguyên /api/status."""
    services = await status.get_status(PROJECTS + SERVICES)
    counts = {key: sum(1 for item in services if item["state"] == key)
              for key in ("up", "waking", "down", "error")}
    measured = [item["latency_ms"] for item in services if isinstance(item.get("latency_ms"), int)]
    return {
        "summary": {
            "total_services": len(services),
            "up": counts["up"], "waking": counts["waking"],
            "down": counts["down"], "error": counts["error"],
            "average_probe_latency_ms": round(sum(measured) / len(measured)) if measured else None,
            "measured_services": len(measured),
        },
        "services": services,
        "models": MODELS,
        "checked_at": max((item.get("checked_at", 0) for item in services), default=0),
    }


@app.get("/health", tags=["Portal"])
def health():
    return {"status": "ok"}
