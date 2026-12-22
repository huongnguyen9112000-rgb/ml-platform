# File: forecast_app/main.py
import asyncio
import json
import logging
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module=r"sklearn\.utils\.parallel")
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from forecast_app.buffer import StationObservationBuffer
from forecast_app.config import settings
from forecast_app.consumer import ObservationConsumer
from forecast_app.predictor import AirQualityPredictor, WarmingUpError
from forecast_app.sso_client import SSOClient
from forecast_app.state import ForecastTracker
from forecast_app.schemas import (
    ForecastRecord,
    ForecastResponse,
    ForecastsLatestResponse,
    HealthResponse,
    ObservationInput,
)

buffer = StationObservationBuffer(max_len_per_station=settings.max_history_per_station)
predictor = AirQualityPredictor(
    model_path=settings.model_path,
    feature_columns_path=settings.feature_columns_path,
    metrics_path=settings.metrics_path,
    min_history=settings.min_history_hours,
    model_version=settings.model_version,
    horizon_model_paths={
        3: settings.artifacts_dir / "model_h3.joblib",
        6: settings.artifacts_dir / "model_h6.joblib",
    },
)
consumer = ObservationConsumer(
    base_url=settings.observation_http_url,
    buffer=buffer,
    poll_interval_seconds=settings.poll_interval_seconds,
    timeout_seconds=settings.request_timeout_seconds,
    api_prefix=settings.observation_api_prefix,
    backfill_events=settings.backfill_events,
)
tracker = ForecastTracker()
_last_forecast_at: datetime | None = None
BASE_DIR = Path(__file__).resolve().parent
log = logging.getLogger("forecast_app")


def _refresh_tracker() -> None:
    """Dự báo cho mọi trạm đã đủ dữ liệu, ghi lại, rồi chấm các dự báo cũ đã có quan trắc thật."""
    tracker.sync_key((consumer.session_id, consumer.cycle))
    for st in buffer.list_stations():
        try:
            r = predictor.predict_station(station=st, buffer=buffer)
        except (WarmingUpError, KeyError):
            continue
        tracker.record(st, r["forecast_for_time"], r["predicted_pm25_t1"], r["current_pm25"])
    tracker.evaluate(buffer)


async def _tracker_loop(stop: asyncio.Event) -> None:
    while not stop.is_set():
        if predictor.is_loaded:
            try:
                await asyncio.to_thread(_refresh_tracker)  # không chặn event loop
            except Exception:  # noqa: BLE001
                log.exception("tracker loop error")
        try:
            await asyncio.wait_for(stop.wait(), timeout=settings.tracker_interval_seconds)
        except asyncio.TimeoutError:
            pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        predictor.load()
    except FileNotFoundError:
        # Cho phép app khởi động để kiểm tra /health, nhưng /forecast sẽ báo rõ nếu thiếu model
        pass
    consumer.start()
    stop_event = asyncio.Event()
    tracker_task = asyncio.create_task(_tracker_loop(stop_event))
    yield
    stop_event.set()
    await tracker_task
    await consumer.stop()


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

# Đăng ký / đăng nhập (SQLite, xem forecast_app/auth.py)
from forecast_app.auth import UserStore, build_auth_router  # noqa: E402
auth_store = UserStore()
app.include_router(build_auth_router(auth_store, lambda: buffer.list_stations()))
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

# Đăng nhập chung (SSO). Chỉ có hiệu lực khi đặt SSO_URL, SSO_CLIENT_ID, SSO_CLIENT_SECRET.
def hub_login(request: Request, ident: dict, response):
    """Ánh xạ tài khoản hub sang một dòng trong bảng users của da3 (khóa 'hub:<sub>'),
    rồi cấp đúng cookie phiên pm25_session như đăng nhập thường. Trạm yêu thích dùng như cũ."""
    import secrets
    import sqlite3
    import time as _time
    from forecast_app.auth import COOKIE_NAME, hash_password
    key = "hub:" + ident["sub"]
    name = (ident.get("username") or ident["name"] or "hub")[:32]
    row = auth_store._run("SELECT id FROM users WHERE username_key = ?", (key,), one=True)
    if row:
        uid = row["id"]
    else:
        try:
            uid = auth_store._run(
                "INSERT INTO users (username, username_key, pw_hash, created_at) VALUES (?, ?, ?, ?)",
                (name, key, hash_password(secrets.token_urlsafe(32)), _time.time()), write=True)
        except sqlite3.IntegrityError:   # hai yêu cầu cùng lúc: dòng đã được tạo
            uid = auth_store._run("SELECT id FROM users WHERE username_key = ?", (key,), one=True)["id"]
    proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip()
    response.set_cookie(COOKIE_NAME, auth_store.create_session(uid), max_age=auth_store.session_seconds,
                        httponly=True, samesite="lax", secure=(proto == "https" or request.url.scheme == "https"), path="/")
    return response


sso = SSOClient(on_login=hub_login).install(app)
# Cổng API (tùy chọn): đặt SSO_PROTECT_API=1 để chỉ nhận người đã đăng nhập hoặc Bearer token từ SSO.
from forecast_app.auth import COOKIE_NAME as _PM_COOKIE
sso.protect_api(app, [r"^/forecast/", r"^/api/v1/forecasts", r"^/api/v1/scenario"], "da3:forecast",
                session_ok=lambda r: bool(auth_store.user_for_token(r.cookies.get(_PM_COOKIE))))


def require_login_for_writes(request: Request) -> None:
    """Dashboard vẫn mở công khai. Các thao tác ghi dữ liệu vào bộ đệm cần đăng nhập khi đã bật hub
    (tài khoản cục bộ hoặc tài khoản hub đều được)."""
    from forecast_app.auth import COOKIE_NAME
    if sso.enabled and not auth_store.user_for_token(request.cookies.get(COOKIE_NAME)):
        raise HTTPException(status_code=401, detail={"code": "unauthorized", "login_url": "/sso/login"})


@app.get("/", include_in_schema=False)
def dashboard(request: Request):
    return templates.TemplateResponse(request=request, name="dashboard.html")


# ---------- helpers ----------
def _data_status(stats: dict[str, int]) -> str:
    if not consumer.connected and stats["tracked_stations"] == 0:
        return "disconnected" if consumer.last_error else "no_data"
    if stats["buffer_ready_stations"] == 0:
        return "warming_up"
    return "ready"


def _to_record(result: dict[str, Any]) -> ForecastRecord:
    return ForecastRecord(
        station=result["station"],
        observation_time=result["observation_time"],
        forecast_time=result["forecast_for_time"],
        observed_pm25=result["current_pm25"],
        predicted_pm25=result["predicted_pm25_t1"],
        aqi_category=result["aqi_category"],
        horizon_hours=1,
        model_version=settings.model_version,
        source_session_id=consumer.session_id,
        source_sequence=consumer.last_sequence,
        outlook=result.get("outlook", []),
    )


# ---------- health / status ----------
@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    stats = buffer.stats(settings.min_history_hours)
    return HealthResponse(
        status="ok",
        data_status=_data_status(stats),
        model_loaded=predictor.is_loaded,
        model_name=predictor.model_name if predictor.is_loaded else None,
        consumer_connected=consumer.connected,
        source_session_id=consumer.session_id,
        last_sequence=consumer.last_sequence,
        tracked_stations=stats["tracked_stations"],
        total_buffered_observations=stats["total_buffered_observations"],
        buffer_ready_stations=stats["buffer_ready_stations"],
        latest_forecast_at=_last_forecast_at,
        last_poll_at=consumer.last_poll_at,
        last_error=consumer.last_error,
        metrics_summary=predictor.metrics_summary,
    )


@app.get("/api/v1/status")
def status() -> dict[str, Any]:
    stats = buffer.stats(settings.min_history_hours)
    return {
        "data_status": _data_status(stats),
        "source_session_id": consumer.session_id,
        "last_sequence": consumer.last_sequence,
        "last_source_datetime": consumer.last_source_datetime,
        "cycle": consumer.cycle,
        "consumer_connected": consumer.connected,
        "total_events_received": consumer.total_events,
        "last_poll_at": consumer.last_poll_at,
        "last_error": consumer.last_error,
        "min_history_hours": settings.min_history_hours,
        **stats,
    }


@app.get("/api/v1/model")
def model_info() -> dict[str, Any]:
    metrics: dict[str, Any] | None = None
    if settings.metrics_path.exists():
        metrics = json.loads(settings.metrics_path.read_text(encoding="utf-8"))
    horizon_metrics: dict[str, Any] | None = None
    hm_path = settings.artifacts_dir / "metrics_horizons.json"
    if hm_path.exists():
        horizon_metrics = json.loads(hm_path.read_text(encoding="utf-8")).get("horizons")
    return {
        "model_version": settings.model_version,
        "model_loaded": predictor.is_loaded,
        "model_name": predictor.model_name if predictor.is_loaded else None,
        "horizon_hours": 1,
        "metrics": metrics,
        "extra_horizons": sorted(predictor.horizon_models),
        "horizon_metrics": horizon_metrics,
    }


# ---------- observations ----------
@app.get("/stations")
def list_stations() -> dict[str, list[str]]:
    return {"stations": buffer.list_stations()}


@app.get("/api/v1/observations/latest")
def latest_observations() -> dict[str, Any]:
    items = []
    for st in buffer.list_stations():
        df = buffer.get_station_dataframe(st)
        if df.empty:
            continue
        row = df.iloc[-1].to_dict()
        row = {k: (None if v != v else v) for k, v in row.items()}  # NaN -> None
        row["source_datetime"] = df["source_datetime"].iloc[-1].isoformat()
        row["history_points"] = int(len(df))
        items.append(row)
    return {"count": len(items), "observations": items}


@app.get("/api/v1/observations/{station}")
def station_history(station: str, limit: int = 72) -> dict[str, Any]:
    df = buffer.get_station_dataframe(station)
    if df.empty:
        raise HTTPException(status_code=404, detail=f"Chưa có dữ liệu cho trạm '{station}'.")
    df = df.tail(max(1, min(limit, 500)))
    points = [
        {
            "source_datetime": r["source_datetime"].isoformat(),
            "pm25": None if r.get("pm25") != r.get("pm25") else r.get("pm25"),
        }
        for r in df.to_dict("records")
    ]
    return {"station": station, "count": len(points), "points": points}


@app.post("/observations", dependencies=[Depends(require_login_for_writes)])
def ingest_observation(obs: ObservationInput) -> dict[str, str]:
    buffer.add_observation(obs.model_dump())
    return {"status": "accepted", "station": obs.station}


@app.post("/observations/poll-now", dependencies=[Depends(require_login_for_writes)])
async def poll_now() -> dict[str, int | str | None]:
    ingested = await consumer.poll_once()
    return {
        "status": "polled",
        "ingested_records": ingested,
        "last_error": consumer.last_error,
    }


# ---------- sai số dự báo ----------
@app.get("/api/v1/errors")
def forecast_errors(station: str | None = None, limit: int = 48) -> dict[str, Any]:
    """Sai số giữa dự báo đã phát và quan trắc thật của giờ đó (đo trên luồng realtime)."""
    return {"summary": tracker.summary(), "recent": tracker.recent(station, limit)}


# ---------- mô phỏng kịch bản ----------
from forecast_app.scenario import clean_values, current_values, run_scenario  # noqa: E402
from forecast_app.schemas import ScenarioRequest  # noqa: E402


@app.get("/api/v1/scenario/{station}")
def scenario_defaults(station: str) -> dict[str, Any]:
    """Số đo hiện tại của trạm (để điền sẵn vào form) và giới hạn của từng trường."""
    try:
        return current_values(buffer, station)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/v1/scenario")
def scenario_run(body: ScenarioRequest) -> dict[str, Any]:
    """Đổi vài giá trị hiện tại của một trạm rồi dự báo lại (1 giờ, và 3 giờ, 6 giờ nếu có)."""
    try:
        values = clean_values(body.values)
        return run_scenario(predictor, buffer, body.station, values)
    except WarmingUpError as exc:
        raise HTTPException(status_code=425, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


# ---------- forecasts ----------
@app.get("/api/v1/forecasts/latest", response_model=ForecastsLatestResponse)
def latest_forecasts() -> ForecastsLatestResponse:
    global _last_forecast_at
    stations = buffer.list_stations()
    records: list[ForecastRecord] = []
    warming: dict[str, str] = {}

    for st in stations:
        try:
            records.append(_to_record(predictor.predict_station(station=st, buffer=buffer)))
        except WarmingUpError as exc:
            warming[st] = f"{exc.have}/{exc.need}"
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    now = datetime.now(timezone.utc)
    if records:
        _last_forecast_at = now
        status_text = "ready" if not warming else "warming_up"
    else:
        status_text = "warming_up" if stations else "no_data"
    return ForecastsLatestResponse(
        generated_at=now,
        status=status_text,
        count=len(records),
        warming_up_stations=warming,
        forecasts=records,
    )


@app.get("/api/v1/forecasts/{station}", response_model=ForecastRecord)
def station_forecast(station: str) -> ForecastRecord:
    try:
        return _to_record(predictor.predict_station(station=station, buffer=buffer))
    except WarmingUpError as exc:
        raise HTTPException(status_code=425, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/forecast/{station}", response_model=ForecastResponse)
def get_forecast(station: str) -> ForecastResponse:
    """Endpoint cũ, giữ lại để tương thích."""
    try:
        result = predictor.predict_station(station=station, buffer=buffer)
        return ForecastResponse(**result)
    except WarmingUpError as exc:
        raise HTTPException(status_code=425, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc