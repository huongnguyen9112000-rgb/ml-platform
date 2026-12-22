"""Tổng hợp trạng thái các dự án: gọi song song, có cache, và đánh thức dịch vụ đang ngủ.

Render gói miễn phí cho dịch vụ ngủ sau ~15 phút không có truy cập, lần gọi đầu mất 30–60 giây.
Vì vậy: trả lời nhanh (timeout ngắn) và để một tác vụ nền giữ kết nối cho tới khi dịch vụ dậy.
"""
import asyncio
import time

import httpx

from portal_app import config

_CACHE: dict[str, dict] = {}
_WAKING: set[str] = set()
_CLIENT: httpx.AsyncClient | None = None


def client() -> httpx.AsyncClient:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = httpx.AsyncClient(follow_redirects=True, headers={"User-Agent": "ml-portal-status/1.0"},
                                    limits=httpx.Limits(max_connections=10, max_keepalive_connections=4))
    return _CLIENT


async def _probe(project: dict, timeout: float) -> dict:
    url = project["app_url"].rstrip("/") + project.get("health_path", "/health")
    started = time.perf_counter()
    try:
        r = await client().get(url, timeout=timeout)
        ms = int((time.perf_counter() - started) * 1000)
        return {"id": project["id"], "state": "up" if r.status_code < 400 else "error",
                "http": r.status_code, "latency_ms": ms, "checked_at": int(time.time())}
    except httpx.TimeoutException:
        return {"id": project["id"], "state": "waking", "checked_at": int(time.time())}
    except Exception:   # một dịch vụ hỏng không được làm hỏng trang tổng hợp
        return {"id": project["id"], "state": "down", "checked_at": int(time.time())}


async def _keep_waking(project: dict) -> None:
    if project["id"] in _WAKING:
        return
    _WAKING.add(project["id"])
    try:
        result = await _probe(project, timeout=90)
        _CACHE[project["id"]] = result
    finally:
        _WAKING.discard(project["id"])


async def get_status(projects: list[dict]) -> list[dict]:
    now = time.time()
    stale = [p for p in projects if p["id"] not in _CACHE or now - _CACHE[p["id"]]["checked_at"] > config.STATUS_TTL]
    if stale:
        results = await asyncio.gather(*[_probe(p, timeout=6) for p in stale])
        for project, result in zip(stale, results):
            _CACHE[project["id"]] = result
            if result["state"] == "waking":
                asyncio.create_task(_keep_waking(project))
    return [_CACHE[p["id"]] for p in projects]
