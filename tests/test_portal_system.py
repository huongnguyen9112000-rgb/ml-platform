import os
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("SSO_URL", "https://sso.example.test")
sys.path.insert(0, str(ROOT / "portal"))

from portal_app import main, status  # noqa: E402


def fake_services(projects):
    return [
        {"id": p["id"], "state": "up" if p["id"] in {"da1", "da2", "sso"} else "waking",
         "latency_ms": 120 if p["id"] == "da1" else 80 if p["id"] == "da2" else None,
         "checked_at": 1_800_000_000}
        for p in projects
    ]


def test_model_catalog_is_explicit_metadata():
    with TestClient(main.app) as client:
        response = client.get("/api/models")
        assert response.status_code == 200
        payload = response.json()
        assert payload["source"] == "portal/config/models.json"
        assert len(payload["models"]) == 4
        assert {item["id"] for item in payload["models"]} == {"da1", "da2", "da3", "da4"}
        assert "Metadata tập trung" in payload["note"]


def test_system_overview_aggregates_live_probe_results(monkeypatch):
    async def fake_get_status(projects):
        return fake_services(projects)

    monkeypatch.setattr(status, "get_status", fake_get_status)
    with TestClient(main.app) as client:
        response = client.get("/api/system")
        assert response.status_code == 200
        payload = response.json()
        assert payload["summary"]["total_services"] == 5
        assert payload["summary"]["up"] == 3
        assert payload["summary"]["waking"] == 2
        assert payload["summary"]["average_probe_latency_ms"] == 100
        assert payload["summary"]["measured_services"] == 2
        assert {item["id"] for item in payload["services"]} == {"da1", "da2", "da3", "da4", "sso"}


def test_legacy_status_contract_remains_available(monkeypatch):
    async def fake_get_status(projects):
        return fake_services(projects)

    monkeypatch.setattr(status, "get_status", fake_get_status)
    with TestClient(main.app) as client:
        response = client.get("/api/status")
        assert response.status_code == 200
        assert "projects" in response.json()
        assert len(response.json()["projects"]) == 5


def test_home_contains_live_system_and_model_sections():
    with TestClient(main.app) as client:
        response = client.get("/")
        assert response.status_code == 200
        for phrase in ("LIVE SYSTEM OVERVIEW", "MODEL CATALOG", "Iris", "OncoCare",
                       "Air Quality Forecast", "MovieMatch", "data-service-state"):
            assert phrase in response.text


class _MetadataResponse:
    status_code = 200

    @staticmethod
    def json():
        return {"model_version": "test-v1"}


class _MetadataClient:
    async def get(self, url, timeout):
        assert url.endswith(("/api/info", "/metadata", "/api/v1/model", "/api/model-info"))
        return _MetadataResponse()


def test_live_model_registry_probes_four_models_and_caches(monkeypatch):
    monkeypatch.setattr(status, "client", lambda: _MetadataClient())
    monkeypatch.setattr(main, "_MODEL_LIVE_CACHE", {"items": [], "expires_at": 0.0})
    with TestClient(main.app) as client:
        first = client.get("/api/models/live")
        assert first.status_code == 200
        payload = first.json()
        assert payload["cached"] is False
        assert len(payload["models"]) == 4
        assert all(item["live"]["state"] == "available" for item in payload["models"])
        second = client.get("/api/models/live")
        assert second.status_code == 200
        assert second.json()["cached"] is True
