import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "portal"))
from portal_app import main, status


class _Response:
    status_code = 200

    @staticmethod
    def json():
        return {"model_version": "test-v1"}


class _Client:
    async def get(self, url, timeout):
        assert url.endswith(("/api/info", "/metadata", "/api/v1/model", "/api/model-info"))
        return _Response()


def test_live_registry_uses_isolated_probes_and_cache(monkeypatch):
    monkeypatch.setattr(status, "client", lambda: _Client())
    monkeypatch.setattr(main, "_MODEL_LIVE_CACHE", {"items": [], "expires_at": 0.0})
    client = TestClient(main.app)

    first = client.get("/api/models/live")
    assert first.status_code == 200
    body = first.json()
    assert body["cached"] is False
    assert len(body["models"]) == 4
    assert all(item["live"]["state"] == "available" for item in body["models"])

    second = client.get("/api/models/live")
    assert second.status_code == 200
    assert second.json()["cached"] is True
