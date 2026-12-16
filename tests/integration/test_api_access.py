from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from api.server import app

EVIL = {"Origin": "https://evil.example"}
LOCAL = {"Origin": "http://localhost:5173"}


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


@pytest.mark.integration
def test_other_websites_are_blocked(client: TestClient) -> None:
    assert client.post("/agent/stop", headers=EVIL).status_code == 403
    assert client.get("/settings", headers=EVIL).status_code == 403


@pytest.mark.integration
@pytest.mark.parametrize(
    "origin", ["http://localhost.evil.example", "http://evil.example/localhost", "null"]
)
def test_lookalike_origins_are_blocked(client: TestClient, origin: str) -> None:
    assert client.get("/settings", headers={"Origin": origin}).status_code == 403


@pytest.mark.integration
def test_dashboard_and_curl_still_work(client: TestClient) -> None:
    r = client.get("/settings", headers=LOCAL)
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == LOCAL["Origin"]
    assert client.get("/settings").status_code == 200


@pytest.mark.integration
def test_websocket_checks_origin(client: TestClient) -> None:
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws", headers=EVIL):
            pass
    with client.websocket_connect("/ws", headers=LOCAL) as ws:
        assert ws.receive_json()["type"] == "state"
