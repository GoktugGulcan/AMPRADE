"""Integration tests for the /settings endpoints.

Uses a fresh per-test vault by monkeypatching the singleton getter.
TestClient is deliberately not awaited — FastAPI's Starlette TestClient
provides a sync interface that runs the async handlers internally.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import config
from utils import settings_vault as vault_mod
from utils.settings_vault import SettingsVault


@pytest.fixture
def isolated_vault(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SettingsVault:
    v = SettingsVault(tmp_path / "secrets.enc", tmp_path / ".vault_key")
    monkeypatch.setattr(vault_mod, "_default_vault", v)
    return v


@pytest.fixture
def client(isolated_vault: SettingsVault) -> TestClient:
    # Import inside the fixture so the monkeypatched vault is in place when
    # the routes module captures `get_default_vault`.
    from api.server import app

    return TestClient(app)


@pytest.mark.integration
def test_get_settings_redacts_secrets(client: TestClient, isolated_vault: SettingsVault) -> None:
    isolated_vault.set("binance_api_key", "should-not-leak")
    r = client.get("/settings")
    assert r.status_code == 200
    body = r.json()
    assert body["secrets_set"]["binance_api_key"] is True
    # No raw values anywhere in response
    assert "should-not-leak" not in r.text


@pytest.mark.integration
def test_post_secrets_writes_vault(client: TestClient, isolated_vault: SettingsVault) -> None:
    r = client.post(
        "/settings/secrets",
        json={"binance_api_key": "k1", "binance_api_secret": "s1"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert set(body["changed"]) == {"binance_api_key", "binance_api_secret"}
    assert isolated_vault.get("binance_api_key") == "k1"
    assert config.BINANCE_API_KEY == "k1"  # runtime refreshed


@pytest.mark.integration
def test_post_secrets_empty_string_keeps_existing(
    client: TestClient, isolated_vault: SettingsVault
) -> None:
    isolated_vault.set("news_api_key", "kept")
    r = client.post("/settings/secrets", json={"news_api_key": ""})
    assert r.status_code == 200
    assert isolated_vault.get("news_api_key") == "kept"


@pytest.mark.integration
def test_delete_secret(client: TestClient, isolated_vault: SettingsVault) -> None:
    isolated_vault.set("telegram_bot_token", "t")
    r = client.delete("/settings/secrets/telegram_bot_token")
    assert r.status_code == 200
    assert r.json()["removed"] is True
    assert isolated_vault.get("telegram_bot_token") is None


@pytest.mark.integration
def test_delete_unknown_key_400(client: TestClient) -> None:
    r = client.delete("/settings/secrets/not_a_real_key")
    assert r.status_code == 400


@pytest.mark.integration
def test_test_unknown_service_400(client: TestClient) -> None:
    r = client.post("/settings/test/foobar")
    assert r.status_code == 400


@pytest.mark.integration
def test_test_cryptopanic_skipped_when_unset(
    client: TestClient, isolated_vault: SettingsVault, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "CRYPTOPANIC_API_KEY", "")
    r = client.post("/settings/test/cryptopanic")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body.get("skipped") is True


@pytest.mark.integration
def test_test_binance_fails_without_keys(
    client: TestClient, isolated_vault: SettingsVault, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "BINANCE_API_KEY", "")
    monkeypatch.setattr(config, "BINANCE_API_SECRET", "")
    r = client.post("/settings/test/binance")
    body = r.json()
    assert body["ok"] is False
    assert "not set" in body["reason"].lower()


@pytest.mark.integration
def test_patch_risk_paper_only(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "PAPER_TRADING", True)
    r = client.post("/settings/risk", json={"base_risk_pct": 0.02})
    assert r.status_code == 200
    assert config.BASE_RISK_PCT == 0.02


@pytest.mark.integration
def test_patch_risk_live_blocked_without_ack(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "PAPER_TRADING", True)
    monkeypatch.setattr(config, "LIVE_RISK_ACK", "")
    r = client.post("/settings/risk", json={"paper_trading": False})
    assert r.status_code == 400
    assert config.PAPER_TRADING is True
