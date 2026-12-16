from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from utils.settings_vault import (
    SECRET_KEYS,
    SettingsVault,
    VaultUnreadableError,
)


@pytest.fixture
def vault_paths(tmp_path: Path) -> tuple[Path, Path]:
    return tmp_path / "secrets.enc", tmp_path / ".vault_key"


@pytest.fixture
def vault(vault_paths: tuple[Path, Path]) -> SettingsVault:
    secrets_path, key_path = vault_paths
    return SettingsVault(vault_path=secrets_path, key_path=key_path)


@pytest.mark.unit
def test_creates_key_on_first_use(vault: SettingsVault, vault_paths: tuple[Path, Path]) -> None:
    _, key_path = vault_paths
    assert key_path.exists()
    assert len(key_path.read_bytes().strip()) > 0


@pytest.mark.unit
def test_set_then_get_round_trip(vault: SettingsVault) -> None:
    vault.set("binance_api_key", "abc123")
    assert vault.get("binance_api_key") == "abc123"


@pytest.mark.unit
def test_get_returns_none_for_unset_key(vault: SettingsVault) -> None:
    assert vault.get("does_not_exist") is None


@pytest.mark.unit
def test_persists_across_instances(vault_paths: tuple[Path, Path]) -> None:
    secrets_path, key_path = vault_paths
    v1 = SettingsVault(secrets_path, key_path)
    v1.set("telegram_bot_token", "tok")
    v2 = SettingsVault(secrets_path, key_path)
    assert v2.get("telegram_bot_token") == "tok"


@pytest.mark.unit
def test_payload_is_encrypted_at_rest(vault: SettingsVault, vault_paths: tuple[Path, Path]) -> None:
    secrets_path, _ = vault_paths
    vault.set("binance_api_secret", "PLAINTEXT_SHOULD_NOT_APPEAR")
    raw = secrets_path.read_bytes()
    assert b"PLAINTEXT_SHOULD_NOT_APPEAR" not in raw


@pytest.mark.unit
def test_set_many_skips_empty_and_unchanged(vault: SettingsVault) -> None:
    vault.set("news_api_key", "existing")
    changed = vault.set_many(
        {
            "news_api_key": "existing",
            "binance_api_key": "",
            "binance_api_secret": None,
            "telegram_bot_token": "new-tok",
        }
    )
    assert changed == ["telegram_bot_token"]
    assert vault.get("binance_api_key") is None
    assert vault.get("telegram_bot_token") == "new-tok"


@pytest.mark.unit
def test_delete_removes_key(vault: SettingsVault) -> None:
    vault.set("cryptopanic_api_key", "x")
    assert vault.delete("cryptopanic_api_key") is True
    assert vault.get("cryptopanic_api_key") is None
    assert vault.delete("cryptopanic_api_key") is False


@pytest.mark.unit
def test_status_returns_redacted_view(vault: SettingsVault) -> None:
    vault.set("binance_api_key", "k")
    status = vault.status(SECRET_KEYS)
    assert status["binance_api_key"] is True
    assert status["binance_api_secret"] is False
    assert all(isinstance(v, bool) for v in status.values())


@pytest.mark.unit
def test_unreadable_vault_raises(vault_paths: tuple[Path, Path]) -> None:
    secrets_path, key_path = vault_paths
    v = SettingsVault(secrets_path, key_path)
    v.set("binance_api_key", "k")

    # wrong key should fail to decrypt
    from cryptography.fernet import Fernet

    key_path.write_bytes(Fernet.generate_key())
    with pytest.raises(VaultUnreadableError):
        SettingsVault(secrets_path, key_path)


@pytest.mark.unit
def test_set_rejects_empty_key(vault: SettingsVault) -> None:
    with pytest.raises(ValueError):
        vault.set("", "x")


@pytest.mark.unit
def test_atomic_save_no_partial_file(vault: SettingsVault, vault_paths: tuple[Path, Path]) -> None:
    secrets_path, _ = vault_paths
    vault.set("news_api_key", "k")
    tmp = secrets_path.with_suffix(secrets_path.suffix + ".tmp")
    assert not tmp.exists()


def test_state_dir_moves_keys_and_news(tmp_path: Path) -> None:
    code = (
        "from utils.settings_vault import DEFAULT_VAULT_PATH, DEFAULT_KEY_PATH;"
        "from data.sentiment_store import DB_PATH;"
        "print(DEFAULT_VAULT_PATH, DEFAULT_KEY_PATH, DB_PATH, sep='\\n')"
    )
    env = {**os.environ, "STATE_DIR": str(tmp_path), "PYTHONIOENCODING": "utf-8"}
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    assert [Path(p).parent for p in out] == [tmp_path] * 3
