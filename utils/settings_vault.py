# Encrypted storage for API keys
# The key file sits next to it, so disk access means full access
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Iterable

from cryptography.fernet import Fernet, InvalidToken

logger = logging.getLogger(__name__)

_VAULT_DIR = Path(os.getenv("STATE_DIR") or "data")
DEFAULT_VAULT_PATH = _VAULT_DIR / "secrets.enc"
DEFAULT_KEY_PATH = _VAULT_DIR / ".vault_key"

SECRET_KEYS: tuple[str, ...] = (
    "binance_api_key",
    "binance_api_secret",
    "cryptopanic_api_key",
    "news_api_key",
    "telegram_bot_token",
    "telegram_chat_id",
)


class VaultUnreadableError(RuntimeError):
    pass


# not safe with multiple processes
class SettingsVault:
    def __init__(
        self,
        vault_path: Path | str | None = None,
        key_path: Path | str | None = None,
    ) -> None:
        self.vault_path = Path(vault_path or DEFAULT_VAULT_PATH)
        self.key_path = Path(key_path or DEFAULT_KEY_PATH)
        self._fernet = Fernet(self._load_or_create_key())
        self._data: dict[str, str] = self._load()

    def _load_or_create_key(self) -> bytes:
        self.key_path.parent.mkdir(parents=True, exist_ok=True)
        if self.key_path.exists():
            key = self.key_path.read_bytes().strip()
            if key:
                return key
        key = Fernet.generate_key()
        self.key_path.write_bytes(key)
        self._chmod_secret(self.key_path)
        logger.info("Generated new vault key at %s", self.key_path)
        return key

    @staticmethod
    def _chmod_secret(path: Path) -> None:
        try:
            os.chmod(path, 0o600)
        except OSError:
            # no effect on Windows
            pass

    def _load(self) -> dict[str, str]:
        if not self.vault_path.exists():
            return {}
        blob = self.vault_path.read_bytes()
        if not blob:
            return {}
        try:
            decrypted = self._fernet.decrypt(blob)
        except InvalidToken as exc:
            raise VaultUnreadableError(
                f"Vault at {self.vault_path} cannot be decrypted with "
                f"key {self.key_path}. The key file may have changed or the "
                f"vault is corrupted. Delete both files to start fresh "
                f"(you'll lose stored secrets)."
            ) from exc
        try:
            obj = json.loads(decrypted.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise VaultUnreadableError(
                f"Vault payload at {self.vault_path} is not valid JSON."
            ) from exc
        if not isinstance(obj, dict):
            raise VaultUnreadableError("Vault payload is not a JSON object.")
        return {str(k): str(v) for k, v in obj.items()}

    def _save(self) -> None:
        self.vault_path.parent.mkdir(parents=True, exist_ok=True)
        encrypted = self._fernet.encrypt(json.dumps(self._data).encode("utf-8"))
        tmp = self.vault_path.with_suffix(self.vault_path.suffix + ".tmp")
        tmp.write_bytes(encrypted)
        os.replace(tmp, self.vault_path)
        self._chmod_secret(self.vault_path)

    def get(self, key: str) -> str | None:
        val = self._data.get(key)
        return val if val else None

    def is_set(self, key: str) -> bool:
        return bool(self._data.get(key))

    def set(self, key: str, value: str) -> None:
        if not key:
            raise ValueError("key must be non-empty")
        if value is None:
            raise ValueError("value must not be None; use delete() to clear")
        self._data[key] = str(value)
        self._save()

    def set_many(self, items: dict[str, str | None]) -> list[str]:
        changed: list[str] = []
        for k, v in items.items():
            if v is None:
                continue
            v_str = str(v)
            if v_str == "":
                # empty means the user didn't change it
                continue
            if self._data.get(k) == v_str:
                continue
            self._data[k] = v_str
            changed.append(k)
        if changed:
            self._save()
        return changed

    def delete(self, key: str) -> bool:
        if key in self._data:
            del self._data[key]
            self._save()
            return True
        return False

    def status(self, keys: Iterable[str] = SECRET_KEYS) -> dict[str, bool]:
        return {k: self.is_set(k) for k in keys}

    def keys(self) -> list[str]:
        return list(self._data.keys())


_default_vault: SettingsVault | None = None


def get_default_vault() -> SettingsVault:
    global _default_vault
    if _default_vault is None:
        _default_vault = SettingsVault()
    return _default_vault


def reset_default_vault_for_tests() -> None:
    global _default_vault
    _default_vault = None


# vault first, then env, never crashes at startup
def resolve_secret(key: str, env_var: str | None = None, default: str = "") -> str:
    try:
        v = get_default_vault().get(key)
        if v:
            return v
    except Exception as exc:  # pragma: no cover
        logger.warning("Vault unreadable, falling back to env: %s", exc)
    if env_var:
        return os.getenv(env_var, default)
    return default
