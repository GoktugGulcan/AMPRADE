"""
Encrypted on-disk vault for user-supplied secrets (Binance keys, news API keys,
Telegram tokens, etc.) entered through the dashboard.

Design goals
------------
1.  Zero env-file editing. The user types secrets into the UI; the API stores
    them here. `.env` remains an optional escape hatch for power users.
2.  Symmetric encryption at rest using Fernet (AES-128-CBC + HMAC-SHA256).
3.  Single-user desktop product trade-off: the master key lives in
    ``data/.vault_key`` with 0600 perms. Anyone with disk access can decrypt;
    that's acceptable for a personal trading bot. Power users can replace the
    key file with one derived from a passphrase if they want stronger custody.
4.  Atomic writes (tmp + replace) so a crash mid-save can't corrupt the vault.

The vault never logs values. Reads are returned as plain strings; the API
layer is responsible for redacting before sending to the frontend.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Iterable

from cryptography.fernet import Fernet, InvalidToken

logger = logging.getLogger(__name__)

DEFAULT_VAULT_PATH = Path("data") / "secrets.enc"
DEFAULT_KEY_PATH = Path("data") / ".vault_key"

# Canonical list of keys the dashboard knows about. Used for status/redaction.
SECRET_KEYS: tuple[str, ...] = (
    "binance_api_key",
    "binance_api_secret",
    "cryptopanic_api_key",
    "news_api_key",
    "telegram_bot_token",
    "telegram_chat_id",
)


class VaultUnreadableError(RuntimeError):
    """Raised when the vault file exists but cannot be decrypted."""


class SettingsVault:
    """Encrypted key/value store for runtime secrets.

    Thread-safe for the typical single-process API server: every mutation
    rewrites the whole file atomically. Not safe under concurrent writers
    from multiple processes — use one vault per process.
    """

    def __init__(
        self,
        vault_path: Path | str | None = None,
        key_path: Path | str | None = None,
    ) -> None:
        self.vault_path = Path(vault_path or DEFAULT_VAULT_PATH)
        self.key_path = Path(key_path or DEFAULT_KEY_PATH)
        self._fernet = Fernet(self._load_or_create_key())
        self._data: dict[str, str] = self._load()

    # ------------------------------------------------------------------ #
    # Key + file management
    # ------------------------------------------------------------------ #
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
            # Windows ignores POSIX modes; ACL hardening would be nicer but
            # is out of scope for a single-user desktop product.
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

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def get(self, key: str) -> str | None:
        """Return the stored value or ``None`` if unset/empty."""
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
        """Bulk update. Skips empty/None values and unchanged entries.

        Returns the list of keys that were actually written.
        """
        changed: list[str] = []
        for k, v in items.items():
            if v is None:
                continue
            v_str = str(v)
            if v_str == "":
                # Treat empty string as "leave alone" rather than "clear" — the
                # frontend sends '' for redacted fields the user didn't touch.
                continue
            if self._data.get(k) == v_str:
                continue
            self._data[k] = v_str
            changed.append(k)
        if changed:
            self._save()
        return changed

    def delete(self, key: str) -> bool:
        """Remove a key. Returns True if it existed."""
        if key in self._data:
            del self._data[key]
            self._save()
            return True
        return False

    def status(self, keys: Iterable[str] = SECRET_KEYS) -> dict[str, bool]:
        """Redacted view: which canonical keys have values set?"""
        return {k: self.is_set(k) for k in keys}

    def keys(self) -> list[str]:
        return list(self._data.keys())


_default_vault: SettingsVault | None = None


def get_default_vault() -> SettingsVault:
    """Process-wide singleton. Lazy so tests can construct their own."""
    global _default_vault
    if _default_vault is None:
        _default_vault = SettingsVault()
    return _default_vault


def reset_default_vault_for_tests() -> None:
    global _default_vault
    _default_vault = None


def resolve_secret(key: str, env_var: str | None = None, default: str = "") -> str:
    """Vault-first secret lookup with env-var fallback.

    Used by ``config.py`` so the user can supply secrets via UI *or* .env.
    Vault wins when both are set so a UI change isn't shadowed by a stale
    env value. If the vault can't be opened for any reason, we silently
    fall back to env — config-time failures should never crash startup.
    """
    try:
        v = get_default_vault().get(key)
        if v:
            return v
    except Exception as exc:  # pragma: no cover — defensive
        logger.warning("Vault unreadable, falling back to env: %s", exc)
    if env_var:
        return os.getenv(env_var, default)
    return default
