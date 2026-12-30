"""API key authentication and authorisation helpers for AgntSpark Core.

Static API-key validation, role checks, and FastAPI dependencies
(``require_auth``, ``require_permission``) for applications that opt in.
The runtime-contract server in ``agntspark_core.server`` leaves them unregistered.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from enum import IntEnum
from typing import Any

from fastapi import Depends, HTTPException, Request, Security
from fastapi.security import APIKeyHeader

from .exceptions import AuthenticationError, AuthorisationError

# ── Roles & permissions ──────────────────────────────────────────────


class Role(IntEnum):
    """Privilege levels, ordered so higher values include lower ones."""

    VIEWER = 0
    OPERATOR = 1
    ADMIN = 2

    def can(self, other: Role) -> bool:
        return self >= other


# Maps of permission strings → minimum required role.
_PERMISSIONS: dict[str, Role] = {
    "agent:create": Role.OPERATOR,
    "agent:start": Role.OPERATOR,
    "agent:stop": Role.OPERATOR,
    "agent:delete": Role.ADMIN,
    "agent:read": Role.VIEWER,
    "pipeline:run": Role.OPERATOR,
    "pipeline:create": Role.ADMIN,
    "runtime:scale": Role.ADMIN,
    "metrics:read": Role.VIEWER,
    "config:read": Role.VIEWER,
    "config:write": Role.ADMIN,
}


class APIKey:
    """An API key with associated principal, roles, and metadata.

    The ``key_hash`` is a SHA-256 hex digest; the raw key is never stored.
    """

    __slots__ = ("principal", "key_hash", "roles", "metadata")

    def __init__(
        self,
        principal: str,
        key: str,
        *,
        roles: list[Role] | None = None,
        metadata: dict[str, str] | None = None,
    ) -> None:
        self.principal = principal
        self.key_hash = self._hash(key)
        self.roles = roles or [Role.VIEWER]
        self.metadata = metadata or {}

    @staticmethod
    def _hash(raw_key: str) -> str:
        return hashlib.sha256(raw_key.encode()).hexdigest()

    def matches(self, raw_key: str) -> bool:
        expected = bytes.fromhex(self.key_hash)
        actual = bytes.fromhex(self._hash(raw_key))
        return hmac.compare_digest(expected, actual)

    @property
    def highest_role(self) -> Role:
        return max(self.roles) if self.roles else Role.VIEWER

    def has_permission(self, permission: str) -> bool:
        required = _PERMISSIONS.get(permission)
        if required is None:
            return False
        return self.highest_role.can(required)

    def to_dict(self) -> dict[str, Any]:
        return {
            "principal": self.principal,
            "key_hash": self.key_hash[:12] + "…",
            "roles": [r.name for r in self.roles],
            "metadata": self.metadata,
        }

    @classmethod
    def generate(
        cls,
        principal: str,
        *,
        roles: list[Role] | None = None,
        prefix: str = "agnt",
    ) -> tuple[APIKey, str]:
        """Create a new API key with a cryptographically random secret.

        Returns the :class:`APIKey` object and the **raw** key string
        (only available at creation time).
        """
        raw_key = f"{prefix}_{secrets.token_urlsafe(32)}"
        return cls(principal, raw_key, roles=roles), raw_key


class APIKeyStore:
    """In-memory store of API keys.

    For production deployments, swap this for a Redis-backed store by
    subclassing and overriding ``_lookup``.
    """

    def __init__(self) -> None:
        self._keys: dict[str, APIKey] = {}  # principal → key object

    def register(self, key: APIKey) -> None:
        self._keys[key.principal] = key

    def register_raw(
        self,
        principal: str,
        raw_key: str,
        *,
        roles: list[Role] | None = None,
    ) -> APIKey:
        key = APIKey(principal, raw_key, roles=roles)
        self.register(key)
        return key

    def revoke(self, principal: str) -> None:
        self._keys.pop(principal, None)

    def _lookup(self, raw_key: str) -> APIKey | None:
        for k in self._keys.values():
            if k.matches(raw_key):
                return k
        return None

    def authenticate(self, raw_key: str) -> APIKey:
        if not raw_key:
            raise AuthenticationError("No API key provided.")
        key = self._lookup(raw_key)
        if key is None:
            raise AuthenticationError("Invalid API key.")
        return key

    def authorize(self, key: APIKey, permission: str) -> None:
        if not key.has_permission(permission):
            raise AuthorisationError(key.principal, permission)


# ── FastAPI integration ───────────────────────────────────────────────

# Singleton store — in practice inject via app.state or dependency override.
_store: APIKeyStore = APIKeyStore()

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_api_key_store(request: Request) -> APIKeyStore:
    """Return the APIKeyStore attached to ``app.state.api_key_store``
    or the global singleton as a fallback."""
    return getattr(request.app.state, "api_key_store", None) or _store


def require_auth(
    request: Request,
    api_key: str = Security(_api_key_header),
) -> APIKey:
    """FastAPI dependency that validates the X-API-Key header."""
    store = get_api_key_store(request)
    try:
        return store.authenticate(api_key or "")
    except AuthenticationError:
        raise HTTPException(status_code=401, detail="Invalid or missing API key.") from None


def require_permission(permission: str) -> Any:  # FastAPI dependency factory
    """Return a FastAPI dependency that checks the given permission.

    Usage::

        @app.post("/agents", dependencies=[Depends(require_permission("agent:create"))])
        def create_agent(...): ...
    """

    def _check(
        request: Request,
        key: APIKey = Depends(require_auth),  # noqa: B008 — FastAPI dependency idiom
    ) -> APIKey:
        store = get_api_key_store(request)
        try:
            store.authorize(key, permission)
        except AuthorisationError:
            raise HTTPException(
                status_code=403,
                detail=f"Insufficient permissions for {permission!r}.",
            ) from None
        return key

    return _check


__all__ = [
    "Role",
    "APIKey",
    "APIKeyStore",
    "get_api_key_store",
    "require_auth",
    "require_permission",
]
