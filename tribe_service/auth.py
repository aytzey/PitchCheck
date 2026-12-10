"""Lightweight optional auth for the shared PitchServer runtime."""
from __future__ import annotations

import argparse
import base64
from contextlib import contextmanager
import fcntl
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


HASH_ITERATIONS = 210_000
MIN_PASSWORD_LENGTH = 8
DEFAULT_SESSION_TTL_SECONDS = 24 * 60 * 60


class AuthError(Exception):
    """Base auth error."""


class AuthConfigurationError(AuthError):
    """Auth is enabled but the seed/state is missing."""


class InvalidCredentialsError(AuthError):
    """Username/password or token is invalid."""


class InvalidCredentialUpdateError(AuthError):
    """Credential update payload is invalid."""


@dataclass
class Session:
    username: str
    expires_at: float


@dataclass(frozen=True)
class AgentToken:
    name: str
    digest: str


def auth_required() -> bool:
    return _env_bool("PITCHSERVER_AUTH_REQUIRED")


def auth_file_path() -> Path:
    return Path(os.getenv("PITCHSERVER_AUTH_FILE", "/auth/pitchserver_auth.json"))


def _env_bool(key: str) -> bool:
    return os.getenv(key, "").strip().lower() in {"1", "true", "yes", "on"}


def _now() -> float:
    return time.time()


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _session_ttl_seconds() -> int:
    raw = os.getenv("PITCHSERVER_SESSION_TTL_SECONDS", "").strip()
    if not raw:
        return DEFAULT_SESSION_TTL_SECONDS
    try:
        return max(300, int(raw))
    except ValueError:
        return DEFAULT_SESSION_TTL_SECONDS


def _normalize_username(username: str | None) -> str:
    value = (username or "").strip()
    if not 3 <= len(value) <= 64:
        raise InvalidCredentialUpdateError("Username must be 3-64 characters.")
    if any(character.isspace() for character in value):
        raise InvalidCredentialUpdateError("Username cannot contain whitespace.")
    return value


def _validate_password(password: str | None) -> str:
    value = password or ""
    if len(value) < MIN_PASSWORD_LENGTH:
        raise InvalidCredentialUpdateError(
            f"Password must be at least {MIN_PASSWORD_LENGTH} characters."
        )
    if any(character in value for character in "\r\n"):
        raise InvalidCredentialUpdateError("Password cannot contain line breaks.")
    return value


def _hash_password(password: str, salt: bytes | None = None) -> dict[str, Any]:
    salt = salt or secrets.token_bytes(24)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, HASH_ITERATIONS)
    return {
        "algorithm": "pbkdf2_sha256",
        "iterations": HASH_ITERATIONS,
        "salt": base64.b64encode(salt).decode("ascii"),
        "hash": base64.b64encode(digest).decode("ascii"),
    }


def _verify_password(password: str, state: dict[str, Any]) -> bool:
    try:
        salt = base64.b64decode(str(state["salt"]))
        expected = base64.b64decode(str(state["hash"]))
        iterations = int(state.get("iterations") or HASH_ITERATIONS)
    except Exception:
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(actual, expected)


class AuthStore:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._sessions: dict[str, Session] = {}
        self._agent_lock = threading.Lock()
        self._agent_file: tuple[Path, int, int] | None = None
        self._agent_digests: dict[str, str] = {}

    def status(self) -> dict[str, Any]:
        try:
            has_password = bool(self._read_state().get("username"))
        except (OSError, ValueError):
            has_password = auth_file_path().exists()
        configured = has_password or bool(
            os.getenv("PITCHSERVER_AUTH_SEED_USERNAME")
            and os.getenv("PITCHSERVER_AUTH_SEED_PASSWORD")
        )
        return {"required": auth_required(), "configured": configured}

    def login(self, username: str, password: str) -> dict[str, Any]:
        with self._lock:
            if not auth_required():
                token = self._create_session("dev")
                return self._session_response("dev", token)
            state = self._ensure_state()
            if username.strip() != state.get("username") or not _verify_password(password, state):
                raise InvalidCredentialsError("Invalid PitchServer username or password.")
            token = self._create_session(str(state["username"]))
            return self._session_response(str(state["username"]), token)

    def verify_token(self, token: str | None) -> str:
        if token and token.startswith("pk_"):
            raise InvalidCredentialsError("Invalid or expired PitchServer auth token.")
        if not auth_required():
            return "dev"
        if not token:
            raise InvalidCredentialsError("Missing PitchServer auth token.")
        with self._lock:
            self._prune_expired_sessions()
            session = self._sessions.get(token)
            if not session:
                raise InvalidCredentialsError("Invalid or expired PitchServer auth token.")
            return session.username

    def logout(self, token: str | None) -> None:
        with self._lock:
            self._sessions.pop(token, None)

    def change_credentials(
        self,
        *,
        token: str | None,
        current_password: str,
        new_username: str,
        new_password: str,
    ) -> dict[str, Any]:
        if not auth_required():
            raise AuthConfigurationError("PitchServer auth is not enabled.")
        username = self.verify_token(token)
        next_username = _normalize_username(new_username)
        next_password = _validate_password(new_password)
        with self._lock, self._state_write_lock():
            state = self._read_state()
            if username != state.get("username") or not _verify_password(current_password, state):
                raise InvalidCredentialsError("Current PitchServer password is incorrect.")
            now = _now_iso()
            updated = {
                **state,
                "username": next_username,
                **_hash_password(next_password),
                "created_at": state.get("created_at") or now,
                "updated_at": now,
            }
            self._write_state(updated)
            self._sessions.clear()
            new_token = self._create_session(next_username)
            return self._session_response(next_username, new_token)

    def verify_agent_token(self, token: str | None) -> AgentToken:
        if not token or not re.fullmatch(r"pk_[A-Za-z0-9_-]{43}", token):
            raise InvalidCredentialsError("Invalid or missing agent token.")
        digest = hashlib.sha256(token.encode("ascii")).hexdigest()
        with self._agent_lock:
            path = auth_file_path()
            try:
                stat = path.stat()
                identity = (path, stat.st_mtime_ns, stat.st_ino)
                if self._agent_file != identity:
                    tokens = self._read_state().get("agent_tokens", {})
                    self._agent_digests = {name: row["digest"] for name, row in tokens.items()}
                    self._agent_file = identity
                matched = None
                for name, stored in self._agent_digests.items():
                    if hmac.compare_digest(digest, stored):
                        matched = AgentToken(name, digest)
                if matched is not None:
                    return matched
            except (AttributeError, KeyError, OSError, TypeError, ValueError) as exc:
                self._agent_file = None
                self._agent_digests = {}
                raise InvalidCredentialsError("Invalid or missing agent token.") from exc
        raise InvalidCredentialsError("Invalid or missing agent token.")

    def add_agent_token(self, name: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", name):
            raise InvalidCredentialUpdateError("Use 1-64 letters, digits, dots, underscores or hyphens, starting with a letter or digit.")
        token = "pk_" + secrets.token_urlsafe(32)
        with self._state_write_lock():
            state = self._read_state()
            tokens = state.setdefault("agent_tokens", {})
            if name in tokens:
                raise InvalidCredentialUpdateError("An agent token with that name already exists.")
            tokens[name] = {"digest": hashlib.sha256(token.encode("ascii")).hexdigest(), "created_at": _now_iso()}
            self._write_state(state)
        return token

    def list_agent_tokens(self) -> dict[str, str]:
        return {name: row["created_at"] for name, row in self._read_state().get("agent_tokens", {}).items()}

    def revoke_agent_token(self, name: str) -> None:
        with self._state_write_lock():
            state = self._read_state()
            if state.get("agent_tokens", {}).pop(name, None) is None:
                raise InvalidCredentialUpdateError("No agent token with that name.")
            self._write_state(state)

    def _read_state(self) -> dict[str, Any]:
        try:
            state = json.loads(auth_file_path().read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        if not isinstance(state, dict):
            raise ValueError("Auth state must be a JSON object.")
        return state

    @contextmanager
    def _state_write_lock(self):
        path = auth_file_path()
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(path.with_name(f".{path.name}.lock"), os.O_RDWR | os.O_CREAT, 0o600)
        with os.fdopen(fd, "rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def _ensure_state(self) -> dict[str, Any]:
        state = self._read_state()
        if state.get("username"):
            return state

        username = _normalize_username(os.getenv("PITCHSERVER_AUTH_SEED_USERNAME"))
        password = _validate_password(os.getenv("PITCHSERVER_AUTH_SEED_PASSWORD"))
        with self._state_write_lock():
            state = self._read_state()
            if not state.get("username"):
                now = _now_iso()
                state.update(username=username, **_hash_password(password), created_at=now, updated_at=now)
                self._write_state(state)
            return state

    def _write_state(self, state: dict[str, Any]) -> None:
        path = auth_file_path()
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp")
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
        with os.fdopen(os.open(tmp, flags, 0o600), "w", encoding="utf-8") as handle:
            json.dump(state, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(tmp, path)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass

    def _create_session(self, username: str) -> str:
        with self._lock:
            self._prune_expired_sessions()
            while len(self._sessions) >= 128:
                self._sessions.pop(next(iter(self._sessions)))
            token = secrets.token_urlsafe(32)
            self._sessions[token] = Session(
                username=username,
                expires_at=_now() + _session_ttl_seconds(),
            )
            return token

    def _session_response(self, username: str, token: str) -> dict[str, Any]:
        session = self._sessions[token]
        return {
            "ok": True,
            "username": username,
            "token": token,
            "expires_at": int(session.expires_at),
        }

    def _prune_expired_sessions(self) -> None:
        now = _now()
        expired = [token for token, session in self._sessions.items() if session.expires_at <= now]
        for token in expired:
            self._sessions.pop(token, None)


AUTH_STORE = AuthStore()


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage PitchServer agent tokens.")
    commands = parser.add_subparsers(dest="command", required=True)
    token = commands.add_parser("token").add_subparsers(dest="action", required=True)
    token.add_parser("add").add_argument("name")
    token.add_parser("list")
    token.add_parser("revoke").add_argument("name")
    args = parser.parse_args()
    try:
        if args.action == "add":
            print(AUTH_STORE.add_agent_token(args.name))
        elif args.action == "list":
            for name, created in sorted(AUTH_STORE.list_agent_tokens().items()):
                print(f"{name}\t{created}")
        else:
            AUTH_STORE.revoke_agent_token(args.name)
    except AuthError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
