"""
core/security/cors.py
Strict environment-driven CORS origin configuration for Moon AI FastAPI backend.

Security Guarantees:
  - Prohibits wildcard '*' origins whenever allow_credentials=True.
  - Production defaults fail closed (empty allowlist unless explicitly configured).
  - Local development origins are only added in explicit non-production development mode.
"""
from __future__ import annotations

import os
import urllib.parse
from typing import List, Mapping, Optional

_LOCAL_DEV_ORIGINS = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
)

_PRODUCTION_CLOUD_ENV_VARS = (
    "SPACE_ID",
    "HF_SPACE_ID",
    "SPACES_ZERO_GPU",
    "RENDER",
    "RAILWAY_ENVIRONMENT",
    "FLY_APP_NAME",
    "HEROKU_APP_NAME",
)


class CORSConfigurationError(ValueError):
    """Raised when CORS origin configuration violates credentialed origin safety rules."""


def is_production_runtime(environ: Optional[Mapping[str, str]] = None) -> bool:
    """Returns True if running in an explicit production/staging or hosted cloud container."""
    env = os.environ if environ is None else environ
    moon_env = str(env.get("MOON_ENV") or "").strip().lower()
    if moon_env in ("production", "prod", "staging"):
        return True
    if any(str(env.get(k) or "").strip() for k in _PRODUCTION_CLOUD_ENV_VARS):
        return True
    return False


def parse_cors_origins(raw_origins: str) -> List[str]:
    """Parses and strictly validates a comma-separated list of HTTP/HTTPS CORS origins."""
    origins: List[str] = []
    for item in str(raw_origins or "").split(","):
        cand = item.strip().rstrip("/")
        if not cand:
            continue
        if "*" in cand:
            raise CORSConfigurationError(
                "Wildcard CORS origins ('*') are strictly prohibited with credentialed requests."
            )
        parsed = urllib.parse.urlsplit(cand)
        if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
            raise CORSConfigurationError(f"Invalid CORS origin '{cand}': expected http(s)://host[:port].")
        if parsed.username or parsed.password or parsed.path or parsed.query or parsed.fragment:
            raise CORSConfigurationError(
                f"Invalid CORS origin '{cand}': origin must not contain credentials, path, query, or fragment."
            )
        port_part = f":{parsed.port}" if parsed.port else ""
        host = parsed.hostname.lower()
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        normalized = f"{parsed.scheme.lower()}://{host}{port_part}"
        if normalized not in origins:
            origins.append(normalized)
    return origins


def get_allowed_cors_origins(environ: Optional[Mapping[str, str]] = None) -> List[str]:
    """
    Computes explicit CORS allowed origins from environment configuration.
    Fails closed (`[]`) when no explicit origins are configured in production.
    """
    env = os.environ if environ is None else environ
    configured: List[str] = []
    for var_name in ("MOON_CORS_ORIGINS", "FRONTEND_ORIGIN", "VERCEL_PRODUCTION_ORIGIN"):
        raw = str(env.get(var_name) or "").strip()
        if raw:
            for origin in parse_cors_origins(raw):
                if origin not in configured:
                    configured.append(origin)

    if not is_production_runtime(env):
        moon_env = str(env.get("MOON_ENV") or "").strip().lower()
        allow_local_flag = str(env.get("MOON_CORS_ALLOW_LOCALHOST") or "").strip().lower() in ("1", "true", "yes")
        if moon_env in ("development", "dev", "local", "test") or allow_local_flag:
            for dev_origin in _LOCAL_DEV_ORIGINS:
                if dev_origin not in configured:
                    configured.append(dev_origin)

    return configured
