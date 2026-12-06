"""
core/security/secret_hygiene.py
Shared secret hygiene, redacted URL formatting, environment loading, and repository
credential scanning utilities for Moon AI.

Chief ML Systems Architect: Prem Gaikwad (India 🇮🇳)
Ownership Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY
"""
from __future__ import annotations

import os
import re
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple


class MissingDatabaseURLError(RuntimeError):
    """Raised when a database URL is missing, empty, or still uses template placeholders."""


_PLACEHOLDER_MARKERS = (
    "<",
    ">",
    "your_",
    "_here",
    "example",
    "placeholder",
    "changeme",
    "replace_me",
)


@dataclass(frozen=True)
class SecretScanFinding:
    """Redacted metadata for a credential/secret match (never stores raw secret values)."""
    rule: str
    file_path: str
    line_number: int
    is_synthetic_fixture: bool
    severity: str  # 'CRITICAL' | 'HIGH' | 'INFO'
    redacted_preview: str


_SECRET_RULES: List[Tuple[str, re.Pattern[str], str]] = [
    (
        "POSTGRES_LIVE_CREDENTIAL",
        re.compile(
            r"postgres(?:ql)?://(?!(?:user|invalid_user|username|postgres|myuser|<|\[|\$\{))[A-Za-z0-9_.-]+:[^@\s\"'\\]{6,}@[A-Za-z0-9.-]+"
        ),
        "CRITICAL",
    ),
    (
        "GITHUB_TOKEN",
        re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
        "CRITICAL",
    ),
    (
        "HUGGINGFACE_TOKEN",
        re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
        "CRITICAL",
    ),
    (
        "SECRET_API_KEY_SK",
        re.compile(r"\bsk_(?:live|test)_[A-Za-z0-9]{16,}\b|\bsk-proj-[A-Za-z0-9_-]{20,}\b|\bsk-[a-zA-Z0-9_-]{20,}\b"),
        "CRITICAL",
    ),
    (
        "GOOGLE_API_KEY",
        re.compile(r"\bAIzaSy[0-9A-Za-z_-]{25,}\b"),
        "CRITICAL",
    ),
    (
        "AWS_ACCESS_KEY_ID",
        re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
        "CRITICAL",
    ),
    (
        "PRIVATE_KEY_BLOCK",
        re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |PGP )?PRIVATE KEY-----"),
        "CRITICAL",
    ),
    (
        "NGROK_AUTHTOKEN_LITERAL",
        re.compile(
            r"NGROK_AUTHTOKEN[\"\x27]?\s*[:=]\s*[\"\x27](?!your_|<|REPLACE|\$\{|os\.environ)[A-Za-z0-9_-]{20,}[\"\x27]",
            re.IGNORECASE,
        ),
        "HIGH",
    ),
    (
        "BRAVE_SEARCH_KEY_LITERAL",
        re.compile(
            r"BRAVE_SEARCH_API_KEY[\"\x27]?\s*[:=]\s*[\"\x27](?!your_|<|REPLACE|\$\{|os\.environ)[A-Za-z0-9_-]{12,}[\"\x27]",
            re.IGNORECASE,
        ),
        "HIGH",
    ),
    (
        "CLERK_PUBLISHABLE_KEY",
        re.compile(r"\bpk_(?:live|test)_[A-Za-z0-9]{16,}\b"),
        "INFO",
    ),
]

_SYNTHETIC_FIXTURE_MARKERS = (
    "1234567890",
    "abcdef123456",
    "akiaiosfodnn7example",
    "user:pass@",
    "invalid_user:invalid_pass@",
    "<db_user>",
    "<db_password>",
    "your_",
    "_here",
    "placeholder",
)


def load_dotenv_defaults(env_path: str | Path) -> int:
    """
    Loads KEY=VALUE entries from a local .env file into os.environ using setdefault.
    Never overwrites variables already explicitly provided by the process environment.
    """
    p = Path(env_path)
    if not p.is_file():
        return 0
    loaded = 0
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        k = key.strip()
        v = val.strip()
        if len(v) >= 2 and ((v[0] == '"' and v[-1] == '"') or (v[0] == "'" and v[-1] == "'")):
            v = v[1:-1]
        if k:
            os.environ.setdefault(k, v)
            loaded += 1
    return loaded


def redact_database_url(db_url: Optional[str]) -> str:
    """
    Returns a safe display form of a database URL with username and password removed.
    Never echoes raw credentials into stdout, logs, or tracebacks.
    """
    raw = str(db_url or "").strip()
    if not raw:
        return "<unset>"
    if raw.startswith("sqlite://"):
        return raw
    try:
        parsed = urllib.parse.urlsplit(raw)
        if not parsed.scheme or not parsed.hostname:
            return "[REDACTED_DATABASE_URL]"
        host_port = parsed.hostname
        if ":" in host_port and not host_port.startswith("["):
            host_port = f"[{host_port}]"
        if parsed.port:
            host_port = f"{host_port}:{parsed.port}"
        netloc = f"***:***@{host_port}" if (parsed.username is not None or parsed.password is not None) else host_port
        return urllib.parse.urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, ""))
    except Exception:
        return "[REDACTED_DATABASE_URL]"


def is_placeholder_database_url(db_url: Optional[str]) -> bool:
    """Returns True when a database URL is empty or clearly an unconfigured template."""
    raw = str(db_url or "").strip()
    if not raw:
        return True
    low = raw.lower()
    if any(marker in low for marker in _PLACEHOLDER_MARKERS):
        return True
    if raw.startswith(("postgresql://", "postgres://")):
        try:
            parsed = urllib.parse.urlsplit(raw)
            host = (parsed.hostname or "").lower()
            user = (parsed.username or "").lower()
            pwd = (parsed.password or "").lower()
            if not host or host in ("localhost.example", "neon-host"):
                return True
            if user in ("user", "db_user", "username") and pwd in ("pass", "password", "db_password"):
                return True
        except Exception:
            return True
    return False


def resolve_required_database_url(
    env_var: str = "DATABASE_URL",
    *,
    fallback_env_vars: Sequence[str] = (),
    env_file: Optional[str | Path] = None,
    allow_sqlite: bool = False,
) -> str:
    """
    Resolves a database URL exclusively from environment configuration.
    Never supplies any hardcoded production host or credential fallback.
    """
    if env_file is not None:
        load_dotenv_defaults(env_file)

    raw_val = ""
    chosen_var = env_var
    for candidate in (env_var, *fallback_env_vars):
        val = os.environ.get(candidate, "").strip()
        if val:
            raw_val = val
            chosen_var = candidate
            break

    if not raw_val or is_placeholder_database_url(raw_val):
        raise MissingDatabaseURLError(
            f"{env_var} is not configured (or still uses placeholder values). "
            "Set a valid DATABASE_URL in your environment or local .env file "
            "(see .env.example); hardcoded fallback credentials are prohibited."
        )

    allowed_schemes = ("postgresql://", "postgres://", "sqlite://") if allow_sqlite else ("postgresql://", "postgres://")
    if not raw_val.startswith(allowed_schemes):
        expected = ", ".join(allowed_schemes)
        raise MissingDatabaseURLError(
            f"{chosen_var} uses an unsupported scheme. Expected one of: {expected}."
        )

    if raw_val.startswith("postgres://"):
        raw_val = "postgresql://" + raw_val[len("postgres://"):]
    return raw_val


def _is_synthetic_match(file_path: str, line_text: str, matched_value: str) -> bool:
    norm_path = str(file_path or "").replace("\\", "/").lstrip("./")
    low_match = matched_value.lower()
    low_line = line_text.lower()
    if any(m in low_match for m in _SYNTHETIC_FIXTURE_MARKERS):
        return True
    if ".env.example" in norm_path:
        return True
    if norm_path.startswith("tests/"):
        # Synthetic fixtures in unit tests are explicitly non-production test data.
        return True
    if "example" in low_line and "pk_test_your_" in low_line:
        return True
    return False


def scan_text_for_secrets(
    text: str,
    *,
    file_path: str = "",
    include_publishable_info: bool = True,
) -> List[SecretScanFinding]:
    """
    Scans text for hardcoded credentials and classifies clearly synthetic test fixtures
    separately from real credential exposures without returning raw secret strings.
    """
    findings: List[SecretScanFinding] = []
    if not text:
        return findings

    for idx, line in enumerate(text.splitlines(), 1):
        for rule, pat, severity in _SECRET_RULES:
            if not include_publishable_info and severity == "INFO":
                continue
            m = pat.search(line)
            if not m:
                continue
            matched = m.group(0)
            is_synth = _is_synthetic_match(file_path, line, matched)
            eff_sev = "INFO" if is_synth and severity != "INFO" else severity
            findings.append(
                SecretScanFinding(
                    rule=rule,
                    file_path=file_path,
                    line_number=idx,
                    is_synthetic_fixture=is_synth,
                    severity=eff_sev,
                    redacted_preview=f"[{rule}:REDACTED]",
                )
            )
    return findings


def scan_files_for_real_secrets(file_paths: Iterable[str | Path]) -> List[SecretScanFinding]:
    """Scans a collection of workspace files and returns non-synthetic HIGH/CRITICAL findings."""
    real_findings: List[SecretScanFinding] = []
    for fp in file_paths:
        p = Path(fp)
        if not p.is_file():
            continue
        try:
            content = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for item in scan_text_for_secrets(content, file_path=str(fp), include_publishable_info=False):
            if not item.is_synthetic_fixture and item.severity in ("CRITICAL", "HIGH"):
                real_findings.append(item)
    return real_findings
