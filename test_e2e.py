"""
test_e2e.py
End-to-end session persistence smoke verification script for Moon AI.

Security & Isolation Rules:
  - Uses an isolated temporary SQLite database by default so ordinary checks never
    touch the production Neon PostgreSQL database.
  - Optional PostgreSQL verification mode (`--mode postgres`) reads TEST_DATABASE_URL
    or DATABASE_URL exclusively from environment configuration; hardcoded fallback
    credentials are strictly prohibited.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Optional, Sequence

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.security.secret_hygiene import (  # noqa: E402
    MissingDatabaseURLError,
    redact_database_url,
    resolve_required_database_url,
)


def _import_database_class():
    """Imports webapp.database.Database without auto-connecting to live Neon when initializing locally."""
    if "webapp.database" in sys.modules:
        return sys.modules["webapp.database"].Database
    prev = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = "sqlite:///:memory:"
    try:
        from webapp.database import Database
        return Database
    finally:
        if prev is None:
            os.environ.pop("DATABASE_URL", None)
        else:
            os.environ["DATABASE_URL"] = prev


def verify_isolated_sqlite_persistence() -> dict:
    """Verifies session + message CRUD cleanly against an isolated temporary SQLite database."""
    Database = _import_database_class()
    with tempfile.TemporaryDirectory(prefix="moon_e2e_sqlite_") as tmp_dir:
        db_file = Path(tmp_dir) / "e2e_isolated.sqlite"
        isolated_url = f"sqlite:///{db_file.as_posix()}"
        db = Database(db_path=str(db_file), db_url=isolated_url)
        sid = db.create_session(title="Isolated SQLite E2E Verification", user_id="e2e_isolated_user")
        db.add_message(sid, "user", "Verify isolated DB persistence", user_id="e2e_isolated_user")
        sessions = db.list_sessions(user_id="e2e_isolated_user")
        messages = db.get_session_messages(sid)
        if not sessions or not messages:
            raise AssertionError("Isolated SQLite verification failed to read back created records.")
        return {
            "mode": "sqlite",
            "target": redact_database_url(isolated_url),
            "sessions_verified": len(sessions),
            "messages_verified": len(messages),
        }


def verify_postgres_with_api(
    *,
    api_base_url: str,
    db_url: str,
    cleanup: bool = True,
) -> dict:
    """Verifies FastAPI session persistence against an explicitly supplied PostgreSQL test DB."""
    import psycopg

    safe_target = redact_database_url(db_url)
    print(f"--- 1. Testing FastAPI Session Creation ({api_base_url}) ---")
    req_data = json.dumps({"title": "Neon + Clerk E2E Verification", "user_id": "clerk_user_live_test"}).encode("utf-8")
    req = urllib.request.Request(
        f"{api_base_url.rstrip('/')}/api/sessions",
        data=req_data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        res = json.loads(resp.read().decode("utf-8"))
        session_id = res["session_id"]
        print(f"Created Session via FastAPI: id={session_id}, title={res['title']}")

    print(f"\n--- 2. Querying PostgreSQL ({safe_target}) ---")
    with psycopg.connect(db_url) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id, user_id, title, created_at FROM sessions WHERE id = %s;", (session_id,))
            row = cur.fetchone()
            if row is None:
                raise AssertionError(f"Session {session_id} was not persisted in PostgreSQL.")
            cur.execute("SELECT count(*) FROM sessions;")
            total_sessions = cur.fetchone()[0]
            cur.execute("SELECT count(*) FROM messages;")
            total_messages = cur.fetchone()[0]
            if cleanup:
                cur.execute("DELETE FROM sessions WHERE id = %s;", (session_id,))
                conn.commit()
    return {
        "mode": "postgres",
        "target": safe_target,
        "session_id": session_id,
        "total_sessions": total_sessions,
        "total_messages": total_messages,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Moon AI E2E database verification helper.")
    parser.add_argument("--mode", choices=("sqlite", "postgres"), default="sqlite", help="Default is isolated temp SQLite.")
    parser.add_argument("--api-base", default=os.environ.get("MOON_API_BASE_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--no-dotenv", action="store_true", help="Require TEST_DATABASE_URL/DATABASE_URL in process env.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.mode == "sqlite":
        summary = verify_isolated_sqlite_persistence()
        print(f"Isolated SQLite E2E verification passed: {summary}")
        return 0

    env_file = None if args.no_dotenv else os.path.join(PROJECT_ROOT, ".env")
    try:
        db_url = resolve_required_database_url(
            "TEST_DATABASE_URL",
            fallback_env_vars=("DATABASE_URL",),
            env_file=env_file,
            allow_sqlite=False,
        )
    except MissingDatabaseURLError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        print("Setup: Set TEST_DATABASE_URL (or DATABASE_URL for explicit non-test verification) in environment/.env.", file=sys.stderr)
        return 1

    summary = verify_postgres_with_api(api_base_url=args.api_base, db_url=db_url)
    print(f"PostgreSQL E2E verification passed: {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
