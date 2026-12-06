"""
init_neon_db.py
Initializes the Moon AI PostgreSQL schema in an environment-configured Neon database.

Security Rules:
  - DATABASE_URL must come exclusively from environment variables or a local .env file.
  - Hardcoded fallback credentials are strictly prohibited.
  - Database URIs containing user/password secrets are never printed in output or errors.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Optional, Sequence

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.security.secret_hygiene import (  # noqa: E402
    MissingDatabaseURLError,
    redact_database_url,
    resolve_required_database_url,
)


def init_neon_schema(database_url: str, *, seed_probe_row: bool = False) -> dict:
    """Connects to PostgreSQL using `database_url`, ensures core tables exist, and verifies schema."""
    import psycopg

    safe_target = redact_database_url(database_url)
    print(f"Connecting to PostgreSQL at {safe_target}...")
    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT version();")
            ver = cur.fetchone()[0]
            print(f"Connected to PostgreSQL:\n  {ver}\n")

            cur.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id VARCHAR(64) PRIMARY KEY,
                    user_id VARCHAR(128) DEFAULT 'guest',
                    title TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id SERIAL PRIMARY KEY,
                    session_id VARCHAR(64) NOT NULL REFERENCES sessions (id) ON DELETE CASCADE,
                    role VARCHAR(32) NOT NULL,
                    content TEXT NOT NULL,
                    meta_json TEXT DEFAULT '{}',
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS memories (
                    id SERIAL PRIMARY KEY,
                    user_id VARCHAR(128) DEFAULT 'guest',
                    fact TEXT NOT NULL UNIQUE,
                    category TEXT DEFAULT 'general',
                    source_session_id VARCHAR(64),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS training_pairs (
                    id SERIAL PRIMARY KEY,
                    instruction TEXT NOT NULL,
                    response TEXT NOT NULL,
                    source TEXT DEFAULT 'chat',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            conn.commit()
            print("Schema verified and initialized on PostgreSQL.")

            if seed_probe_row:
                test_session_id = "test-neon-init-001"
                cur.execute("""
                    INSERT INTO sessions (id, user_id, title)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (id) DO UPDATE SET updated_at = CURRENT_TIMESTAMP;
                """, (test_session_id, "test_user_neon", "Neon Schema Verification Session"))
                cur.execute("""
                    INSERT INTO messages (session_id, role, content, meta_json)
                    VALUES (%s, %s, %s, %s);
                """, (test_session_id, "user", "Neon DB Schema Verification", '{"purpose": "schema_verification"}'))
                conn.commit()

            cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'public';")
            tables = sorted(r[0] for r in cur.fetchall())
            print(f"All Public Tables: {tables}")
            return {"target": safe_target, "tables": tables}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Initialize Moon AI Neon PostgreSQL schema safely.")
    parser.add_argument("--env-file", default=os.path.join(PROJECT_ROOT, ".env"), help="Optional local .env file path.")
    parser.add_argument("--no-dotenv", action="store_true", help="Do not read local .env; require process env only.")
    parser.add_argument("--seed-probe-row", action="store_true", help="Insert a schema verification row.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    env_file = None if args.no_dotenv else args.env_file
    try:
        db_url = resolve_required_database_url("DATABASE_URL", env_file=env_file, allow_sqlite=False)
    except MissingDatabaseURLError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        print("Setup: Copy .env.example to .env and configure DATABASE_URL before running init_neon_db.py.", file=sys.stderr)
        return 1

    init_neon_schema(db_url, seed_probe_row=args.seed_probe_row)
    print("\nNEON POSTGRESQL VERIFICATION COMPLETE & SUCCESSFUL!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
