"""
tests/test_phase_2_9_3_1_secret_remediation.py
Phase 2.9.3.1: Critical Secret Remediation & Repository Security Verification Suite.

Proves cleanly (offline, without touching any live Neon PostgreSQL instance):
1. Missing/placeholder DATABASE_URL fails safely across resolver, init_neon_db.py, and test_e2e.py.
2. Zero hardcoded production DB credentials remain in init_neon_db.py, test_e2e.py, or non-test tracked files.
3. test_e2e.py uses an isolated temporary SQLite database by default and ignores ambient DATABASE_URL.
4. webapp.database.Database redacts credentials from PostgreSQL failure tracebacks/exceptions.
5. .env.example and frontend/.env.example exist and contain strictly placeholder values only.
6. .gitignore & frontend/.gitignore ignore secret env files while keeping .env.example trackable.
7. Secret scanner separates synthetic test fixtures from non-test credentials without leaking secrets.
8. Strict sovereign ownership policy (AUTHORIZED_BY_PREM is False) remains unchanged.
"""
from __future__ import annotations

import importlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import core.policy as policy  # noqa: E402
from core.security.secret_hygiene import (  # noqa: E402
    MissingDatabaseURLError,
    is_placeholder_database_url,
    redact_database_url,
    resolve_required_database_url,
    scan_files_for_real_secrets,
    scan_text_for_secrets,
)


def _get_database_cls():
    """Imports webapp.database.Database with DATABASE_URL isolated to in-memory SQLite."""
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


class TestPhase2931SecretRemediation(unittest.TestCase):
    def test_01_missing_or_placeholder_database_url_fails_safely(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(MissingDatabaseURLError):
                resolve_required_database_url("DATABASE_URL")

        with patch.dict(
            os.environ,
            {"DATABASE_URL": "postgresql://<db_user>:<db_password>@<neon-host>/<db_name>?sslmode=require"},
            clear=True,
        ):
            with self.assertRaises(MissingDatabaseURLError):
                resolve_required_database_url("DATABASE_URL")

    def test_02_init_neon_db_and_test_e2e_fail_closed_without_env_and_never_connect_on_import(self):
        with patch.dict(os.environ, {}, clear=True):
            import init_neon_db
            import test_e2e

            importlib.reload(init_neon_db)
            importlib.reload(test_e2e)

            with patch.object(init_neon_db, "init_neon_schema") as mock_init:
                rc = init_neon_db.main(["--no-dotenv"])
                self.assertEqual(rc, 1)
                mock_init.assert_not_called()

            with patch.object(test_e2e, "verify_postgres_with_api") as mock_pg:
                rc_pg = test_e2e.main(["--mode", "postgres", "--no-dotenv"])
                self.assertEqual(rc_pg, 1)
                mock_pg.assert_not_called()

    def test_03_test_e2e_defaults_to_isolated_sqlite_and_never_uses_ambient_production_db(self):
        import test_e2e

        fake_ambient_pg = f"postgresql://{'svc_user'}:{'NeverUsedSecret99'}@unconfigured-host.invalid/prod_db"
        with patch.dict(os.environ, {"DATABASE_URL": fake_ambient_pg}, clear=True):
            with patch.object(test_e2e, "verify_postgres_with_api") as mock_pg:
                rc = test_e2e.main(["--mode", "sqlite"])
                self.assertEqual(rc, 0)
                mock_pg.assert_not_called()

    def test_04_affected_files_and_non_test_tracked_files_contain_zero_hardcoded_secrets(self):
        for rel in ("init_neon_db.py", "test_e2e.py"):
            content = Path(PROJECT_ROOT, rel).read_text(encoding="utf-8")
            self.assertNotIn("neondb_owner", content)
            self.assertNotIn("ep-tiny-moon-", content)

        tracked = subprocess.check_output(
            ["git", "ls-files"],
            cwd=PROJECT_ROOT,
            text=True,
        ).splitlines()
        target_files = [
            Path(PROJECT_ROOT, rel)
            for rel in tracked
            if not rel.startswith("tests/") and Path(PROJECT_ROOT, rel).is_file()
        ]
        real_hits = scan_files_for_real_secrets(target_files)
        self.assertEqual(
            real_hits,
            [],
            f"Unexpected real credential hits in non-test tracked files: {real_hits}",
        )

    def test_05_database_error_redacts_postgresql_password(self):
        secret_pwd = "AuditSecretPassword9988"
        bad_pg_url = f"postgresql://audit_user:{secret_pwd}@127.0.0.1:54329/nonexistent_db"
        self.assertNotIn(secret_pwd, redact_database_url(bad_pg_url))
        self.assertIn("***:***@127.0.0.1:54329", redact_database_url(bad_pg_url))

        Database = _get_database_cls()
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.assertRaises(RuntimeError) as ctx:
                Database(
                    db_path=os.path.join(tmp_dir, "fail_closed.db"),
                    db_url=bad_pg_url,
                    allow_sqlite_fallback=False,
                )
            msg = str(ctx.exception)
            self.assertIn("Silent SQLite fallback is disabled", msg)
            self.assertNotIn(secret_pwd, msg)
            self.assertIn("***:***@127.0.0.1:54329", msg)

    def test_06_env_examples_exist_and_contain_placeholders_only(self):
        root_example = Path(PROJECT_ROOT, ".env.example")
        fe_example = Path(PROJECT_ROOT, "frontend", ".env.example")
        self.assertTrue(root_example.is_file())
        self.assertTrue(fe_example.is_file())

        root_txt = root_example.read_text(encoding="utf-8")
        fe_txt = fe_example.read_text(encoding="utf-8")
        self.assertIn("DATABASE_URL=", root_txt)
        self.assertIn("VITE_CLERK_PUBLISHABLE_KEY=", fe_txt)
        self.assertIn("VITE_API_URL=", fe_txt)

        # Ensure DATABASE_URL in .env.example is strictly detected as a placeholder
        for line in root_txt.splitlines():
            if line.startswith("DATABASE_URL="):
                val = line.split("=", 1)[1].strip()
                self.assertTrue(is_placeholder_database_url(val), f"Non-placeholder DATABASE_URL in .env.example: {val}")

        # Ensure zero real credential findings in either example template
        self.assertEqual(scan_files_for_real_secrets([root_example, fe_example]), [])
        self.assertNotIn("cG9ldGljLXJhcHRvci00MjM0", root_txt + fe_txt)

    def test_07_gitignore_ignores_local_env_files_and_preserves_examples(self):
        ignored_cases = (".env", ".env.local", ".env.production", "frontend/.env", "frontend/.env.local")
        for rel in ignored_cases:
            res = subprocess.run(["git", "check-ignore", rel], cwd=PROJECT_ROOT, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"Expected {rel} to be ignored by git")

        for rel in (".env.example", "frontend/.env.example"):
            res = subprocess.run(["git", "check-ignore", rel], cwd=PROJECT_ROOT, capture_output=True, text=True)
            self.assertNotEqual(res.returncode, 0, f"Expected template {rel} NOT to be ignored by git")

    def test_08_secret_scanner_distinguishes_synthetic_fixtures_from_real_credentials(self):
        synth_sample = (
            "DATABASE_URL='postgresql://user:pass@remote.host:5432/test_env_db'\n"
            "TOKEN='ghp_" + "1234567890" * 3 + "123456'\n"
        )
        synth_findings = scan_text_for_secrets(synth_sample, file_path="tests/test_example_fixture.py")
        self.assertTrue(len(synth_findings) >= 1)
        self.assertTrue(all(f.is_synthetic_fixture for f in synth_findings))

        fake_real_pwd = "RealLookingPwd4242"
        non_test_sample = f"db = 'postgresql://prod_app:{fake_real_pwd}@db.internal-service.invalid:5432/prod'\n"
        real_findings = scan_text_for_secrets(non_test_sample, file_path="scripts/bad_helper.py")
        self.assertTrue(any((not f.is_synthetic_fixture) and f.severity == "CRITICAL" for f in real_findings))
        for f in real_findings:
            self.assertNotIn(fake_real_pwd, f.redacted_preview)

    def test_09_strict_sovereign_policy_and_training_lock_unchanged(self):
        self.assertIs(policy.AUTHORIZED_BY_PREM, False)
        self.assertEqual(policy.get_active_policy(), "STRICT_SOVEREIGN_RANDOM_INIT_ONLY")


if __name__ == "__main__":
    unittest.main()
