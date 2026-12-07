"""
tests/test_phase_2_9_3_4_vercel_hf_integration.py
Moon AI — Phase 2.9.3.4 Vercel <-> Hugging Face API Integration & Deployment Gate Hardening Tests.

Covers:
  1. Vercel configuration files (root vercel.json & frontend/vercel.json) remove broken
     self-referential /api rewrites while preserving SPA catch-all routing & Vite proxy config.
  2. Frontend API client & env templates enforce VITE_API_URL in production, reject insecure
     or untrusted origins, preserve local Vite dev proxy, and avoid exposing backend secrets.
  3. HF deployment workflow (.github/workflows/sync_to_hf.yml) locks target Space strictly to
     a7006418/moon-ai-backend, removes arbitrary space_repo override input, checks branch & SHA,
     requires manual DEPLOY_HF_DOCKER confirmation + huggingface-production environment, and
     fails non-zero if HF_TOKEN is absent.
  4. HF Space staging bundle & .dockerignore strictly exclude datasets/staging/pending_review_queue.jsonl
     and unapproved staging/dev data while keeping GET /api/dataset/progress operational from the
     staged bundle (HTTP 200, read_only=True, training_locked=True, authorized_by_prem=False).
  5. End-to-end Vercel <-> HF backend CORS + Clerk JWT (iss, aud, azp) + SSE streaming +
     spoof rejection + training lock invariants preserved.
"""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from fastapi.testclient import TestClient

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import core.policy as policy_mod  # noqa: E402
import scripts.stage_hf_space as stager  # noqa: E402
import webapp.database as web_db_mod  # noqa: E402
import webapp.learning_service as web_learning_mod  # noqa: E402
import webapp.main as web_main  # noqa: E402
from webapp.database import Database  # noqa: E402


def _b64u(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _sign_rs256(payload: dict, priv_key, kid: str = "vh-rsa-1") -> str:
    header = {"alg": "RS256", "typ": "JWT", "kid": kid}
    h_b64 = _b64u(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p_b64 = _b64u(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    sig = priv_key.sign(signing_input, padding.PKCS1v15(), hashes.SHA256())
    return f"{h_b64}.{p_b64}.{_b64u(sig)}"


class TestPhase2934VercelHFIntegration(unittest.TestCase):
    """Comprehensive Phase 2.9.3.4 integration and deployment gate test suite."""

    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.mkdtemp(prefix="moon_phase_2_9_3_4_")
        cls.orig_db_mod = web_db_mod.db
        cls.orig_learn_db = web_learning_mod.db
        cls.orig_main_db = web_main.db

        cls.test_db_path = os.path.join(cls.tmp_dir, "phase_2_9_3_4.sqlite").replace("\\", "/")
        isolated_db = Database(db_url=f"sqlite:///{cls.test_db_path}")
        isolated_db._init_db()
        web_db_mod.db = isolated_db
        web_learning_mod.db = isolated_db
        web_main.db = isolated_db

        cls.rsa_priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        cls.rsa_pem = cls.rsa_priv.public_key().public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        ).decode("utf-8")

    @classmethod
    def tearDownClass(cls):
        web_db_mod.db = cls.orig_db_mod
        web_learning_mod.db = cls.orig_learn_db
        web_main.db = cls.orig_main_db
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def _reset_verifier_cache(self):
        web_main._CACHED_VERIFIER_KEY = None
        web_main._CACHED_VERIFIER_INSTANCE = None

    def _issue_jwt(
        self,
        *,
        sub: str = "vercel_hf_user_1",
        iss: str = "https://clerk.moon-prod.example.dev",
        aud: str = "moon-api",
        azp: str = "https://moon-ai.vercel.app",
    ) -> str:
        now = int(time.time())
        return _sign_rs256(
            {
                "sub": sub,
                "iss": iss,
                "aud": aud,
                "azp": azp,
                "iat": now - 5,
                "nbf": now - 5,
                "exp": now + 300,
            },
            self.rsa_priv,
        )

    def test_01_vercel_configs_remove_self_referential_api_rewrites_and_keep_spa_proxy(self):
        """Both root and frontend vercel.json omit /api rewrites while preserving SPA fallback and Vite local proxy."""
        for rel in ("vercel.json", "frontend/vercel.json"):
            data = json.loads(Path(PROJECT_ROOT, rel).read_text(encoding="utf-8"))
            rewrites = data.get("rewrites", [])
            self.assertEqual(len(rewrites), 1, f"Expected single SPA rewrite in {rel}, got {rewrites}")
            self.assertEqual(rewrites[0]["destination"], "/index.html")
            self.assertFalse(any("/api" in str(r.get("source", "")) or "/api" in str(r.get("destination", "")) for r in rewrites))

        vite_cfg = Path(PROJECT_ROOT, "frontend", "vite.config.js").read_text(encoding="utf-8")
        self.assertIn("'/api'", vite_cfg)
        self.assertIn("http://127.0.0.1:8000", vite_cfg)

    def test_02_frontend_api_client_contracts_env_examples_and_docs_alignment(self):
        """apiClient.js, App.jsx, .env templates, and runbook align on VITE_API_URL and trusted origins."""
        api_client = Path(PROJECT_ROOT, "frontend", "src", "apiClient.js").read_text(encoding="utf-8")
        app_jsx = Path(PROJECT_ROOT, "frontend", "src", "App.jsx").read_text(encoding="utf-8")
        fe_env_ex = Path(PROJECT_ROOT, "frontend", ".env.example").read_text(encoding="utf-8")
        root_env_ex = Path(PROJECT_ROOT, ".env.example").read_text(encoding="utf-8")
        runbook = Path(PROJECT_ROOT, "docs", "HUGGINGFACE_DOCKER_DEPLOYMENT_RUNBOOK.md").read_text(encoding="utf-8")

        # Buggy vercel.app same-origin override must be completely gone
        self.assertNotIn("isVercelOrLocal", api_client)
        self.assertNotIn("hostname.includes('vercel.app')", api_client)
        self.assertIn("APPROVED_HF_BACKEND_ORIGIN = 'https://a7006418-moon-ai-backend.hf.space'", api_client)
        self.assertIn("UNTRUSTED_API_ORIGIN", api_client)
        self.assertIn("INSECURE_API_ORIGIN", api_client)
        self.assertIn("resolveConfiguredApiBase", api_client)
        self.assertIn("resolveConfiguredApiBase", app_jsx)

        # Ensure no backend secrets leak into VITE_* template variables
        self.assertNotRegex(fe_env_ex, r"VITE_.*(?:DATABASE_URL|HF_TOKEN|SECRET|PRIVATE_KEY|BRAVE_SEARCH)")
        self.assertIn("VITE_API_URL=", fe_env_ex)
        self.assertIn("https://a7006418-moon-ai-backend.hf.space", fe_env_ex)
        self.assertIn("MOON_CORS_ORIGINS=https://moon-ai.vercel.app", root_env_ex)

        # Runbook covers all 5 production subsystems explicitly
        for section in ("Vercel Frontend", "Hugging Face Backend", "Clerk Auth", "Neon Postgres", "Web Search"):
            self.assertIn(section, runbook)

    def test_03_sync_to_hf_workflow_locks_space_repo_branch_sha_and_gates(self):
        """sync_to_hf.yml locks target Space to a7006418/moon-ai-backend with branch, SHA, dry-run, and env gates."""
        wf_text = Path(PROJECT_ROOT, ".github", "workflows", "sync_to_hf.yml").read_text(encoding="utf-8")
        wf = yaml.safe_load(wf_text)

        triggers = wf.get("on") or wf.get(True) or {}
        self.assertIn("workflow_dispatch", triggers)
        self.assertNotIn("push", triggers)
        self.assertNotIn("pull_request", triggers)

        inputs = triggers["workflow_dispatch"]["inputs"]
        self.assertNotIn("space_repo", inputs, "Arbitrary space_repo input override must be rejected")
        self.assertIn("expected_commit_sha", inputs)
        self.assertTrue(inputs["dry_run"]["default"])
        self.assertEqual(inputs["confirm_deploy"]["default"], "")
        self.assertEqual(inputs["source_branch"]["default"], "feature/phase-2-7-5-training-lock-audit-closure")

        top_env = wf.get("env", {})
        self.assertEqual(top_env.get("APPROVED_HF_SPACE_REPO"), "a7006418/moon-ai-backend")
        self.assertEqual(top_env.get("APPROVED_SOURCE_BRANCH"), "feature/phase-2-7-5-training-lock-audit-closure")

        validate_step = wf["jobs"]["validate-and-stage"]["steps"][2]
        self.assertIn("scripts/verify_hf_dispatch_env.py", validate_step["run"])
        self.assertNotIn("${{", validate_step["run"])
        step_env = validate_step.get("env", {})
        for expected_var in ("INPUT_SOURCE_BRANCH", "INPUT_EXPECTED_COMMIT_SHA", "INPUT_DRY_RUN", "INPUT_CONFIRM_DEPLOY"):
            self.assertIn(expected_var, step_env)
        gate_script = Path(PROJECT_ROOT, "scripts", "verify_hf_dispatch_env.py").read_text(encoding="utf-8")
        self.assertIn("APPROVED_SOURCE_BRANCH", gate_script)
        self.assertIn("INPUT_EXPECTED_COMMIT_SHA", gate_script)
        self.assertIn("DEPLOY_HF_DOCKER", gate_script)

        deploy_job = wf["jobs"]["deploy-to-hf-space"]
        self.assertEqual(deploy_job.get("environment"), "huggingface-production")
        self.assertIn("inputs.dry_run == false", str(deploy_job.get("if", "")))
        self.assertIn("DEPLOY_HF_DOCKER", str(deploy_job.get("if", "")))
        self.assertIn('APPROVED_REPO = "a7006418/moon-ai-backend"', wf_text)
        self.assertIn("sys.exit(1)", wf_text)

    def test_04_hf_bundle_excludes_pending_review_queue_and_dataset_progress_stays_live(self):
        """HF Space bundle excludes datasets/staging/pending_review_queue.jsonl while /api/dataset/progress serves 200."""
        self.assertEqual(stager.APPROVED_HF_SPACE_REPO, "a7006418/moon-ai-backend")
        dockerignore = Path(PROJECT_ROOT, ".dockerignore").read_text(encoding="utf-8")
        self.assertIn("datasets/staging/", dockerignore)

        bundle_dir = os.path.join(self.tmp_dir, "staged_hf_bundle")
        res = stager.validate_and_stage_hf_space(source_root=PROJECT_ROOT, output_dir=bundle_dir, dry_run=False)
        staged = set(res["staged_files"])
        self.assertEqual(res["secret_findings"], 0)
        self.assertNotIn("datasets/staging/pending_review_queue.jsonl", staged)
        self.assertFalse(any(p.startswith("datasets/staging/") for p in staged))
        self.assertFalse(Path(bundle_dir, "datasets", "staging").exists())

        # Verify staging exclusion even if fixture source contains pending_review_queue.jsonl
        fixture_repo = os.path.join(self.tmp_dir, "fixture_repo_with_staging")
        shutil.copytree(bundle_dir, fixture_repo)
        shutil.copy2(Path(PROJECT_ROOT, "README_SPACES.md"), Path(fixture_repo, "README_SPACES.md"))
        (Path(fixture_repo) / "datasets" / "staging").mkdir(parents=True, exist_ok=True)
        (Path(fixture_repo) / "datasets" / "staging" / "pending_review_queue.jsonl").write_text('{"id":"pending"}\n', encoding="utf-8")

        restaged_out = os.path.join(self.tmp_dir, "restaged_hf_bundle")
        restaged = stager.validate_and_stage_hf_space(source_root=fixture_repo, output_dir=restaged_out, dry_run=False)
        self.assertFalse(any(p.startswith("datasets/staging/") for p in restaged["staged_files"]))
        self.assertFalse(Path(restaged_out, "datasets", "staging").exists())

        # Confirm public GET /api/dataset/progress works directly from the staged HF bundle without pending_review_queue.jsonl
        app = web_main.create_app()
        app.state.dataset_progress_base_dir = bundle_dir
        with TestClient(app) as client:
            ds_resp = client.get("/api/dataset/progress")
            self.assertEqual(ds_resp.status_code, 200)
            payload = ds_resp.json()
            self.assertTrue(payload["read_only"])
            self.assertTrue(payload["training_locked"])
            self.assertFalse(payload["authorized_by_prem"])
            self.assertEqual(payload["review_queue"]["pending_review_count"], 0)
            self.assertGreater(payload["current_approved_production"]["total_records"], 0)

    def test_05_end_to_end_vercel_to_hf_cors_clerk_claims_sse_and_policy_invariants(self):
        """Vercel origin receives strict CORS, Bearer Clerk claims (iss/aud/azp) are verified, and SSE streams cleanly."""
        self._reset_verifier_cache()
        prod_env = {
            "MOON_ENV": "production",
            "SPACE_ID": "a7006418/moon-ai-backend",
            "MOON_DEV_AUTH_BYPASS": "true",  # Must be ignored in production
            "MOON_CORS_ORIGINS": "https://moon-ai.vercel.app",
            "CLERK_JWT_PUBLIC_KEY": self.rsa_pem,
            "CLERK_ISSUER": "https://clerk.moon-prod.example.dev",
            "CLERK_AUDIENCE": "moon-api",
            "CLERK_AUTHORIZED_PARTIES": "https://moon-ai.vercel.app",
            "DATABASE_URL": f"sqlite:///{self.test_db_path}",
        }

        valid_tok = self._issue_jwt()
        wrong_iss = self._issue_jwt(iss="https://other-issuer.example.dev")
        wrong_aud = self._issue_jwt(aud="other-audience")
        wrong_azp = self._issue_jwt(azp="https://evil-app.vercel.app")

        with patch.dict(os.environ, prod_env, clear=False):
            with TestClient(web_main.create_app()) as client:
                # 1. CORS preflight for exact Vercel frontend origin vs evil origin
                preflight_ok = client.options(
                    "/api/chat/stream",
                    headers={
                        "Origin": "https://moon-ai.vercel.app",
                        "Access-Control-Request-Method": "POST",
                        "Access-Control-Request-Headers": "Authorization,Content-Type",
                    },
                )
                self.assertEqual(preflight_ok.status_code, 200)
                self.assertEqual(preflight_ok.headers.get("access-control-allow-origin"), "https://moon-ai.vercel.app")
                self.assertEqual(preflight_ok.headers.get("access-control-allow-credentials"), "true")

                evil_health = client.get("/api/health", headers={"Origin": "https://evil.example.com"})
                self.assertEqual(evil_health.status_code, 200)
                self.assertIsNone(evil_health.headers.get("access-control-allow-origin"))

                # 2. Unauthenticated or mismatched JWT claims fail closed with 401
                self.assertEqual(client.get("/api/sessions", headers={"X-User-Id": "spoof"}).status_code, 401)
                for bad_tok in (wrong_iss, wrong_aud, wrong_azp):
                    r = client.get("/api/sessions", headers={"Authorization": f"Bearer {bad_tok}"})
                    self.assertEqual(r.status_code, 401)

                # 3. Valid JWT + Vercel origin works across sessions, SSE, and spoofing rejection
                auth_hdrs = {
                    "Authorization": f"Bearer {valid_tok}",
                    "Origin": "https://moon-ai.vercel.app",
                }
                spoof_res = client.get("/api/sessions", headers={**auth_hdrs, "X-User-Id": "victim_user"})
                self.assertEqual(spoof_res.status_code, 403)

                sess_create = client.post("/api/sessions", headers=auth_hdrs, json={"title": "Vercel HF Check"})
                self.assertEqual(sess_create.status_code, 200)
                self.assertEqual(sess_create.json()["user_id"], "vercel_hf_user_1")
                self.assertEqual(sess_create.headers.get("access-control-allow-origin"), "https://moon-ai.vercel.app")

                sse = client.post(
                    "/api/chat/stream",
                    headers={**auth_hdrs, "Accept": "text/event-stream"},
                    json={"message": "Explain gradient descent optimization", "session_id": sess_create.json()["session_id"]},
                )
                self.assertEqual(sse.status_code, 200)
                self.assertIn("text/event-stream", sse.headers.get("content-type", ""))
                self.assertIn("event: result", sse.text)
                self.assertIn("MODEL_NOT_READY", sse.text)
                self.assertIn('"is_neural_generation": false', sse.text)

        self.assertFalse(policy_mod.AUTHORIZED_BY_PREM)
        self.assertEqual(policy_mod.get_active_policy(), "STRICT_SOVEREIGN_RANDOM_INIT_ONLY")


if __name__ == "__main__":
    unittest.main(verbosity=2)
