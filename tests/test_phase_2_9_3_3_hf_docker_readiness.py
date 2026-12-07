"""
tests/test_phase_2_9_3_3_hf_docker_readiness.py
Moon AI — Phase 2.9.3.3 Hugging Face Docker Backend Deployment Readiness Tests.

Covers:
  1. Hardened Dockerfile, .dockerignore, requirements-webapp.txt, and README_SPACES.md contracts.
  2. Active runtime Python AST imports free of legacy/excluded dependencies.
  3. Fail-closed production Clerk JWT verification (mandatory CLERK_ISSUER, audience,
     dev-bypass block, placeholder rejection, strict startup diagnostics without secret leaks).
  4. Non-blocking public GET /api/health (MODEL_NOT_READY), read-only /api/dataset/progress,
     protected JWT/JWKS flow with application/jwk-set+json support, and SSE /api/chat/stream.
  5. Deterministic HF Space whitelist stager (dry-run, real copy, secret scan, leak rejection).
  6. Safe manual-only .github/workflows/sync_to_hf.yml workflow structure and fail-closed gates.
  7. Preservation of sovereign random-init training lock (AUTHORIZED_BY_PREM = False).
"""
from __future__ import annotations

import ast
import base64
import json
import os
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
from core.security.clerk_auth import (  # noqa: E402
    ClerkJWTVerifier,
    validate_production_configuration,
)
from core.tools.web.client import SafeHTTPClient  # noqa: E402
import scripts.stage_hf_space as stager  # noqa: E402
import webapp.database as web_db_mod  # noqa: E402
import webapp.learning_service as web_learning_mod  # noqa: E402
import webapp.main as web_main  # noqa: E402
from webapp.database import Database  # noqa: E402


def _b64u(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _rsa_jwk(pub_key, kid: str = "hf-rsa-1") -> dict:
    nums = pub_key.public_numbers()
    n_bytes = nums.n.to_bytes((nums.n.bit_length() + 7) // 8, "big")
    e_bytes = nums.e.to_bytes((nums.e.bit_length() + 7) // 8, "big")
    return {
        "kty": "RSA",
        "use": "sig",
        "alg": "RS256",
        "kid": kid,
        "n": _b64u(n_bytes),
        "e": _b64u(e_bytes),
    }


def _sign_rs256(header: dict, payload: dict, priv_key) -> str:
    h_b64 = _b64u(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p_b64 = _b64u(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    sig = priv_key.sign(signing_input, padding.PKCS1v15(), hashes.SHA256())
    return f"{h_b64}.{p_b64}.{_b64u(sig)}"


def _public_resolver(*_args, **_kwargs):
    return [(2, 1, 6, "", ("93.184.216.34", 443))]


class _MockHTTPResponse:
    def __init__(self, status: int, headers: dict, body: bytes):
        self.status = status
        self.headers = headers
        self._body = body
        self._offset = 0

    def read(self, amt: int = 8192, decode_content: bool = False):
        del decode_content
        if self._offset >= len(self._body):
            return b""
        chunk = self._body[self._offset : self._offset + amt]
        self._offset += len(chunk)
        return chunk

    def release_conn(self):
        return None


class _MockRouterPool:
    def __init__(self, handler):
        self.handler = handler

    def request(self, method, url_path, headers=None, **kwargs):
        return self.handler(method, url_path, headers or {})

    def close(self):
        return None


class TestPhase2933HFDockerReadiness(unittest.TestCase):
    """Comprehensive offline Phase 2.9.3.3 readiness and security contract verification."""

    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.mkdtemp(prefix="moon_phase_2_9_3_3_")
        cls.orig_db_mod = web_db_mod.db
        cls.orig_learn_db = web_learning_mod.db
        cls.orig_main_db = web_main.db

        cls.test_db_path = os.path.join(cls.tmp_dir, "phase_2_9_3_3.sqlite").replace("\\", "/")
        isolated_db = Database(db_url=f"sqlite:///{cls.test_db_path}")
        isolated_db._init_db()
        web_db_mod.db = isolated_db
        web_learning_mod.db = isolated_db
        web_main.db = isolated_db

        cls.rsa_priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        cls.rsa_pub = cls.rsa_priv.public_key()
        cls.rsa_pem = cls.rsa_pub.public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        ).decode("utf-8")
        cls.jwks_doc = {"keys": [_rsa_jwk(cls.rsa_pub, kid="hf-rsa-1")]}

    @classmethod
    def tearDownClass(cls):
        web_db_mod.db = cls.orig_db_mod
        web_learning_mod.db = cls.orig_learn_db
        web_main.db = cls.orig_main_db
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def _reset_verifier_cache(self):
        web_main._CACHED_VERIFIER_KEY = None
        web_main._CACHED_VERIFIER_INSTANCE = None

    def _issue_token(
        self,
        *,
        sub: str = "user_hf_ready",
        iss: str = "https://clerk.moon-prod.example.dev",
        aud: str = "moon-api",
        azp: str = "https://moon-ai.vercel.app",
    ) -> str:
        now = int(time.time())
        header = {"alg": "RS256", "typ": "JWT", "kid": "hf-rsa-1"}
        payload = {
            "sub": sub,
            "iss": iss,
            "aud": aud,
            "azp": azp,
            "iat": now - 5,
            "nbf": now - 5,
            "exp": now + 300,
        }
        return _sign_rs256(header, payload, self.rsa_priv)

    def test_01_docker_contract_files_and_non_root_runtime(self):
        """Dockerfile, .dockerignore, requirements-webapp.txt, and README_SPACES.md satisfy HF Docker invariants."""
        dockerfile = Path(PROJECT_ROOT, "Dockerfile").read_text(encoding="utf-8")
        dockerfile_instructions = "\n".join(
            line for line in dockerfile.splitlines() if line.strip() and not line.strip().startswith("#")
        )
        dockerignore = Path(PROJECT_ROOT, ".dockerignore").read_text(encoding="utf-8")
        reqs = Path(PROJECT_ROOT, "requirements-webapp.txt").read_text(encoding="utf-8").lower()
        readme_spaces = Path(PROJECT_ROOT, "README_SPACES.md").read_text(encoding="utf-8")

        self.assertIn("FROM python:3.11-slim", dockerfile_instructions)
        self.assertIn("PORT=7860", dockerfile_instructions)
        self.assertIn("MOON_ENV=production", dockerfile_instructions)
        self.assertIn("USER user", dockerfile_instructions)
        self.assertIn("EXPOSE 7860", dockerfile_instructions)
        self.assertIn("HEALTHCHECK", dockerfile_instructions)
        self.assertIn("/api/health", dockerfile_instructions)
        self.assertIn("download.pytorch.org/whl/cpu", dockerfile_instructions)
        self.assertIn('CMD ["uvicorn", "webapp.main:app", "--host", "0.0.0.0", "--port", "7860"', dockerfile_instructions)

        self.assertNotIn("build-essential", dockerfile_instructions.lower())
        self.assertNotIn("llama-cpp-python", dockerfile_instructions.lower())
        self.assertNotIn("chmod -r 777", dockerfile_instructions.lower())
        self.assertNotIn("gradio", dockerfile_instructions.lower())

        for pattern in (".env", ".git/", "frontend/", "tests/", "docs/", "*.db", "*.sqlite", "*.pt", "*.gguf", "app.py"):
            self.assertIn(pattern, dockerignore)

        for required_pkg in ("fastapi", "uvicorn", "pydantic", "urllib3", "cryptography", "tiktoken", "pyyaml", "pillow", "imageio", "torch", "psycopg[binary]"):
            self.assertIn(required_pkg, reqs)
        for excluded_pkg in ("transformers", "gradio", "llama-cpp-python", "spaces"):
            self.assertNotRegex(reqs, rf"(?m)^\s*{excluded_pkg}(?:[><=!~\[\s]|$)")

        self.assertIn("sdk: docker", readme_spaces)
        self.assertIn("app_port: 7860", readme_spaces)
        self.assertIn("MODEL_NOT_READY", readme_spaces)
        self.assertNotIn("Autonomous Self-Learning", readme_spaces)

    def test_02_active_backend_runtime_imports_free_of_excluded_packages(self):
        """Production runtime packages never import legacy Gradio, Spaces, transformers, or top-level llama_cpp."""
        strict_forbidden_anywhere = {"gradio", "spaces", "transformers"}
        runtime_dirs = ("webapp", "core", "multimodal", "sandbox", "backend", "datasets/chat")
        for rel_dir in runtime_dirs:
            for py_file in (Path(PROJECT_ROOT) / rel_dir).rglob("*.py"):
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
                for node in tree.body:
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            root = alias.name.split(".")[0]
                            self.assertNotIn(root, strict_forbidden_anywhere | {"llama_cpp"}, f"Top-level forbidden import {root} in {py_file}")
                    elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                        root = node.module.split(".")[0]
                        self.assertNotIn(root, strict_forbidden_anywhere | {"llama_cpp"}, f"Top-level forbidden import {root} in {py_file}")
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            root = alias.name.split(".")[0]
                            self.assertNotIn(root, strict_forbidden_anywhere, f"Unexpected import {root} in {py_file}")
                    elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                        root = node.module.split(".")[0]
                        self.assertNotIn(root, strict_forbidden_anywhere, f"Unexpected import {root} in {py_file}")

    def test_03_fail_closed_production_auth_requires_issuer_and_diagnostics(self):
        """Production mode never skips CLERK_ISSUER, blocks bypass/placeholders, and enforces strict startup when enabled."""
        self._reset_verifier_cache()
        incomplete_prod_env = {
            "MOON_ENV": "production",
            "MOON_DEV_AUTH_BYPASS": "true",
            "CLERK_JWT_PUBLIC_KEY": self.rsa_pem,
            "CLERK_ISSUER": "",
            "CLERK_JWKS_URL": "",
            "CLERK_JWKS_JSON": "",
            "CLERK_AUDIENCE": "",
            "CLERK_AUTHORIZED_PARTIES": "",
            "MOON_CORS_ORIGINS": "https://moon-ai.vercel.app",
            "DATABASE_URL": "postgresql://<db_user>:<db_password>@<neon-host>/<db_name>?sslmode=require",
        }
        token = self._issue_token(sub="user_issuer_required")

        with patch.dict(os.environ, incomplete_prod_env, clear=False):
            client = TestClient(web_main.create_app())
            # Unauthenticated fails closed 401 even when MOON_DEV_AUTH_BYPASS=true and X-User-Id provided
            unauth = client.get("/api/sessions", headers={"X-User-Id": "spoofed_user"})
            self.assertEqual(unauth.status_code, 401)

            # Even with a valid RSA public key, missing CLERK_ISSUER in production MUST fail closed (503)
            missing_iss_resp = client.get("/api/sessions", headers={"Authorization": f"Bearer {token}"})
            self.assertEqual(missing_iss_resp.status_code, 503)
            self.assertIn("CLERK_ISSUER", missing_iss_resp.json()["detail"])

            # Health endpoint stays live & non-blocking with honest MODEL_NOT_READY
            health = client.get("/api/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["status"], "ok")
            self.assertEqual(health.json()["model_status"], "MODEL_NOT_READY")

            diag = validate_production_configuration(os.environ)
            self.assertTrue(diag["is_production"])
            self.assertFalse(diag["is_valid"])
            self.assertFalse(diag["auth_configured"])
            joined = " | ".join(diag["errors"])
            self.assertIn("CLERK_ISSUER", joined)
            self.assertIn("MOON_DEV_AUTH_BYPASS", joined)
            self.assertIn("DATABASE_URL contains placeholder", joined)
            self.assertNotIn("<db_password>", joined)
            self.assertNotIn("BEGIN PUBLIC KEY", joined)

        # Space env alone triggers production rules even if MOON_ENV=development
        with patch.dict(
            os.environ,
            {
                "SPACE_ID": "a7006418/moon-ai-backend",
                "MOON_ENV": "development",
                "MOON_DEV_AUTH_BYPASS": "true",
                "CLERK_JWT_PUBLIC_KEY": self.rsa_pem,
                "CLERK_ISSUER": "",
                "MOON_CORS_ORIGINS": "",
                "MOON_STRICT_PRODUCTION_STARTUP": "true",
            },
            clear=False,
        ):
            self._reset_verifier_cache()
            with self.assertRaises(RuntimeError):
                with TestClient(web_main.create_app()):
                    pass

        # Explicit audience requirement fails closed when CLERK_AUDIENCE is absent
        with patch.dict(
            os.environ,
            {
                "MOON_ENV": "production",
                "CLERK_JWT_PUBLIC_KEY": self.rsa_pem,
                "CLERK_ISSUER": "https://clerk.moon-prod.example.dev",
                "CLERK_AUDIENCE": "",
                "MOON_REQUIRE_CLERK_AUDIENCE": "true",
            },
            clear=False,
        ):
            self._reset_verifier_cache()
            client_aud = TestClient(web_main.create_app())
            res_aud = client_aud.get("/api/sessions", headers={"Authorization": f"Bearer {token}"})
            self.assertEqual(res_aud.status_code, 503)
            self.assertIn("CLERK_AUDIENCE", res_aud.json()["detail"])

    def test_04_public_health_dataset_progress_and_protected_jwks_sse_flow(self):
        """Production startup verifies JWKS (application/jwk-set+json), preserves MODEL_NOT_READY, and streams SSE."""
        self._reset_verifier_cache()
        jwks_bytes = json.dumps(self.jwks_doc).encode("utf-8")

        def _jwks_handler(_method, _url, _headers):
            return _MockHTTPResponse(200, {"Content-Type": "application/jwk-set+json"}, jwks_bytes)

        default_verifier = ClerkJWTVerifier.from_env(
            {
                "MOON_ENV": "production",
                "CLERK_ISSUER": "https://clerk.moon-prod.example.dev",
            }
        )
        self.assertIn("application/jwk-set+json", default_verifier.http_client.allowed_content_types)

        mock_http = SafeHTTPClient(
            socket_resolver=_public_resolver,
            pool_factory=lambda *a: _MockRouterPool(_jwks_handler),
            allowed_content_types=default_verifier.http_client.allowed_content_types,
        )
        verifier = ClerkJWTVerifier(
            jwks_url="https://clerk.moon-prod.example.dev/.well-known/jwks.json",
            expected_issuer="https://clerk.moon-prod.example.dev",
            expected_audiences=["moon-api"],
            authorized_parties=["https://moon-ai.vercel.app"],
            require_issuer=True,
            require_audience=True,
            http_client=mock_http,
        )
        self.assertTrue(verifier.is_configured)
        token = self._issue_token(sub="user_prod_docker_1")
        verified = verifier.verify_token(token)
        self.assertEqual(verified.user_id, "user_prod_docker_1")

        prod_env = {
            "MOON_ENV": "production",
            "MOON_DEV_AUTH_BYPASS": "false",
            "MOON_STRICT_PRODUCTION_STARTUP": "true",
            "MOON_CORS_ORIGINS": "https://moon-ai.vercel.app",
            "CLERK_JWT_PUBLIC_KEY": self.rsa_pem,
            "CLERK_ISSUER": "https://clerk.moon-prod.example.dev",
            "CLERK_AUDIENCE": "moon-api",
            "CLERK_AUTHORIZED_PARTIES": "https://moon-ai.vercel.app",
            "DATABASE_URL": f"sqlite:///{self.test_db_path}",
        }
        with patch.dict(os.environ, prod_env, clear=False):
            diag = validate_production_configuration(os.environ)
            self.assertTrue(diag["is_valid"], f"Expected valid production config, got errors: {diag['errors']}")
            with TestClient(web_main.create_app()) as client:
                health = client.get("/api/health", headers={"Origin": "https://moon-ai.vercel.app"})
                self.assertEqual(health.status_code, 200)
                hdata = health.json()
                self.assertEqual(hdata["status"], "ok")
                self.assertEqual(hdata["model_status"], "MODEL_NOT_READY")
                self.assertFalse(hdata["is_sovereign_ready"])
                self.assertEqual(health.headers.get("access-control-allow-origin"), "https://moon-ai.vercel.app")

                ds = client.get("/api/dataset/progress")
                self.assertEqual(ds.status_code, 200)
                self.assertTrue(ds.json()["read_only"])
                self.assertTrue(ds.json()["training_locked"])
                self.assertFalse(ds.json()["authorized_by_prem"])

                # Spoofing X-User-Id against valid JWT is rejected with 403
                spoof = client.get(
                    "/api/sessions",
                    headers={"Authorization": f"Bearer {token}", "X-User-Id": "other_user"},
                )
                self.assertEqual(spoof.status_code, 403)

                # Protected SSE chat stream runs cleanly while remaining honest MODEL_NOT_READY
                sse = client.post(
                    "/api/chat/stream",
                    headers={"Authorization": f"Bearer {token}", "Accept": "text/event-stream"},
                    json={"message": "Hello from Space health probe"},
                )
                self.assertEqual(sse.status_code, 200)
                self.assertIn("text/event-stream", sse.headers.get("content-type", ""))
                self.assertIn("event: result", sse.text)
                self.assertIn("MODEL_NOT_READY", sse.text)

        self.assertFalse(policy_mod.AUTHORIZED_BY_PREM)
        self.assertEqual(policy_mod.get_active_policy(), "STRICT_SOVEREIGN_RANDOM_INIT_ONLY")

    def test_05_hf_space_stager_whitelist_dry_run_and_leak_prevention(self):
        """stage_hf_space stages only required Docker backend assets and blocks secrets/DBs/checkpoints/legacy files."""
        dry = stager.validate_and_stage_hf_space(source_root=PROJECT_ROOT, dry_run=True)
        self.assertTrue(dry["dry_run"])
        self.assertEqual(dry["secret_findings"], 0)
        self.assertEqual(dry["frontmatter_sdk"], "docker")
        self.assertEqual(dry["frontmatter_app_port"], 7860)

        staged = set(dry["staged_files"])
        for must_have in (
            "Dockerfile",
            "README.md",
            ".dockerignore",
            "requirements-webapp.txt",
            "model.py",
            "webapp/main.py",
            "core/security/clerk_auth.py",
            "datasets/chat/truth_audit.py",
            "models/chat/tokenizer.json",
            "datasets/manifests/prod_chat_train.jsonl",
            "data/reports/moon_preflight_audit.json",
        ):
            self.assertIn(must_have, staged, f"Missing required bundle file: {must_have}")

        for must_exclude in ("app.py", "spaces_app.py", ".env", "requirements.txt", "DEPLOYMENT_GUIDE.md"):
            self.assertNotIn(must_exclude, staged, f"Forbidden file present in staged bundle: {must_exclude}")
        self.assertFalse(any(p.startswith(("frontend/", "tests/", "docs/", "scripts/", "models/checkpoints/")) for p in staged))
        self.assertFalse(any(p.endswith((".db", ".sqlite", ".pt", ".gguf", ".mp4", ".pyc")) for p in staged))

        # Copy dry-run into isolated fixture tree, inject forbidden artifacts, ensure clean exclusion + secret block
        fixture_root = os.path.join(self.tmp_dir, "synthetic_repo")
        stage_out = os.path.join(self.tmp_dir, "staged_out")
        clean_res = stager.validate_and_stage_hf_space(source_root=PROJECT_ROOT, output_dir=fixture_root, dry_run=False)
        self.assertEqual(clean_res["staged_file_count"], dry["staged_file_count"])

        # Add README_SPACES.md (mapped earlier to README.md) and dirty artifacts
        shutil.copy2(os.path.join(PROJECT_ROOT, "README_SPACES.md"), os.path.join(fixture_root, "README_SPACES.md"))
        Path(fixture_root, ".env").write_text("DATABASE_URL=postgresql://admin:Sup3rS3cretP4ss@neon.tech/db\n", encoding="utf-8")
        Path(fixture_root, "app.py").write_text("import gradio as gr\n", encoding="utf-8")
        Path(fixture_root, "data", "chats.db").write_text("sqlite", encoding="utf-8")
        Path(fixture_root, "models", "checkpoints").mkdir(parents=True, exist_ok=True)
        Path(fixture_root, "models", "checkpoints", "leak.pt").write_bytes(b"weights")
        Path(fixture_root, "webapp", "static", "generated", "video_test.mp4").write_bytes(b"mp4")

        filtered_res = stager.validate_and_stage_hf_space(source_root=fixture_root, output_dir=stage_out, dry_run=False)
        self.assertFalse(Path(stage_out, ".env").exists())
        self.assertFalse(Path(stage_out, "app.py").exists())
        self.assertFalse(Path(stage_out, "data", "chats.db").exists())
        self.assertFalse(Path(stage_out, "models", "checkpoints", "leak.pt").exists())
        self.assertFalse(Path(stage_out, "webapp", "static", "generated", "video_test.mp4").exists())
        self.assertTrue(Path(stage_out, "Dockerfile").is_file())
        self.assertTrue(Path(stage_out, "README.md").is_file())
        self.assertGreater(filtered_res["staged_file_count"], 50)

        # Inject a live credential inside a staged source file and confirm stager fails closed
        fake_hf_tok = "hf_" + "A1B2C3D4E5F6G7H8I9J0K1L2M3N4"
        Path(fixture_root, "webapp", "leaked_secret.py").write_text(f'TOKEN = "{fake_hf_tok}"\n', encoding="utf-8")
        with self.assertRaises(stager.BundleValidationError):
            stager.validate_and_stage_hf_space(source_root=fixture_root, output_dir=stage_out, dry_run=False)

    def test_06_sync_to_hf_workflow_manual_gate_and_fail_closed_checks(self):
        """sync_to_hf.yml triggers ONLY manually via workflow_dispatch with dry-run, branch, environment, and token checks."""
        wf_path = Path(PROJECT_ROOT, ".github", "workflows", "sync_to_hf.yml")
        wf_text = wf_path.read_text(encoding="utf-8")
        wf = yaml.safe_load(wf_text)

        # PyYAML parses bare `on:` as boolean True key in YAML 1.1
        triggers = wf.get("on") or wf.get(True) or {}
        self.assertIn("workflow_dispatch", triggers)
        self.assertNotIn("push", triggers)
        self.assertNotIn("pull_request", triggers)

        inputs = triggers["workflow_dispatch"]["inputs"]
        self.assertTrue(inputs["dry_run"]["default"])
        self.assertEqual(inputs["confirm_deploy"]["default"], "")
        self.assertEqual(inputs["source_branch"]["default"], "feature/phase-2-7-5-training-lock-audit-closure")

        jobs = wf["jobs"]
        self.assertIn("validate-and-stage", jobs)
        self.assertIn("deploy-to-hf-space", jobs)
        deploy_job = jobs["deploy-to-hf-space"]
        self.assertEqual(deploy_job.get("environment"), "huggingface-production")
        self.assertIn("inputs.dry_run == false", str(deploy_job.get("if", "")))
        self.assertIn("DEPLOY_HF_DOCKER", str(deploy_job.get("if", "")))

        self.assertIn("scripts/stage_hf_space.py", wf_text)
        self.assertIn("sys.exit(1)", wf_text)
        self.assertNotIn('upload_file(path_or_fileobj="app.py"', wf_text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
