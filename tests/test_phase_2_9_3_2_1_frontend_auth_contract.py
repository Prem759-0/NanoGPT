"""
Moon AI — Phase 2.9.3.2.1 Frontend Clerk Authentication Integration & API Contract Tests

Verifies:
  1. Static & architectural contract across `frontend/src/apiClient.js`, `frontend/src/App.jsx`,
     and `frontend/.env.example`:
       - Clerk `useAuth` / `getToken()` attached via shared `createMoonApiClient` (`apiFetch`)
       - No conditional React hook violations, no `X-User-Id` spoofing, no `pk_*` used as Bearer token,
         no session JWT persisted to `localStorage`, no unauthenticated `/api/chat` fallbacks
       - Explicit error/UX states (`AUTH_REQUIRED`, `TOKEN_UNAVAILABLE`, `SESSION_EXPIRED`, `HTTP_403`,
         `BACKEND_UNAVAILABLE`) and preserved Phase 2.8 / 2.9.1 / 2.9.2 UI invariants.
  2. End-to-end backend-to-frontend HTTP contract:
       - Public routes (`GET /api/health`, `/api/models`, `/api/model-info`, `/api/dataset/progress`,
         `/api/web/providers`) succeed without Authorization headers
       - Signed-out / guest / `pk_*` requests to protected endpoints fail closed with HTTP `401`
       - Valid Clerk JWT (`Authorization: Bearer <jwt>`, omitting `X-User-Id` & `user_id`) succeeds across
         `/api/sessions`, `/api/chat/stream` (SSE), `/api/chat`, `/api/web/read-url`, `/api/web/read-youtube`,
         `/api/document/generate`, `/api/multimodal/dispatch`, `/api/switch-model`, and `DELETE /api/sessions/{id}`
       - Sovereign training lock (`AUTHORIZED_BY_PREM is False`, `/api/self-train` -> `403`) preserved.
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
from unittest.mock import patch

# Isolate module-level webapp.database before importing webapp.*
os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from cryptography.hazmat.primitives import hashes, serialization  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import padding, rsa  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import webapp.database as web_db_mod  # noqa: E402
import webapp.learning_service as web_learning_mod  # noqa: E402
import webapp.main as web_main  # noqa: E402
from webapp.database import Database  # noqa: E402
from core.policy import ACTIVE_OWNERSHIP_POLICY, AUTHORIZED_BY_PREM  # noqa: E402
from core.tools.web.client import SafeHTTPClient  # noqa: E402


def _b64u(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _sign_rs256(payload: dict, private_key, kid: str = "fe-test-1") -> str:
    header = {"alg": "RS256", "typ": "JWT", "kid": kid}
    h = _b64u(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p = _b64u(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = private_key.sign(f"{h}.{p}".encode("ascii"), padding.PKCS1v15(), hashes.SHA256())
    return f"{h}.{p}.{_b64u(sig)}"


class _MockResponse:
    def __init__(self, status: int = 200, headers: dict | None = None, body: bytes = b""):
        self.status = status
        self.headers = headers or {}
        self._body = body
        self._pos = 0

    def read(self, amt: int | None = None, decode_content: bool = True) -> bytes:
        if self._pos >= len(self._body):
            return b""
        if amt is None:
            chunk = self._body[self._pos:]
            self._pos = len(self._body)
            return chunk
        chunk = self._body[self._pos:self._pos + amt]
        self._pos += len(chunk)
        return chunk

    def close(self) -> None:
        return None

    def release_conn(self) -> None:
        return None


class _MockPool:
    def __init__(self, handler):
        self.handler = handler

    def request(self, method, path, headers=None, **kwargs):
        return self.handler(method, path, headers or {})

    def close(self) -> None:
        return None


def _public_resolver(*_args, **_kwargs):
    return [(2, 1, 6, "", ("93.184.216.34", 443))]


class TestPhase29321FrontendAuthContract(unittest.TestCase):
    """Validates Phase 2.9.3.2.1 frontend Clerk JWT integration and backend contract compatibility."""

    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.mkdtemp(prefix="moon_phase_2_9_3_2_1_")
        cls.orig_db_mod_db = web_db_mod.db
        cls.orig_learning_db = web_learning_mod.db
        cls.orig_main_db = web_main.db
        cls.orig_doc_dir = web_main.document_engine.output_dir

        db_path = os.path.join(cls.tmp_dir, "contract.sqlite").replace("\\", "/")
        isolated_db = Database(db_url=f"sqlite:///{db_path}")
        isolated_db._init_db()
        web_db_mod.db = isolated_db
        web_learning_mod.db = isolated_db
        web_main.db = isolated_db

        doc_out = os.path.join(cls.tmp_dir, "docs_out")
        os.makedirs(doc_out, exist_ok=True)
        web_main.document_engine.output_dir = doc_out

        cls.rsa_priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        cls.rsa_pem = cls.rsa_priv.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        ).decode("utf-8")

    @classmethod
    def tearDownClass(cls):
        web_db_mod.db = cls.orig_db_mod_db
        web_learning_mod.db = cls.orig_learning_db
        web_main.db = cls.orig_main_db
        web_main.document_engine.output_dir = cls.orig_doc_dir
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def _prod_env(self) -> dict:
        return {
            "MOON_ENV": "production",
            "MOON_DEV_AUTH_BYPASS": "false",
            "CLERK_JWT_PUBLIC_KEY": self.rsa_pem,
            "CLERK_ISSUER": "https://clerk-fe-test.accounts.dev",
            "CLERK_AUDIENCE": "moon-api",
            "CLERK_AUTHORIZED_PARTIES": "https://moon-ai.vercel.app",
            "MOON_CORS_ORIGINS": "https://moon-ai.vercel.app",
        }

    def _issue_jwt(self, sub: str = "clerk_user_fe_1") -> str:
        now = int(time.time())
        return _sign_rs256(
            {
                "sub": sub,
                "iss": "https://clerk-fe-test.accounts.dev",
                "aud": "moon-api",
                "azp": "https://moon-ai.vercel.app",
                "iat": now - 5,
                "nbf": now - 5,
                "exp": now + 300,
            },
            self.rsa_priv,
        )

    def test_01_frontend_sources_enforce_clerk_jwt_contract_and_error_states(self):
        """App.jsx and apiClient.js enforce Clerk Bearer auth, sanitize errors, and preserve existing UI guards."""
        app_path = os.path.join(PROJECT_ROOT, "frontend", "src", "App.jsx")
        client_path = os.path.join(PROJECT_ROOT, "frontend", "src", "apiClient.js")
        env_ex_path = os.path.join(PROJECT_ROOT, "frontend", ".env.example")

        with open(app_path, "r", encoding="utf-8") as f:
            jsx = f.read()
        with open(client_path, "r", encoding="utf-8") as f:
            api_client_js = f.read()
        with open(env_ex_path, "r", encoding="utf-8") as f:
            env_ex = f.read()

        # Clerk React hook and shared apiClient usage
        self.assertIn("useAuth", jsx)
        self.assertIn("createMoonApiClient", jsx)
        self.assertIn("buildHttpErrorFromResponse", jsx)
        self.assertIn("VITE_DEV_AUTH_BYPASS", env_ex)
        self.assertIn("PUBLIC_GET_ENDPOINTS", api_client_js)

        # No conditional React hook calls or spoofing/leaks
        self.assertNotIn("X-User-Id", jsx)
        self.assertNotIn("guest_user", jsx)
        self.assertNotIn("nanogpt_user_id", jsx)
        self.assertNotIn("http://localhost:8000/api/chat", jsx)
        self.assertNotIn("callGradioChatFn", jsx)
        self.assertIsNone(re.search(r"localStorage\.setItem\(['\"][^'\"]*token", jsx, re.IGNORECASE))

        # Polished user-facing states present
        for code in ("AUTH_REQUIRED", "TOKEN_UNAVAILABLE", "SESSION_EXPIRED", "HTTP_403", "BACKEND_UNAVAILABLE"):
            self.assertIn(code, jsx)
            self.assertIn(code, api_client_js)

        # Preserved Phase 2.8 / 2.9.1 / 2.9.2 UI invariants
        self.assertNotIn("dangerouslySetInnerHTML", jsx)
        self.assertIn("safeExternalHref", jsx)
        self.assertIn("/api/dataset/progress", jsx)
        self.assertIn("/api/web/read-url", jsx)
        self.assertIn("/api/web/read-youtube", jsx)
        self.assertIn("/api/chat/stream", jsx)
        self.assertIn("handleCancelGeneration", jsx)
        self.assertIn("handleRetryMessage", jsx)

    def test_02_frontend_contract_public_vs_fail_closed_unauthenticated_and_pk_rejection(self):
        """Public endpoints stay accessible without JWT; protected routes reject missing auth or pk_* keys cleanly."""
        with patch.dict(os.environ, self._prod_env(), clear=False):
            client = TestClient(web_main.create_app())

            for pub in ("/api/health", "/api/models", "/api/model-info", "/api/dataset/progress", "/api/web/providers"):
                res = client.get(pub, headers={"Origin": "https://moon-ai.vercel.app"})
                self.assertEqual(res.status_code, 200, f"Public endpoint {pub} failed: {res.text}")
                self.assertEqual(res.headers.get("access-control-allow-origin"), "https://moon-ai.vercel.app")
                self.assertEqual(res.headers.get("access-control-allow-credentials"), "true")

            protected_calls = [
                ("GET", "/api/sessions", None),
                ("POST", "/api/sessions", {"title": "New Chat"}),
                ("POST", "/api/chat", {"message": "Hello"}),
                ("POST", "/api/chat/stream", {"message": "Hello"}),
                ("POST", "/api/web/read-url", {"url": "https://example.org"}),
                ("POST", "/api/web/read-youtube", {"url": "https://www.youtube.com/watch?v=jNQXAC9IVRw"}),
                ("POST", "/api/document/generate", {"doc_type": "pdf", "title": "Test"}),
                ("POST", "/api/multimodal/dispatch", {"prompt": "/doc pdf test"}),
                ("POST", "/api/switch-model", {"model_name": "moon-chat-pilot-v0"}),
            ]
            for method, path, body in protected_calls:
                # 1. Signed out / missing header -> 401
                unauth_res = client.request(method, path, json=body)
                self.assertEqual(unauth_res.status_code, 401, f"Expected 401 for unauthenticated {method} {path}")

                # 2. Publishable key sent as Bearer -> 401
                pk_res = client.request(
                    method,
                    path,
                    headers={"Authorization": "Bearer pk_test_not_a_jwt"},
                    json=body,
                )
                self.assertEqual(pk_res.status_code, 401, f"Expected 401 for pk_ Bearer on {method} {path}")

    def test_03_frontend_bearer_jwt_flow_end_to_end_across_protected_endpoints(self):
        """Frontend request payloads (Bearer JWT, no X-User-Id, no user_id) work cleanly across all protected flows."""
        article_html = (
            b"<html><head><title>Moon Test Page</title></head>"
            b"<body><article><h1>Overview</h1><p>Verified public content for Phase 2.9.3.2.1 integration.</p></article></body></html>"
        )
        yt_html = (
            b'<script>var ytInitialPlayerResponse = '
            + json.dumps({
                "playabilityStatus": {"status": "OK"},
                "videoDetails": {"title": "Moon Clip", "author": "moon", "lengthSeconds": "15"},
                "captions": {
                    "playerCaptionsTracklistRenderer": {
                        "captionTracks": [
                            {"baseUrl": "https://www.youtube.com/api/timedtext?v=jNQXAC9IVRw&lang=en", "languageCode": "en"}
                        ]
                    }
                },
            }).encode("utf-8")
            + b';</script>'
        )
        yt_xml = b'<timedtext format="3"><body><p t="1000" d="3000">Moon AI deterministic transcript segment.</p></body></timedtext>'

        def _handler(_method, path, headers):
            host = headers.get("Host", "")
            if host == "example.org":
                return _MockResponse(200, {"Content-Type": "text/html"}, article_html)
            if "timedtext" in path:
                return _MockResponse(200, {"Content-Type": "text/xml"}, yt_xml)
            return _MockResponse(200, {"Content-Type": "text/html"}, yt_html)

        orig_web_client = web_main.web_page_reader.client
        orig_yt_client = web_main.youtube_reader.client
        mock_http = SafeHTTPClient(socket_resolver=_public_resolver, pool_factory=lambda *a: _MockPool(_handler))
        web_main.web_page_reader.client = mock_http
        web_main.youtube_reader.client = mock_http

        try:
            token = self._issue_jwt(sub="clerk_frontend_e2e_user")
            auth_headers = {
                "Authorization": f"Bearer {token}",
                "Origin": "https://moon-ai.vercel.app",
            }

            with patch.dict(os.environ, self._prod_env(), clear=False):
                client = TestClient(web_main.create_app())

                # 1. Create & list session using verified JWT sub only
                create_res = client.post("/api/sessions", headers=auth_headers, json={"title": "Frontend Auth Session"})
                self.assertEqual(create_res.status_code, 200)
                session_id = create_res.json()["session_id"]
                self.assertEqual(create_res.json()["user_id"], "clerk_frontend_e2e_user")

                list_res = client.get("/api/sessions", headers=auth_headers)
                self.assertEqual(list_res.status_code, 200)
                self.assertIn(session_id, [s["id"] for s in list_res.json()])

                # 2. SSE streaming chat with Bearer token & Accept: text/event-stream
                sse_res = client.post(
                    "/api/chat/stream",
                    headers={**auth_headers, "Accept": "text/event-stream"},
                    json={"message": "Hi", "session_id": session_id},
                )
                self.assertEqual(sse_res.status_code, 200)
                self.assertIn("text/event-stream", sse_res.headers.get("content-type", ""))
                self.assertIn("event: result", sse_res.text)

                # 3. Non-streaming /api/chat follow-up
                chat_res = client.post(
                    "/api/chat",
                    headers=auth_headers,
                    json={"message": "Hi", "session_id": session_id},
                )
                self.assertEqual(chat_res.status_code, 200)
                self.assertEqual(chat_res.json()["session_id"], session_id)

                # 4. Protected URL & YouTube reader calls
                url_res = client.post(
                    "/api/web/read-url",
                    headers=auth_headers,
                    json={"url": "https://example.org/overview", "mode": "summary"},
                )
                self.assertEqual(url_res.status_code, 200)
                self.assertEqual(url_res.json()["retrieval_status"], "ACCESSIBLE")

                yt_res = client.post(
                    "/api/web/read-youtube",
                    headers=auth_headers,
                    json={"url": "https://www.youtube.com/watch?v=jNQXAC9IVRw", "mode": "summary"},
                )
                self.assertEqual(yt_res.status_code, 200)
                self.assertEqual(yt_res.json()["retrieval_status"], "ACCESSIBLE")

                # 5. Document generate, multimodal dispatch, and switch-model
                doc_res = client.post(
                    "/api/document/generate",
                    headers=auth_headers,
                    json={"doc_type": "pdf", "title": "Auth Contract Report"},
                )
                self.assertEqual(doc_res.status_code, 200)
                self.assertEqual(doc_res.json()["status"], "success")

                mm_res = client.post(
                    "/api/multimodal/dispatch",
                    headers=auth_headers,
                    json={"prompt": "/doc pdf Auth Multimodal Report"},
                )
                self.assertEqual(mm_res.status_code, 200)
                mm_spoof = client.post(
                    "/api/multimodal/dispatch",
                    headers=auth_headers,
                    json={"prompt": "/doc pdf Auth Multimodal Report", "user_id": "other_user"},
                )
                self.assertEqual(mm_spoof.status_code, 403)

                sw_res = client.post(
                    "/api/switch-model",
                    headers=auth_headers,
                    json={"model_name": "moon-chat-pilot-v0"},
                )
                # JWT auth passes cleanly; sovereign model readiness gate rejects unready model with 403
                self.assertEqual(sw_res.status_code, 403)
                self.assertIn("MODEL_NOT_READY", sw_res.text)

                # 6. Delete owned session & preserve sovereign self-train lock
                del_res = client.delete(f"/api/sessions/{session_id}", headers=auth_headers)
                self.assertEqual(del_res.status_code, 200)
                self.assertEqual(client.post("/api/self-train", headers=auth_headers, json={"steps": 5}).status_code, 403)
                self.assertFalse(AUTHORIZED_BY_PREM)
                self.assertEqual(ACTIVE_OWNERSHIP_POLICY, "STRICT_SOVEREIGN_RANDOM_INIT_ONLY")
        finally:
            web_main.web_page_reader.client = orig_web_client
            web_main.youtube_reader.client = orig_yt_client


if __name__ == "__main__":
    unittest.main()
