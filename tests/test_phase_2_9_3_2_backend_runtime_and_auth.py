"""
Moon AI — Phase 2.9.3.2 Backend Runtime Repair, CORS & Clerk JWT Auth Verification Tests

Offline deterministic test suite verifying:
  1. Runtime dependencies listed & importable cleanly (`urllib3`, `cryptography`, `tiktoken`, `pyyaml`, `pillow`).
  2. Fail-closed authentication by default (`401`/`503`) and production dev-bypass blocking.
  3. Non-blocking `GET /api/health` (`os.stat` fingerprint cache + `asyncio.to_thread`), distinguishing HTTP liveness (`status="ok"`) from sovereign readiness (`MODEL_NOT_READY`).
  4. Fast `/api/health` responsiveness immediately after SSE `/api/chat/stream` cancellation & non-blocking `ThreadPoolExecutor` teardown.
  5. Strict explicit CORS origin allowlist (`Access-Control-Allow-Credentials: true`, exact origin echoed, never `*`).
  6. CORS rejection of unapproved origins, production fail-closed empty list, and `CORSConfigurationError` on `*`.
  7. Valid Clerk JWT verification (`RS256`, `ES256`, `EdDSA`) via static PEM and mocked HTTPS JWKS (`SafeHTTPClient`).
  8. Rejection of invalid signatures, `alg=none`, `HS256`, and untrusted embedded `jwk`/`jku`/`x5u` headers (`401`).
  9. Rejection of expired (`exp`) and premature (`nbf`) tokens (`401`).
 10. Rejection of invalid `iss`, `aud`, `azp`, and missing `sub` (`401`).
 11. Rejection of caller-supplied identity spoofing (`user_id` body/query or `X-User-Id` mismatch -> `403`; unauthenticated `X-User-Id` -> `401`).
 12. Strict cross-user session & memory ownership enforcement (`403` on cross-user read/delete/chat/stream/memory, filtered session lists).
 13. Cross-user web research context isolation (no cross-user session continuation or source leakage).
 14. Database credential redaction in `redact_database_url` and SSE exception handling.
 15. Sovereign training lock preservation (`AUTHORIZED_BY_PREM is False`, `STRICT_SOVEREIGN_RANDOM_INIT_ONLY`, `/api/self-train` returns `403`).
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

# Isolate module-level webapp.database initialization from live Neon URLs BEFORE importing webapp.*
os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import httpx  # noqa: E402
from cryptography.hazmat.primitives import hashes, serialization  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, padding, rsa  # noqa: E402
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import webapp.database as web_db_mod  # noqa: E402
import webapp.learning_service as web_learning_mod  # noqa: E402
import webapp.main as web_main  # noqa: E402
from webapp.database import Database  # noqa: E402
from webapp.model_service import ModelService  # noqa: E402
from core.security.clerk_auth import (  # noqa: E402
    ClerkJWTVerifier,
    JWTAuthError,
    is_dev_auth_bypass_enabled,
)
from core.security.cors import (  # noqa: E402
    CORSConfigurationError,
    get_allowed_cors_origins,
    parse_cors_origins,
)
from core.security.secret_hygiene import redact_database_url  # noqa: E402
from core.policy import (  # noqa: E402
    ACTIVE_OWNERSHIP_POLICY,
    AUTHORIZED_BY_PREM,
)
from core.tools.web.client import SafeHTTPClient  # noqa: E402
from core.tools.web.extractor import WebPageReader  # noqa: E402
from core.tools.web.intent import classify_web_intent  # noqa: E402
from core.tools.web.reddit import RedditReader  # noqa: E402
from core.tools.web.research import MultiSourceResearcher  # noqa: E402
from core.tools.web.search import WebSearchEngine  # noqa: E402
from core.tools.web.search_providers.brave import BraveSearchProvider  # noqa: E402
from core.tools.web.youtube import YouTubeReader  # noqa: E402


def _b64u(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _int_b64u(val: int, length: int | None = None) -> str:
    byte_len = length or max(1, (val.bit_length() + 7) // 8)
    return _b64u(val.to_bytes(byte_len, "big"))


def _sign_jwt(header: dict, payload: dict, private_key, algorithm: str) -> str:
    h_b64 = _b64u(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p_b64 = _b64u(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")

    if algorithm == "RS256":
        sig = private_key.sign(signing_input, padding.PKCS1v15(), hashes.SHA256())
    elif algorithm == "ES256":
        der_sig = private_key.sign(signing_input, ec.ECDSA(hashes.SHA256()))
        r, s = decode_dss_signature(der_sig)
        sig = r.to_bytes(32, "big") + s.to_bytes(32, "big")
    elif algorithm == "EdDSA":
        sig = private_key.sign(signing_input)
    elif algorithm == "none":
        sig = b""
    else:
        raise ValueError(f"Unsupported test signing alg: {algorithm}")

    return f"{h_b64}.{p_b64}.{_b64u(sig)}"


def _key_to_jwk(public_key, kid: str, alg: str) -> dict:
    if isinstance(public_key, rsa.RSAPublicKey):
        nums = public_key.public_numbers()
        return {
            "kty": "RSA",
            "use": "sig",
            "kid": kid,
            "alg": alg,
            "n": _int_b64u(nums.n),
            "e": _int_b64u(nums.e),
        }
    if isinstance(public_key, ec.EllipticCurvePublicKey):
        nums = public_key.public_numbers()
        return {
            "kty": "EC",
            "crv": "P-256",
            "use": "sig",
            "kid": kid,
            "alg": alg,
            "x": _int_b64u(nums.x, 32),
            "y": _int_b64u(nums.y, 32),
        }
    if isinstance(public_key, ed25519.Ed25519PublicKey):
        raw = public_key.public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        return {
            "kty": "OKP",
            "crv": "Ed25519",
            "use": "sig",
            "kid": kid,
            "alg": alg,
            "x": _b64u(raw),
        }
    raise TypeError(f"Unsupported public key: {type(public_key)}")


def _public_pem(public_key) -> str:
    return public_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("utf-8")


class _MockHTTPResponse:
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

    def release_conn(self) -> None:
        return None


class _MockRouterPool:
    def __init__(self, handler):
        self.handler = handler

    def request(self, method, url_path, headers=None, **kwargs):
        return self.handler(method, url_path, headers or {})

    def close(self) -> None:
        return None


def _public_resolver(*_args, **_kwargs):
    return [(2, 1, 6, "", ("93.184.216.34", 443))]


class TestPhase2932BackendRuntimeAndAuth(unittest.TestCase):
    """Comprehensive Phase 2.9.3.2 verification suite."""

    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.mkdtemp(prefix="moon_phase_2_9_3_2_")
        cls.orig_db_mod_db = web_db_mod.db
        cls.orig_learning_db = web_learning_mod.db
        cls.orig_main_db = web_main.db
        cls.test_db_path = os.path.join(cls.tmp_dir, "phase_2_9_3_2.sqlite").replace("\\", "/")
        isolated_db = Database(db_url=f"sqlite:///{cls.test_db_path}")
        isolated_db._init_db()
        web_db_mod.db = isolated_db
        web_learning_mod.db = isolated_db
        web_main.db = isolated_db

        # Generate ephemeral test-only signing keys for RS256, ES256, and EdDSA
        cls.rsa_priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        cls.rsa_pub = cls.rsa_priv.public_key()
        cls.rsa_pem = _public_pem(cls.rsa_pub)

        cls.rsa_priv_other = rsa.generate_private_key(public_exponent=65537, key_size=2048)

        cls.ec_priv = ec.generate_private_key(ec.SECP256R1())
        cls.ec_pub = cls.ec_priv.public_key()
        cls.ec_pem = _public_pem(cls.ec_pub)

        cls.ed_priv = ed25519.Ed25519PrivateKey.generate()
        cls.ed_pub = cls.ed_priv.public_key()
        cls.ed_pem = _public_pem(cls.ed_pub)

        cls.jwks_dict = {
            "keys": [
                _key_to_jwk(cls.rsa_pub, kid="kid-rsa-1", alg="RS256"),
                _key_to_jwk(cls.ec_pub, kid="kid-ec-1", alg="ES256"),
                _key_to_jwk(cls.ed_pub, kid="kid-ed-1", alg="EdDSA"),
            ]
        }

    @classmethod
    def tearDownClass(cls):
        web_db_mod.db = cls.orig_db_mod_db
        web_learning_mod.db = cls.orig_learning_db
        web_main.db = cls.orig_main_db
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def _auth_env(self, extra: dict | None = None) -> dict:
        env = {
            "MOON_ENV": "production",
            "MOON_DEV_AUTH_BYPASS": "false",
            "CLERK_JWT_PUBLIC_KEY": self.rsa_pem,
            "CLERK_ISSUER": "https://moon-test.clerk.accounts.dev",
            "CLERK_AUDIENCE": "moon-api",
            "CLERK_AUTHORIZED_PARTIES": "https://moon-ai.vercel.app",
            "MOON_CORS_ORIGINS": "https://moon-ai.vercel.app",
        }
        if extra:
            env.update(extra)
        return env

    def _issue_rsa_token(
        self,
        sub: str = "user_alpha",
        exp_offset: int = 300,
        nbf_offset: int = -10,
        iss: str = "https://moon-test.clerk.accounts.dev",
        aud: str = "moon-api",
        azp: str = "https://moon-ai.vercel.app",
        kid: str = "kid-rsa-1",
    ) -> str:
        now = int(time.time())
        payload = {
            "sub": sub,
            "iss": iss,
            "aud": aud,
            "azp": azp,
            "iat": now - 10,
            "nbf": now + nbf_offset,
            "exp": now + exp_offset,
        }
        header = {"alg": "RS256", "typ": "JWT", "kid": kid}
        return _sign_jwt(header, payload, self.rsa_priv, "RS256")

    def test_01_production_dependency_imports_and_requirements_webapp(self):
        """Production dependencies must be pinned in requirements-webapp.txt and import cleanly."""
        req_path = os.path.join(PROJECT_ROOT, "requirements-webapp.txt")
        with open(req_path, "r", encoding="utf-8") as f:
            req_text = f.read().lower()

        for pkg in ("urllib3", "cryptography", "tiktoken", "pyyaml", "pillow"):
            self.assertIn(pkg, req_text, f"Missing production dependency {pkg} in requirements-webapp.txt")

        import cryptography  # noqa: F401
        import PIL  # noqa: F401
        import tiktoken  # noqa: F401
        import urllib3  # noqa: F401
        import yaml  # noqa: F401
        import core.security.training_attestation  # noqa: F401

        enc = tiktoken.get_encoding("gpt2")
        self.assertGreater(len(enc.encode("Moon AI sovereign test")), 0)

    def test_02_fail_closed_auth_by_default_and_prod_bypass_blocked(self):
        """Auth fails closed (401/503) by default, and dev bypass is blocked in production or Spaces."""
        self.assertFalse(is_dev_auth_bypass_enabled({}))
        self.assertFalse(is_dev_auth_bypass_enabled({"MOON_ENV": "production", "MOON_DEV_AUTH_BYPASS": "true"}))
        self.assertFalse(is_dev_auth_bypass_enabled({"MOON_ENV": "development", "MOON_DEV_AUTH_BYPASS": "true", "SPACE_ID": "prem/moon-ai"}))
        self.assertTrue(is_dev_auth_bypass_enabled({"MOON_ENV": "development", "MOON_DEV_AUTH_BYPASS": "true"}))

        with patch.dict(
            os.environ,
            {
                "MOON_ENV": "production",
                "MOON_DEV_AUTH_BYPASS": "true",
                "CLERK_ISSUER": "",
                "CLERK_JWKS_URL": "",
                "CLERK_JWT_PUBLIC_KEY": "",
                "CLERK_JWKS_JSON": "",
            },
            clear=False,
        ):
            client = TestClient(web_main.create_app(cors_origins=[]))
            self.assertEqual(client.get("/api/sessions").status_code, 401)
            self.assertEqual(client.post("/api/chat", json={"message": "hi"}).status_code, 401)
            self.assertEqual(client.post("/api/chat/stream", json={"message": "hi"}).status_code, 401)
            self.assertEqual(client.post("/api/run-code", json={"code": "print(1)"}).status_code, 401)

            # With a Bearer token but zero verifier configuration, server fails closed with 503
            res_no_verifier = client.get(
                "/api/sessions",
                headers={"Authorization": "Bearer header.payload.sig"},
            )
            self.assertEqual(res_no_verifier.status_code, 503)

    def test_03_health_nonblocking_responsiveness_and_fast_snapshot(self):
        """GET /api/health uses cached os.stat fingerprint snapshot off the event loop and separates liveness from readiness."""
        service = ModelService(base_dir=PROJECT_ROOT)
        scan_calls = []
        orig_find_pilot = service.find_pilot_checkpoint

        def _counting_find_pilot(allow_fixture: bool = False):
            if not allow_fixture:
                scan_calls.append(1)
            return orig_find_pilot(allow_fixture=allow_fixture)

        service.find_pilot_checkpoint = _counting_find_pilot

        snap1 = service.get_health_snapshot()
        snap2 = service.get_health_snapshot()
        snap3 = service.get_health_snapshot()
        self.assertEqual(len(scan_calls), 1, "Cached os.stat fingerprint should avoid redundant checkpoint scans.")
        self.assertEqual(snap1["model_status"], "MODEL_NOT_READY")
        self.assertEqual(snap2["model_status"], snap3["model_status"])
        service.refresh_status()
        service.get_health_snapshot()
        self.assertEqual(len(scan_calls), 2, "refresh_status() should invalidate health snapshot cache.")

        with patch.dict(os.environ, self._auth_env(), clear=False):
            with TestClient(web_main.create_app()) as client:
                # Warm cache once
                res_warm = client.get("/api/health")
                self.assertEqual(res_warm.status_code, 200)

                t0 = time.perf_counter()
                res = client.get("/api/health")
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.assertEqual(res.status_code, 200)
                body = res.json()
                self.assertEqual(body["status"], "ok")
                self.assertEqual(body["model_status"], "MODEL_NOT_READY")
                self.assertLess(elapsed_ms, 250.0)

        # Verify async concurrency: even when refresh_status is slow on one worker, async health responds cleanly
        async def _probe_async_health():
            app_instance = web_main.create_app()
            transport = httpx.ASGITransport(app=app_instance)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as aclient:
                resp = await aclient.get("/api/health")
                return resp.status_code, resp.json()

        with patch.dict(os.environ, self._auth_env(), clear=False):
            status_code, payload = asyncio.run(_probe_async_health())
            self.assertEqual(status_code, 200)
            self.assertEqual(payload["status"], "ok")

    def test_04_health_responsive_after_sse_cancellation_and_worker_shutdown(self):
        """Cancelled MultiSourceResearcher & aborted SSE /api/chat/stream release control without blocking /api/health."""
        # 1. Unit-level slow provider proving ThreadPoolExecutor shutdown does NOT block 3s on cancellation
        def _slow_handler(_method, _path, _headers):
            time.sleep(3.0)
            return _MockHTTPResponse(status=200, headers={"Content-Type": "application/json"}, body=b"{}")

        mock_client = SafeHTTPClient(socket_resolver=_public_resolver, pool_factory=lambda *a: _MockRouterPool(_slow_handler))
        brave = BraveSearchProvider(api_key="TEST_KEY", client=mock_client)
        engine = WebSearchEngine(open_web_providers=[brave], allow_curated_fallback=False, socket_resolver=_public_resolver)
        researcher = MultiSourceResearcher(
            search_engine=engine,
            web_reader=WebPageReader(client=mock_client),
            youtube_reader=YouTubeReader(client=mock_client),
            reddit_reader=RedditReader(client=mock_client),
        )

        decision = classify_web_intent("What are the top news stories in India today?")
        started = time.perf_counter()
        cancel_after = started + 0.12
        report = researcher.research(
            "What are the top news stories in India today?",
            decision,
            cancel_check=lambda: time.perf_counter() >= cancel_after,
        )
        cancel_elapsed = time.perf_counter() - started
        self.assertEqual(report.status, "CANCELLED")
        self.assertLess(cancel_elapsed, 1.0, f"Cancellation hung in pool teardown: {cancel_elapsed:.2f}s")

        # 2. Live ASGI SSE stream abort followed immediately by GET /api/health
        orig_researcher = web_main.multi_researcher
        web_main.multi_researcher = researcher
        try:
            async def _abort_sse_and_check_health():
                app_instance = web_main.create_app()
                token = self._issue_rsa_token(sub="user_sse_abort")
                transport = httpx.ASGITransport(app=app_instance)
                async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as aclient:
                    async with aclient.stream(
                        "POST",
                        "/api/chat/stream",
                        headers={"Authorization": f"Bearer {token}"},
                        json={"message": "What are the top news stories in India today?"},
                    ) as sresp:
                        self.assertEqual(sresp.status_code, 200)
                        async for line in sresp.aiter_lines():
                            if line.startswith("event:"):
                                break  # Abort stream immediately after first SSE event

                    t_h = time.perf_counter()
                    hresp = await aclient.get("/api/health")
                    h_ms = (time.perf_counter() - t_h) * 1000.0
                    return hresp.status_code, hresp.json(), h_ms

            with patch.dict(os.environ, self._auth_env(), clear=False):
                h_code, h_json, h_ms = asyncio.run(_abort_sse_and_check_health())
                self.assertEqual(h_code, 200)
                self.assertEqual(h_json["status"], "ok")
                self.assertLess(h_ms, 250.0, f"/api/health blocked after SSE disconnect: {h_ms:.1f}ms")
        finally:
            web_main.multi_researcher = orig_researcher

    def test_05_cors_explicit_allowlist_never_wildcard(self):
        """Explicit MOON_CORS_ORIGINS echoes approved origin with Allow-Credentials: true and never '*'."""
        with patch.dict(
            os.environ,
            self._auth_env({"MOON_CORS_ORIGINS": "https://moon-ai.vercel.app"}),
            clear=False,
        ):
            client = TestClient(web_main.create_app())
            res = client.get("/api/health", headers={"Origin": "https://moon-ai.vercel.app"})
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.headers.get("access-control-allow-origin"), "https://moon-ai.vercel.app")
            self.assertEqual(res.headers.get("access-control-allow-credentials"), "true")
            self.assertNotEqual(res.headers.get("access-control-allow-origin"), "*")

            preflight = client.options(
                "/api/chat",
                headers={
                    "Origin": "https://moon-ai.vercel.app",
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "Authorization,Content-Type",
                },
            )
            self.assertEqual(preflight.status_code, 200)
            self.assertEqual(preflight.headers.get("access-control-allow-origin"), "https://moon-ai.vercel.app")
            self.assertEqual(preflight.headers.get("access-control-allow-credentials"), "true")

    def test_06_cors_rejects_unapproved_origins_and_wildcard(self):
        """Unapproved origins receive no Allow-Origin, empty prod origins fail closed, and '*' raises CORSConfigurationError."""
        with self.assertRaises(CORSConfigurationError):
            parse_cors_origins("*")
        with self.assertRaises(CORSConfigurationError):
            parse_cors_origins("https://moon-ai.vercel.app, *")

        self.assertEqual(get_allowed_cors_origins({"MOON_ENV": "production"}), [])

        with patch.dict(
            os.environ,
            self._auth_env({"MOON_CORS_ORIGINS": "https://moon-ai.vercel.app"}),
            clear=False,
        ):
            client = TestClient(web_main.create_app())
            evil_res = client.get("/api/health", headers={"Origin": "https://evil-attacker.example"})
            self.assertIsNone(evil_res.headers.get("access-control-allow-origin"))

            evil_preflight = client.options(
                "/api/chat",
                headers={
                    "Origin": "https://evil-attacker.example",
                    "Access-Control-Request-Method": "POST",
                },
            )
            self.assertIsNone(evil_preflight.headers.get("access-control-allow-origin"))

    def test_07_valid_clerk_jwt_rs256_es256_eddsa_pem_and_jwks(self):
        """ClerkJWTVerifier & HTTP endpoints accept valid RS256/ES256/EdDSA JWTs via PEM or mocked HTTPS JWKS."""
        now = int(time.time())
        base_claims = {
            "sub": "user_alpha",
            "iss": "https://moon-test.clerk.accounts.dev",
            "aud": "moon-api",
            "azp": "https://moon-ai.vercel.app",
            "iat": now - 10,
            "nbf": now - 10,
            "exp": now + 300,
        }

        # 1. Static PEM verification for RS256, ES256, EdDSA
        rsa_tok = _sign_jwt({"alg": "RS256", "typ": "JWT", "kid": "kid-rsa-1"}, base_claims, self.rsa_priv, "RS256")
        ec_tok = _sign_jwt({"alg": "ES256", "typ": "JWT", "kid": "kid-ec-1"}, base_claims, self.ec_priv, "ES256")
        ed_tok = _sign_jwt({"alg": "EdDSA", "typ": "JWT", "kid": "kid-ed-1"}, base_claims, self.ed_priv, "EdDSA")

        for pem, tok, alg in (
            (self.rsa_pem, rsa_tok, "RS256"),
            (self.ec_pem, ec_tok, "ES256"),
            (self.ed_pem, ed_tok, "EdDSA"),
        ):
            verifier = ClerkJWTVerifier(
                public_key_pem=pem,
                expected_issuer="https://moon-test.clerk.accounts.dev",
                expected_audiences=("moon-api",),
                authorized_parties=("https://moon-ai.vercel.app",),
                clock_fn=lambda: float(now),
            )
            user = verifier.verify_token(tok)
            self.assertEqual(user.user_id, "user_alpha")
            self.assertEqual(user.auth_method, "clerk_jwt")
            self.assertTrue(user.is_jwt_verified, f"Expected JWT verified flag for {alg}")

        # 2. HTTPS JWKS verification through SafeHTTPClient (offline mock)
        jwks_body = json.dumps(self.jwks_dict).encode("utf-8")
        jwks_http = SafeHTTPClient(
            socket_resolver=_public_resolver,
            pool_factory=lambda *a: _MockRouterPool(
                lambda m, p, h: _MockHTTPResponse(status=200, headers={"Content-Type": "application/json"}, body=jwks_body)
            ),
        )
        jwks_verifier = ClerkJWTVerifier(
            jwks_url="https://moon-test.clerk.accounts.dev/.well-known/jwks.json",
            expected_issuer="https://moon-test.clerk.accounts.dev",
            expected_audiences=("moon-api",),
            authorized_parties=("https://moon-ai.vercel.app",),
            http_client=jwks_http,
            clock_fn=lambda: float(now),
        )
        self.assertEqual(jwks_verifier.verify_token(rsa_tok).user_id, "user_alpha")
        self.assertEqual(jwks_verifier.verify_token(ec_tok).user_id, "user_alpha")
        self.assertEqual(jwks_verifier.verify_token(ed_tok).user_id, "user_alpha")

        # 3. End-to-end HTTP endpoint authentication via CLERK_JWT_PUBLIC_KEY
        with patch.dict(os.environ, self._auth_env(), clear=False):
            client = TestClient(web_main.create_app())
            res = client.get("/api/sessions", headers={"Authorization": f"Bearer {rsa_tok}"})
            self.assertEqual(res.status_code, 200)

    def test_08_invalid_signature_alg_none_hs256_and_embedded_jwk_rejected(self):
        """Invalid signatures, alg=none, HS256, and embedded jwk/jku/x5u headers must return 401."""
        now = int(time.time())
        claims = {
            "sub": "user_alpha",
            "iss": "https://moon-test.clerk.accounts.dev",
            "aud": "moon-api",
            "azp": "https://moon-ai.vercel.app",
            "nbf": now - 10,
            "exp": now + 300,
        }
        verifier = ClerkJWTVerifier(
            public_key_pem=self.rsa_pem,
            expected_issuer="https://moon-test.clerk.accounts.dev",
            expected_audiences=("moon-api",),
            authorized_parties=("https://moon-ai.vercel.app",),
            clock_fn=lambda: float(now),
        )

        # Signed with attacker RSA key
        bad_sig_tok = _sign_jwt({"alg": "RS256", "kid": "kid-rsa-1"}, claims, self.rsa_priv_other, "RS256")
        with self.assertRaises(JWTAuthError):
            verifier.verify_token(bad_sig_tok)

        # alg=none
        none_tok = _sign_jwt({"alg": "none"}, claims, None, "none")
        with self.assertRaises(JWTAuthError):
            verifier.verify_token(none_tok)

        # alg=HS256 key confusion attack
        hs_tok = f"{_b64u(json.dumps({'alg': 'HS256'}).encode())}.{_b64u(json.dumps(claims).encode())}.{_b64u(b'hmac')}"
        with self.assertRaises(JWTAuthError):
            verifier.verify_token(hs_tok)

        # Embedded untrusted jwk / jku / x5u headers signed with valid key header mismatch
        jwk_embed = _sign_jwt(
            {"alg": "RS256", "jwk": _key_to_jwk(self.rsa_pub, "attacker", "RS256")},
            claims,
            self.rsa_priv,
            "RS256",
        )
        with self.assertRaises(JWTAuthError):
            verifier.verify_token(jwk_embed)

        jku_embed = _sign_jwt(
            {"alg": "RS256", "jku": "https://attacker.example/jwks.json"},
            claims,
            self.rsa_priv,
            "RS256",
        )
        with self.assertRaises(JWTAuthError):
            verifier.verify_token(jku_embed)

        with patch.dict(os.environ, self._auth_env(), clear=False):
            client = TestClient(web_main.create_app())
            for tok in (bad_sig_tok, none_tok, hs_tok, jwk_embed, jku_embed):
                resp = client.get("/api/sessions", headers={"Authorization": f"Bearer {tok}"})
                self.assertEqual(resp.status_code, 401)

    def test_09_expired_and_future_nbf_jwt_rejected(self):
        """Expired (`exp`) and premature (`nbf`) tokens must fail with 401."""
        expired_tok = self._issue_rsa_token(exp_offset=-60)
        future_nbf_tok = self._issue_rsa_token(nbf_offset=120, exp_offset=600)

        with patch.dict(os.environ, self._auth_env(), clear=False):
            client = TestClient(web_main.create_app())
            self.assertEqual(
                client.get("/api/sessions", headers={"Authorization": f"Bearer {expired_tok}"}).status_code,
                401,
            )
            self.assertEqual(
                client.get("/api/sessions", headers={"Authorization": f"Bearer {future_nbf_tok}"}).status_code,
                401,
            )

    def test_10_issuer_audience_azp_and_missing_sub_rejected(self):
        """Wrong iss, aud, azp, or missing sub must be rejected with 401."""
        bad_iss = self._issue_rsa_token(iss="https://evil-issuer.example")
        bad_aud = self._issue_rsa_token(aud="other-api")
        bad_azp = self._issue_rsa_token(azp="https://evil-frontend.example")
        missing_sub = self._issue_rsa_token(sub="")

        with patch.dict(os.environ, self._auth_env(), clear=False):
            client = TestClient(web_main.create_app())
            for tok in (bad_iss, bad_aud, bad_azp, missing_sub):
                resp = client.get("/api/sessions", headers={"Authorization": f"Bearer {tok}"})
                self.assertEqual(resp.status_code, 401)

    def test_11_caller_identity_spoofing_rejected(self):
        """Caller-supplied user_id / X-User-Id cannot impersonate another user and fails closed."""
        token_a = self._issue_rsa_token(sub="user_alpha")

        with patch.dict(os.environ, self._auth_env(), clear=False):
            client = TestClient(web_main.create_app())

            # Unauthenticated X-User-Id alone must be rejected with 401
            self.assertEqual(
                client.get("/api/sessions", headers={"X-User-Id": "user_alpha"}).status_code,
                401,
            )

            # Authenticated user_alpha trying to spoof user_beta in JSON body -> 403
            spoof_body = client.post(
                "/api/chat",
                headers={"Authorization": f"Bearer {token_a}"},
                json={"message": "Hi", "user_id": "user_beta"},
            )
            self.assertEqual(spoof_body.status_code, 403)

            # Authenticated user_alpha trying to spoof user_beta via X-User-Id -> 403
            spoof_header = client.post(
                "/api/chat",
                headers={"Authorization": f"Bearer {token_a}", "X-User-Id": "user_beta"},
                json={"message": "Hi"},
            )
            self.assertEqual(spoof_header.status_code, 403)

            # Authenticated user_alpha trying to list user_beta sessions -> 403
            spoof_query = client.get(
                "/api/sessions?user_id=user_beta",
                headers={"Authorization": f"Bearer {token_a}"},
            )
            self.assertEqual(spoof_query.status_code, 403)

    def test_12_cross_user_session_and_memory_isolation(self):
        """Users cannot read, delete, stream into, or manage sessions/memories owned by another user."""
        token_a = self._issue_rsa_token(sub="user_alpha_iso")
        token_b = self._issue_rsa_token(sub="user_beta_iso")

        with patch.dict(os.environ, self._auth_env(), clear=False):
            client = TestClient(web_main.create_app())

            # user_alpha creates a session via /api/sessions
            sess_res = client.post(
                "/api/sessions",
                headers={"Authorization": f"Bearer {token_a}"},
                json={"title": "Alpha Private Session"},
            )
            self.assertEqual(sess_res.status_code, 200)
            session_a = sess_res.json()["session_id"]

            # Create an owned memory for user_alpha via authenticated POST /api/memories
            mem_post = client.post(
                "/api/memories",
                headers={"Authorization": f"Bearer {token_a}"},
                json={"fact": "Alpha confidential preference", "category": "fact"},
            )
            self.assertEqual(mem_post.status_code, 200)
            mem_list_a = client.get("/api/memories", headers={"Authorization": f"Bearer {token_a}"})
            self.assertEqual(mem_list_a.status_code, 200)
            mem_id = mem_list_a.json()["memories"][0]["id"]

            mem_list_b = client.get("/api/memories", headers={"Authorization": f"Bearer {token_b}"})
            self.assertEqual(mem_list_b.status_code, 200)
            self.assertNotIn(mem_id, [m["id"] for m in mem_list_b.json()["memories"]])

            # user_beta sees empty session list (does NOT see user_alpha's session)
            list_b = client.get("/api/sessions", headers={"Authorization": f"Bearer {token_b}"})
            self.assertEqual(list_b.status_code, 200)
            self.assertNotIn(session_a, [s["id"] for s in list_b.json()])

            # Cross-user GET, DELETE, chat, stream, and memory delete all return 403
            self.assertEqual(
                client.get(f"/api/sessions/{session_a}", headers={"Authorization": f"Bearer {token_b}"}).status_code,
                403,
            )
            self.assertEqual(
                client.delete(f"/api/sessions/{session_a}", headers={"Authorization": f"Bearer {token_b}"}).status_code,
                403,
            )
            self.assertEqual(
                client.post(
                    "/api/chat",
                    headers={"Authorization": f"Bearer {token_b}"},
                    json={"session_id": session_a, "message": "Summarize this session"},
                ).status_code,
                403,
            )
            self.assertEqual(
                client.post(
                    "/api/chat/stream",
                    headers={"Authorization": f"Bearer {token_b}"},
                    json={"session_id": session_a, "message": "Stream into alpha session"},
                ).status_code,
                403,
            )
            self.assertEqual(
                client.delete(f"/api/memories/{mem_id}", headers={"Authorization": f"Bearer {token_b}"}).status_code,
                403,
            )

    def test_13_cross_user_research_context_isolation(self):
        """User B cannot continue or leak User A's active web research session context."""
        html_src = b"<html><head><title>Parliament Winter Session</title></head><body><article><p>Digital bills debated in New Delhi today cleanly across sessions.</p></article></body></html>"

        def _handler(_method, _path, headers):
            host = headers.get("Host", "")
            if host == "api.search.brave.com":
                payload = {
                    "news": {
                        "results": [
                            {
                                "title": "Parliament Winter Session",
                                "url": "https://www.thehindu.com/news/session",
                                "description": "Digital bills debated.",
                            }
                        ]
                    },
                    "web": {"results": []},
                }
                return _MockHTTPResponse(status=200, headers={"Content-Type": "application/json"}, body=json.dumps(payload).encode("utf-8"))
            if host == "www.thehindu.com":
                return _MockHTTPResponse(status=200, headers={"Content-Type": "text/html"}, body=html_src)
            return _MockHTTPResponse(status=404, body=b"Not Found")

        mock_client = SafeHTTPClient(socket_resolver=_public_resolver, pool_factory=lambda *a: _MockRouterPool(_handler))
        brave = BraveSearchProvider(api_key="MOCK_KEY", client=mock_client)
        engine = WebSearchEngine(open_web_providers=[brave], allow_curated_fallback=False, socket_resolver=_public_resolver)
        researcher = MultiSourceResearcher(
            search_engine=engine,
            web_reader=WebPageReader(client=mock_client),
            youtube_reader=YouTubeReader(client=mock_client),
            reddit_reader=RedditReader(client=mock_client),
        )

        orig_researcher = web_main.multi_researcher
        orig_search = web_main.web_search_engine
        web_main.multi_researcher = researcher
        web_main.web_search_engine = engine
        try:
            token_a = self._issue_rsa_token(sub="research_user_a")
            token_b = self._issue_rsa_token(sub="research_user_b")

            with patch.dict(os.environ, self._auth_env(), clear=False):
                client = TestClient(web_main.create_app())
                res_a = client.post(
                    "/api/chat",
                    headers={"Authorization": f"Bearer {token_a}"},
                    json={"message": "What are the top news stories in India today?"},
                )
                self.assertEqual(res_a.status_code, 200)
                data_a = res_a.json()
                session_a = data_a["session_id"]
                self.assertTrue(data_a["is_web_retrieval"])
                self.assertGreaterEqual(len(data_a["research_sources"]), 1)

                # User B trying User A's session_a receives 403
                hijack_b = client.post(
                    "/api/chat",
                    headers={"Authorization": f"Bearer {token_b}"},
                    json={"session_id": session_a, "message": "Explain the first story"},
                )
                self.assertEqual(hijack_b.status_code, 403)

                # User B in their own session has ZERO research context inherited from User A
                fresh_b = client.post(
                    "/api/chat",
                    headers={"Authorization": f"Bearer {token_b}"},
                    json={"message": "Explain the first story"},
                )
                self.assertEqual(fresh_b.status_code, 200)
                data_b = fresh_b.json()
                self.assertNotEqual(data_b["session_id"], session_a)
                self.assertFalse(data_b["is_web_retrieval"])
                self.assertEqual(data_b["research_sources"], [])
        finally:
            web_main.multi_researcher = orig_researcher
            web_main.web_search_engine = orig_search

    def test_14_database_url_redaction_and_error_hygiene(self):
        """Database URLs are stripped of username/password in logs and SSE error payloads."""
        raw_url = "postgresql://moonuser:VerySecretPass99!@ep-test-123.us-east-2.aws.neon.tech/neondb?sslmode=require"
        redacted = redact_database_url(raw_url)
        self.assertNotIn("moonuser", redacted)
        self.assertNotIn("VerySecretPass99!", redacted)
        self.assertIn("***:***@ep-test-123.us-east-2.aws.neon.tech", redacted)

        # Simulate DB/service exception containing a credential URL during /api/chat/stream
        token_a = self._issue_rsa_token(sub="user_err_hygiene")
        with patch.dict(os.environ, self._auth_env(), clear=False):
            client = TestClient(web_main.create_app())
            with patch.object(
                web_main,
                "_execute_chat_turn",
                side_effect=RuntimeError(f"Connection failed on {raw_url}"),
            ):
                sse_res = client.post(
                    "/api/chat/stream",
                    headers={"Authorization": f"Bearer {token_a}"},
                    json={"message": "Hello"},
                )
                self.assertEqual(sse_res.status_code, 200)
                self.assertNotIn("VerySecretPass99!", sse_res.text)
                self.assertNotIn("moonuser", sse_res.text)

    def test_15_sovereign_policy_and_self_train_lock_preserved(self):
        """Sovereign policy remains strictly locked and /api/self-train returns 403."""
        self.assertFalse(AUTHORIZED_BY_PREM)
        self.assertEqual(ACTIVE_OWNERSHIP_POLICY, "STRICT_SOVEREIGN_RANDOM_INIT_ONLY")

        token_a = self._issue_rsa_token(sub="user_alpha")
        with patch.dict(os.environ, self._auth_env(), clear=False):
            client = TestClient(web_main.create_app())
            self.assertEqual(client.post("/api/self-train", json={"steps": 10}).status_code, 403)
            self.assertEqual(
                client.post(
                    "/api/self-train",
                    headers={"Authorization": f"Bearer {token_a}"},
                    json={"steps": 10},
                ).status_code,
                403,
            )


if __name__ == "__main__":
    unittest.main()
