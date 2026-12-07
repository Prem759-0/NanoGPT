"""
core/security/clerk_auth.py
Server-Side Clerk JWT Verification & Strict Identity Enforcement for Moon AI.

Security Guarantees:
  1. Verifies asymmetric JWS signatures (RS256, RS384, RS512, ES256, EdDSA) using
     `cryptography` against server-configured PEM keys or JWKS endpoints ONLY.
  2. Rejects 'alg=none', symmetric HMAC ('HS*') confusion, and embedded 'jwk'/'jku'/'x5u'.
  3. Validates expiration ('exp'), not-before ('nbf'), non-empty subject ('sub'),
     issuer ('iss' when CLERK_ISSUER set), audience ('aud' when CLERK_AUDIENCE set),
     and authorized party ('azp' when CLERK_AUTHORIZED_PARTIES set).
  4. Never trusts caller-supplied `user_id` or `X-User-Id` as authentication proof.
  5. Fails closed by default (`401` / `503`); development bypass requires explicit
     opt-in (`MOON_ENV=development` + `MOON_DEV_AUTH_BYPASS=true`) and is permanently
     disabled in production / hosted environments.
"""
from __future__ import annotations

import base64
import json
import os
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, padding, rsa
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature

from core.security.cors import CORSConfigurationError, get_allowed_cors_origins, is_production_runtime
from core.security.secret_hygiene import is_placeholder_database_url
from core.tools.web.client import DEFAULT_ALLOWED_CONTENT_TYPES, SafeHTTPClient

_SUPPORTED_ALGS = {
    "RS256": hashes.SHA256,
    "RS384": hashes.SHA384,
    "RS512": hashes.SHA512,
    "ES256": hashes.SHA256,
    "EdDSA": None,
}
_FORBIDDEN_HEADER_PARAMS = {"jwk", "jku", "x5u", "x5c"}


class JWTAuthError(Exception):
    """Raised when JWT authentication or verifier configuration fails closed."""

    def __init__(self, detail: str, status_code: int = 401) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


@dataclass(frozen=True)
class AuthenticatedUser:
    """Authoritative server-verified caller identity."""
    user_id: str
    auth_method: str  # 'clerk_jwt' | 'dev_bypass'
    is_jwt_verified: bool
    issuer: Optional[str] = None
    audience: Optional[str] = None
    session_id: Optional[str] = None
    claims: Dict[str, Any] = field(default_factory=dict)


def _b64url_decode(segment: str) -> bytes:
    raw = str(segment or "").strip()
    if not raw or len(raw) % 4 == 1:
        raise JWTAuthError("Malformed JWT base64url segment.", status_code=401)
    padded = raw + "=" * (-len(raw) % 4)
    try:
        return base64.urlsafe_b64decode(padded.encode("ascii"))
    except Exception as exc:
        raise JWTAuthError("Malformed JWT base64url encoding.", status_code=401) from exc


def _jwk_to_public_key(jwk: Mapping[str, Any]) -> Any:
    kty = str(jwk.get("kty") or "").upper()
    use = str(jwk.get("use") or "sig").lower()
    if use not in ("sig", ""):
        raise JWTAuthError("Unsupported JWK usage.", status_code=401)

    if kty == "RSA":
        n_bytes = _b64url_decode(str(jwk.get("n") or ""))
        e_bytes = _b64url_decode(str(jwk.get("e") or ""))
        n_val = int.from_bytes(n_bytes, "big")
        e_val = int.from_bytes(e_bytes, "big")
        if n_val <= 0 or e_val <= 0:
            raise JWTAuthError("Invalid RSA JWK parameters.", status_code=401)
        return rsa.RSAPublicNumbers(e_val, n_val).public_key()

    if kty == "EC":
        crv = str(jwk.get("crv") or "")
        if crv != "P-256":
            raise JWTAuthError("Unsupported EC curve in JWK.", status_code=401)
        x_val = int.from_bytes(_b64url_decode(str(jwk.get("x") or "")), "big")
        y_val = int.from_bytes(_b64url_decode(str(jwk.get("y") or "")), "big")
        return ec.EllipticCurvePublicNumbers(x_val, y_val, ec.SECP256R1()).public_key()

    if kty == "OKP" and str(jwk.get("crv") or "") == "Ed25519":
        return ed25519.Ed25519PublicKey.from_public_bytes(_b64url_decode(str(jwk.get("x") or "")))

    raise JWTAuthError("Unsupported JWK key type.", status_code=401)


def _normalize_issuer(val: Optional[str]) -> str:
    return str(val or "").strip().rstrip("/")


def _parse_bool_flag(raw: Optional[str], default: bool = False) -> bool:
    if raw is None or not str(raw).strip():
        return default
    low = str(raw).strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    return default


_AUTH_PLACEHOLDER_MARKERS = (
    "your-clerk-domain",
    "your_clerk",
    "your-api-audience",
    "your_api_audience",
    "<",
    ">",
    "placeholder",
    "replace_me",
    "changeme",
)


def _looks_like_auth_placeholder(val: Optional[str]) -> bool:
    low = str(val or "").strip().lower()
    if not low:
        return False
    return any(marker in low for marker in _AUTH_PLACEHOLDER_MARKERS)


class ClerkJWTVerifier:
    """
    Server-side cryptographic Clerk JWT verifier supporting static PEM keys,
    static JWKS JSON, and SSRF-safe HTTPS JWKS endpoint fetching with key caching.
    """

    def __init__(
        self,
        *,
        public_key_pem: Optional[str] = None,
        jwks_json: Optional[str] = None,
        jwks_url: Optional[str] = None,
        expected_issuer: Optional[str] = None,
        expected_audiences: Sequence[str] = (),
        authorized_parties: Sequence[str] = (),
        require_issuer: bool = False,
        require_audience: bool = False,
        require_authorized_parties: bool = False,
        leeway_seconds: int = 5,
        jwks_cache_ttl_sec: float = 300.0,
        http_client: Optional[SafeHTTPClient] = None,
        clock_fn=None,
    ) -> None:
        self.expected_issuer = _normalize_issuer(expected_issuer) if expected_issuer else None
        if self.expected_issuer and _looks_like_auth_placeholder(self.expected_issuer):
            raise JWTAuthError("Configured CLERK_ISSUER contains unresolved placeholder text.", status_code=503)
        self.expected_audiences = [a.strip() for a in expected_audiences if str(a).strip()]
        if any(_looks_like_auth_placeholder(a) for a in self.expected_audiences):
            raise JWTAuthError("Configured CLERK_AUDIENCE contains unresolved placeholder text.", status_code=503)
        self.authorized_parties = [p.strip().rstrip("/") for p in authorized_parties if str(p).strip()]
        self.require_issuer = bool(require_issuer)
        self.require_audience = bool(require_audience)
        self.require_authorized_parties = bool(require_authorized_parties)
        self.leeway_seconds = max(0, int(leeway_seconds))
        self.jwks_cache_ttl_sec = max(1.0, float(jwks_cache_ttl_sec))
        self.http_client = http_client or SafeHTTPClient(
            connect_timeout=4.0,
            read_timeout=6.0,
            max_redirects=2,
            allowed_content_types=DEFAULT_ALLOWED_CONTENT_TYPES | {"application/jwk-set+json"},
        )
        self._clock_fn = clock_fn or time.time

        self._lock = threading.RLock()
        self._static_pem_key = None
        if public_key_pem and str(public_key_pem).strip():
            norm_pem = str(public_key_pem).replace("\\n", "\n").strip()
            try:
                self._static_pem_key = serialization.load_pem_public_key(norm_pem.encode("utf-8"))
            except Exception as exc:
                raise JWTAuthError("Configured CLERK_JWT_PUBLIC_KEY PEM is invalid.", status_code=503) from exc

        self._static_jwks_by_kid: Dict[str, Any] = {}
        self._static_jwks_list: List[Any] = []
        if jwks_json and str(jwks_json).strip():
            self._load_jwks_into(str(jwks_json), self._static_jwks_by_kid, self._static_jwks_list)

        self.jwks_url = str(jwks_url or "").strip() or None
        if self.jwks_url:
            if _looks_like_auth_placeholder(self.jwks_url):
                raise JWTAuthError("Configured CLERK_JWKS_URL contains unresolved placeholder text.", status_code=503)
            parsed = urllib.parse.urlsplit(self.jwks_url)
            if parsed.scheme.lower() != "https" or not parsed.hostname:
                raise JWTAuthError("CLERK_JWKS_URL must be a valid HTTPS URL.", status_code=503)

        self._cached_remote_by_kid: Dict[str, Any] = {}
        self._cached_remote_list: List[Any] = []
        self._cache_expires_at: float = 0.0
        self._last_refresh_at: float = 0.0

    @classmethod
    def from_env(
        cls,
        environ: Optional[Mapping[str, str]] = None,
        *,
        http_client: Optional[SafeHTTPClient] = None,
    ) -> "ClerkJWTVerifier":
        env = os.environ if environ is None else environ
        pem = env.get("CLERK_JWT_PUBLIC_KEY") or env.get("CLERK_JWT_KEY")
        jwks_json = env.get("CLERK_JWKS_JSON")
        issuer = str(env.get("CLERK_ISSUER") or "").strip() or None
        jwks_url = str(env.get("CLERK_JWKS_URL") or "").strip() or None
        if not jwks_url and not pem and not jwks_json and issuer and issuer.startswith("https://"):
            jwks_url = f"{issuer.rstrip('/')}/.well-known/jwks.json"

        raw_aud = str(env.get("CLERK_AUDIENCE") or "").strip()
        audiences = [a.strip() for a in raw_aud.split(",") if a.strip()] if raw_aud else []
        raw_azp = str(env.get("CLERK_AUTHORIZED_PARTIES") or "").strip()
        azp_list = [p.strip() for p in raw_azp.split(",") if p.strip()] if raw_azp else []

        is_prod = is_production_runtime(env)
        require_issuer = is_prod or _parse_bool_flag(env.get("MOON_REQUIRE_CLERK_ISSUER"), default=False)
        require_audience = bool(audiences) or _parse_bool_flag(env.get("MOON_REQUIRE_CLERK_AUDIENCE"), default=False)
        require_azp = bool(azp_list) or _parse_bool_flag(env.get("MOON_REQUIRE_CLERK_AZP"), default=False)

        return cls(
            public_key_pem=pem,
            jwks_json=jwks_json,
            jwks_url=jwks_url,
            expected_issuer=issuer,
            expected_audiences=audiences,
            authorized_parties=azp_list,
            require_issuer=require_issuer,
            require_audience=require_audience,
            require_authorized_parties=require_azp,
            http_client=http_client,
        )

    @property
    def has_signing_keys(self) -> bool:
        return bool(self._static_pem_key is not None or self._static_jwks_list or self.jwks_url)

    @property
    def is_configured(self) -> bool:
        if not self.has_signing_keys:
            return False
        if self.require_issuer and not self.expected_issuer:
            return False
        if self.require_audience and not self.expected_audiences:
            return False
        if self.require_authorized_parties and not self.authorized_parties:
            return False
        return True

    @staticmethod
    def _load_jwks_into(raw_json: str, by_kid: Dict[str, Any], key_list: List[Any]) -> None:
        try:
            doc = json.loads(raw_json)
        except Exception as exc:
            raise JWTAuthError("Invalid JWKS JSON document.", status_code=503) from exc
        keys = doc.get("keys")
        if not isinstance(keys, list) or not keys:
            raise JWTAuthError("JWKS document contains no keys.", status_code=503)
        by_kid.clear()
        key_list.clear()
        for entry in keys:
            if not isinstance(entry, dict):
                continue
            try:
                pub = _jwk_to_public_key(entry)
            except JWTAuthError:
                continue
            key_list.append(pub)
            kid = entry.get("kid")
            if isinstance(kid, str) and kid.strip():
                by_kid[kid.strip()] = pub
        if not key_list:
            raise JWTAuthError("JWKS contains no supported signing keys.", status_code=503)

    def _refresh_remote_jwks(self, *, force: bool = False) -> None:
        if not self.jwks_url:
            return
        now = float(self._clock_fn())
        with self._lock:
            if not force and self._cached_remote_list and now < self._cache_expires_at:
                return
            if force and self._last_refresh_at and (now - self._last_refresh_at) < 5.0 and self._cached_remote_list:
                return
            res = self.http_client.get(self.jwks_url, custom_headers={"Accept": "application/json"})
            self._last_refresh_at = now
            if not res.is_success:
                raise JWTAuthError("Unable to retrieve Clerk JWKS signing keys.", status_code=503)
            new_kid: Dict[str, Any] = {}
            new_list: List[Any] = []
            self._load_jwks_into(res.content_text, new_kid, new_list)
            self._cached_remote_by_kid = new_kid
            self._cached_remote_list = new_list
            self._cache_expires_at = now + self.jwks_cache_ttl_sec

    def _assert_configured(self) -> None:
        if not self.has_signing_keys:
            raise JWTAuthError("Server Clerk JWT verifier is not configured.", status_code=503)
        if self.require_issuer and not self.expected_issuer:
            raise JWTAuthError("CLERK_ISSUER is required in production mode.", status_code=503)
        if self.require_audience and not self.expected_audiences:
            raise JWTAuthError("CLERK_AUDIENCE is required when audience validation is enforced.", status_code=503)
        if self.require_authorized_parties and not self.authorized_parties:
            raise JWTAuthError(
                "CLERK_AUTHORIZED_PARTIES is required when authorized-party validation is enforced.",
                status_code=503,
            )

    def _resolve_signing_keys(self, kid: Optional[str]) -> List[Any]:
        self._assert_configured()

        candidates: List[Any] = []
        if self._static_pem_key is not None:
            candidates.append(self._static_pem_key)

        if self._static_pem_key is not None and not self._static_jwks_list and not self.jwks_url:
            return candidates

        if kid:
            if kid in self._static_jwks_by_kid:
                candidates.append(self._static_jwks_by_kid[kid])
            if self.jwks_url:
                with self._lock:
                    if not self._cached_remote_list or float(self._clock_fn()) >= self._cache_expires_at:
                        self._refresh_remote_jwks(force=False)
                    if kid not in self._cached_remote_by_kid:
                        self._refresh_remote_jwks(force=True)
                    if kid in self._cached_remote_by_kid:
                        candidates.append(self._cached_remote_by_kid[kid])
        else:
            if len(self._static_jwks_list) == 1:
                candidates.append(self._static_jwks_list[0])
            elif self.jwks_url and not self._static_jwks_list:
                self._refresh_remote_jwks(force=False)
                if len(self._cached_remote_list) == 1:
                    candidates.append(self._cached_remote_list[0])

        if not candidates:
            raise JWTAuthError("JWT signing key ('kid') was not found in server verifier keys.", status_code=401)
        return candidates

    @staticmethod
    def _verify_signature(pub_key: Any, alg: str, signing_input: bytes, signature: bytes) -> bool:
        try:
            if alg.startswith("RS"):
                if not isinstance(pub_key, rsa.RSAPublicKey):
                    return False
                hash_cls = _SUPPORTED_ALGS[alg]
                pub_key.verify(signature, signing_input, padding.PKCS1v15(), hash_cls())
                return True
            if alg == "ES256":
                if not isinstance(pub_key, ec.EllipticCurvePublicKey) or len(signature) != 64:
                    return False
                r_int = int.from_bytes(signature[:32], "big")
                s_int = int.from_bytes(signature[32:], "big")
                der_sig = encode_dss_signature(r_int, s_int)
                pub_key.verify(der_sig, signing_input, ec.ECDSA(hashes.SHA256()))
                return True
            if alg == "EdDSA":
                if not isinstance(pub_key, ed25519.Ed25519PublicKey):
                    return False
                pub_key.verify(signature, signing_input)
                return True
        except InvalidSignature:
            return False
        except Exception:
            return False
        return False

    def verify_token(self, token: str) -> AuthenticatedUser:
        """Cryptographically verifies a JWT and validates standard & Clerk claims."""
        self._assert_configured()

        raw = str(token or "").strip()
        parts = raw.split(".")
        if len(parts) != 3 or any(not p for p in parts):
            raise JWTAuthError("Malformed JWT token structure.", status_code=401)

        header_b64, payload_b64, sig_b64 = parts
        try:
            header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
            claims = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        except JWTAuthError:
            raise
        except Exception as exc:
            raise JWTAuthError("Invalid JWT JSON payload.", status_code=401) from exc

        if not isinstance(header, dict) or not isinstance(claims, dict):
            raise JWTAuthError("JWT header and payload must be JSON objects.", status_code=401)

        if any(k in header for k in _FORBIDDEN_HEADER_PARAMS):
            raise JWTAuthError("Embedded JWT key headers are strictly prohibited.", status_code=401)

        alg = str(header.get("alg") or "").strip()
        if alg not in _SUPPORTED_ALGS:
            raise JWTAuthError("Unsupported or insecure JWT signing algorithm.", status_code=401)

        kid_raw = header.get("kid")
        kid = kid_raw.strip() if isinstance(kid_raw, str) and kid_raw.strip() else None
        sig_bytes = _b64url_decode(sig_b64)
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")

        candidate_keys = self._resolve_signing_keys(kid)
        if not any(self._verify_signature(k, alg, signing_input, sig_bytes) for k in candidate_keys):
            raise JWTAuthError("Invalid JWT cryptographic signature.", status_code=401)

        now = float(self._clock_fn())

        # Mandatory expiration validation
        exp = claims.get("exp")
        if isinstance(exp, bool) or not isinstance(exp, (int, float)):
            raise JWTAuthError("JWT is missing valid 'exp' claim.", status_code=401)
        if now - self.leeway_seconds > float(exp):
            raise JWTAuthError("JWT has expired.", status_code=401)

        # Optional not-before validation
        nbf = claims.get("nbf")
        if nbf is not None:
            if isinstance(nbf, bool) or not isinstance(nbf, (int, float)):
                raise JWTAuthError("JWT contains malformed 'nbf' claim.", status_code=401)
            if now + self.leeway_seconds < float(nbf):
                raise JWTAuthError("JWT is not yet valid ('nbf').", status_code=401)

        # Mandatory non-empty subject
        sub = claims.get("sub")
        if not isinstance(sub, str) or not sub.strip():
            raise JWTAuthError("JWT is missing valid 'sub' claim.", status_code=401)

        # Issuer check
        iss_norm = _normalize_issuer(claims.get("iss")) if claims.get("iss") is not None else None
        if self.expected_issuer:
            if not iss_norm or iss_norm != self.expected_issuer:
                raise JWTAuthError("JWT issuer does not match expected CLERK_ISSUER.", status_code=401)

        # Audience check (when CLERK_AUDIENCE is configured)
        aud_claim = claims.get("aud")
        if self.expected_audiences:
            if isinstance(aud_claim, str):
                aud_set = {aud_claim.strip()}
            elif isinstance(aud_claim, list):
                aud_set = {str(a).strip() for a in aud_claim}
            else:
                aud_set = set()
            if not aud_set.intersection(self.expected_audiences):
                raise JWTAuthError("JWT audience does not match expected CLERK_AUDIENCE.", status_code=401)

        # Authorized party check (when CLERK_AUTHORIZED_PARTIES is configured)
        if self.authorized_parties:
            azp = str(claims.get("azp") or "").strip().rstrip("/")
            if not azp or azp not in self.authorized_parties:
                raise JWTAuthError("JWT 'azp' claim is not an authorized party.", status_code=401)

        aud_out = aud_claim if isinstance(aud_claim, str) else (",".join(aud_claim) if isinstance(aud_claim, list) else None)
        sid = claims.get("sid") if isinstance(claims.get("sid"), str) else None
        return AuthenticatedUser(
            user_id=sub.strip(),
            auth_method="clerk_jwt",
            is_jwt_verified=True,
            issuer=iss_norm,
            audience=aud_out,
            session_id=sid,
            claims=claims,
        )


def is_dev_auth_bypass_enabled(environ: Optional[Mapping[str, str]] = None) -> bool:
    """
    Returns True ONLY when explicitly opted into in a non-production development environment.
    Permanently False in production, staging, or hosted Space/cloud containers.
    """
    env = os.environ if environ is None else environ
    if is_production_runtime(env):
        return False
    moon_env = str(env.get("MOON_ENV") or "").strip().lower()
    if moon_env not in ("development", "dev", "local", "test"):
        return False
    return str(env.get("MOON_DEV_AUTH_BYPASS") or "").strip().lower() in ("1", "true", "yes")


def validate_production_configuration(environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """
    Performs non-secret runtime readiness & security configuration validation.
    Never logs or returns credential values, PEM keys, JWKS JSON, or raw DB URLs.
    """
    env = os.environ if environ is None else environ
    is_prod = is_production_runtime(env)
    errors: List[str] = []
    warnings: List[str] = []

    verifier: Optional[ClerkJWTVerifier] = None
    try:
        verifier = ClerkJWTVerifier.from_env(env)
    except JWTAuthError as exc:
        errors.append(exc.detail)

    if verifier is not None:
        if is_prod and not verifier.has_signing_keys:
            errors.append(
                "Clerk signing keys are unconfigured (set CLERK_ISSUER, CLERK_JWKS_URL, or CLERK_JWT_PUBLIC_KEY)."
            )
        if is_prod and not verifier.expected_issuer:
            errors.append("CLERK_ISSUER is required in production mode.")
        if verifier.require_audience and not verifier.expected_audiences:
            errors.append("CLERK_AUDIENCE is required when MOON_REQUIRE_CLERK_AUDIENCE=true.")
        elif is_prod and not verifier.expected_audiences:
            warnings.append("CLERK_AUDIENCE is unset; audience validation is recommended if using Clerk JWT templates.")
        if verifier.require_authorized_parties and not verifier.authorized_parties:
            errors.append("CLERK_AUTHORIZED_PARTIES is required when MOON_REQUIRE_CLERK_AZP=true.")
        elif is_prod and not verifier.authorized_parties:
            warnings.append("CLERK_AUTHORIZED_PARTIES is unset; azp allowlisting is recommended for production origins.")

    if is_prod and _parse_bool_flag(env.get("MOON_DEV_AUTH_BYPASS"), default=False):
        errors.append("MOON_DEV_AUTH_BYPASS=true is prohibited in production or hosted Space environments.")

    cors_count = 0
    try:
        cors_origins = get_allowed_cors_origins(env)
        cors_count = len(cors_origins)
        if is_prod and cors_count == 0:
            errors.append("MOON_CORS_ORIGINS (or FRONTEND_ORIGIN) must configure explicit non-wildcard production origins.")
    except CORSConfigurationError as exc:
        errors.append(str(exc))

    raw_db_url = str(env.get("DATABASE_URL") or "").strip()
    require_db = _parse_bool_flag(env.get("MOON_REQUIRE_DATABASE_URL"), default=False)
    if raw_db_url:
        if raw_db_url.startswith(("postgresql://", "postgres://")):
            if is_placeholder_database_url(raw_db_url):
                db_backend = "invalid_placeholder"
                db_configured = False
                errors.append("DATABASE_URL contains placeholder template text; configure a real Postgres URL or unset it.")
            else:
                db_backend = "postgres"
                db_configured = True
        elif raw_db_url.startswith("sqlite://"):
            db_backend = "sqlite_explicit"
            db_configured = True
            if is_prod:
                warnings.append("DATABASE_URL uses SQLite; ephemeral container filesystems reset across Space rebuilds.")
        else:
            db_backend = "unsupported_scheme"
            db_configured = False
            errors.append("DATABASE_URL uses an unsupported scheme; expected postgresql://, postgres://, or sqlite://.")
    else:
        db_backend = "sqlite_ephemeral" if is_prod else "sqlite_local"
        db_configured = False
        if is_prod and require_db:
            errors.append("DATABASE_URL is required when MOON_REQUIRE_DATABASE_URL=true in production mode.")
        elif is_prod:
            warnings.append("DATABASE_URL is unset; container uses ephemeral local SQLite unless Postgres is configured.")

    return {
        "is_production": is_prod,
        "is_valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "auth_configured": bool(verifier is not None and verifier.is_configured),
        "issuer_configured": bool(verifier is not None and verifier.expected_issuer),
        "audience_configured": bool(verifier is not None and verifier.expected_audiences),
        "authorized_parties_configured": bool(verifier is not None and verifier.authorized_parties),
        "cors_origins_count": cors_count,
        "database_configured": db_configured,
        "database_backend": db_backend,
    }
