"""
core/security package
Sovereign security, integrity, filtering, external trust, and evidence engines for Moon AI.
"""

from core.security.filtering import (
    SensitiveDataFilter,
    PromptInjectionFilter,
    InputIntegrityValidator
)
from core.security.trust_provider import (
    BaseTrustRootProvider,
    ExternalTrustRootProvider,
    TestIsolatedTrustProvider,
    get_default_trust_provider,
)
from core.security.training_evidence import (
    TrainingEvidenceValidator,
    create_sample_training_evidence,
    is_valid_hex64,
    parse_iso_utc_timestamp,
)
from core.security.training_attestation import (
    compute_file_sha256,
    compute_bytes_sha256,
    construct_canonical_training_payload,
    generate_training_authority_keypair,
    sign_training_attestation,
    verify_training_attestation,
    create_test_training_attestation,
    VALID_TRAINING_PROVENANCE_TIERS,
)
from core.security.secret_hygiene import (
    MissingDatabaseURLError,
    SecretScanFinding,
    load_dotenv_defaults,
    redact_database_url,
    is_placeholder_database_url,
    resolve_required_database_url,
    scan_text_for_secrets,
    scan_files_for_real_secrets,
)
from core.security.cors import (
    CORSConfigurationError,
    is_production_runtime,
    parse_cors_origins,
    get_allowed_cors_origins,
)
from core.security.clerk_auth import (
    AuthenticatedUser,
    ClerkJWTVerifier,
    JWTAuthError,
    is_dev_auth_bypass_enabled,
    validate_production_configuration,
)

__all__ = [
    "SensitiveDataFilter",
    "PromptInjectionFilter",
    "InputIntegrityValidator",
    "BaseTrustRootProvider",
    "ExternalTrustRootProvider",
    "TestIsolatedTrustProvider",
    "get_default_trust_provider",
    "TrainingEvidenceValidator",
    "create_sample_training_evidence",
    "is_valid_hex64",
    "parse_iso_utc_timestamp",
    "compute_file_sha256",
    "compute_bytes_sha256",
    "construct_canonical_training_payload",
    "generate_training_authority_keypair",
    "sign_training_attestation",
    "verify_training_attestation",
    "create_test_training_attestation",
    "VALID_TRAINING_PROVENANCE_TIERS",
    "MissingDatabaseURLError",
    "SecretScanFinding",
    "load_dotenv_defaults",
    "redact_database_url",
    "is_placeholder_database_url",
    "resolve_required_database_url",
    "scan_text_for_secrets",
    "scan_files_for_real_secrets",
    "CORSConfigurationError",
    "is_production_runtime",
    "parse_cors_origins",
    "get_allowed_cors_origins",
    "AuthenticatedUser",
    "ClerkJWTVerifier",
    "JWTAuthError",
    "is_dev_auth_bypass_enabled",
    "validate_production_configuration",
]
