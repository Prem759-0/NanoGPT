#!/usr/bin/env python3
"""
scripts/verify_hf_dispatch_env.py
Fail-closed GitHub Actions workflow_dispatch gate verifier for sync_to_hf.yml.

Reads all user-supplied workflow inputs strictly from environment variables (never
interpolated into shell source) and rejects malformed, injection-shaped, unapproved
branch, wrong commit SHA, or missing confirmation values.
"""
from __future__ import annotations

import os
import re
import sys
from typing import Any, Dict, Mapping, Optional

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import core.policy as policy_mod  # noqa: E402

APPROVED_HF_SPACE_REPO = "a7006418/moon-ai-backend"
APPROVED_SOURCE_BRANCH = "feature/phase-2-7-5-training-lock-audit-closure"
CONFIRM_DEPLOY_PHRASE = "DEPLOY_HF_DOCKER"

# Reject shell metacharacters, newlines, control chars, whitespace, or quotes
_UNSAFE_SHELL_CHARS_RE = re.compile(r"[\x00-\x20\x7f$;|&<>`(){}'\"\\*?!~\[\]]")
_HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_FULL_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_SAFE_BRANCH_RE = re.compile(r"^[A-Za-z0-9._/-]{1,128}$")
_SAFE_CONFIRM_RE = re.compile(r"^[A-Z0-9_]{0,64}$")


class DispatchGateError(ValueError):
    """Raised when workflow_dispatch environment inputs fail validation or security checks."""


def _read_clean_env_value(env: Mapping[str, str], key: str, *, allow_empty: bool = True) -> str:
    raw = env.get(key)
    if raw is None:
        raw_str = ""
    else:
        raw_str = str(raw)
    if not raw_str:
        if not allow_empty:
            raise DispatchGateError(f"Missing required environment variable '{key}'.")
        return ""
    if _UNSAFE_SHELL_CHARS_RE.search(raw_str):
        raise DispatchGateError(
            f"Rejected unsafe or control characters in workflow input/env '{key}'."
        )
    return raw_str


def validate_hf_dispatch_env(environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """
    Validates step-level environment variables populated from GitHub Actions `workflow_dispatch`
    inputs and runner context (`GITHUB_REF_NAME`, `GITHUB_SHA`).
    """
    env = os.environ if environ is None else environ

    locked_repo = _read_clean_env_value(env, "APPROVED_HF_SPACE_REPO", allow_empty=False)
    if locked_repo != APPROVED_HF_SPACE_REPO:
        raise DispatchGateError(
            f"Destination Space repo must be locked to '{APPROVED_HF_SPACE_REPO}', got '{locked_repo}'."
        )

    locked_branch = _read_clean_env_value(env, "APPROVED_SOURCE_BRANCH", allow_empty=False)
    if locked_branch != APPROVED_SOURCE_BRANCH:
        raise DispatchGateError(
            f"Approved source branch must be locked to '{APPROVED_SOURCE_BRANCH}', got '{locked_branch}'."
        )

    actual_branch = _read_clean_env_value(env, "ACTUAL_BRANCH", allow_empty=False)
    input_branch = _read_clean_env_value(env, "INPUT_SOURCE_BRANCH", allow_empty=False)
    if not _SAFE_BRANCH_RE.fullmatch(actual_branch) or not _SAFE_BRANCH_RE.fullmatch(input_branch):
        raise DispatchGateError("Branch name contains invalid characters.")
    if actual_branch != APPROVED_SOURCE_BRANCH or input_branch != APPROVED_SOURCE_BRANCH:
        raise DispatchGateError(
            f"Refusing HF Space sync from unapproved branch actual='{actual_branch}' / input='{input_branch}' "
            f"(locked to '{APPROVED_SOURCE_BRANCH}')."
        )

    actual_sha = _read_clean_env_value(env, "ACTUAL_SHA", allow_empty=False)
    if not _FULL_SHA_RE.fullmatch(actual_sha):
        raise DispatchGateError(f"ACTUAL_SHA must be a valid 40-char Git hex SHA, got '{actual_sha}'.")

    raw_dry_run = _read_clean_env_value(env, "INPUT_DRY_RUN", allow_empty=False)
    if raw_dry_run not in ("true", "false"):
        raise DispatchGateError(f"INPUT_DRY_RUN must be literal 'true' or 'false', got '{raw_dry_run}'.")
    dry_run = raw_dry_run == "true"

    pinned_sha = _read_clean_env_value(env, "INPUT_EXPECTED_COMMIT_SHA", allow_empty=True)
    if pinned_sha:
        if not _HEX_SHA_RE.fullmatch(pinned_sha):
            raise DispatchGateError("INPUT_EXPECTED_COMMIT_SHA must be 7-40 hexadecimal characters.")
        if not actual_sha.lower().startswith(pinned_sha.lower()):
            raise DispatchGateError(
                f"Commit SHA mismatch: expected prefix '{pinned_sha}', got '{actual_sha}'."
            )
    elif not dry_run:
        raise DispatchGateError(
            "Live deployment (dry_run=false) requires INPUT_EXPECTED_COMMIT_SHA pinned to 7-40 hex chars."
        )

    confirm_deploy = _read_clean_env_value(env, "INPUT_CONFIRM_DEPLOY", allow_empty=True)
    if not _SAFE_CONFIRM_RE.fullmatch(confirm_deploy):
        raise DispatchGateError("INPUT_CONFIRM_DEPLOY contains invalid characters.")
    if not dry_run and confirm_deploy != CONFIRM_DEPLOY_PHRASE:
        raise DispatchGateError(f"Live deployment requires INPUT_CONFIRM_DEPLOY='{CONFIRM_DEPLOY_PHRASE}'.")

    # Reject any accidental attempt to reintroduce a runtime space_repo override env var
    extra_override = env.get("INPUT_SPACE_REPO")
    if extra_override is not None and str(extra_override).strip() != "":
        raise DispatchGateError("Arbitrary space_repo workflow overrides are strictly prohibited.")

    if policy_mod.AUTHORIZED_BY_PREM is not False:
        raise DispatchGateError("Sovereign policy violation: AUTHORIZED_BY_PREM must be False.")
    if policy_mod.get_active_policy() != "STRICT_SOVEREIGN_RANDOM_INIT_ONLY":
        raise DispatchGateError("Sovereign policy violation: active policy must be STRICT_SOVEREIGN_RANDOM_INIT_ONLY.")

    return {
        "approved_repo": locked_repo,
        "approved_branch": actual_branch,
        "actual_sha": actual_sha,
        "dry_run": dry_run,
        "pinned_sha": pinned_sha or None,
        "policy": policy_mod.get_active_policy(),
    }


def main() -> int:
    try:
        res = validate_hf_dispatch_env(os.environ)
    except DispatchGateError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(
        f"[HF-DISPATCH-GATE-OK] target={res['approved_repo']} branch={res['approved_branch']} "
        f"sha={res['actual_sha'][:12]} dry_run={res['dry_run']} policy={res['policy']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
