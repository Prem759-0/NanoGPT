#!/usr/bin/env python3
"""
scripts/stage_hf_space.py
Deterministic Hugging Face Docker Space bundler and security/whitelist verifier.

Guarantees:
  - Stages ONLY verified FastAPI Docker backend code, dependencies, and required
    read-only dataset/registry metadata (mapping README_SPACES.md -> README.md).
  - Strictly excludes legacy Gradio entrypoints (app.py, spaces_app.py), secrets
    (.env*), local SQLite databases, checkpoints/weights (*.pt, *.gguf, *.bin),
    generated user media, tests, docs, frontend/node_modules, and quarantine data.
  - Scans all staged text files via `core.security.secret_hygiene` to block any
    accidental live credentials before staging or upload completes.
  - Supports --dry-run (validation without writing bundle) and --output-dir.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

def _load_scan_files_for_real_secrets():
    try:
        from core.security.secret_hygiene import scan_files_for_real_secrets as _fn
        return _fn
    except ModuleNotFoundError:
        import importlib.util

        hygiene_path = os.path.join(PROJECT_ROOT, "core", "security", "secret_hygiene.py")
        spec = importlib.util.spec_from_file_location("_moon_secret_hygiene_stdlib", hygiene_path)
        if spec is None or spec.loader is None:
            raise
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod.scan_files_for_real_secrets


scan_files_for_real_secrets = _load_scan_files_for_real_secrets()  # noqa: E402

APPROVED_HF_SPACE_REPO = "a7006418/moon-ai-backend"

# Single-source-of-truth whitelist rules for the Hugging Face Docker Space bundle
REQUIRED_ROOT_FILE_MAP: Dict[str, str] = {
    "Dockerfile": "Dockerfile",
    "README_SPACES.md": "README.md",
    "requirements-webapp.txt": "requirements-webapp.txt",
    ".dockerignore": ".dockerignore",
    "model.py": "model.py",
}

REQUIRED_DATA_FILES: Tuple[str, ...] = (
    "datasets/__init__.py",
    "datasets/manifests/prod_chat_train.jsonl",
    "datasets/manifests/prod_chat_val.jsonl",
    "datasets/manifests/prod_chat_test.jsonl",
    "datasets/manifests/prod_chat_provenance.json",
    "datasets/sources/source_registry.json",
    "models/chat/tokenizer.json",
    "models/model_registry.json",
    "models/registry.json",
    "models/registry_manager.py",
    "data/reports/moon_preflight_audit.json",
    "data/reports/moon_chat_preflight_readiness.json",
    "data/reports/moon_chat_dataset_truth_audit.json",
    "data/reports/moon_chat_dataset_progress.json",
)

PLACEHOLDER_KEEP_FILES: Tuple[str, ...] = (
    "webapp/static/generated/.gitkeep",
    "data/documents/.gitkeep",
    "data/sandbox/.gitkeep",
)

ALLOWED_SOURCE_TREE_RULES: Sequence[Tuple[str, Tuple[str, ...]]] = (
    ("webapp", (".py", ".html", ".js", ".css", ".gitkeep")),
    ("core", (".py", ".json")),
    ("multimodal", (".py",)),
    ("sandbox", (".py",)),
    ("backend", (".py",)),
    ("datasets/chat", (".py",)),
    ("datasets/security", (".py", ".json")),
)

# Fail-closed blocklist checked against EVERY staged bundle relative path
FORBIDDEN_PATH_EXACT: set[str] = {
    "app.py",
    "spaces_app.py",
    "spaces_requirements.txt",
    "requirements.txt",
    "requirements-gpu.txt",
    "train.py",
    "sample.py",
    "bench.py",
    "configurator.py",
    ".env",
    ".env.example",
    "DEPLOYMENT_GUIDE.md",
}

FORBIDDEN_DIR_PREFIXES: Tuple[str, ...] = (
    ".git/",
    ".github/",
    ".venv/",
    "venv/",
    "frontend/",
    "node_modules/",
    "tests/",
    "docs/",
    "notebooks/",
    "scripts/",
    "outputs/",
    "models/checkpoints/",
    "models/teachers/",
    "models/higgsfield_3d/",
    "datasets/quarantine/",
    "datasets/staging/",
    "datasets/pretrain/staging/",
    "datasets/pretrain/manifests/",
    "datasets/pretrain/snapshots/",
    "datasets/pretrain/shards/",
    "datasets/development/",
    "datasets/sources/raw_cache/",
)

FORBIDDEN_EXTENSIONS: Tuple[str, ...] = (
    ".db",
    ".db-wal",
    ".db-shm",
    ".sqlite",
    ".sqlite3",
    ".pt",
    ".pth",
    ".bin",
    ".safetensors",
    ".ckpt",
    ".gguf",
    ".pkl",
    ".onnx",
    ".h5",
    ".pem",
    ".key",
    ".mp4",
    ".avi",
    ".mov",
    ".pptx",
    ".xlsx",
    ".pdf",
    ".pyc",
    ".pyo",
)

TEXT_SCAN_EXTENSIONS: Tuple[str, ...] = (
    ".py",
    ".txt",
    ".md",
    ".json",
    ".jsonl",
    ".html",
    ".js",
    ".css",
    ".yml",
    ".yaml",
)


class BundleValidationError(RuntimeError):
    """Raised when the Hugging Face Space bundle fails whitelist, security, or contract checks."""


def _is_forbidden_bundle_path(rel_posix: str) -> Optional[str]:
    norm = rel_posix.replace("\\", "/").lstrip("./")
    base = os.path.basename(norm)
    low = norm.lower()
    low_base = base.lower()

    if base == ".env" or low_base.startswith(".env."):
        return f"Forbidden environment file '{norm}'"
    if norm in FORBIDDEN_PATH_EXACT:
        return f"Forbidden legacy/non-runtime file '{norm}'"
    for prefix in FORBIDDEN_DIR_PREFIXES:
        if low.startswith(prefix) or f"/{prefix}" in low:
            return f"Forbidden directory prefix '{prefix}' in '{norm}'"
    if "__pycache__/" in low or low_base.endswith(".pyc") or low_base.endswith(".pyo"):
        return f"Forbidden Python bytecode artifact '{norm}'"
    if low.startswith("webapp/static/generated/") and low != "webapp/static/generated/.gitkeep":
        return f"Forbidden generated media artifact '{norm}'"
    if low.startswith(("data/documents/", "data/sandbox/")) and not low.endswith("/.gitkeep"):
        return f"Forbidden runtime document/sandbox file '{norm}'"
    for ext in FORBIDDEN_EXTENSIONS:
        if low_base.endswith(ext):
            return f"Forbidden binary/db/media extension '{ext}' in '{norm}'"
    if fnmatch.fnmatch(low_base, "moon_chat_*.pt"):
        return f"Forbidden checkpoint artifact '{norm}'"
    return None


def _validate_space_frontmatter_and_dockerfile(
    readme_text: str,
    dockerfile_text: str,
    requirements_text: str,
) -> None:
    fm_match = re.match(r"^---\s*\n(.*?)\n---\s*\n", readme_text, flags=re.DOTALL)
    if not fm_match:
        raise BundleValidationError("Space README.md is missing required YAML frontmatter ('--- ... ---').")
    frontmatter = fm_match.group(1)
    if not re.search(r"(?m)^sdk:\s*docker\s*$", frontmatter):
        raise BundleValidationError("Space README.md frontmatter must declare 'sdk: docker'.")
    if not re.search(r"(?m)^app_port:\s*7860\s*$", frontmatter):
        raise BundleValidationError("Space README.md frontmatter must declare 'app_port: 7860'.")

    if "uvicorn webapp.main:app" not in dockerfile_text and '["uvicorn", "webapp.main:app"' not in dockerfile_text:
        raise BundleValidationError("Dockerfile must launch FastAPI via 'uvicorn webapp.main:app'.")
    if "7860" not in dockerfile_text:
        raise BundleValidationError("Dockerfile must expose and bind port 7860.")
    if "USER user" not in dockerfile_text:
        raise BundleValidationError("Dockerfile must run under non-root 'USER user'.")
    if "llama-cpp-python" in dockerfile_text.lower():
        raise BundleValidationError("Dockerfile must not install unused 'llama-cpp-python'.")
    if "chmod -r 777" in dockerfile_text.lower():
        raise BundleValidationError("Dockerfile must not use insecure world-writable 'chmod -R 777'.")
    for blocked_pkg in ("gradio", "transformers", "llama-cpp-python"):
        if re.search(rf"(?im)^\s*{re.escape(blocked_pkg)}(?:[><=!~\[\s]|$)", requirements_text):
            raise BundleValidationError(f"requirements-webapp.txt must not require unused '{blocked_pkg}'.")


def collect_hf_space_manifest(source_root: str = PROJECT_ROOT) -> List[Tuple[str, str]]:
    """
    Collects deterministic (src_abs_path, bundle_rel_posix_path) pairs from `source_root`
    using strict allowlist rules and validates every path against the blocklist.
    """
    root_path = Path(source_root).resolve()
    pairs: Dict[str, str] = {}

    for src_rel, dst_rel in REQUIRED_ROOT_FILE_MAP.items():
        src_file = root_path / src_rel
        if not src_file.is_file():
            raise BundleValidationError(f"Missing required Space root file: {src_rel}")
        pairs[dst_rel] = str(src_file)

    for rel in REQUIRED_DATA_FILES:
        src_file = root_path / rel
        if not src_file.is_file():
            raise BundleValidationError(f"Missing required runtime metadata asset: {rel}")
        pairs[rel] = str(src_file)

    for rel in PLACEHOLDER_KEEP_FILES:
        src_file = root_path / rel
        if src_file.is_file():
            pairs[rel] = str(src_file)

    for tree_rel, allowed_exts in ALLOWED_SOURCE_TREE_RULES:
        tree_root = root_path / tree_rel
        if not tree_root.is_dir():
            raise BundleValidationError(f"Missing required source tree: {tree_rel}")
        for dirpath, dirnames, filenames in os.walk(tree_root):
            # Prune forbidden subdirectories early
            dirnames[:] = sorted(
                d for d in dirnames
                if d not in ("__pycache__", ".pytest_cache", ".git", "node_modules")
            )
            for fname in sorted(filenames):
                full_p = Path(dirpath) / fname
                rel_posix = full_p.relative_to(root_path).as_posix()
                if rel_posix.startswith("webapp/static/generated/") and rel_posix != "webapp/static/generated/.gitkeep":
                    continue
                if any(fname.lower().endswith(ext) for ext in allowed_exts):
                    violation = _is_forbidden_bundle_path(rel_posix)
                    if violation:
                        raise BundleValidationError(f"Allowlisted tree contained forbidden item: {violation}")
                    pairs[rel_posix] = str(full_p)

    # Final blocklist verification across every selected entry
    ordered_pairs: List[Tuple[str, str]] = []
    for dst_rel in sorted(pairs.keys()):
        violation = _is_forbidden_bundle_path(dst_rel)
        if violation:
            raise BundleValidationError(f"Staged bundle contract violation: {violation}")
        ordered_pairs.append((pairs[dst_rel], dst_rel))

    return ordered_pairs


def validate_and_stage_hf_space(
    *,
    source_root: str = PROJECT_ROOT,
    output_dir: Optional[str] = None,
    dry_run: bool = True,
) -> Dict[str, Any]:
    """
    Validates and optionally materializes the Hugging Face Docker Space upload folder.
    Runs secret scanning across all staged text files.
    """
    pairs = collect_hf_space_manifest(source_root=source_root)
    path_map = {dst: src for src, dst in pairs}

    readme_text = Path(path_map["README.md"]).read_text(encoding="utf-8")
    dockerfile_text = Path(path_map["Dockerfile"]).read_text(encoding="utf-8")
    req_text = Path(path_map["requirements-webapp.txt"]).read_text(encoding="utf-8")
    _validate_space_frontmatter_and_dockerfile(readme_text, dockerfile_text, req_text)

    # Scan every staged text/code/config file for accidental credentials
    scan_targets = [
        src for src, dst in pairs
        if os.path.basename(dst) in ("Dockerfile", ".dockerignore", "README.md", "requirements-webapp.txt")
        or dst.lower().endswith(TEXT_SCAN_EXTENSIONS)
    ]
    real_findings = scan_files_for_real_secrets(scan_targets)
    if real_findings:
        summary = "; ".join(f"{f.rule} in {f.file_path}:{f.line_number}" for f in real_findings[:5])
        raise BundleValidationError(f"Secret scan blocked HF Space staging ({len(real_findings)} findings): {summary}")

    total_bytes = sum(os.path.getsize(src) for src, _ in pairs)
    staged_paths = [dst for _, dst in pairs]

    materialized_dir: Optional[str] = None
    if not dry_run:
        if not output_dir:
            raise BundleValidationError("output_dir is required when dry_run=False.")
        out_root = Path(output_dir).resolve()
        if out_root == Path(source_root).resolve():
            raise BundleValidationError("Refusing to stage directly over repository root.")
        if out_root.exists():
            shutil.rmtree(out_root)
        out_root.mkdir(parents=True, exist_ok=True)
        for src, dst in pairs:
            target = out_root / dst
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)
        materialized_dir = str(out_root)

    return {
        "dry_run": dry_run,
        "source_root": str(Path(source_root).resolve()),
        "output_dir": materialized_dir,
        "staged_file_count": len(staged_paths),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 3),
        "staged_files": staged_paths,
        "secret_findings": 0,
        "frontmatter_sdk": "docker",
        "frontmatter_app_port": 7860,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Stage and verify Moon AI Hugging Face Docker Space bundle.")
    parser.add_argument("--source-root", default=PROJECT_ROOT, help="Repository root directory")
    parser.add_argument("--output-dir", default=None, help="Destination directory for staged Space upload")
    parser.add_argument("--dry-run", action="store_true", help="Validate bundle whitelist and secrets without copying files")
    parser.add_argument("--json", action="store_true", help="Print JSON summary instead of compact summary text")
    args = parser.parse_args(argv)

    result = validate_and_stage_hf_space(
        source_root=args.source_root,
        output_dir=args.output_dir,
        dry_run=bool(args.dry_run or not args.output_dir),
    )

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        mode = "DRY_RUN" if result["dry_run"] else "STAGED"
        print(
            f"[HF-SPACE-{mode}] files={result['staged_file_count']} "
            f"size_mb={result['total_mb']} secret_findings={result['secret_findings']} "
            f"sdk={result['frontmatter_sdk']} port={result['frontmatter_app_port']}"
        )
        if result["output_dir"]:
            print(f"[HF-SPACE-OUTPUT] {result['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
