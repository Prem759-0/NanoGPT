#!/usr/bin/env python3
"""
scripts/acquire_pretrain_batch.py
Reproducible Non-Generative Stage A Corpus Acquisition Runner (Phase 3.1).

Chief ML Systems Architect: Prem Gaikwad (India)
Ownership Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY

Rules Enforced:
- Reads explicit source catalog (`datasets/pretrain/sources/pretrain_source_catalog.json`).
- Skips `DEFERRED` entries (e.g., Project Gutenberg) cleanly without network calls.
- Uses strict HTTPS allowlisted adapters with polite pacing, bounded size, and pinned revisions.
- Stages EVERY acquired item strictly as `PENDING_REVIEW` (`human_verified=False`).
- NEVER writes approved train/val/test manifests.
- Emits non-text audit ledger `data/reports/phase_3_1_acquisition_report.json`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from datasets.pretrain.acquisition import (
    AcquisitionSecurityError,
    fetch_github_pinned_file_to_staging,
    fetch_wikimedia_article_to_staging,
)
from datasets.pretrain.dedup import MinHashLSHIndex
from datasets.pretrain.pipeline import (
    DEFAULT_PRETRAIN_MANIFESTS_DIR,
    DEFAULT_PRETRAIN_SNAPSHOTS_DIR,
    DEFAULT_PRETRAIN_STAGING_DIR,
    PretrainCorpusPipeline,
    _iter_jsonl_raw,
    atomic_replace_file,
    audit_pretrain_corpus,
)

DEFAULT_CATALOG_PATH = os.path.join(PROJECT_ROOT, "datasets", "pretrain", "sources", "pretrain_source_catalog.json")
DEFAULT_REPORT_PATH = os.path.join(PROJECT_ROOT, "data", "reports", "phase_3_1_acquisition_report.json")


def _atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_p = f"{path}.tmp_{os.getpid()}"
    try:
        with open(tmp_p, "w", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        atomic_replace_file(tmp_p, path)
    finally:
        if os.path.exists(tmp_p):
            try:
                os.remove(tmp_p)
            except OSError:
                pass


def run_acquisition_batch(
    *,
    catalog_path: str = DEFAULT_CATALOG_PATH,
    report_path: str = DEFAULT_REPORT_PATH,
    staging_dir: str = DEFAULT_PRETRAIN_STAGING_DIR,
    manifests_dir: str = DEFAULT_PRETRAIN_MANIFESTS_DIR,
    snapshots_dir: str = DEFAULT_PRETRAIN_SNAPSHOTS_DIR,
    base_dir: str = PROJECT_ROOT,
    delay_seconds: float = 0.25,
    max_items: int = 0,
) -> Dict[str, Any]:
    with open(catalog_path, "r", encoding="utf-8") as cf:
        catalog = json.load(cf)

    entries: List[Dict[str, Any]] = catalog.get("sources", [])
    pipe = PretrainCorpusPipeline(
        staging_dir=staging_dir,
        manifests_dir=manifests_dir,
        snapshots_dir=snapshots_dir,
        base_dir=base_dir,
    )

    attempts = 0
    succeeded = 0
    skipped_idempotent = 0
    deferred = 0
    failed = 0
    item_logs: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []

    for entry in entries:
        status_flag = str(entry.get("status", "ENABLED")).upper()
        if status_flag == "DEFERRED":
            deferred += 1
            item_logs.append(
                {
                    "doc_id": entry.get("doc_id"),
                    "adapter": entry.get("adapter"),
                    "status": "DEFERRED",
                    "reason": entry.get("defer_reason", "Deferred pending review."),
                }
            )
            continue

        if max_items > 0 and attempts >= max_items:
            break

        attempts += 1
        adapter = str(entry.get("adapter", "")).strip()
        doc_id = str(entry.get("doc_id", "")).strip()
        try:
            if adapter == "wikimedia_rest_v1":
                res = fetch_wikimedia_article_to_staging(
                    pipeline=pipe,
                    title=entry["title"],
                    doc_id=doc_id,
                    language=entry.get("language", "en"),
                    domain=entry.get("domain", "general_knowledge"),
                    expected_license_id=entry.get("expected_license_id"),
                )
            elif adapter == "github_pinned_commit_v1":
                res = fetch_github_pinned_file_to_staging(
                    pipeline=pipe,
                    doc_id=doc_id,
                    owner=entry["owner"],
                    repo=entry["repo"],
                    commit_sha=entry["commit_sha"],
                    file_path=entry["file_path"],
                    license_file_path=entry.get("license_file_path", "LICENSE"),
                    declared_license_id=entry["declared_license_id"],
                    license_url=entry["license_url"],
                    publisher_or_author=entry["publisher_or_author"],
                    language=entry.get("language", "code"),
                    domain=entry.get("domain", "programming"),
                    require_spdx_header=bool(entry.get("require_spdx_header", False)),
                )
            else:
                raise AcquisitionSecurityError(f"Unsupported catalog adapter: {adapter!r}")

            if res.get("status") == "SKIPPED_IDEMPOTENT":
                skipped_idempotent += 1
                item_logs.append(
                    {
                        "doc_id": doc_id,
                        "adapter": adapter,
                        "status": "SKIPPED_IDEMPOTENT",
                        "revision_or_version": res.get("revision_or_version"),
                    }
                )
            else:
                succeeded += 1
                ev = res.get("license_evidence") or {}
                item_logs.append(
                    {
                        "doc_id": doc_id,
                        "adapter": adapter,
                        "status": "STAGED_PENDING_REVIEW",
                        "approval_status": res.get("approval_status"),
                        "language": res.get("language"),
                        "domain": res.get("domain"),
                        "license_id": res.get("license_id"),
                        "share_alike_required": bool(res.get("share_alike_required")),
                        "human_verified": bool(ev.get("human_verified")),
                        "revision_or_version": res.get("revision_or_version"),
                        "original_url": res.get("original_url"),
                        "raw_source_sha256": res.get("raw_source_sha256"),
                        "normalized_content_sha256": res.get("normalized_content_sha256"),
                        "raw_snapshot_relpath": res.get("raw_snapshot_relpath"),
                        "utf8_bytes": res.get("utf8_bytes"),
                        "retrieved_license_metadata": ev.get("retrieved_license_metadata"),
                    }
                )
            if delay_seconds > 0:
                time.sleep(delay_seconds)
        except Exception as exc:
            failed += 1
            err_rec = {"doc_id": doc_id, "adapter": adapter, "error": f"{type(exc).__name__}: {exc}"}
            errors.append(err_rec)
            item_logs.append({"doc_id": doc_id, "adapter": adapter, "status": "FAILED", "error": err_rec["error"]})

    # Post-batch duplicate audit across staged candidates (non-destructive)
    staged_sha_seen: Counter[str] = Counter()
    staged_lsh = MinHashLSHIndex()
    staged_lang = Counter()
    staged_domain = Counter()
    staged_license = Counter()
    staged_total_bytes = 0
    for rec in _iter_jsonl_raw(pipe.candidates_path):
        staged_sha_seen[str(rec.get("normalized_content_sha256", ""))] += 1
        staged_lsh.add_document(doc_key=str(rec.get("doc_id")), text=str(rec.get("text", "")))
        staged_lang[str(rec.get("language", "unspecified"))] += 1
        staged_domain[str(rec.get("domain", "unspecified"))] += 1
        staged_license[str(rec.get("license_id", "UNKNOWN"))] += 1
        staged_total_bytes += int(rec.get("utf8_bytes", 0))

    exact_dups_staged = sum(c - 1 for c in staged_sha_seen.values() if c > 1)
    near_dups_staged = staged_lsh.audit_all_indexed_pairs()
    corpus_audit = audit_pretrain_corpus(
        manifests_dir=manifests_dir,
        staging_dir=staging_dir,
        base_dir=base_dir,
        require_snapshots=True,
    )

    report = {
        "schema_version": "moon_phase3_1_acquisition_report_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "ownership_policy": "STRICT_SOVEREIGN_RANDOM_INIT_ONLY",
        "catalog_path": os.path.relpath(catalog_path, base_dir).replace("\\", "/"),
        "catalog_entries_total": len(entries),
        "source_urls_discovered": sum(1 for e in entries if str(e.get("status", "ENABLED")).upper() != "DEFERRED"),
        "deferred_entries": deferred,
        "download_attempts": attempts,
        "successfully_downloaded_new": succeeded,
        "skipped_idempotent": skipped_idempotent,
        "failed_downloads": failed,
        "staged_candidates_total": corpus_audit["pending_review_documents"],
        "staged_utf8_bytes": staged_total_bytes,
        "staged_candidates_with_attached_license_evidence": corpus_audit["candidates_with_attached_license_evidence"],
        "staged_candidates_with_human_verified_license_evidence": corpus_audit["candidates_with_human_verified_license_evidence"],
        "staged_candidates_requiring_share_alike_review": corpus_audit["candidates_requiring_share_alike_review"],
        "staged_language_distribution": dict(staged_lang),
        "staged_domain_distribution": dict(staged_domain),
        "staged_license_distribution": dict(staged_license),
        "staged_exact_duplicates": exact_dups_staged,
        "staged_near_duplicates": near_dups_staged,
        "approved_documents": corpus_audit["approved_documents"],
        "rejected_documents": corpus_audit["rejected_documents"],
        "errors": errors,
        "items": item_logs,
        "disclaimer": (
            "All acquired records remain PENDING_REVIEW with human_verified=False. "
            "Acquisition success does NOT constitute legal approval or training readiness."
        ),
    }
    _atomic_write_json(report_path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Moon AI Phase 3.1 Non-Generative Corpus Acquisition Runner")
    parser.add_argument("--catalog", default=DEFAULT_CATALOG_PATH)
    parser.add_argument("--report", default=DEFAULT_REPORT_PATH)
    parser.add_argument("--delay", type=float, default=0.25)
    parser.add_argument("--max-items", type=int, default=0)
    args = parser.parse_args()

    rep = run_acquisition_batch(
        catalog_path=args.catalog,
        report_path=args.report,
        delay_seconds=args.delay,
        max_items=args.max_items,
    )
    summary = {k: v for k, v in rep.items() if k != "items"}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
