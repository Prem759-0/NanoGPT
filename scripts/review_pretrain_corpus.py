#!/usr/bin/env python3
"""
scripts/review_pretrain_corpus.py
Human-in-the-Loop Pretraining Corpus Review CLI (Phase 3.1).

Chief ML Systems Architect: Prem Gaikwad (India)
Ownership Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY

Safety Guarantees:
- NO bulk auto-approval command exists.
- Approving a candidate requires explicit human reviewer identity, mandatory review notes,
  and explicit `--confirm-license-verified` sign-off.
- Delegates directly to PretrainCorpusPipeline.approve_candidate() / reject_candidate(),
  preserving snapshot SHA-256 verification, duplicate checks, split-lock & schema validation.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from datasets.pretrain.pipeline import (
    DEFAULT_PRETRAIN_MANIFESTS_DIR,
    DEFAULT_PRETRAIN_SNAPSHOTS_DIR,
    DEFAULT_PRETRAIN_STAGING_DIR,
    PretrainCorpusPipeline,
    _iter_jsonl_raw,
    audit_pretrain_corpus,
)
from datasets.pretrain.schema import _verify_snapshot_on_disk


def _make_pipeline(args: argparse.Namespace) -> PretrainCorpusPipeline:
    return PretrainCorpusPipeline(
        staging_dir=args.staging_dir,
        manifests_dir=args.manifests_dir,
        snapshots_dir=args.snapshots_dir,
        base_dir=args.base_dir,
    )


def cmd_list(args: argparse.Namespace) -> int:
    pipe = _make_pipeline(args)
    items: List[Dict[str, Any]] = []
    for rec in _iter_jsonl_raw(pipe.candidates_path):
        if args.language and rec.get("language") != args.language:
            continue
        if args.domain and rec.get("domain") != args.domain:
            continue
        if args.share_alike_only and not rec.get("share_alike_required"):
            continue
        ev = rec.get("license_evidence") or {}
        items.append(
            {
                "doc_id": rec.get("doc_id"),
                "language": rec.get("language"),
                "domain": rec.get("domain"),
                "license_id": rec.get("license_id"),
                "share_alike_required": bool(rec.get("share_alike_required")),
                "human_verified": bool(ev.get("human_verified")),
                "revision_or_version": rec.get("revision_or_version"),
                "utf8_bytes": rec.get("utf8_bytes"),
                "original_url": rec.get("original_url"),
            }
        )
        if args.limit and len(items) >= args.limit:
            break
    print(json.dumps({"pending_count_shown": len(items), "candidates": items}, indent=2, ensure_ascii=False))
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    pipe = _make_pipeline(args)
    for rec in _iter_jsonl_raw(pipe.candidates_path):
        if rec.get("doc_id") == args.doc_id:
            snap_err = _verify_snapshot_on_disk(
                rec,
                str(rec.get("raw_source_sha256", "")).lower(),
                pipe.base_dir,
            )
            preview = str(rec.get("text", ""))[: args.preview_chars]
            out = {k: v for k, v in rec.items() if k != "text"}
            out["snapshot_verified"] = snap_err is None
            out["snapshot_error"] = snap_err
            out["text_preview"] = preview
            print(json.dumps(out, indent=2, ensure_ascii=False))
            return 0
    print(json.dumps({"error": f"Candidate '{args.doc_id}' not found in staging."}, indent=2), file=sys.stderr)
    return 2


def cmd_approve(args: argparse.Namespace) -> int:
    if not args.confirm_license_verified:
        print(
            json.dumps(
                {
                    "error": (
                        "Refusing approval: explicit '--confirm-license-verified' flag is required "
                        "after inspecting source-specific license evidence and raw snapshot."
                    )
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2
    if not (args.notes or "").strip():
        print(
            json.dumps({"error": "Refusing approval: mandatory non-empty '--notes' required."}, indent=2),
            file=sys.stderr,
        )
        return 2

    pipe = _make_pipeline(args)
    approved = pipe.approve_candidate(
        doc_id=args.doc_id,
        reviewer=args.reviewer,
        review_notes=args.notes.strip(),
        split_override=args.split,
        verify_human_license=True,
    )
    print(
        json.dumps(
            {
                "status": "APPROVED",
                "doc_id": approved["doc_id"],
                "assigned_split": approved["assigned_split"],
                "reviewer": approved["reviewer"],
                "reviewed_at_utc": approved["reviewed_at_utc"],
                "human_verified": approved["license_evidence"]["human_verified"],
                "share_alike_required": approved["share_alike_required"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def cmd_reject(args: argparse.Namespace) -> int:
    pipe = _make_pipeline(args)
    rejected = pipe.reject_candidate(
        doc_id=args.doc_id,
        reviewer=args.reviewer,
        reason=args.reason,
    )
    print(
        json.dumps(
            {
                "status": "REJECTED",
                "doc_id": rejected["doc_id"],
                "reviewer": rejected["reviewer"],
                "reviewed_at_utc": rejected["reviewed_at_utc"],
                "review_notes": rejected["review_notes"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    pipe = _make_pipeline(args)
    summary = audit_pretrain_corpus(
        manifests_dir=pipe.manifests_dir,
        staging_dir=pipe.staging_dir,
        base_dir=pipe.base_dir,
        require_snapshots=True,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Moon AI Stage A Pretraining Corpus Human Review CLI (no bulk auto-approve)."
    )
    parser.add_argument("--staging-dir", default=DEFAULT_PRETRAIN_STAGING_DIR)
    parser.add_argument("--manifests-dir", default=DEFAULT_PRETRAIN_MANIFESTS_DIR)
    parser.add_argument("--snapshots-dir", default=DEFAULT_PRETRAIN_SNAPSHOTS_DIR)
    parser.add_argument("--base-dir", default=PROJECT_ROOT)

    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List PENDING_REVIEW candidates.")
    p_list.add_argument("--language", default=None)
    p_list.add_argument("--domain", default=None)
    p_list.add_argument("--share-alike-only", action="store_true")
    p_list.add_argument("--limit", type=int, default=0)
    p_list.set_defaults(func=cmd_list)

    p_show = sub.add_parser("show", help="Show full provenance, license evidence, and snapshot check.")
    p_show.add_argument("doc_id")
    p_show.add_argument("--preview-chars", type=int, default=600)
    p_show.set_defaults(func=cmd_show)

    p_app = sub.add_parser("approve", help="Approve ONE candidate after human license & provenance review.")
    p_app.add_argument("doc_id")
    p_app.add_argument("--reviewer", required=True)
    p_app.add_argument("--notes", required=True)
    p_app.add_argument("--split", choices=("train", "val", "test"), default=None)
    p_app.add_argument("--confirm-license-verified", action="store_true")
    p_app.set_defaults(func=cmd_approve)

    p_rej = sub.add_parser("reject", help="Reject ONE candidate with recorded reason.")
    p_rej.add_argument("doc_id")
    p_rej.add_argument("--reviewer", required=True)
    p_rej.add_argument("--reason", required=True)
    p_rej.set_defaults(func=cmd_reject)

    p_rep = sub.add_parser("report", help="Print honest Stage A corpus review summary.")
    p_rep.set_defaults(func=cmd_report)
    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, KeyError, RuntimeError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
