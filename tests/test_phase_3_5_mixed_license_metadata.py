"""
tests/test_phase_3_5_mixed_license_metadata.py
Focused Verification Suite for Phase 3.5 Mixed-License Provenance Support (15 required checks).

Uses isolated temporary directories and fixtures only — never approves real Candidate 1,
never builds production tokenizers or shards, and never modifies staging files.
"""
from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest

from core import policy
from datasets.pretrain.pipeline import PretrainCorpusPipeline, audit_pretrain_corpus
from datasets.pretrain.schema import validate_pretrain_document
from training.pretrain.dataset import build_doc_offset_record

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REAL_CAND_PATH = os.path.join(PROJECT_ROOT, "datasets", "pretrain", "staging", "candidates.jsonl")
PINNED_LIC_URL = "https://github.com/example/lesson/blob/0123456789abcdef0123456789abcdef01234567/LICENSE.md"
SAMPLE_TEXT = (
    "Introduction to variables and data types in Python programming for scientific computing. "
    "```python\nweight_kg = 65.0\nprint(weight_kg)\n```\n"
)


def _valid_components():
    return [
        {
            "component_id": "instructional_prose",
            "scope": "instructional_material",
            "license_id": "CC-BY-4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "source_evidence_url": PINNED_LIC_URL,
            "attribution_required": True,
            "attribution_text": "Copyright (c) Example Org (CC-BY-4.0).",
            "notice_text": "",
            "included_in_training_text": True,
            "share_alike_required": False,
        },
        {
            "component_id": "example_code",
            "scope": "example_programs_and_code",
            "license_id": "MIT",
            "license_url": "https://opensource.org/license/mit/",
            "source_evidence_url": PINNED_LIC_URL,
            "attribution_required": True,
            "attribution_text": "Example code by Example Org (MIT).",
            "notice_text": "Permission is hereby granted, free of charge, to any person obtaining a copy of this software...",
            "included_in_training_text": True,
            "share_alike_required": False,
        },
    ]


class TestPhase35MixedLicenseMetadata(unittest.TestCase):

    def _make_pipe(self, tmpdir: str) -> PretrainCorpusPipeline:
        return PretrainCorpusPipeline(
            staging_dir=os.path.join(tmpdir, "staging"),
            manifests_dir=os.path.join(tmpdir, "manifests"),
            snapshots_dir=os.path.join(tmpdir, "snapshots"),
            base_dir=tmpdir,
        )

    def _submit_fixture(self, pipe: PretrainCorpusPipeline, doc_id: str, components=None, excluded=None):
        return pipe.submit_candidate(
            doc_id=doc_id,
            raw_text=SAMPLE_TEXT,
            raw_bytes=SAMPLE_TEXT.encode("utf-8"),
            source_id="src_fixture_lesson",
            original_url="https://github.com/example/lesson/blob/0123456789abcdef0123456789abcdef01234567/01.md",
            revision_or_version="commit_0123456789abcdef0123456789abcdef01234567",
            publisher_or_author="Example Educational Project",
            license_id="CC-BY-4.0",
            license_url="https://creativecommons.org/licenses/by/4.0/",
            attribution_required=True,
            attribution_text="Example Educational Project (CC-BY-4.0).",
            share_alike_required=False,
            language="en",
            domain="computer_science",
            license_evidence={
                "verification_method": "repo_license_file",
                "evidence_url": PINNED_LIC_URL,
                "evidence_excerpt": "Dual-licensed fixture LICENSE.md.",
                "redistribution_permitted": True,
                "training_permitted": True,
                "human_verified": False,
            },
            license_components=components,
            excluded_assets=excluded,
        )

    def test_01_single_license_record_remains_valid(self):
        with tempfile.TemporaryDirectory() as td:
            pipe = self._make_pipe(td)
            cand = self._submit_fixture(pipe, "single_doc_01", components=None)
            self.assertNotIn("license_components", cand)
            ok, errs = validate_pretrain_document(cand, require_approved=False, base_dir=td, require_snapshot=True)
            self.assertTrue(ok, errs)

    def test_02_valid_multi_license_record_passes_validation(self):
        with tempfile.TemporaryDirectory() as td:
            pipe = self._make_pipe(td)
            cand = self._submit_fixture(pipe, "multi_doc_01", components=_valid_components())
            ok, errs = validate_pretrain_document(cand, require_approved=False, base_dir=td, require_snapshot=True)
            self.assertTrue(ok, errs)
            self.assertEqual(len(cand["license_components"]), 2)

    def test_03_empty_component_array_fails(self):
        with tempfile.TemporaryDirectory() as td:
            pipe = self._make_pipe(td)
            cand = self._submit_fixture(pipe, "base_03", components=_valid_components())
            cand["license_components"] = []
            ok, errs = validate_pretrain_document(cand, require_approved=False, base_dir=td)
            self.assertFalse(ok)
            self.assertTrue(any("non-empty" in e for e in errs))

    def test_04_invalid_component_structures_and_unknown_keys_fail(self):
        with tempfile.TemporaryDirectory() as td:
            pipe = self._make_pipe(td)
            base = self._submit_fixture(pipe, "base_04", components=_valid_components())

            bad1 = copy.deepcopy(base)
            bad1["license_components"] = ["not_a_dict"]
            ok, _ = validate_pretrain_document(bad1, require_approved=False, base_dir=td)
            self.assertFalse(ok)

            bad2 = copy.deepcopy(base)
            bad2["license_components"][0]["unexpected_field"] = "oops"
            ok, errs = validate_pretrain_document(bad2, require_approved=False, base_dir=td)
            self.assertFalse(ok)
            self.assertTrue(any("unknown key" in e for e in errs))

            bad3 = copy.deepcopy(base)
            bad3["license_components"][0]["scope"] = "invented_scope"
            ok, errs = validate_pretrain_document(bad3, require_approved=False, base_dir=td)
            self.assertFalse(ok)
            self.assertTrue(any("scope invalid" in e for e in errs))

    def test_05_duplicate_component_ids_fail(self):
        with tempfile.TemporaryDirectory() as td:
            pipe = self._make_pipe(td)
            cand = self._submit_fixture(pipe, "base_05", components=_valid_components())
            cand["license_components"][1]["component_id"] = "instructional_prose"
            ok, errs = validate_pretrain_document(cand, require_approved=False, base_dir=td)
            self.assertFalse(ok)
            self.assertTrue(any("duplicate component_id" in e for e in errs))

    def test_06_unknown_or_prohibited_licenses_fail(self):
        with tempfile.TemporaryDirectory() as td:
            pipe = self._make_pipe(td)
            cand = self._submit_fixture(pipe, "base_06", components=_valid_components())
            for bad_lic in ("UNKNOWN", "PROPRIETARY", "GPL-3.0"):
                mod = copy.deepcopy(cand)
                mod["license_components"][1]["license_id"] = bad_lic
                ok, _ = validate_pretrain_document(mod, require_approved=False, base_dir=td)
                self.assertFalse(ok, f"Expected failure for {bad_lic}")

    def test_07_nc_and_nd_components_fail(self):
        with tempfile.TemporaryDirectory() as td:
            pipe = self._make_pipe(td)
            cand = self._submit_fixture(pipe, "base_07", components=_valid_components())
            for bad_lic in ("CC-BY-NC-4.0", "CC-BY-ND-4.0", "CC-BY-NC-SA-4.0"):
                mod = copy.deepcopy(cand)
                mod["license_components"][0]["license_id"] = bad_lic
                ok, errs = validate_pretrain_document(mod, require_approved=False, base_dir=td)
                self.assertFalse(ok)
                self.assertTrue(any("prohibited" in e for e in errs))

    def test_08_invalid_license_and_evidence_urls_fail(self):
        with tempfile.TemporaryDirectory() as td:
            pipe = self._make_pipe(td)
            cand = self._submit_fixture(pipe, "base_08", components=_valid_components())

            b1 = copy.deepcopy(cand)
            b1["license_components"][0]["license_url"] = "not-a-url"
            self.assertFalse(validate_pretrain_document(b1, require_approved=False, base_dir=td)[0])

            b2 = copy.deepcopy(cand)
            b2["license_components"][1]["source_evidence_url"] = "ftp://bad.example/LICENSE"
            self.assertFalse(validate_pretrain_document(b2, require_approved=False, base_dir=td)[0])

    def test_09_missing_required_attribution_fails(self):
        with tempfile.TemporaryDirectory() as td:
            pipe = self._make_pipe(td)
            cand = self._submit_fixture(pipe, "base_09", components=_valid_components())
            cand["license_components"][0]["attribution_text"] = "   "
            ok, errs = validate_pretrain_document(cand, require_approved=False, base_dir=td)
            self.assertFalse(ok)
            self.assertTrue(any("attribution_text" in e for e in errs))

    def test_10_missing_required_notice_text_fails(self):
        with tempfile.TemporaryDirectory() as td:
            pipe = self._make_pipe(td)
            cand = self._submit_fixture(pipe, "base_10", components=_valid_components())
            cand["license_components"][1]["notice_text"] = ""
            ok, errs = validate_pretrain_document(cand, require_approved=False, base_dir=td)
            self.assertFalse(ok)
            self.assertTrue(any("notice_text" in e for e in errs))

    def test_11_approval_preserves_component_metadata_in_temp_env(self):
        with tempfile.TemporaryDirectory() as td:
            pipe = self._make_pipe(td)
            excl = [{"reference": "fig/a.svg", "included_in_dataset": False, "license_verified": False}]
            self._submit_fixture(pipe, "temp_approve_01", components=_valid_components(), excluded=excl)
            approved = pipe.approve_candidate(
                doc_id="temp_approve_01",
                reviewer="Temp Test Reviewer",
                review_notes="Isolated unit-test fixture approval only.",
                split_override="train",
                verify_human_license=True,
            )
            self.assertEqual(len(approved["license_components"]), 2)
            self.assertEqual(approved["license_components"][1]["license_id"], "MIT")
            self.assertEqual(approved["excluded_assets"], excl)
            self.assertTrue(approved["license_evidence"]["human_verified"])

    def test_12_provenance_audit_separates_primary_and_component_counts(self):
        with tempfile.TemporaryDirectory() as td:
            pipe = self._make_pipe(td)
            self._submit_fixture(pipe, "audit_multi_01", components=_valid_components())
            pipe.approve_candidate(
                doc_id="audit_multi_01",
                reviewer="Temp Test Reviewer",
                review_notes="Isolated temp fixture for provenance count separation.",
                split_override="train",
                verify_human_license=True,
            )
            summary = audit_pretrain_corpus(
                manifests_dir=pipe.manifests_dir,
                staging_dir=pipe.staging_dir,
                base_dir=td,
                require_snapshots=True,
            )
            self.assertEqual(summary["approved_documents"], 1)
            self.assertEqual(summary["license_distribution"], {"CC-BY-4.0": 1})
            self.assertEqual(summary["license_component_distribution"], {"CC-BY-4.0": 1, "MIT": 1})
            self.assertEqual(summary["documents_with_multiple_license_components"], 1)

    def test_13_offset_metadata_mapping_preserves_license_components(self):
        with tempfile.TemporaryDirectory() as td:
            pipe = self._make_pipe(td)
            excl = [{"reference": "fig/a.svg", "included_in_dataset": False, "license_verified": False}]
            cand = self._submit_fixture(pipe, "offset_meta_01", components=_valid_components(), excluded=excl)
            off = build_doc_offset_record(
                local_doc_idx=0,
                rec=cand,
                shard_index=0,
                shard_token_start=0,
                token_count=42,
            )
            self.assertEqual(off["doc_id"], "offset_meta_01")
            self.assertEqual(off["token_count"], 42)
            lm = off["license_metadata"]
            self.assertEqual(lm["license_id"], "CC-BY-4.0")
            self.assertEqual(len(lm["license_components"]), 2)
            self.assertEqual(lm["license_components"][1]["license_id"], "MIT")
            self.assertEqual(lm["excluded_assets"], excl)
            self.assertFalse(lm["human_verified"])

    def test_14_real_candidate_1_remains_pending_and_unapproved(self):
        if not os.path.isfile(REAL_CAND_PATH):
            self.skipTest("Local gitignored candidates.jsonl not present in this checkout.")
        c1 = None
        with open(REAL_CAND_PATH, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("doc_id") == "oe34c_python_novice_infl_01_intro":
                    c1 = r
                    break
        self.assertIsNotNone(c1)
        self.assertEqual(c1["approval_status"], "PENDING_REVIEW")
        self.assertEqual(c1["assigned_split"], "unassigned")
        self.assertIsNone(c1["reviewer"])
        self.assertEqual(c1["review_notes"], "")
        self.assertFalse(c1["license_evidence"]["human_verified"])
        self.assertEqual(c1["raw_source_sha256"], "0826d3c4fb99ca0f2bd876c702c12257800d5236dc0c8e61d48f679fcf937ff4")
        self.assertEqual(c1["normalized_content_sha256"], "13784a77251552c6063a833e978dc68ef485127f1b86e58ab8631fca02919d97")
        self.assertEqual([c["license_id"] for c in c1["license_components"]], ["CC-BY-4.0", "MIT"])
        self.assertEqual(len(c1["excluded_assets"]), 3)
        self.assertTrue(all(not a["included_in_dataset"] and not a["license_verified"] for a in c1["excluded_assets"]))
        ok, errs = validate_pretrain_document(c1, require_approved=False, base_dir=PROJECT_ROOT, require_snapshot=True)
        self.assertTrue(ok, errs)

    def test_15_sovereign_policy_and_training_lock_preserved(self):
        self.assertFalse(policy.AUTHORIZED_BY_PREM)
        self.assertEqual(policy.ACTIVE_OWNERSHIP_POLICY, "STRICT_SOVEREIGN_RANDOM_INIT_ONLY")
        self.assertFalse(policy.is_production_training_authorized())
        self.assertFalse(os.path.exists(os.path.join(PROJECT_ROOT, "models", "pretrain", "tokenizer.json")))
        self.assertFalse(os.path.exists(os.path.join(PROJECT_ROOT, "models", "checkpoints", "experimental")))


if __name__ == "__main__":
    unittest.main()
