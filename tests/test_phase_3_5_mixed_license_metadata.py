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
from datasets.pretrain.schema import (
    build_document_license_metadata,
    validate_excluded_assets,
    validate_license_components,
    validate_pretrain_document,
)
from training.pretrain.dataset import build_doc_offset_record

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REAL_CAND_PATH = os.path.join(PROJECT_ROOT, "datasets", "pretrain", "staging", "candidates.jsonl")
CAND_1_FIXTURE_PATH = os.path.join(PROJECT_ROOT, "tests", "fixtures", "candidate_1_mixed_license_fixture.json")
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

    def test_16_share_alike_component_validation_rules(self):
        # Valid CC-BY-SA-4.0 component with explicit share_alike_required=True
        valid_sa = [
            {
                "component_id": "wiki_prose",
                "scope": "prose_and_documentation",
                "license_id": "CC-BY-SA-4.0",
                "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
                "source_evidence_url": PINNED_LIC_URL,
                "attribution_required": True,
                "attribution_text": "Contributors (CC-BY-SA-4.0).",
                "notice_text": "",
                "included_in_training_text": True,
                "share_alike_required": True,
            }
        ]
        self.assertEqual(validate_license_components(valid_sa), [])

        # Missing share_alike_required must fail
        missing = copy.deepcopy(valid_sa)
        del missing[0]["share_alike_required"]
        errs = validate_license_components(missing)
        self.assertTrue(any("explicit bool" in e for e in errs), errs)

        # Incorrect False on CC-BY-SA-4.0 must fail
        wrong_false = copy.deepcopy(valid_sa)
        wrong_false[0]["share_alike_required"] = False
        errs = validate_license_components(wrong_false)
        self.assertTrue(any("requires share_alike_required=True" in e for e in errs), errs)

        # Incorrect True on non-share-alike CC-BY-4.0 and MIT must fail
        for lic_idx in (0, 1):
            comps = _valid_components()
            comps[lic_idx]["share_alike_required"] = True
            errs = validate_license_components(comps)
            self.assertTrue(any("must be False" in e for e in errs), errs)

        # Normal CC-BY-4.0 and MIT remain valid
        self.assertEqual(validate_license_components(_valid_components()), [])

    def test_17_malformed_scope_fails_safely_without_typeerror(self):
        for bad_scope in ([], {}, None, 123, "unknown_scope_xyz"):
            comps = _valid_components()
            comps[0]["scope"] = bad_scope
            errs = validate_license_components(comps)
            self.assertTrue(any("scope invalid" in e for e in errs), f"Failed for {bad_scope!r}: {errs}")

    def test_18_excluded_assets_validation_and_no_silent_drop(self):
        valid_assets = [
            {
                "reference": "fig/example-01.svg",
                "asset_type": "svg_diagram",
                "included_in_dataset": False,
                "markdown_reference_and_alt_text_retained": True,
                "license_verified": False,
                "note": "Excluded from staged dataset; not independently license-verified.",
            }
        ]
        self.assertEqual(validate_excluded_assets(valid_assets), [])

        for bad_payload in (
            [],
            "not-a-list",
            ["not-a-dict"],
            [{"reference": "   ", "included_in_dataset": False, "license_verified": False}],
            [{"reference": "fig/a.svg", "included_in_dataset": True, "license_verified": False}],
            [{"reference": "fig/a.svg", "included_in_dataset": "no", "license_verified": False}],
            [{"reference": "fig/a.svg", "included_in_dataset": False, "license_verified": "no"}],
            [{"reference": "fig/a.svg", "included_in_dataset": False, "license_verified": False, "extra_bad": 1}],
        ):
            self.assertTrue(validate_excluded_assets(bad_payload), f"Expected error for {bad_payload!r}")
            with self.assertRaises(ValueError):
                build_document_license_metadata({"license_id": "CC-BY-4.0", "excluded_assets": bad_payload})

        # Malformed license_components must also raise ValueError in build_document_license_metadata
        with self.assertRaises(ValueError):
            build_document_license_metadata({"license_id": "CC-BY-4.0", "license_components": ["bad"]})

    def test_19_primary_component_license_consistency(self):
        with tempfile.TemporaryDirectory() as td:
            pipe = self._make_pipe(td)
            cand = self._submit_fixture(pipe, "consistency_01", components=_valid_components())
            # Matching primary CC-BY-4.0 passes
            ok, errs = validate_pretrain_document(cand, require_approved=False, base_dir=td, require_snapshot=True)
            self.assertTrue(ok, errs)

            # Conflicting primary Apache-2.0 absent from [CC-BY-4.0, MIT] fails
            bad = copy.deepcopy(cand)
            bad["license_id"] = "Apache-2.0"
            ok, errs = validate_pretrain_document(bad, require_approved=False, base_dir=td, require_snapshot=True)
            self.assertFalse(ok)
            self.assertTrue(any("not represented in license_components" in e for e in errs), errs)

    def test_20_clean_ci_candidate_1_metadata_fixture_no_skip(self):
        self.assertTrue(os.path.isfile(CAND_1_FIXTURE_PATH))
        with open(CAND_1_FIXTURE_PATH, "r", encoding="utf-8") as f:
            fx = json.load(f)

        # Must never contain full lesson text or snapshot pointer/bytes
        self.assertNotIn("text", fx)
        self.assertNotIn("raw_snapshot_relpath", fx)

        # Exact verified identity, hashes, and pending status
        self.assertEqual(fx["doc_id"], "oe34c_python_novice_infl_01_intro")
        self.assertEqual(fx["document_group_id"], "gh_swcarpentry_python-novice-inflammation")
        self.assertEqual(fx["license_id"], "CC-BY-4.0")
        self.assertEqual(fx["approval_status"], "PENDING_REVIEW")
        self.assertEqual(fx["assigned_split"], "unassigned")
        self.assertIsNone(fx["reviewer"])
        self.assertFalse(fx["license_evidence"]["human_verified"])
        self.assertEqual(fx["raw_source_sha256"], "0826d3c4fb99ca0f2bd876c702c12257800d5236dc0c8e61d48f679fcf937ff4")
        self.assertEqual(fx["normalized_content_sha256"], "13784a77251552c6063a833e978dc68ef485127f1b86e58ab8631fca02919d97")

        # Validated by hardened validators
        self.assertEqual(validate_license_components(fx["license_components"]), [])
        self.assertEqual(validate_excluded_assets(fx["excluded_assets"]), [])
        self.assertEqual([c["license_id"] for c in fx["license_components"]], ["CC-BY-4.0", "MIT"])
        self.assertEqual(len(fx["excluded_assets"]), 3)
        self.assertTrue(all(not a["included_in_dataset"] and not a["license_verified"] for a in fx["excluded_assets"]))

        # Self-contained metadata helper succeeds
        meta = build_document_license_metadata(fx)
        self.assertEqual(len(meta["license_components"]), 2)
        self.assertEqual(len(meta["excluded_assets"]), 3)

        # Mutating fixture to invalid state must fail validation
        tampered = copy.deepcopy(fx)
        tampered["license_components"][1]["share_alike_required"] = True
        self.assertTrue(validate_license_components(tampered["license_components"]))

    def _sa_component(self, *, included: bool = True):
        return {
            "component_id": "embedded_wiki_sa",
            "scope": "reference_data",
            "license_id": "CC-BY-SA-4.0",
            "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
            "source_evidence_url": PINNED_LIC_URL,
            "attribution_required": True,
            "attribution_text": "Wikimedia contributors (CC-BY-SA-4.0).",
            "notice_text": "",
            "included_in_training_text": included,
            "share_alike_required": True,
        }

    def test_21_primary_cc_by_with_included_sa_component_requires_toplevel_true(self):
        with tempfile.TemporaryDirectory() as td:
            pipe = self._make_pipe(td)
            comps = [_valid_components()[0], self._sa_component(included=True)]
            # submit_candidate fails closed when top-level share_alike_required=False contradicts included SA component
            with self.assertRaises(ValueError) as ctx:
                self._submit_fixture(pipe, "agg_sa_fail_01", components=comps)
            self.assertIn("embedded_wiki_sa", str(ctx.exception))

            # Construct valid doc with top-level share_alike_required=True via submit_candidate
            cand_ok = pipe.submit_candidate(
                doc_id="agg_sa_ok_01",
                raw_text=SAMPLE_TEXT,
                raw_bytes=SAMPLE_TEXT.encode("utf-8"),
                source_id="src_fixture_lesson",
                original_url="https://github.com/example/lesson/blob/0123456789abcdef0123456789abcdef01234567/01.md",
                revision_or_version="commit_0123456789abcdef0123456789abcdef01234567",
                publisher_or_author="Example Educational Project",
                license_id="CC-BY-4.0",
                license_url="https://creativecommons.org/licenses/by/4.0/",
                attribution_required=True,
                attribution_text="Example Educational Project (CC-BY-4.0 + CC-BY-SA-4.0).",
                share_alike_required=True,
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
                license_components=comps,
            )
            ok, errs = validate_pretrain_document(cand_ok, require_approved=False, base_dir=td, require_snapshot=True)
            self.assertTrue(ok, errs)

            # Flipping top-level flag to False must fail validate_pretrain_document directly
            cand_bad = copy.deepcopy(cand_ok)
            cand_bad["share_alike_required"] = False
            ok_bad, errs_bad = validate_pretrain_document(cand_bad, require_approved=False, base_dir=td, require_snapshot=True)
            self.assertFalse(ok_bad)
            self.assertTrue(any("share_alike_required" in e and "embedded_wiki_sa" in e for e in errs_bad), errs_bad)

    def test_22_excluded_sa_component_does_not_force_toplevel_sa_true(self):
        with tempfile.TemporaryDirectory() as td:
            pipe = self._make_pipe(td)
            comps = [_valid_components()[0], self._sa_component(included=False)]
            cand = self._submit_fixture(pipe, "excl_sa_ok_01", components=comps)
            self.assertFalse(cand["share_alike_required"])
            ok, errs = validate_pretrain_document(cand, require_approved=False, base_dir=td, require_snapshot=True)
            self.assertTrue(ok, errs)

    def test_23_pending_audit_counts_component_sa_and_warns_on_malformed_components(self):
        with tempfile.TemporaryDirectory() as td:
            pipe = self._make_pipe(td)
            # 1) Valid legacy single-license candidate (no license_components)
            base_legacy = self._submit_fixture(pipe, "pending_legacy_02", components=None)
            # 2) Simulate pre-hardening pending rows directly in staging JSONL:
            #    - SA requirement expressed ONLY in included component (top-level False, evidence False)
            #    - Malformed non-dict component entry
            #    - Empty license_components list
            cand_comp_sa = copy.deepcopy(base_legacy)
            cand_comp_sa["doc_id"] = "pending_comp_sa_01"
            cand_comp_sa["license_components"] = [_valid_components()[0], self._sa_component(included=True)]
            cand_bad = copy.deepcopy(base_legacy)
            cand_bad["doc_id"] = "pending_malformed_03"
            cand_bad["license_components"] = [_valid_components()[0], "not-a-dict"]
            cand_empty = copy.deepcopy(base_legacy)
            cand_empty["doc_id"] = "pending_empty_04"
            cand_empty["license_components"] = []
            with open(pipe.candidates_path, "a", encoding="utf-8", newline="\n") as cf:
                cf.write(json.dumps(cand_comp_sa) + "\n")
                cf.write(json.dumps(cand_bad) + "\n")
                cf.write(json.dumps(cand_empty) + "\n")

            summary = audit_pretrain_corpus(
                manifests_dir=pipe.manifests_dir,
                staging_dir=pipe.staging_dir,
                base_dir=td,
            )
            self.assertEqual(summary["pending_review_documents"], 4)
            # pending_comp_sa_01 must be counted via included component SA
            self.assertEqual(summary["candidates_requiring_share_alike_review"], 1)
            self.assertGreaterEqual(summary["pending_license_component_warning_count"], 2)
            warnings = summary["pending_license_component_warnings"]
            self.assertTrue(
                any(w["doc_id"] == "pending_malformed_03" and w["component_index"] == 1 for w in warnings),
                warnings,
            )
            self.assertTrue(
                any(w["doc_id"] == "pending_empty_04" and w["component_index"] is None for w in warnings),
                warnings,
            )

    def test_24_uri_fields_reject_non_string_values(self):
        for field in ("license_url", "source_evidence_url"):
            for bad_val in (None, 123, [], {}, "   ", "ftp://bad.example/file"):
                comps = _valid_components()
                comps[0][field] = bad_val
                errs = validate_license_components(comps)
                self.assertTrue(
                    any(f".{field} must be a valid URI string" in e for e in errs),
                    f"Expected error for {field}={bad_val!r}: {errs}",
                )
            # Valid HTTP and HTTPS strings pass
            for good_val in ("https://example.org/license", "http://example.org/license"):
                comps = _valid_components()
                comps[0][field] = good_val
                self.assertEqual(validate_license_components(comps), [])


if __name__ == "__main__":
    unittest.main()
