"""
tests/test_phase_3_5_human_review_prep.py
Verification Suite for Phase 3.5: Readiness Report Reconciliation,
Source-Grouped Human Review Package Separation (A=488, B=2, C=116),
Blank Reviewer Fields, and Sovereign Training-Lock Invariants.

Chief ML Systems Architect: Prem Gaikwad (India)
Ownership Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY
"""
from __future__ import annotations

import json
import os
import unittest

from core import policy

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
READINESS_PATH = os.path.join(PROJECT_ROOT, "data", "reports", "moon_phase3_readiness_report.json")
PACKAGE_JSON = os.path.join(PROJECT_ROOT, "data", "reports", "phase_3_5_source_grouped_review_package.json")
DOCKET_JSON = os.path.join(PROJECT_ROOT, "data", "reports", "phase_3_4c_human_review_docket.json")


class TestPhase35HumanReviewPrep(unittest.TestCase):

    def test_01_readiness_report_reconciled_honestly(self):
        with open(READINESS_PATH, "r", encoding="utf-8") as f:
            rpt = json.load(f)

        self.assertEqual(rpt["ownership_policy"], "STRICT_SOVEREIGN_RANDOM_INIT_ONLY")
        self.assertFalse(rpt["owner_authorization"]["authorized_by_prem"])
        self.assertTrue(rpt["owner_authorization"]["production_training_locked"])

        supply = rpt["corpus_supply_chain"]
        self.assertEqual(supply["raw_source_candidates_in_staging"], 606)
        self.assertEqual(supply["immutable_raw_snapshots_on_disk"], 606)
        self.assertEqual(supply["candidates_with_attached_license_evidence"], 606)
        self.assertEqual(supply["candidates_with_human_verified_license_evidence"], 0)
        self.assertEqual(supply["candidates_requiring_share_alike_review"], 116)
        self.assertEqual(supply["approved_train_documents"], 0)
        self.assertEqual(supply["approved_val_documents"], 0)
        self.assertEqual(supply["approved_test_documents"], 0)

        stage_a = rpt["stage_a_pretraining"]
        self.assertEqual(stage_a["status"], "PRETRAIN_DATA_INSUFFICIENT")
        self.assertEqual(stage_a["approved_documents"], 0)
        self.assertIsNone(stage_a["actual_tokenizer_derived_tokens"])
        self.assertEqual(stage_a["document_level_cross_split_leakage"], 0)
        self.assertEqual(rpt["tokenizer_status"]["stage_a_tokenizer_build_status"], "MISSING")
        self.assertEqual(rpt["tokenized_shard_status"]["status"], "NOT_BUILT")

    def test_02_source_grouped_review_package_separation_and_blank_fields(self):
        with open(PACKAGE_JSON, "r", encoding="utf-8") as f:
            pkg = json.load(f)

        self.assertFalse(pkg["authorized_by_prem"])
        self.assertEqual(pkg["actual_approved_documents"], 0)
        self.assertEqual(pkg["total_candidates"], 606)

        counts = pkg["category_counts"]
        self.assertEqual(counts["A_permissive_qualified_recommendations"], 488)
        self.assertEqual(counts["B_conservative_keyword_holds"], 2)
        self.assertEqual(counts["C_separate_cc_by_sa_4_0"], 116)

        seen_ids = set()
        for grp in pkg["category_A_permissive_by_source"]:
            for it in grp["candidates"]:
                self.assertFalse(it["share_alike_required"])
                self.assertEqual(it["existing_recommendation"], "QUALIFIED_RECOMMENDATION")
                self._assert_blank_unapproved(it, seen_ids)

        for it in pkg["category_B_conservative_keyword_holds"]:
            self.assertFalse(it["share_alike_required"])
            self.assertEqual(it["existing_recommendation"], "HOLD")
            self._assert_blank_unapproved(it, seen_ids)

        for grp in pkg["category_C_share_alike_by_source"]:
            for it in grp["candidates"]:
                self.assertTrue(it["share_alike_required"])
                self.assertEqual(it["license_id"], "CC-BY-SA-4.0")
                self._assert_blank_unapproved(it, seen_ids)

        self.assertEqual(len(seen_ids), 606)

        # Confirm exact ID parity with Phase 3.4c docket
        with open(DOCKET_JSON, "r", encoding="utf-8") as df:
            docket = json.load(df)
        docket_ids = {
            c["candidate_id"]
            for grp in docket["review_groups"]
            for c in grp["candidates"]
        }
        self.assertEqual(seen_ids, docket_ids)

    def _assert_blank_unapproved(self, it, seen_ids):
        cid = it["candidate_id"]
        self.assertNotIn(cid, seen_ids)
        seen_ids.add(cid)
        self.assertEqual(it["actual_approval_status"], "PENDING_REVIEW")
        self.assertFalse(it["human_verified"])
        self.assertTrue(it["snapshot_verified"])
        self.assertTrue(it["normalized_sha256_verified"])
        self.assertEqual(it["reviewer_decision"], "")
        self.assertEqual(it["reviewer_identity"], "")
        self.assertEqual(it["review_notes"], "")

    def test_03_sovereign_policy_and_no_training_artifacts(self):
        self.assertFalse(policy.AUTHORIZED_BY_PREM)
        self.assertEqual(policy.ACTIVE_OWNERSHIP_POLICY, "STRICT_SOVEREIGN_RANDOM_INIT_ONLY")
        self.assertFalse(policy.is_production_training_authorized())
        self.assertFalse(os.path.exists(os.path.join(PROJECT_ROOT, "models", "pretrain", "tokenizer.json")))
        self.assertFalse(os.path.exists(os.path.join(PROJECT_ROOT, "models", "checkpoints", "experimental")))


if __name__ == "__main__":
    unittest.main()
