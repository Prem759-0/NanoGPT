"""
tests/test_phase_3_4c_open_education.py
Verification Suite for Phase 3.4c: Open Educational Textbooks (CC-BY-4.0 / MIT),
Marathi Wikimedia Host Allowlist, AI-Translation Exclusions, and Human-Review Docket Invariants.

Chief ML Systems Architect: Prem Gaikwad (India)
Ownership Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY
"""
from __future__ import annotations

import json
import os
import re
import unittest
from collections import Counter

from core import policy
from datasets.pretrain.acquisition import (
    ALLOWED_FETCH_HOSTS,
    ALLOWED_WIKIMEDIA_HOSTS,
    AcquisitionSecurityError,
    validate_fetch_url,
)
from datasets.pretrain.schema import PRETRAIN_APPROVED_LICENSES, PRETRAIN_PROHIBITED_LICENSES

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SOURCES_DIR = os.path.join(PROJECT_ROOT, "datasets", "pretrain", "sources")
OPEN_ED_CATALOG = os.path.join(SOURCES_DIR, "phase_3_4c_open_education_catalog.json")
WIKI_HI_MR_CATALOG = os.path.join(SOURCES_DIR, "phase_3_4c_wikimedia_hi_mr_catalog.json")
DOCKET_JSON = os.path.join(PROJECT_ROOT, "data", "reports", "phase_3_4c_human_review_docket.json")
SHA40_RE = re.compile(r"^[0-9a-f]{40}$")


class TestPhase34cOpenEducation(unittest.TestCase):

    def test_01_cc_by_4_0_and_marathi_host_allowlist_security(self):
        self.assertIn("CC-BY-4.0", PRETRAIN_APPROVED_LICENSES)
        self.assertFalse(PRETRAIN_APPROVED_LICENSES["CC-BY-4.0"]["share_alike"])
        self.assertTrue(PRETRAIN_APPROVED_LICENSES["CC-BY-4.0"]["attribution_recommended"])
        self.assertIn("CC-BY-NC-4.0", PRETRAIN_PROHIBITED_LICENSES)
        self.assertIn("CC-BY-ND-4.0", PRETRAIN_PROHIBITED_LICENSES)

        self.assertIn("mr.wikipedia.org", ALLOWED_WIKIMEDIA_HOSTS)
        self.assertIn("mr.wikipedia.org", ALLOWED_FETCH_HOSTS)
        validate_fetch_url(
            "https://mr.wikipedia.org/w/rest.php/v1/page/Test/bare",
            allowed_hosts=ALLOWED_WIKIMEDIA_HOSTS,
        )
        # Ensure HTTP downgrade and non-allowlisted hosts stay rejected
        with self.assertRaises(AcquisitionSecurityError):
            validate_fetch_url(
                "http://mr.wikipedia.org/w/rest.php/v1/page/Test/bare",
                allowed_hosts=ALLOWED_WIKIMEDIA_HOSTS,
            )
        with self.assertRaises(AcquisitionSecurityError):
            validate_fetch_url(
                "https://127.0.0.1/w/rest.php/v1/page/Test/bare",
                allowed_hosts=ALLOWED_WIKIMEDIA_HOSTS,
            )

    def test_02_open_education_catalog_excludes_ai_translations_and_nc_nd_sa(self):
        with open(OPEN_ED_CATALOG, "r", encoding="utf-8") as cf:
            cat = json.load(cf)
        self.assertEqual(cat["ownership_policy"], "STRICT_SOVEREIGN_RANDOM_INIT_ONLY")
        sources = cat["sources"]
        self.assertGreaterEqual(len(sources), 100)

        seen_ids = set()
        seen_blobs = set()
        repo_counts = Counter()
        cc_by_count = 0
        for e in sources:
            did = e["doc_id"]
            self.assertNotIn(did, seen_ids)
            seen_ids.add(did)
            self.assertEqual(e["adapter"], "github_pinned_commit_v1")
            self.assertTrue(SHA40_RE.match(e["commit_sha"]))
            lic = e["declared_license_id"]
            self.assertIn(lic, ("CC-BY-4.0", "CC0-1.0", "MIT", "Apache-2.0", "BSD-3-Clause"))
            self.assertFalse(PRETRAIN_APPROVED_LICENSES[lic]["share_alike"])
            if lic == "CC-BY-4.0":
                cc_by_count += 1
            fp = e["file_path"].lower()
            self.assertNotIn("translations/", fp, "AI-maintained translations/ must never enter catalog!")
            self.assertNotIn("translated_images/", fp)
            self.assertNotIn("..", fp.split("/"))
            blob = f"{e['owner']}/{e['repo']}@{e['commit_sha']}:{e['file_path']}"
            self.assertNotIn(blob, seen_blobs)
            seen_blobs.add(blob)
            repo_counts[f"{e['owner']}/{e['repo']}"] += 1

        self.assertGreaterEqual(cc_by_count, 80)
        for repo, cnt in repo_counts.items():
            self.assertLessEqual(cnt, 25, f"Repo {repo} exceeded balance cap: {cnt}")

    def test_03_wikimedia_hi_mr_catalog_strictly_separate_dynamic_cc_by_sa(self):
        with open(WIKI_HI_MR_CATALOG, "r", encoding="utf-8") as cf:
            cat = json.load(cf)
        self.assertEqual(cat["ownership_policy"], "STRICT_SOVEREIGN_RANDOM_INIT_ONLY")
        sources = cat["sources"]
        langs = Counter(e["language"] for e in sources)
        self.assertGreaterEqual(langs["hi"], 20)
        self.assertGreaterEqual(langs["mr"], 15)
        seen_ids = set()
        for e in sources:
            self.assertNotIn(e["doc_id"], seen_ids)
            seen_ids.add(e["doc_id"])
            self.assertEqual(e["adapter"], "wikimedia_rest_v1")
            self.assertEqual(e["expected_license_id"], "CC-BY-SA-4.0")
            self.assertIn(e["language"], ("hi", "mr"))

    def test_04_human_review_docket_fields_remain_blank_and_unverified(self):
        if not os.path.isfile(DOCKET_JSON):
            self.skipTest("Docket JSON not yet generated in this checkout.")
        with open(DOCKET_JSON, "r", encoding="utf-8") as df:
            docket = json.load(df)
        self.assertFalse(docket["authorized_by_prem"])
        self.assertEqual(docket["actual_approved_documents"], 0)
        total_items = 0
        for grp in docket["review_groups"]:
            for item in grp["candidates"]:
                total_items += 1
                self.assertEqual(item["actual_approval_status"], "PENDING_REVIEW")
                self.assertFalse(item["human_verified"])
                self.assertEqual(item["reviewer_decision"], "")
                self.assertEqual(item["reviewer_identity"], "")
                self.assertEqual(item["review_notes"], "")
        self.assertGreaterEqual(total_items, 399)

    def test_05_sovereign_policy_lock_preserved(self):
        self.assertFalse(policy.AUTHORIZED_BY_PREM)
        self.assertEqual(policy.ACTIVE_OWNERSHIP_POLICY, "STRICT_SOVEREIGN_RANDOM_INIT_ONLY")
        self.assertFalse(policy.is_production_training_authorized())


if __name__ == "__main__":
    unittest.main()
