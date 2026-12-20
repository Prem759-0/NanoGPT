"""
tests/test_phase_3_4_corpus_expansion.py
Verification Suite for Phase 3.4: Balanced Sovereign Corpus Expansion Catalog & Invariants.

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
from datasets.pretrain.schema import PRETRAIN_APPROVED_LICENSES, PRETRAIN_PROHIBITED_LICENSES

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CATALOG_PATH = os.path.join(PROJECT_ROOT, "datasets", "pretrain", "sources", "phase_3_4_source_catalog.json")
CATALOG_34B_PATH = os.path.join(PROJECT_ROOT, "datasets", "pretrain", "sources", "phase_3_4b_science_catalog.json")
SHA40_RE = re.compile(r"^[0-9a-f]{40}$")


class TestPhase34CorpusExpansion(unittest.TestCase):

    def _validate_catalog(self, path, seen_ids, seen_urls, repo_counts, min_entries, min_repos):
        self.assertTrue(os.path.isfile(path), f"Missing catalog: {path}")
        with open(path, "r", encoding="utf-8") as cf:
            cat = json.load(cf)

        self.assertEqual(cat["ownership_policy"], "STRICT_SOVEREIGN_RANDOM_INIT_ONLY")
        sources = cat["sources"]
        self.assertGreaterEqual(len(sources), min_entries)

        local_repos = set()
        for entry in sources:
            doc_id = entry["doc_id"]
            self.assertNotIn(doc_id, seen_ids, f"Duplicate doc_id across catalogs: {doc_id}")
            seen_ids.add(doc_id)

            self.assertEqual(entry["adapter"], "github_pinned_commit_v1")
            self.assertEqual(entry["status"], "ENABLED")
            sha = entry["commit_sha"]
            self.assertTrue(SHA40_RE.match(sha), f"Non-pinned commit SHA for {doc_id}: {sha!r}")

            lic = entry["declared_license_id"]
            self.assertNotIn(lic, PRETRAIN_PROHIBITED_LICENSES)
            self.assertIn(lic, PRETRAIN_APPROVED_LICENSES)
            self.assertFalse(
                PRETRAIN_APPROVED_LICENSES[lic]["share_alike"],
                f"Share-alike license {lic} must stay separate from permissive Phase 3.4 catalogs!",
            )

            fp = entry["file_path"]
            self.assertNotIn("..", fp.split("/"))
            self.assertNotIn("vendor/", fp.lower())
            self.assertNotIn("third_party/", fp.lower())

            key = f"{entry['owner']}/{entry['repo']}"
            local_repos.add(key)
            repo_counts[key] += 1
            blob_key = f"{key}@{sha}:{fp}"
            self.assertNotIn(blob_key, seen_urls, f"Duplicate repo file across catalogs: {blob_key}")
            seen_urls.add(blob_key)

        self.assertGreaterEqual(len(local_repos), min_repos)

    def test_01_catalog_pinning_balance_and_permissive_only(self):
        seen_ids = set()
        seen_urls = set()
        repo_counts = Counter()
        self._validate_catalog(CATALOG_PATH, seen_ids, seen_urls, repo_counts, min_entries=150, min_repos=8)
        self._validate_catalog(CATALOG_34B_PATH, seen_ids, seen_urls, repo_counts, min_entries=50, min_repos=6)

        # Ensure no single repository dominates (cap 25 files per repo)
        for repo, count in repo_counts.items():
            self.assertLessEqual(count, 25, f"Repository {repo} exceeded 25-file balance cap ({count})")
        self.assertGreaterEqual(len(repo_counts), 16)

    def test_02_sovereign_policy_lock_preserved(self):
        self.assertFalse(policy.AUTHORIZED_BY_PREM)
        self.assertEqual(policy.ACTIVE_OWNERSHIP_POLICY, "STRICT_SOVEREIGN_RANDOM_INIT_ONLY")
        self.assertFalse(policy.is_production_training_authorized())


if __name__ == "__main__":
    unittest.main()
