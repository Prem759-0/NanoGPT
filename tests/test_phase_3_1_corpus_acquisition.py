"""
tests/test_phase_3_1_corpus_acquisition.py
Verification Suite for Phase 3.1: Genuine Corpus Acquisition, Dynamic License Verification,
GitHub Commit Pinning, Safe HTTPS Fetching & Human Review CLI.

Chief ML Systems Architect: Prem Gaikwad (India)
Ownership Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY

All tests use isolated temporary fixtures and mock HTTP fetchers (zero network calls).
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core import policy
from datasets.pretrain.acquisition import (
    ALLOWED_WIKIMEDIA_HOSTS,
    AcquisitionSecurityError,
    extract_mediawiki_html_prose,
    fetch_github_pinned_file_to_staging,
    fetch_wikimedia_article_to_staging,
    import_github_pinned_payload,
    import_verified_wikimedia_payload,
    import_wikimedia_rest_bundle,
    map_wikimedia_license,
    safe_https_fetch,
    validate_fetch_url,
)
from datasets.pretrain.pipeline import PretrainCorpusPipeline, audit_pretrain_corpus
from datasets.pretrain.schema import APPROVAL_STATUS_APPROVED, APPROVAL_STATUS_PENDING, APPROVAL_STATUS_REJECTED
from datasets.readiness.honest_readiness import generate_honest_readiness_report
from scripts import review_pretrain_corpus as review_cli


class _FakeHTTPResponse:
    def __init__(self, body: bytes, status: int = 200, headers: dict | None = None):
        self._body = body
        self._pos = 0
        self.status = status
        self.headers = headers or {"Content-Length": str(len(body))}

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            out = self._body[self._pos :]
            self._pos = len(self._body)
            return out
        out = self._body[self._pos : self._pos + n]
        self._pos += len(out)
        return out

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


def _make_wiki_bundle(
    *,
    page_id: int = 4266,
    key: str = "Binary_search",
    title: str = "Binary search",
    rev_id: int = 1392063363,
    license_url: str = "https://creativecommons.org/licenses/by-sa/4.0/deed.en",
    license_title: str = "Creative Commons Attribution-Share Alike 4.0",
    rev_license_override: dict | None = None,
    rev_page_id_override: int | None = None,
    source_wikitext: str = "'''Binary search''' finds a target value inside a sorted array.",
    html_body: str = "<html><body><p>Binary search is a fast search algorithm that finds the position of a target value within a sorted array by repeatedly halving the search interval.</p><script>bad()</script><table><tr><td>ignore</td></tr></table></body></html>",
) -> tuple[bytes, bytes, bytes]:
    lic = {"url": license_url, "title": license_title}
    meta = {
        "id": page_id,
        "key": key,
        "title": title,
        "latest": {"id": rev_id, "timestamp": "2026-12-17T13:36:45Z"},
        "license": lic,
    }
    rev = {
        "id": rev_id,
        "page": {"id": rev_page_id_override if rev_page_id_override is not None else page_id, "key": key, "title": title},
        "timestamp": "2026-12-17T13:36:45Z",
        "license": rev_license_override if rev_license_override is not None else lic,
        "user": {"name": "ExampleEditor"},
        "source": source_wikitext,
    }
    return (
        json.dumps(meta).encode("utf-8"),
        json.dumps(rev).encode("utf-8"),
        html_body.encode("utf-8"),
    )


class TestPhase31CorpusAcquisition(unittest.TestCase):

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = self._tmp.name
        self.staging = os.path.join(self.tmp_dir, "staging")
        self.manifests = os.path.join(self.tmp_dir, "manifests")
        self.snapshots = os.path.join(self.tmp_dir, "snapshots")
        self.pipe = PretrainCorpusPipeline(
            staging_dir=self.staging,
            manifests_dir=self.manifests,
            snapshots_dir=self.snapshots,
            base_dir=self.tmp_dir,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_01_wikimedia_dynamic_license_verification_and_rejections(self):
        # Supported CC-BY-SA-4.0 (deed.en & deed.hi)
        lic_en = map_wikimedia_license({
            "url": "https://creativecommons.org/licenses/by-sa/4.0/deed.en",
            "title": "Creative Commons Attribution-Share Alike 4.0",
        })
        self.assertEqual(lic_en, ("CC-BY-SA-4.0", "https://creativecommons.org/licenses/by-sa/4.0/", True))

        lic_hi = map_wikimedia_license({
            "url": "https://creativecommons.org/licenses/by-sa/4.0/deed.hi",
            "title": "Creative Commons Attribution-Share Alike 4.0",
        })
        self.assertEqual(lic_hi[0], "CC-BY-SA-4.0")
        self.assertTrue(lic_hi[2])

        # Missing license metadata fails closed
        with self.assertRaises(AcquisitionSecurityError):
            map_wikimedia_license(None)

        # NC/ND license rejected
        with self.assertRaises(AcquisitionSecurityError):
            map_wikimedia_license({
                "url": "https://creativecommons.org/licenses/by-nc/4.0/",
                "title": "Creative Commons Attribution-NonCommercial 4.0",
            })

        # URL/title mismatch rejected
        with self.assertRaises(AcquisitionSecurityError):
            map_wikimedia_license({
                "url": "https://creativecommons.org/licenses/by/4.0/",
                "title": "Creative Commons Attribution-Share Alike 4.0",
            })

        # Unsupported license rejected
        with self.assertRaises(AcquisitionSecurityError):
            map_wikimedia_license({
                "url": "https://example.org/custom-license",
                "title": "Custom Unknown License",
            })

        # Legacy payload importer rejects missing license object (no hardcoded CC-BY-SA-4.0)
        with self.assertRaises(AcquisitionSecurityError):
            import_verified_wikimedia_payload(
                pipeline=self.pipe,
                doc_id="wiki_no_lic",
                raw_json_bytes=json.dumps({
                    "title": "Test",
                    "revision": "123",
                    "extract": "Long enough extract text without license metadata must fail closed safely.",
                }).encode("utf-8"),
                page_url="https://en.wikipedia.org/w/index.php?title=Test&oldid=123",
                revision_id="123",
            )

    def test_02_wikimedia_rest_bundle_pinning_hindi_and_redirects(self):
        meta_b, rev_b, html_b = _make_wiki_bundle()
        rec = import_wikimedia_rest_bundle(
            pipeline=self.pipe,
            doc_id="wiki_en_bsearch",
            wiki_host="en.wikipedia.org",
            metadata_bytes=meta_b,
            revision_bytes=rev_b,
            html_bytes=html_b,
            language="en",
            domain="computer_science",
            expected_license_id="CC-BY-SA-4.0",
        )
        self.assertEqual(rec["approval_status"], APPROVAL_STATUS_PENDING)
        self.assertFalse(rec["license_evidence"]["human_verified"])
        self.assertTrue(rec["share_alike_required"])
        self.assertTrue(rec["license_evidence"]["share_alike_review_required"])
        self.assertTrue(rec["license_evidence"]["embedded_third_party_media_excluded"])
        self.assertIn("oldid=1392063363", rec["original_url"])
        self.assertNotIn("bad()", rec["text"])
        self.assertNotIn("ignore", rec["text"])
        self.assertTrue(os.path.isfile(os.path.join(self.tmp_dir, rec["raw_snapshot_relpath"])))

        # Page vs revision license mismatch fails closed
        bm, br, bh = _make_wiki_bundle(
            rev_license_override={
                "url": "https://creativecommons.org/licenses/by-sa/3.0/",
                "title": "Creative Commons Attribution-Share Alike 3.0",
            }
        )
        with self.assertRaises(AcquisitionSecurityError):
            import_wikimedia_rest_bundle(
                pipeline=self.pipe,
                doc_id="wiki_lic_mismatch",
                wiki_host="en.wikipedia.org",
                metadata_bytes=bm,
                revision_bytes=br,
                html_bytes=bh,
            )

        # Page ID vs revision page ID mismatch fails closed
        pm, pr, ph = _make_wiki_bundle(rev_page_id_override=99999)
        with self.assertRaises(AcquisitionSecurityError):
            import_wikimedia_rest_bundle(
                pipeline=self.pipe,
                doc_id="wiki_pid_mismatch",
                wiki_host="en.wikipedia.org",
                metadata_bytes=pm,
                revision_bytes=pr,
                html_bytes=ph,
            )

        # Redirect wikitext stub rejected
        rm, rr, rh = _make_wiki_bundle(source_wikitext="#REDIRECT [[Binary search algorithm]]")
        with self.assertRaises(AcquisitionSecurityError):
            import_wikimedia_rest_bundle(
                pipeline=self.pipe,
                doc_id="wiki_redir_stub",
                wiki_host="en.wikipedia.org",
                metadata_bytes=rm,
                revision_bytes=rr,
                html_bytes=rh,
            )

        # Missing revision ID rejected
        bad_meta = json.loads(meta_b.decode("utf-8"))
        bad_meta["latest"] = {}
        with self.assertRaises(AcquisitionSecurityError):
            import_wikimedia_rest_bundle(
                pipeline=self.pipe,
                doc_id="wiki_no_rev",
                wiki_host="en.wikipedia.org",
                metadata_bytes=json.dumps(bad_meta).encode("utf-8"),
                revision_bytes=rev_b,
                html_bytes=html_b,
            )

        # Hindi metadata + redirect-following fetcher + idempotency
        hi_redir_meta = json.dumps({
            "id": 100,
            "key": "प्रकाश_संश्लेषण",
            "title": "प्रकाश संश्लेषण",
            "latest": {"id": 101},
            "license": {"url": "https://creativecommons.org/licenses/by-sa/4.0/deed.hi", "title": "Creative Commons Attribution-Share Alike 4.0"},
            "redirect_target": "/w/rest.php/v1/page/%E0%A4%AA%E0%A5%8D%E0%A4%B0%E0%A4%95%E0%A4%BE%E0%A4%B6-%E0%A4%B8%E0%A4%82%E0%A4%B6%E0%A5%8D%E0%A4%B2%E0%A5%87%E0%A4%B7%E0%A4%A3/bare?redirect=no",
        }).encode("utf-8")
        hi_meta, hi_rev, hi_html = _make_wiki_bundle(
            page_id=200,
            key="प्रकाश-संश्लेषण",
            title="प्रकाश-संश्लेषण",
            rev_id=555555,
            license_url="https://creativecommons.org/licenses/by-sa/4.0/deed.hi",
            html_body="<html><body><p>प्रकाश-संश्लेषण वह जैव-रासायनिक प्रक्रिया है जिसके द्वारा हरे पौधे सूर्य के प्रकाश से ऊर्जा प्राप्त करते हैं।</p></body></html>",
        )

        calls = []

        def fake_fetcher(url, **_kwargs):
            calls.append(url)
            if "/revision/555555/html" in url:
                return hi_html, {}
            if "/revision/555555" in url:
                return hi_rev, {}
            if "%E0%A4%AA%E0%A5%8D%E0%A4%B0%E0%A4%95%E0%A4%BE%E0%A4%B6-%E0%A4%B8%E0%A4%82%E0%A4%B6%E0%A5%8D%E0%A4%B2%E0%A5%87%E0%A4%B7%E0%A4%A3/bare" in url:
                return hi_meta, {}
            return hi_redir_meta, {}

        hi_res = fetch_wikimedia_article_to_staging(
            pipeline=self.pipe,
            title="प्रकाश संश्लेषण",
            doc_id="wiki_hi_photo",
            language="hi",
            domain="biology",
            expected_license_id="CC-BY-SA-4.0",
            fetcher=fake_fetcher,
        )
        self.assertEqual(hi_res["language"], "hi")
        self.assertEqual(hi_res["revision_or_version"], "oldid_555555")
        self.assertEqual(hi_res["approval_status"], APPROVAL_STATUS_PENDING)

        # Second call with same revision is idempotent (skipped cleanly)
        dup_res = fetch_wikimedia_article_to_staging(
            pipeline=self.pipe,
            title="प्रकाश संश्लेषण",
            doc_id="wiki_hi_photo",
            language="hi",
            domain="biology",
            expected_license_id="CC-BY-SA-4.0",
            fetcher=fake_fetcher,
        )
        self.assertEqual(dup_res["status"], "SKIPPED_IDEMPOTENT")

    def test_03_github_pinned_commit_spdx_and_vendored_guards(self):
        sha = "a" * 40
        lic_bytes = b"MIT License\n\nCopyright (c) 2026 Example Org. Permission is hereby granted, free of charge, to any person obtaining a copy.\n"
        good_file = b"# SPDX-License-Identifier: MIT\ndef add(a: int, b: int) -> int:\n    '''Adds two integers deterministically with no side effects.'''\n    return a + b\n"

        # Non-pinned branch ref fails closed
        with self.assertRaises(AcquisitionSecurityError):
            import_github_pinned_payload(
                pipeline=self.pipe,
                doc_id="gh_unpinned",
                owner="org",
                repo="proj",
                commit_sha="main",
                file_path="src/math.py",
                file_bytes=good_file,
                license_file_path="LICENSE",
                license_file_bytes=lic_bytes,
                declared_license_id="MIT",
                license_url="https://opensource.org/license/mit",
                publisher_or_author="Example Org",
                language="en",
                domain="computer_science",
            )

        # SPDX mismatch fails closed
        with self.assertRaises(AcquisitionSecurityError):
            import_github_pinned_payload(
                pipeline=self.pipe,
                doc_id="gh_bad_spdx",
                owner="org",
                repo="proj",
                commit_sha=sha,
                file_path="src/math.py",
                file_bytes=b"# SPDX-License-Identifier: GPL-3.0\n" + good_file[28:],
                license_file_path="LICENSE",
                license_file_bytes=lic_bytes,
                declared_license_id="MIT",
                license_url="https://opensource.org/license/mit",
                publisher_or_author="Example Org",
                language="en",
                domain="computer_science",
            )

        # Vendored path & notice rejected
        with self.assertRaises(AcquisitionSecurityError):
            import_github_pinned_payload(
                pipeline=self.pipe,
                doc_id="gh_vendor_path",
                owner="org",
                repo="proj",
                commit_sha=sha,
                file_path="vendor/dep/foo.py",
                file_bytes=good_file,
                license_file_path="LICENSE",
                license_file_bytes=lic_bytes,
                declared_license_id="MIT",
                license_url="https://opensource.org/license/mit",
                publisher_or_author="Example Org",
                language="en",
                domain="computer_science",
            )

        with self.assertRaises(AcquisitionSecurityError):
            import_github_pinned_payload(
                pipeline=self.pipe,
                doc_id="gh_vendor_notice",
                owner="org",
                repo="proj",
                commit_sha=sha,
                file_path="src/copied.py",
                file_bytes=b"# Copyright ACME Corp. All rights reserved.\ndef foo(): return 1 + 2 + 3 + 4\n",
                license_file_path="LICENSE",
                license_file_bytes=lic_bytes,
                declared_license_id="MIT",
                license_url="https://opensource.org/license/mit",
                publisher_or_author="Example Org",
                language="en",
                domain="computer_science",
            )

        # Valid pinned commit stages as PENDING_REVIEW with disclaimer & raw LICENSE snapshot
        rec = fetch_github_pinned_file_to_staging(
            pipeline=self.pipe,
            doc_id="gh_valid_01",
            owner="org",
            repo="proj",
            commit_sha=sha,
            file_path="src/math.py",
            license_file_path="LICENSE",
            declared_license_id="MIT",
            license_url="https://opensource.org/license/mit",
            publisher_or_author="Example Org",
            language="en",
            domain="computer_science",
            require_spdx_header=True,
            fetcher=lambda url, **_kw: (lic_bytes, {}) if url.endswith("/LICENSE") else (good_file, {}),
        )
        self.assertEqual(rec["approval_status"], APPROVAL_STATUS_PENDING)
        self.assertFalse(rec["license_evidence"]["human_verified"])
        self.assertFalse(rec["share_alike_required"])
        self.assertIn("repo_license_disclaimer", rec["license_evidence"])
        self.assertIn(sha, rec["original_url"])

    def test_04_safe_https_fetch_allowlist_size_and_rate_limit_retry(self):
        # Reject insecure HTTP, disallowed host, userinfo
        with self.assertRaises(AcquisitionSecurityError):
            validate_fetch_url("http://en.wikipedia.org/w/rest.php/v1/page/Test/bare")
        with self.assertRaises(AcquisitionSecurityError):
            validate_fetch_url("https://evil.example.com/data.json")
        with self.assertRaises(AcquisitionSecurityError):
            validate_fetch_url("https://user:pass@en.wikipedia.org/w/rest.php/v1/page/Test/bare")

        # Reject oversized response
        with self.assertRaises(AcquisitionSecurityError):
            safe_https_fetch(
                "https://en.wikipedia.org/w/rest.php/v1/page/Test/bare",
                max_bytes=16,
                opener_fn=lambda _req, timeout=15: _FakeHTTPResponse(b"x" * 64),
            )

        # Retry cleanly after HTTP 429 rate limit
        state = {"n": 0}
        slept = []

        def flaky_open(_req, timeout=15):
            state["n"] += 1
            if state["n"] == 1:
                return _FakeHTTPResponse(b"", status=429, headers={"Retry-After": "1"})
            return _FakeHTTPResponse(b'{"ok": true}', status=200)

        body, _hdrs = safe_https_fetch(
            "https://en.wikipedia.org/w/rest.php/v1/page/Test/bare",
            allowed_hosts=ALLOWED_WIKIMEDIA_HOSTS,
            opener_fn=flaky_open,
            sleep_fn=lambda s: slept.append(s),
        )
        self.assertEqual(body, b'{"ok": true}')
        self.assertEqual(state["n"], 2)
        self.assertEqual(len(slept), 1)

    def test_05_human_review_cli_blocks_auto_approve_and_enforces_checks(self):
        meta_b, rev_b, html_b = _make_wiki_bundle()
        import_wikimedia_rest_bundle(
            pipeline=self.pipe,
            doc_id="wiki_cli_01",
            wiki_host="en.wikipedia.org",
            metadata_bytes=meta_b,
            revision_bytes=rev_b,
            html_bytes=html_b,
            language="en",
            domain="computer_science",
        )
        base_args = [
            "--staging-dir", self.staging,
            "--manifests-dir", self.manifests,
            "--snapshots-dir", self.snapshots,
            "--base-dir", self.tmp_dir,
        ]
        # list & show succeed cleanly
        self.assertEqual(review_cli.main(base_args + ["list", "--share-alike-only"]), 0)
        self.assertEqual(review_cli.main(base_args + ["show", "wiki_cli_01"]), 0)

        # approve WITHOUT --confirm-license-verified fails closed
        self.assertEqual(
            review_cli.main(base_args + ["approve", "wiki_cli_01", "--reviewer", "Prem Gaikwad", "--notes", "Checked"]),
            2,
        )
        # approve WITH automated reviewer fails closed
        self.assertEqual(
            review_cli.main(
                base_args + ["approve", "wiki_cli_01", "--reviewer", "auto_bot", "--notes", "Checked", "--confirm-license-verified"]
            ),
            2,
        )
        # Still 0 approved docs!
        audit_before = audit_pretrain_corpus(manifests_dir=self.manifests, staging_dir=self.staging, base_dir=self.tmp_dir)
        self.assertEqual(audit_before["approved_documents"], 0)
        self.assertEqual(audit_before["candidates_requiring_share_alike_review"], 1)

        # Explicit human approval promotes cleanly
        self.assertEqual(
            review_cli.main(
                base_args
                + [
                    "approve",
                    "wiki_cli_01",
                    "--reviewer",
                    "Prem Gaikwad",
                    "--notes",
                    "Verified CC-BY-SA-4.0 metadata and oldid 1392063363",
                    "--split",
                    "train",
                    "--confirm-license-verified",
                ]
            ),
            0,
        )
        audit_after = audit_pretrain_corpus(manifests_dir=self.manifests, staging_dir=self.staging, base_dir=self.tmp_dir)
        self.assertEqual(audit_after["approved_documents"], 1)
        self.assertEqual(audit_after["approved_docs_with_human_verified_license_evidence"], 1)

        # Reject path works cleanly on second candidate
        m2, r2, h2 = _make_wiki_bundle(page_id=500, key="Heap", title="Heap", rev_id=777777)
        import_wikimedia_rest_bundle(
            pipeline=self.pipe,
            doc_id="wiki_cli_reject",
            wiki_host="en.wikipedia.org",
            metadata_bytes=m2,
            revision_bytes=r2,
            html_bytes=h2,
        )
        self.assertEqual(
            review_cli.main(base_args + ["reject", "wiki_cli_reject", "--reviewer", "Prem Gaikwad", "--reason", "Out of scope"]),
            0,
        )
        self.assertEqual(review_cli.main(base_args + ["report"]), 0)
        audit_final = audit_pretrain_corpus(manifests_dir=self.manifests, staging_dir=self.staging, base_dir=self.tmp_dir)
        self.assertEqual(audit_final["rejected_documents"], 1)
        self.assertEqual(audit_final["pending_review_documents"], 0)

    def test_06_catalog_integrity_and_sovereign_policy_lock(self):
        self.assertFalse(policy.AUTHORIZED_BY_PREM)
        self.assertEqual(policy.ACTIVE_OWNERSHIP_POLICY, "STRICT_SOVEREIGN_RANDOM_INIT_ONLY")

        cat_path = os.path.join(PROJECT_ROOT, "datasets", "pretrain", "sources", "pretrain_source_catalog.json")
        with open(cat_path, "r", encoding="utf-8") as cf:
            cat = json.load(cf)
        sources = cat["sources"]
        deferred = [s for s in sources if s.get("status") == "DEFERRED"]
        enabled = [s for s in sources if s.get("status") == "ENABLED"]
        self.assertTrue(any("gutenberg" in str(s.get("doc_id")).lower() for s in deferred))
        self.assertGreaterEqual(len(enabled), 95)

        out_rep = os.path.join(self.tmp_dir, "readiness.json")
        rep = generate_honest_readiness_report(output_path=out_rep)
        self.assertEqual(rep["stage_a_pretraining"]["approved_documents"], 0)
        self.assertEqual(rep["stage_a_pretraining"]["targets"]["pilot_min_docs"], 1000)
        self.assertEqual(rep["stage_a_pretraining"]["targets"]["pilot_min_tokens"], 5000000)
        self.assertGreaterEqual(rep["corpus_supply_chain"]["source_catalog_entries"], 96)
        self.assertFalse(rep["owner_authorization"]["authorized_by_prem"])


if __name__ == "__main__":
    unittest.main()
