"""
Moon AI — Phase 2.8 Verification & Security Suite
Covers:
  1. Reconciled genuine counts match verified prod_chat_* manifests & tokenizer masking.
  2. Preflight non-training audit, Dataset Truth Audit, and Live Dashboard agree.
  3. Preserved historical Phase 2.4.8 preflight report (moon_preflight_audit.json) is
     clearly flagged HISTORICAL_STALE_SUPERSEDED while current preflight readiness
     reflects genuine prod_chat_* manifests without running training/optimizers/writes.
  4. 1,100-record DETERMINISTIC_TEMPLATE corpus (scaled_chat_*) can NEVER pass genuine
     production readiness across ChatReadinessGate, verify_production_manifest_group, or preflight.
  5. Synthetic, AI-generated, missing-attribution, disallowed-license, PENDING_REVIEW,
     REJECTED, duplicate, and cross-split-leaking records are rejected fail-closed.
  6. 13-category coverage accurately surfaces missing zero-count and underrepresented categories.
  7. GET /api/dataset/progress is strictly read-only, rejects writes, leaks no raw source
     extracts or private chat data, and fails closed with HTTP 503 on missing/corrupt inputs
     rather than returning fabricated metrics.
  8. Improved acquisition topic selection & registry integrity audit stage only PENDING_REVIEW.
  9. core.policy.AUTHORIZED_BY_PREM stays False; zero optimizer steps or checkpoints written.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.policy import ACTIVE_OWNERSHIP_POLICY, AUTHORIZED_BY_PREM
from datasets.chat.acquisition import (
    register_local_permitted_source,
    select_acquisition_topics,
    verify_source_registry_integrity,
)
from datasets.chat.contribute import build_shortfall_plan
from datasets.chat.schema import (
    APPROVAL_STATUS_APPROVED,
    APPROVAL_STATUS_PENDING,
    APPROVAL_STATUS_REJECTED,
    SUPPORTED_CHAT_CATEGORIES,
    compute_conversation_sha256,
)
from datasets.chat.tokenizer import SovereignTokenizer
from datasets.chat.truth_audit import (
    DEFAULT_PROGRESS_REPORT_PATH,
    DEFAULT_REPORT_PATH,
    DEFAULT_TOKENIZER_PATH,
    TAXONOMY_HUMAN_AUTHORED_VERIFIED,
    build_live_dataset_progress_payload,
    run_full_truth_audit,
    verify_production_manifest_group,
)
from scripts.preflight_pilot_training import run_no_training_preflight_audit, run_preflight
from training.chat.readiness_gate import ChatReadinessGate, STATUS_READY_FOR_PILOT
from webapp.main import app


PROD_TRAIN = os.path.join(PROJECT_ROOT, "datasets", "manifests", "prod_chat_train.jsonl")
PROD_VAL = os.path.join(PROJECT_ROOT, "datasets", "manifests", "prod_chat_val.jsonl")
PROD_TEST = os.path.join(PROJECT_ROOT, "datasets", "manifests", "prod_chat_test.jsonl")
SCALED_TRAIN = os.path.join(PROJECT_ROOT, "datasets", "manifests", "scaled_chat_train.jsonl")
SCALED_VAL = os.path.join(PROJECT_ROOT, "datasets", "manifests", "scaled_chat_val.jsonl")
SCALED_TEST = os.path.join(PROJECT_ROOT, "datasets", "manifests", "scaled_chat_test.jsonl")
HISTORICAL_PREFLIGHT = os.path.join(PROJECT_ROOT, "data", "reports", "moon_preflight_audit.json")
CURRENT_PREFLIGHT = os.path.join(PROJECT_ROOT, "data", "reports", "moon_chat_preflight_readiness.json")


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_jsonl(path: str):
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if raw:
                out.append(json.loads(raw))
    return out


def _make_genuine_record(
    rec_id: str,
    split: str = "train",
    category: str = "python",
    prompt: str = "What is a Python dictionary comprehension?",
    answer: str = (
        "A Python dictionary comprehension creates a new dict by transforming items from an "
        "iterable inline, for example {k: v * 2 for k, v in pairs}."
    ),
    provenance_type: str = "ORIGINAL_SELF_AUTHORED_QA",
    license_name: str = "CustomSovereign",
    source_url: str = "repo://owner_authored_phase_2_8_test",
    attribution: str = "Prem Gaikwad (Moon AI Owner)",
    approval_status: str = APPROVAL_STATUS_APPROVED,
):
    msgs = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": answer},
    ]
    sha = compute_conversation_sha256(msgs)
    return {
        "id": rec_id,
        "category": category,
        "domain": category,
        "task_type": "educational_qa",
        "source": "Moon AI Test Suite",
        "source_url": source_url,
        "license": license_name,
        "license_url": "https://creativecommons.org/licenses/by-sa/4.0/" if license_name == "CC-BY-SA-4.0" else None,
        "attribution": attribution,
        "provenance_type": provenance_type,
        "is_dev_fixture": False,
        "is_synthetic": False,
        "approval_status": approval_status,
        "reviewed_by": "Prem Gaikwad" if approval_status == APPROVAL_STATUS_APPROVED else None,
        "review_status": "HUMAN_APPROVED" if approval_status == APPROVAL_STATUS_APPROVED else approval_status,
        "validation_status": "APPROVED" if approval_status == APPROVAL_STATUS_APPROVED else approval_status,
        "split": split,
        "messages": msgs,
        "sha256": sha,
        "content_hash": sha,
    }


def _write_jsonl(path: str, records) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


class TestPhase28TruthReconciliationAndDashboard(unittest.TestCase):
    """Tests Phase 2.8 dataset truth reconciliation, readiness gates, dashboard API, and acquisition."""

    def test_01_policy_locked_and_genuine_counts_match_actual_manifests(self):
        self.assertFalse(AUTHORIZED_BY_PREM)
        self.assertEqual(ACTIVE_OWNERSHIP_POLICY, "STRICT_SOVEREIGN_RANDOM_INIT_ONLY")

        tok = SovereignTokenizer.load(DEFAULT_TOKENIZER_PATH)
        tr = _load_jsonl(PROD_TRAIN)
        va = _load_jsonl(PROD_VAL)
        te = _load_jsonl(PROD_TEST)
        all_recs = tr + va + te

        expected_chatml = 0
        expected_sup = 0
        for rec in all_recs:
            ids, mask = tok.encode_chat_with_loss_mask(rec["messages"])
            expected_chatml += len(ids)
            expected_sup += sum(1 for m in mask if m)

        self.assertEqual(len(tr), 18)
        self.assertEqual(len(va), 2)
        self.assertEqual(len(te), 2)
        self.assertEqual(len(all_recs), 22)
        self.assertEqual(expected_sup, 7199)
        self.assertEqual(expected_chatml, 9445)

        gate = verify_production_manifest_group(PROD_TRAIN, PROD_VAL, PROD_TEST, require_scale=True)
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["dataset_status"], "DATASET_NOT_READY")
        aud = gate["audit"]
        self.assertEqual(aud["qualifying_production_genuine_records"], 22)
        self.assertEqual(aud["token_stats"]["assistant_supervised_tokens"], expected_sup)
        self.assertEqual(aud["token_stats"]["total_chatml_tokens"], expected_chatml)
        self.assertEqual(aud["cross_split_leakage"]["total_leakage_events"], 0)

    def test_02_preflight_truth_audit_and_dashboard_agree_without_training(self):
        # run_preflight() must remain fail-closed when AUTHORIZED_BY_PREM = False
        with self.assertRaises(PermissionError):
            run_preflight()

        # Non-training preflight reconciliation must never construct AdamW, call backward, or call torch.save
        with patch("torch.optim.AdamW") as mock_adamw, \
             patch("torch.Tensor.backward") as mock_backward, \
             patch("torch.save") as mock_save:
            pre = run_no_training_preflight_audit()
            mock_adamw.assert_not_called()
            mock_backward.assert_not_called()
            mock_save.assert_not_called()

        truth = run_full_truth_audit(output_path=None, use_cache=False)
        client = TestClient(app)
        resp = client.get("/api/dataset/progress")
        self.assertEqual(resp.status_code, 200)
        dash = resp.json()

        # All three sources agree strictly on status, counts, splits, tokens, and leakage
        self.assertEqual(pre["dataset_status"], "DATASET_NOT_READY")
        self.assertEqual(pre["training_status"], "TRAINING_LOCKED")
        self.assertEqual(pre["audit_mode"], "PURE_DATA_ONLY_READINESS_AUDIT")
        self.assertEqual(pre["verified_genuine_records"], 22)
        self.assertEqual(pre["verified_split_counts"], {"train": 18, "val": 2, "test": 2})
        self.assertEqual(pre["verified_supervised_tokens"], 7199)
        self.assertEqual(pre["verified_total_chatml_tokens"], 9445)
        self.assertFalse(pre["chat_readiness_gate_called"])
        self.assertFalse(pre["model_instantiated"])
        self.assertFalse(pre["forward_executed"])
        self.assertFalse(pre["cuda_accessed"])
        self.assertTrue(pre["data_only_readiness"]["data_pipeline_structure_passed"])
        self.assertFalse(pre["data_only_readiness"]["production_scale_targets_met"])
        self.assertFalse(pre["data_only_readiness"]["model_smoke_test_executed"])
        self.assertTrue(pre["checks"]["tokenizer_symmetry"]["passed"])
        self.assertTrue(pre["checks"]["loss_masking_dataset_window_check"]["passed"])
        self.assertFalse(pre["authorized_by_prem"])
        self.assertFalse(pre["optimizer_constructed"])
        self.assertFalse(pre["backward_executed"])
        self.assertFalse(pre["checkpoint_written"])

        es = truth["executive_summary"]
        self.assertEqual(es["dataset_status"], dash["dataset_status"])
        self.assertEqual(es["production_candidate_qualifying_records"], dash["current_approved_production"]["total_records"])
        self.assertEqual(
            es["production_candidate_supervised_assistant_tokens"],
            dash["current_approved_production"]["supervised_assistant_tokens"],
        )
        self.assertEqual(dash["splits"]["train"]["count"], pre["verified_split_counts"]["train"])
        self.assertEqual(dash["splits"]["val"]["count"], pre["verified_split_counts"]["val"])
        self.assertEqual(dash["splits"]["test"]["count"], pre["verified_split_counts"]["test"])

        # Historical Phase 2.4.8 preflight report preserved and clearly marked superseded
        self.assertTrue(os.path.isfile(HISTORICAL_PREFLIGHT))
        self.assertTrue(os.path.isfile(CURRENT_PREFLIGHT))
        with open(CURRENT_PREFLIGHT, "r", encoding="utf-8") as cf:
            saved_pre = json.load(cf)
        self.assertEqual(saved_pre["verified_genuine_records"], 22)
        self.assertEqual(saved_pre["verified_supervised_tokens"], 7199)
        hist = dash["historical_preflight_discrepancy"]["historical_report"]
        self.assertEqual(hist["reconciliation_status"], "HISTORICAL_STALE_SUPERSEDED")
        self.assertEqual(hist["reported_total_records"], 1100)
        self.assertTrue(dash["preflight_reconciliation"]["in_sync"])

    def test_03_scaled_deterministic_template_corpus_cannot_pass_production_readiness(self):
        gate = ChatReadinessGate(
            train_manifest=SCALED_TRAIN,
            val_manifest=SCALED_VAL,
            test_manifest=SCALED_TEST,
        )
        res = gate.run_all_checks()
        self.assertFalse(res["passed"])
        self.assertNotEqual(res["status"], STATUS_READY_FOR_PILOT)
        self.assertFalse(res["checks"]["provenance_and_licensing"]["passed"])
        self.assertFalse(res["checks"]["cross_split_leakage"]["passed"])
        self.assertEqual(res["checks"]["pilot_scale_evaluation"]["total_records"], 0)

        truth_gate = verify_production_manifest_group(SCALED_TRAIN, SCALED_VAL, SCALED_TEST, require_scale=True)
        self.assertFalse(truth_gate["passed"])
        self.assertEqual(truth_gate["dataset_status"], "DATASET_NOT_READY")
        self.assertGreater(truth_gate["audit"]["disallowed_production_records"], 0)

        # Even if someone passes legacy phase_2_4_t4_pilot.yaml to no-training preflight, config + data fail
        pre_legacy = run_no_training_preflight_audit(config_path="training/chat/phase_2_4_t4_pilot.yaml")
        self.assertEqual(pre_legacy["dataset_status"], "DATASET_NOT_READY")
        self.assertFalse(pre_legacy["eligible_for_production_training"])
        self.assertFalse(pre_legacy["checks"]["config_and_t4_vram"]["valid_config"])

    def test_04_rejects_synthetic_ai_missing_attr_bad_license_unapproved_dups_leakage(self):
        scenarios = {
            "synthetic": _make_genuine_record("s1", provenance_type="SYNTHETIC_DEV_FIXTURE"),
            "ai_generated": _make_genuine_record("a1", provenance_type="TEACHER_DISTILLATION_OFFLINE_QUALIFIED"),
            "missing_attribution": _make_genuine_record("m1", attribution=""),
            "disallowed_license": _make_genuine_record("l1", license_name="CC-BY-NC-SA-4.0", provenance_type="SOURCE_DERIVED_EDUCATIONAL_SUMMARY", source_url="https://example.org/item"),
            "pending_review": _make_genuine_record("p1", approval_status=APPROVAL_STATUS_PENDING),
            "rejected": _make_genuine_record("r1", approval_status=APPROVAL_STATUS_REJECTED),
        }

        for name, bad_rec in scenarios.items():
            with self.subTest(scenario=name), tempfile.TemporaryDirectory() as tmp:
                tr = os.path.join(tmp, "train.jsonl")
                va = os.path.join(tmp, "val.jsonl")
                te = os.path.join(tmp, "test.jsonl")
                _write_jsonl(tr, [bad_rec])
                _write_jsonl(va, [_make_genuine_record("v_ok", split="val", prompt="Unique val q?", answer="Unique val educational explanation answer.")])
                _write_jsonl(te, [_make_genuine_record("t_ok", split="test", prompt="Unique test q?", answer="Unique test educational explanation answer.")])

                gate = verify_production_manifest_group(tr, va, te, require_scale=False)
                self.assertFalse(gate["passed"], f"Scenario '{name}' unexpectedly passed verify_production_manifest_group!")
                rg = ChatReadinessGate(train_manifest=tr, val_manifest=va, test_manifest=te).run_all_checks()
                self.assertFalse(rg["passed"], f"Scenario '{name}' unexpectedly passed ChatReadinessGate!")

        # Duplicate / cross-split assistant reply leakage scenario
        with tempfile.TemporaryDirectory() as tmp:
            shared_reply = "Identical explanation leaked across train and blind test splits for verification."
            tr = os.path.join(tmp, "train.jsonl")
            va = os.path.join(tmp, "val.jsonl")
            te = os.path.join(tmp, "test.jsonl")
            _write_jsonl(tr, [_make_genuine_record("tr_dup", split="train", prompt="Train question A?", answer=shared_reply)])
            _write_jsonl(va, [_make_genuine_record("va_ok", split="val", prompt="Val question B?", answer="Distinct validation answer with clear reasoning.")])
            _write_jsonl(te, [_make_genuine_record("te_dup", split="test", prompt="Test question C?", answer=shared_reply)])

            gate = verify_production_manifest_group(tr, va, te, require_scale=False)
            self.assertFalse(gate["passed"])
            self.assertGreater(gate["audit"]["cross_split_leakage"]["total_leakage_events"], 0)
            rg = ChatReadinessGate(train_manifest=tr, val_manifest=va, test_manifest=te).run_all_checks()
            self.assertFalse(rg["checks"]["cross_split_leakage"]["passed"])

    def test_05_category_13_coverage_highlights_zero_count_and_underrepresented_categories(self):
        client = TestClient(app)
        dash = client.get("/api/dataset/progress").json()
        cat_dist = dash["current_approved_production"]["category_13_distribution"]
        self.assertEqual(set(cat_dist.keys()), set(SUPPORTED_CHAT_CATEGORIES.keys()))
        expected_zero = {"general_knowledge", "python", "javascript", "html_css", "web_development"}
        self.assertEqual(set(dash["current_approved_production"]["missing_or_zero_categories"]), expected_zero)
        for cat in expected_zero:
            self.assertEqual(cat_dist[cat], 0)

        plan = build_shortfall_plan()
        self.assertEqual(plan["records_shortfall"], 478)
        self.assertEqual(plan["supervised_tokens_shortfall"], 92801)
        zero_from_plan = {row["slug"] for row in plan["categories"] if row["priority"] == "ZERO_MISSING"}
        self.assertEqual(zero_from_plan, expected_zero)

    def test_06_supervised_token_counts_use_actual_tokenizer_masking(self):
        tok = SovereignTokenizer.load(DEFAULT_TOKENIZER_PATH)
        rec = _make_genuine_record(
            "tok_check",
            prompt="What is recursion in computer science?",
            answer="Recursion occurs when a function solves a problem by calling itself on smaller subproblems until reaching a base case.",
        )
        ids, mask = tok.encode_chat_with_loss_mask(rec["messages"])
        expected_total = len(ids)
        expected_sup = sum(1 for m in mask if m)
        self.assertGreater(expected_total, expected_sup)
        self.assertGreater(expected_sup, 0)

        with tempfile.TemporaryDirectory() as tmp:
            tr = os.path.join(tmp, "train.jsonl")
            va = os.path.join(tmp, "val.jsonl")
            te = os.path.join(tmp, "test.jsonl")
            _write_jsonl(tr, [rec])
            _write_jsonl(va, [_make_genuine_record("v1", split="val", prompt="Unique val q?", answer="Val educational answer.")])
            _write_jsonl(te, [_make_genuine_record("t1", split="test", prompt="Unique test q?", answer="Test educational answer.")])

            ids_v, mask_v = tok.encode_chat_with_loss_mask(_load_jsonl(va)[0]["messages"])
            ids_t, mask_t = tok.encode_chat_with_loss_mask(_load_jsonl(te)[0]["messages"])
            expected_all_sup = expected_sup + sum(1 for m in mask_v if m) + sum(1 for m in mask_t if m)

            gate = verify_production_manifest_group(tr, va, te, require_scale=False)
            self.assertEqual(gate["audit"]["token_stats"]["assistant_supervised_tokens"], expected_all_sup)

    def test_07_dashboard_api_read_only_rejects_writes_and_leaks_no_private_data(self):
        before_hashes = {p: _file_sha256(p) for p in (PROD_TRAIN, PROD_VAL, PROD_TEST, DEFAULT_REPORT_PATH, DEFAULT_PROGRESS_REPORT_PATH)}
        client = TestClient(app)

        res = client.get("/api/dataset/progress")
        self.assertEqual(res.status_code, 200)
        body_text = res.text
        data = res.json()
        self.assertTrue(data["read_only"])

        # Never leak raw source extracts or confidential strings
        self.assertNotIn("source_reference_extract", body_text)
        self.assertNotIn("OPENAI_API_KEY", body_text)
        self.assertNotIn("SECRET", body_text)

        # Reject mutating HTTP methods on dashboard endpoints
        for method in ("POST", "PUT", "PATCH", "DELETE"):
            bad_res = client.request(method, "/api/dataset/progress", json={"action": "approve_all"})
            self.assertEqual(bad_res.status_code, 405, f"{method} /api/dataset/progress should return 405")

        # Verify self-train remains disabled (403)
        self.assertEqual(client.post("/api/self-train", json={"iterations": 20}).status_code, 403)

        after_hashes = {p: _file_sha256(p) for p in before_hashes}
        self.assertEqual(before_hashes, after_hashes)

    def test_08_dashboard_api_fails_closed_on_missing_or_corrupt_manifests(self):
        client = TestClient(app)
        prev_override = getattr(app.state, "dataset_progress_base_dir", None)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                # 1. Missing manifests -> HTTP 503 (never fabricated zeros)
                app.state.dataset_progress_base_dir = tmp
                r_missing = client.get("/api/dataset/progress")
                self.assertEqual(r_missing.status_code, 503)
                self.assertEqual(r_missing.json()["detail"]["error"], "DATASET_PROGRESS_UNAVAILABLE")

                # 2. Corrupt JSONL line in prod_chat_train.jsonl -> HTTP 503
                mdir = os.path.join(tmp, "datasets", "manifests")
                tdir = os.path.join(tmp, "models", "chat")
                os.makedirs(mdir, exist_ok=True)
                os.makedirs(tdir, exist_ok=True)
                shutil.copy2(DEFAULT_TOKENIZER_PATH, os.path.join(tdir, "tokenizer.json"))
                shutil.copy2(PROD_VAL, os.path.join(mdir, "prod_chat_val.jsonl"))
                shutil.copy2(PROD_TEST, os.path.join(mdir, "prod_chat_test.jsonl"))
                with open(os.path.join(mdir, "prod_chat_train.jsonl"), "w", encoding="utf-8") as cf:
                    cf.write("{not valid json\n")

                r_corrupt = client.get("/api/dataset/progress")
                self.assertEqual(r_corrupt.status_code, 503)
                self.assertEqual(r_corrupt.json()["detail"]["error"], "DATASET_PROGRESS_UNAVAILABLE")

                # 3. Valid manifests + corrupt source_registry.json -> HTTP 503
                shutil.copy2(PROD_TRAIN, os.path.join(mdir, "prod_chat_train.jsonl"))
                sdir = os.path.join(tmp, "datasets", "sources")
                os.makedirs(sdir, exist_ok=True)
                with open(os.path.join(sdir, "source_registry.json"), "w", encoding="utf-8") as sf:
                    sf.write("{corrupt registry json")
                r_bad_reg = client.get("/api/dataset/progress")
                self.assertEqual(r_bad_reg.status_code, 503)
        finally:
            app.state.dataset_progress_base_dir = prev_override

    def test_09_acquisition_improvement_missing_categories_and_registry_integrity(self):
        # Missing categories selection covers the 5 zero-count categories
        missing_topics = select_acquisition_topics(missing_categories_only=True)
        selected_cats = {cat for _, cat, _ in missing_topics}
        self.assertTrue({"general_knowledge", "python", "javascript", "html_css", "web_development"}.issubset(selected_cats))

        # Repository source_registry.json passes SHA-256 and license integrity check.
        # Note: datasets/sources/raw_cache/ is gitignored in CI checkouts, so cached artifacts
        # are 20 when local cache is present and 0 on clean CI clones while registry stays valid.
        reg_check = verify_source_registry_integrity()
        self.assertTrue(reg_check["valid"], f"Repository source registry invalid: {reg_check['errors']}")
        self.assertEqual(reg_check["sources_checked"], 20)
        raw_cache_dir = os.path.join(PROJECT_ROOT, "datasets", "sources", "raw_cache")
        if os.path.isdir(raw_cache_dir) and len(os.listdir(raw_cache_dir)) > 0:
            self.assertEqual(reg_check["verified_cached_artifacts"], 20)
        else:
            self.assertEqual(reg_check["verified_cached_artifacts"], 0)

        # Staging local permitted source lands strictly as PENDING_REVIEW and catches SHA tampering
        with tempfile.TemporaryDirectory() as tmp:
            src_txt = os.path.join(tmp, "python_ref.txt")
            with open(src_txt, "w", encoding="utf-8") as f:
                f.write("Python lists support comprehensions to construct transformed lists cleanly.")
            reg_path = os.path.join(tmp, "source_registry.json")
            q_path = os.path.join(tmp, "pending.jsonl")
            res = register_local_permitted_source(
                file_path=src_txt,
                source_id="local_python_notes",
                source_url="https://docs.python.org/3/tutorial/datastructures.html",
                title="Python Data Structures",
                category="python",
                author_or_publisher="Python Software Foundation",
                license_name="PSF-2.0",
                license_url="https://docs.python.org/3/license.html",
                attribution="Python Software Foundation (PSF-2.0)",
                transformation_performed="Registered local tutorial extract as empty conversion work item.",
                suggested_question="Explain Python list comprehensions.",
                summary_excerpt="List comprehensions provide a concise way to create lists.",
                registry_path=reg_path,
                queue_path=q_path,
            )
            self.assertEqual(res["status"], "REGISTERED")
            staged = _load_jsonl(q_path)
            self.assertEqual(len(staged), 1)
            self.assertEqual(staged[0]["approval_status"], APPROVAL_STATUS_PENDING)
            self.assertEqual(staged[0]["messages"][1]["content"], "")

            audit_ok = verify_source_registry_integrity(registry_path=reg_path, base_dir=tmp)
            self.assertTrue(audit_ok["valid"])

            # Verify cached artifact SHA mismatch fails integrity verification
            with open(reg_path, "r", encoding="utf-8") as rf:
                reg_doc = json.load(rf)
            reg_doc["sources"]["local_python_notes"]["raw_cache_relpath"] = "python_ref.txt"
            with open(reg_path, "w", encoding="utf-8") as wf:
                json.dump(reg_doc, wf, indent=2)
            self.assertEqual(verify_source_registry_integrity(registry_path=reg_path, base_dir=tmp)["verified_cached_artifacts"], 1)

            with open(src_txt, "w", encoding="utf-8") as f:
                f.write("Tampered contents after checksum registration.")
            audit_tampered = verify_source_registry_integrity(registry_path=reg_path, base_dir=tmp)
            self.assertFalse(audit_tampered["valid"])

    def test_10_frontend_wires_live_dashboard_without_mocks_and_zero_checkpoints_written(self):
        app_jsx_path = os.path.join(PROJECT_ROOT, "frontend", "src", "App.jsx")
        with open(app_jsx_path, "r", encoding="utf-8") as f:
            src = f.read()

        self.assertIn("/api/dataset/progress", src)
        self.assertIn("Moon AI Dataset Progress & Truth Dashboard", src)
        self.assertIn("Verified Dataset Audit Unavailable", src)
        self.assertIn("HISTORICAL_STALE_SUPERSEDED", json.dumps(build_live_dataset_progress_payload()))
        self.assertFalse(AUTHORIZED_BY_PREM)

        # Ensure release checkpoint directory has no trained model weights
        release_ckpt_dir = os.path.join(PROJECT_ROOT, "models", "checkpoints", "chat_v0_1_release")
        if os.path.isdir(release_ckpt_dir):
            pts = [n for n in os.listdir(release_ckpt_dir) if n.endswith(".pt")]
            self.assertEqual(pts, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
