"""
Moon AI — Phase 2.8.1 Pure Read-Only Preflight Audit Verification Suite
Verifies that `run_no_training_preflight_audit()` / `--no-training-audit`:
  1. Never instantiates `model.GPT` or calls `GPT.forward`.
  2. Never calls `ChatReadinessGate.run_all_checks()`.
  3. Never constructs `AdamW`, `SGD`, or any optimizer, nor calls `backward()` or `torch.save()`.
  4. Never calls CUDA APIs (`torch.cuda.is_available`, `torch.cuda.device_count`).
  5. Preserves bit-for-bit SHA-256 hashes of all manifests, staging queues, source registry,
     historical preflight evidence, and existing audit reports (only writing explicit `--export` if given).
  6. Distinguishes data-only readiness, historical engineering smoke-test context,
     actual production dataset readiness (`22/500`, `7,199/100,000`), and owner authorization lock.
  7. Still verifies license, attribution, provenance, tokenizer symmetry, window loss-masking,
     cross-split leakage, historical reconciliation, and `AUTHORIZED_BY_PREM is False`.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.policy import ACTIVE_OWNERSHIP_POLICY, AUTHORIZED_BY_PREM
from scripts.preflight_pilot_training import run_no_training_preflight_audit, run_preflight


def _sha256_or_none(path: str):
    if not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class TestPhase281PureReadOnlyPreflight(unittest.TestCase):
    """Enforces pure data/config/tokenizer-only execution in --no-training-audit."""

    IMPORTANT_FILES = (
        os.path.join(PROJECT_ROOT, "datasets", "manifests", "prod_chat_train.jsonl"),
        os.path.join(PROJECT_ROOT, "datasets", "manifests", "prod_chat_val.jsonl"),
        os.path.join(PROJECT_ROOT, "datasets", "manifests", "prod_chat_test.jsonl"),
        os.path.join(PROJECT_ROOT, "datasets", "manifests", "chat_train.jsonl"),
        os.path.join(PROJECT_ROOT, "datasets", "manifests", "chat_val.jsonl"),
        os.path.join(PROJECT_ROOT, "datasets", "manifests", "chat_test.jsonl"),
        os.path.join(PROJECT_ROOT, "datasets", "staging", "pending_review_queue.jsonl"),
        os.path.join(PROJECT_ROOT, "datasets", "staging", "rejected_queue.jsonl"),
        os.path.join(PROJECT_ROOT, "datasets", "sources", "source_registry.json"),
        os.path.join(PROJECT_ROOT, "datasets", "sources", ".manifest_audit_cache.json"),
        os.path.join(PROJECT_ROOT, "data", "reports", "moon_preflight_audit.json"),
        os.path.join(PROJECT_ROOT, "data", "reports", "moon_chat_dataset_truth_audit.json"),
        os.path.join(PROJECT_ROOT, "data", "reports", "moon_chat_dataset_progress.json"),
        os.path.join(PROJECT_ROOT, "data", "reports", "moon_chat_preflight_readiness.json"),
        os.path.join(PROJECT_ROOT, "models", "chat", "tokenizer.json"),
        os.path.join(PROJECT_ROOT, "models", "registry.json"),
    )

    def test_01_no_gpt_forward_optimizer_backward_save_cuda_or_readiness_gate(self):
        with patch("model.GPT") as mock_gpt, \
             patch("model.GPT.forward") as mock_forward, \
             patch("training.chat.readiness_gate.ChatReadinessGate.run_all_checks") as mock_gate, \
             patch("torch.optim.AdamW") as mock_adamw, \
             patch("torch.optim.SGD") as mock_sgd, \
             patch("torch.Tensor.backward") as mock_backward, \
             patch("torch.save") as mock_save, \
             patch("torch.cuda.is_available") as mock_cuda_avail, \
             patch("torch.cuda.device_count") as mock_cuda_count:
            res = run_no_training_preflight_audit(export_path=None)

            mock_gpt.assert_not_called()
            mock_forward.assert_not_called()
            mock_gate.assert_not_called()
            mock_adamw.assert_not_called()
            mock_sgd.assert_not_called()
            mock_backward.assert_not_called()
            mock_save.assert_not_called()
            mock_cuda_avail.assert_not_called()
            mock_cuda_count.assert_not_called()

        self.assertEqual(res["audit_mode"], "PURE_DATA_ONLY_READINESS_AUDIT")
        self.assertTrue(res["no_training_executed"])
        self.assertFalse(res["model_instantiated"])
        self.assertFalse(res["forward_executed"])
        self.assertFalse(res["optimizer_constructed"])
        self.assertFalse(res["backward_executed"])
        self.assertFalse(res["checkpoint_written"])
        self.assertFalse(res["cuda_accessed"])
        self.assertFalse(res["chat_readiness_gate_called"])

    def test_02_hashes_unchanged_before_and_after_audit_with_explicit_export(self):
        before_hashes = {p: _sha256_or_none(p) for p in self.IMPORTANT_FILES}
        with tempfile.TemporaryDirectory() as tmp:
            export_file = os.path.join(tmp, "exported_readiness.json")
            res = run_no_training_preflight_audit(export_path=export_file)
            self.assertTrue(os.path.isfile(export_file))
            with open(export_file, "r", encoding="utf-8") as ef:
                exported = json.load(ef)
            self.assertEqual(exported["verified_genuine_records"], 22)
            self.assertEqual(exported["verified_supervised_tokens"], 7199)
            self.assertEqual(exported["status"], "DATASET_NOT_READY")
            self.assertEqual(res["status"], "DATASET_NOT_READY")

        after_hashes = {p: _sha256_or_none(p) for p in self.IMPORTANT_FILES}
        self.assertEqual(before_hashes, after_hashes)

    def test_03_report_schema_and_distinctions_match_saved_artifact(self):
        self.assertFalse(AUTHORIZED_BY_PREM)
        self.assertEqual(ACTIVE_OWNERSHIP_POLICY, "STRICT_SOVEREIGN_RANDOM_INIT_ONLY")

        report_path = os.path.join(PROJECT_ROOT, "data", "reports", "moon_chat_preflight_readiness.json")
        self.assertTrue(os.path.isfile(report_path))
        with open(report_path, "r", encoding="utf-8") as rf:
            saved = json.load(rf)

        self.assertEqual(saved["schema_version"], "phase_2_8_1_data_only_preflight_readiness_v2")
        self.assertEqual(saved["audit_mode"], "PURE_DATA_ONLY_READINESS_AUDIT")
        self.assertNotEqual(saved["status"], "ENGINEERING_SMOKE_TEST_ONLY")
        self.assertNotEqual(saved["dataset_status"], "ENGINEERING_SMOKE_TEST_ONLY")
        self.assertFalse(saved["model_instantiated"])
        self.assertFalse(saved["forward_executed"])
        self.assertFalse(saved["optimizer_constructed"])
        self.assertFalse(saved["backward_executed"])
        self.assertFalse(saved["checkpoint_written"])
        self.assertFalse(saved["cuda_accessed"])
        self.assertFalse(saved["chat_readiness_gate_called"])

        # Data-only vs historical smoke test vs production dataset readiness vs owner auth
        dor = saved["data_only_readiness"]
        self.assertEqual(dor["audit_scope"], "DATA_CONFIG_TOKENIZER_ONLY")
        self.assertFalse(dor["model_smoke_test_executed"])
        self.assertTrue(dor["data_pipeline_structure_passed"])
        self.assertFalse(dor["production_scale_targets_met"])
        self.assertEqual(dor["dataset_status"], "DATASET_NOT_READY")
        self.assertEqual(dor["targets"]["min_total_records"], 500)
        self.assertEqual(dor["targets"]["min_train_records"], 400)
        self.assertEqual(dor["targets"]["min_val_records"], 50)
        self.assertEqual(dor["targets"]["min_test_records"], 50)
        self.assertEqual(dor["targets"]["min_supervised_tokens"], 100000)

        hsm = saved["historical_engineering_smoke_test_context"]
        self.assertFalse(hsm["executed_in_no_training_audit"])

        pdr = saved["production_dataset_readiness"]
        self.assertEqual(pdr["status"], "DATASET_NOT_READY")
        self.assertFalse(pdr["eligible_for_production_dataset_gate"])
        self.assertEqual(pdr["verified_genuine_records"], 22)
        self.assertEqual(pdr["verified_split_counts"], {"train": 18, "val": 2, "test": 2})
        self.assertEqual(pdr["verified_supervised_tokens"], 7199)
        self.assertEqual(pdr["verified_total_chatml_tokens"], 9445)

        auth = saved["owner_authorization"]
        self.assertEqual(auth["active_ownership_policy"], "STRICT_SOVEREIGN_RANDOM_INIT_ONLY")
        self.assertFalse(auth["authorized_by_prem"])
        self.assertEqual(auth["training_status"], "TRAINING_LOCKED")
        self.assertFalse(auth["eligible_for_production_training"])

        checks = saved["checks"]
        self.assertTrue(checks["config_and_t4_vram"]["valid_config"])
        self.assertTrue(checks["architecture_metadata_consistency"]["passed"])
        self.assertTrue(checks["license_and_attribution_compliance"]["passed"])
        self.assertEqual(checks["license_and_attribution_compliance"]["records_checked"], 22)
        self.assertTrue(checks["tokenizer_symmetry"]["passed"])
        self.assertEqual(checks["tokenizer_symmetry"]["vocab_size"], 512)
        self.assertTrue(checks["tokenizer_symmetry"]["roundtrip_verified"])
        self.assertTrue(checks["loss_masking_dataset_window_check"]["passed"])
        self.assertGreater(checks["loss_masking_dataset_window_check"]["train_windows_count"], 0)
        self.assertGreater(checks["loss_masking_dataset_window_check"]["val_windows_count"], 0)
        self.assertEqual(checks["loss_masking_dataset_window_check"]["invalid_windows"], 0)
        self.assertTrue(checks["cross_split_leakage"]["passed"])
        self.assertEqual(checks["cross_split_leakage"]["total_leakage_events"], 0)
        self.assertFalse(checks["production_dataset_truth"]["passed"])

        hist = saved["historical_preflight_reconciliation"]
        self.assertEqual(hist["reconciliation_status"], "HISTORICAL_STALE_SUPERSEDED")
        self.assertEqual(hist["reported_total_records"], 1100)

    def test_04_cli_no_training_audit_and_training_path_fail_closed(self):
        # Training path must still fail closed when AUTHORIZED_BY_PREM is False
        with self.assertRaises(PermissionError):
            run_preflight()

        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "cli_preflight_readiness.json")
            proc = subprocess.run(
                [
                    sys.executable,
                    os.path.join(PROJECT_ROOT, "scripts", "preflight_pilot_training.py"),
                    "--no-training-audit",
                    "--export",
                    out_path,
                ],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 0, f"CLI failed: {proc.stderr}\n{proc.stdout}")
            self.assertIn("audit_mode=PURE_DATA_ONLY_READINESS_AUDIT", proc.stdout)
            self.assertIn("dataset_status=DATASET_NOT_READY", proc.stdout)
            with open(out_path, "r", encoding="utf-8") as cf:
                doc = json.load(cf)
            self.assertFalse(doc["model_instantiated"])
            self.assertFalse(doc["forward_executed"])
            self.assertFalse(doc["chat_readiness_gate_called"])
            self.assertEqual(doc["verified_genuine_records"], 22)

    def test_05_data_only_audit_fails_on_legacy_template_config(self):
        with patch("model.GPT") as mock_gpt, \
             patch("model.GPT.forward") as mock_forward, \
             patch("torch.optim.AdamW") as mock_adamw, \
             patch("torch.Tensor.backward") as mock_backward, \
             patch("torch.save") as mock_save:
            legacy_res = run_no_training_preflight_audit(config_path="training/chat/phase_2_4_t4_pilot.yaml")
            mock_gpt.assert_not_called()
            mock_forward.assert_not_called()
            mock_adamw.assert_not_called()
            mock_backward.assert_not_called()
            mock_save.assert_not_called()

        self.assertEqual(legacy_res["dataset_status"], "DATASET_NOT_READY")
        self.assertFalse(legacy_res["data_only_readiness"]["data_pipeline_structure_passed"])
        self.assertFalse(legacy_res["data_only_readiness"]["production_scale_targets_met"])
        self.assertGreater(legacy_res["disallowed_production_records"], 0)
        self.assertFalse(legacy_res["checks"]["cross_split_leakage"]["passed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
