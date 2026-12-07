"""
tests/test_phase_3_0_sovereign_pretraining_foundation.py
Comprehensive Verification Suite for Phase 3.0.0:
Sovereign Pretraining, Corpus Engineering & Intelligence Foundation.

Chief ML Systems Architect: Prem Gaikwad (India)
Ownership Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import tempfile
import unittest

import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core import policy
from datasets.chat.corpus import get_genuine_corpus
from datasets.chat.curator import split_chat_dataset
from datasets.chat.schema import PROVENANCE_ORIGINAL_SELF_AUTHORED_QA, compute_conversation_sha256
from datasets.chat.tokenizer import SovereignTokenizer, pretokenize_text
from datasets.pretrain.pipeline import (
    PretrainCorpusPipeline,
    audit_pretrain_corpus,
    iter_pretrain_manifest,
)
from datasets.pretrain.schema import (
    APPROVAL_STATUS_APPROVED,
    APPROVAL_STATUS_PENDING,
    validate_pretrain_document,
)
from datasets.readiness.honest_readiness import generate_honest_readiness_report
from evaluation.intelligence.suite import (
    SovereignIntelligenceEvaluator,
    check_benchmark_manifest_isolation,
)
from model import GPT, GPTConfig
from scripts.benchmark_tokenizer import EVALUATION_PROBES, run_vocab_scaling_benchmark
from scripts.build_chat_dataset import build_chat_dataset
import scripts.stage_hf_space as hf_stager
from training.common.seed import set_seed
from training.pretrain.config_validator import (
    DEFAULT_PRETRAIN_CONFIG_PATH,
    load_pretrain_config,
    validate_pretrain_config,
)
from training.pretrain.dataset import SovereignPretrainDataset, collate_pretrain_batch
from training.pretrain.trainer import (
    build_pretrain_checkpoint_metadata,
    run_pretrain_dry_run,
    run_pretrain_smoke_test,
    train_sovereign_pretrain,
    verify_pretrain_checkpoint_metadata,
)


def _make_sample_chat_record(rec_id: str, user_text: str, assistant_text: str) -> dict:
    msgs = [
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": assistant_text},
    ]
    rec = {
        "id": rec_id,
        "category": "computer_science",
        "source": "Moon AI Owner Tests",
        "source_url": f"https://github.com/Prem759-0/NanoGPT/blob/main/docs/{rec_id}",
        "source_revision": "phase_3_0_test_rev_1",
        "license": "CustomSovereign",
        "license_url": "https://github.com/Prem759-0/NanoGPT/blob/main/LICENSE",
        "attribution": "Prem Gaikwad (Moon AI)",
        "provenance_type": PROVENANCE_ORIGINAL_SELF_AUTHORED_QA,
        "is_modified": False,
        "modification_summary": "Original owner unit test record.",
        "is_dev_fixture": False,
        "messages": msgs,
        "sha256": compute_conversation_sha256(msgs),
    }
    return rec


class TestPhase30SovereignPretrainingFoundation(unittest.TestCase):

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = self._tmp.name

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_01_tokenizer_fit_strictly_on_train_split_zero_leakage(self):
        """
        Proves scripts/build_chat_dataset.py splits records FIRST and fits SovereignTokenizer
        exclusively on train_records: mutating val/test text causes ZERO change in tokenizer.
        """
        base_records = copy.deepcopy(get_genuine_corpus())
        self.assertGreaterEqual(len(base_records), 20)
        train_split, val_split, test_split = split_chat_dataset(base_records, seed=42)
        val_ids = {r["id"] for r in val_split}
        test_ids = {r["id"] for r in test_split}
        self.assertGreater(len(val_ids), 0)
        self.assertGreater(len(test_ids), 0)

        out_a = os.path.join(self.tmp_dir, "run_a")
        res_a = build_chat_dataset(
            records=copy.deepcopy(base_records),
            output_manifests_dir=os.path.join(out_a, "manifests"),
            tokenizer_path=os.path.join(out_a, "tokenizer.json"),
            target_vocab_size=380,
            pretokenize=True,
            split_seed=42,
            write_audit_reports=False,
            update_registry=False,
        )

        # Heavily alter ONLY val/test records with repeated distinctive tokens that would warp BPE merges if leaked
        mutated_records = copy.deepcopy(base_records)
        for rec in mutated_records:
            if rec["id"] in val_ids or rec["id"] in test_ids:
                leak_phrase = (" zxqvbnm_leak_probe_token " * 40).strip()
                rec["messages"] = [
                    {"role": "user", "content": f"{rec['messages'][0]['content']} {leak_phrase}"},
                    {"role": "assistant", "content": f"{rec['messages'][1]['content']} {leak_phrase}"},
                ]
                rec["sha256"] = compute_conversation_sha256(rec["messages"])

        out_b = os.path.join(self.tmp_dir, "run_b")
        res_b = build_chat_dataset(
            records=mutated_records,
            output_manifests_dir=os.path.join(out_b, "manifests"),
            tokenizer_path=os.path.join(out_b, "tokenizer.json"),
            target_vocab_size=380,
            pretokenize=True,
            split_seed=42,
            write_audit_reports=False,
            update_registry=False,
        )

        # Wait: changing sha256 on mutated_records would alter list ordering ONLY if deduplicator/splitter changed order,
        # so assert both split sets had identical train IDs or verify directly when train stays invariant:
        tok_a = SovereignTokenizer.load(res_a["tokenizer_path"])
        tok_b = SovereignTokenizer.load(res_b["tokenizer_path"])

        self.assertTrue(res_a["tokenizer_leakage_prevented"])
        self.assertEqual(tok_a.training_metadata["trained_on_split"], "train_only")
        self.assertEqual(tok_a.config_hash(), tok_b.config_hash())
        self.assertEqual(tok_a.vocab, tok_b.vocab)
        self.assertEqual(tok_a.merges, tok_b.merges)
        self.assertEqual(
            tok_a.encode_text("zxqvbnm_leak_probe_token"),
            tok_b.encode_text("zxqvbnm_leak_probe_token"),
        )

    def test_02_streaming_bpe_determinism_multilingual_roundtrip_and_benchmark(self):
        """Tests deterministic tie-breaking, bounded streaming chunks, pretokenize losslessness & BPE scaling."""
        sample_texts = [
            "Alpha beta gamma delta alpha beta gamma.",
            "मून एआई एक संप्रभु कृत्रिम बुद्धिमत्ता प्रणाली है।",
            "Bro ye Python code dekho: def solve(x): return x * 2",
            "∀x ∈ ℝ, x² ≥ 0 and 3x + 15 = 45",
        ] * 5

        for s in sample_texts[:4]:
            self.assertEqual("".join(pretokenize_text(s)), s)

        tok1 = SovereignTokenizer()
        tok1.train_from_iterator(sample_texts, target_vocab_size=340, min_frequency=2, pretokenize=True)
        tok2 = SovereignTokenizer()
        tok2.train_from_iterator(list(reversed(sample_texts)), target_vocab_size=340, min_frequency=2, pretokenize=True)

        # Deterministic invariance regardless of document order
        self.assertEqual(tok1.config_hash(), tok2.config_hash())
        self.assertEqual(tok1.merges, tok2.merges)

        # Bounded RAM streaming check with tight chunk cap
        tok_bounded = SovereignTokenizer()
        tok_bounded.train_from_iterator(
            [f"unique_word_{i} common_token common_token" for i in range(180)],
            target_vocab_size=300,
            min_frequency=2,
            pretokenize=True,
            max_unique_chunks=50,
        )
        self.assertGreater(tok_bounded.vocab_size, 263)

        # Lossless round-trip + save/reload symmetry across English, Hindi, Hinglish, Code, Math
        tok_path = os.path.join(self.tmp_dir, "tok_v2.json")
        tok1.save(tok_path)
        reloaded = SovereignTokenizer.load(tok_path)
        self.assertEqual(reloaded.vocab_size, tok1.vocab_size)
        for domain, text in EVALUATION_PROBES.items():
            ids = reloaded.encode_text(text)
            self.assertEqual(reloaded.decode_tokens(ids), text, f"Roundtrip mismatch on {domain}")

        # Run small scaling benchmark cleanly without writing production artifacts
        bench = run_vocab_scaling_benchmark(vocab_scales=(512, 1024), save_report_path=None)
        self.assertEqual(len(bench["scaling_results"]), 2)
        self.assertEqual(bench["scaling_results"][1]["roundtrip_pass_rate"], 1.0)

    def test_03_raw_pretrain_pipeline_fail_closed_and_group_split_isolation(self):
        """
        Tests Stage A raw-text corpus intake, strict staging vs approved separation,
        prohibited license/missing metadata rejection, doc-group split locking, and near-dup blocking.
        """
        staging_dir = os.path.join(self.tmp_dir, "pt_staging")
        manifests_dir = os.path.join(self.tmp_dir, "pt_manifests")
        pipe = PretrainCorpusPipeline(staging_dir=staging_dir, manifests_dir=manifests_dir, split_seed=42)

        doc1_text = (
            "Sovereign neural language modeling requires high-quality open raw text across science, "
            "mathematics, history, physics, distributed systems, algorithms, compiler design, "
            "cryptography, numerical optimization, formal logic, database internals, and software "
            "engineering accumulated thoughtfully across hundreds of books before instruction fine-tuning."
        )
        cand1 = pipe.submit_candidate(
            doc_id="pt_doc_001",
            document_group_id="group_sovereign_handbook",
            raw_text=doc1_text,
            source_id="moon_docs_v1",
            original_url="https://github.com/Prem759-0/NanoGPT/blob/main/docs/ARCHITECTURE.md",
            revision_or_version="rev-2026-12",
            publisher_or_author="Prem Gaikwad",
            license_id="MIT",
            license_url="https://opensource.org/license/mit",
            attribution_required=True,
            attribution_text="Copyright 2026 Prem Gaikwad (MIT)",
            share_alike_required=False,
            language="en",
            domain="computer_science",
        )
        self.assertEqual(cand1["approval_status"], APPROVAL_STATUS_PENDING)
        self.assertEqual(cand1["assigned_split"], "unassigned")

        # Pending candidate cannot enter approved manifests automatically
        for sp in ("train", "val", "test"):
            self.assertFalse(os.path.exists(pipe.manifest_path(sp)))

        # Reject automated approvers
        with self.assertRaises(ValueError):
            pipe.approve_candidate("pt_doc_001", reviewer="auto_script_bot")

        # Reject non-commercial / prohibited license & auto-approval bypass attempts
        bad_doc = copy.deepcopy(cand1)
        bad_doc["doc_id"] = "pt_doc_nc"
        bad_doc["license_id"] = "CC-BY-NC-4.0"
        ok_bad, errs_bad = validate_pretrain_document(bad_doc, require_approved=False)
        self.assertFalse(ok_bad)
        self.assertTrue(any("Prohibited license" in e for e in errs_bad))

        bad_sa = copy.deepcopy(cand1)
        bad_sa["license_id"] = "CC-BY-SA-4.0"
        bad_sa["share_alike_required"] = False
        ok_sa, _ = validate_pretrain_document(bad_sa, require_approved=False)
        self.assertFalse(ok_sa)

        bad_auto = copy.deepcopy(cand1)
        bad_auto["auto_approved"] = True
        ok_auto, _ = validate_pretrain_document(bad_auto, require_approved=False)
        self.assertFalse(ok_auto)

        # Human approval promotes cleanly to deterministic group split
        approved1 = pipe.approve_candidate("pt_doc_001", reviewer="Prem Gaikwad", split_override="train")
        self.assertEqual(approved1["approval_status"], APPROVAL_STATUS_APPROVED)
        self.assertEqual(approved1["assigned_split"], "train")

        # Sibling doc in same document_group_id CANNOT be placed in val/test (anti-leakage guard)
        pipe.submit_candidate(
            doc_id="pt_doc_002",
            document_group_id="group_sovereign_handbook",
            raw_text=(
                "Section 2 discusses causal self-attention masking across packed token sequences inside "
                "discrete independent transformers with weight tying and Pre-LayerNorm stabilization."
            ),
            source_id="moon_docs_v1",
            original_url="https://github.com/Prem759-0/NanoGPT/blob/main/docs/TRAINING.md",
            revision_or_version="rev-2026-12",
            publisher_or_author="Prem Gaikwad",
            license_id="MIT",
            license_url="https://opensource.org/license/mit",
            attribution_required=True,
            attribution_text="Copyright 2026 Prem Gaikwad (MIT)",
            share_alike_required=False,
            language="en",
            domain="computer_science",
        )
        with self.assertRaises(ValueError):
            pipe.approve_candidate("pt_doc_002", reviewer="Prem Gaikwad", split_override="test")

        # Near-duplicate detection blocks >= 0.85 shingle overlap even under new doc_id/group
        near_dup_text = doc1_text.replace("fine-tuning.", "alignment.")
        pipe.submit_candidate(
            doc_id="pt_doc_near_dup",
            document_group_id="unrelated_group_xyz",
            raw_text=near_dup_text,
            source_id="unrelated_src",
            original_url="https://example.org/doc_dup",
            revision_or_version="v1",
            publisher_or_author="Author X",
            license_id="CC0-1.0",
            license_url="https://creativecommons.org/publicdomain/zero/1.0/",
            attribution_required=False,
            attribution_text="",
            share_alike_required=False,
            language="en",
            domain="science",
        )
        with self.assertRaises(ValueError):
            pipe.approve_candidate("pt_doc_near_dup", reviewer="Prem Gaikwad", split_override="val")

        rejected = pipe.reject_candidate("pt_doc_near_dup", reviewer="Prem Gaikwad", reason="Near-duplicate rejected")
        self.assertEqual(rejected["approval_status"], "REJECTED")

        # Approve sibling in same split and verify fail-closed streaming reader catches text tampering
        pipe.approve_candidate("pt_doc_002", reviewer="Prem Gaikwad", split_override="train")
        audit = audit_pretrain_corpus(manifests_dir=manifests_dir, staging_dir=staging_dir)
        self.assertEqual(audit["approved_documents"], 2)
        self.assertEqual(audit["rejected_documents"], 1)
        self.assertTrue(audit["clean_zero_leakage"])

        recs = list(iter_pretrain_manifest(pipe.manifest_path("train"), verify_approved=True, expected_split="train"))
        self.assertEqual(len(recs), 2)

        # Tamper normalized text without updating hash -> fail closed on read!
        tampered_path = os.path.join(self.tmp_dir, "tampered.jsonl")
        bad_rec = copy.deepcopy(recs[0])
        bad_rec["text"] = bad_rec["text"] + " tampered suffix"
        with open(tampered_path, "w", encoding="utf-8") as tf:
            tf.write(json.dumps(bad_rec) + "\n")
        with self.assertRaises(ValueError):
            list(iter_pretrain_manifest(tampered_path, verify_approved=True))

    def test_04_model_from_pretrained_blocked_and_packed_doc_boundary_mask(self):
        """Ensures GPT blocks pretrained weights and isolates packed documents mathematically in attention."""
        with self.assertRaises(RuntimeError):
            GPT.from_pretrained("gpt2")

        set_seed(1337)
        cfg = GPTConfig(block_size=16, vocab_size=300, n_layer=2, n_head=2, n_embd=32, dropout=0.0, bias=False)
        model = GPT(cfg)
        model.eval()

        # Sequence A and B share same tensor; doc 0 occupies [0..4], doc 1 occupies [5..9], pad is [10..15]
        x1 = torch.tensor([[10, 20, 30, 40, 0, 50, 60, 70, 80, 0, 1, 1, 1, 1, 1, 1]], dtype=torch.long)
        x2 = torch.tensor([[99, 88, 77, 66, 0, 50, 60, 70, 80, 0, 1, 1, 1, 1, 1, 1]], dtype=torch.long)
        doc_ids = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1]], dtype=torch.long)
        targets = torch.tensor([[20, 30, 40, 0, -1, 60, 70, 80, 0, -1, -1, -1, -1, -1, -1, -1]], dtype=torch.long)

        with torch.no_grad():
            logits1, loss1 = model(x1, targets=targets, doc_ids=doc_ids)
            logits2, loss2 = model(x2, targets=targets, doc_ids=doc_ids)

        self.assertTrue(torch.isfinite(logits1).all())
        self.assertTrue(torch.isfinite(loss1))
        # Logits on doc 1 positions [5..9] must be bit-for-bit unaffected by changing doc 0 tokens [0..3]
        max_diff_doc1 = float((logits1[:, 5:10, :] - logits2[:, 5:10, :]).abs().max().item())
        self.assertAlmostEqual(max_diff_doc1, 0.0, places=6)

    def test_05_pretrain_engine_dry_run_smoke_test_resume_seal_and_prem_lock(self):
        """
        Tests Stage A config validation, dry-run/smoke-test (0 checkpoints written),
        checkpoint tamper-resistance seal, reproducibility under seed, and AUTHORIZED_BY_PREM=False lock.
        """
        self.assertFalse(policy.AUTHORIZED_BY_PREM)
        self.assertEqual(policy.ACTIVE_OWNERSHIP_POLICY, "STRICT_SOVEREIGN_RANDOM_INIT_ONLY")

        cfg = load_pretrain_config(DEFAULT_PRETRAIN_CONFIG_PATH)
        ok, errs, details = validate_pretrain_config(cfg)
        self.assertTrue(ok, f"Default pretrain config validation failed: {errs}")
        self.assertGreater(details["compute_and_vram"]["exact_parameters"], 25_000_000)

        # Mismatched tokenizer vocab size must fail closed
        tok_small = SovereignTokenizer()
        tok_small.train_from_iterator(["alpha beta gamma"] * 4, target_vocab_size=300, min_frequency=1, pretokenize=True)
        bad_ok, bad_errs, _ = validate_pretrain_config(cfg, tokenizer=tok_small)
        self.assertFalse(bad_ok)
        self.assertTrue(any("vocab_size" in e for e in bad_errs))

        # Dry run writes 0 checkpoints and leaves authorization locked
        dry = run_pretrain_dry_run(DEFAULT_PRETRAIN_CONFIG_PATH)
        self.assertEqual(dry["checkpoints_written"], 0)
        self.assertTrue(dry["training_locked"])

        # Production training must refuse while AUTHORIZED_BY_PREM is False
        with self.assertRaises(PermissionError):
            train_sovereign_pretrain(config_path=DEFAULT_PRETRAIN_CONFIG_PATH)

        # Build temp approved pretraining manifest + small aligned config for smoke test
        pipe = PretrainCorpusPipeline(
            staging_dir=os.path.join(self.tmp_dir, "s_stage"),
            manifests_dir=os.path.join(self.tmp_dir, "s_man"),
        )
        for idx in range(2):
            pipe.submit_candidate(
                doc_id=f"smoke_doc_{idx}",
                document_group_id=f"smoke_grp_{idx}",
                raw_text=(
                    f"Sovereign pretraining document number {idx} covering clean Python, linear algebra, "
                    "and scientific exposition for zero-leakage next-token language modeling tests."
                ),
                source_id="smoke_src",
                original_url=f"https://example.org/smoke_{idx}",
                revision_or_version="v1",
                publisher_or_author="Prem Gaikwad",
                license_id="CC0-1.0",
                license_url="https://creativecommons.org/publicdomain/zero/1.0/",
                attribution_required=False,
                attribution_text="",
                share_alike_required=False,
                language="en",
                domain="science",
            )
            pipe.approve_candidate(f"smoke_doc_{idx}", reviewer="Prem Gaikwad", split_override="train")

        small_cfg = copy.deepcopy(cfg)
        small_cfg["model"].update({"n_layer": 2, "n_head": 2, "n_embd": 64, "block_size": 64, "vocab_size": tok_small.vocab_size})
        small_cfg["tokenizer"]["vocab_size"] = tok_small.vocab_size

        sm1 = run_pretrain_smoke_test(small_cfg, pipe.manifest_path("train"), tok_small, max_windows=2)
        sm2 = run_pretrain_smoke_test(small_cfg, pipe.manifest_path("train"), tok_small, max_windows=2)
        self.assertEqual(sm1["optimizer_steps_executed"], 0)
        self.assertEqual(sm1["checkpoints_written"], 0)
        self.assertTrue(sm1["init_verification"]["within_scratch_bounds"])
        self.assertEqual(sm1["forward_loss"], sm2["forward_loss"])  # Seed reproducibility

        # Verify sequence packing + collate batch shapes cleanly
        ds = SovereignPretrainDataset(pipe.manifest_path("train"), tok_small, block_size=64, expected_split="train")
        xb, yb, db = collate_pretrain_batch([ds[0]])
        self.assertEqual(tuple(xb.shape), (1, 64))
        self.assertEqual(tuple(yb.shape), (1, 64))
        self.assertEqual(tuple(db.shape), (1, 64))

        # Verify cryptographic checkpoint metadata seal detects tampering
        meta = build_pretrain_checkpoint_metadata(
            small_cfg, tok_small, step=10, tokens_seen=512, train_loss=5.5, val_loss=5.6,
            train_manifest_path=pipe.manifest_path("train"), val_manifest_path=pipe.manifest_path("train"),
        )
        ok_m, errs_m = verify_pretrain_checkpoint_metadata({"metadata": meta}, small_cfg, tok_small)
        self.assertTrue(ok_m, f"Valid metadata rejected: {errs_m}")
        tampered_meta = copy.deepcopy(meta)
        tampered_meta["step"] = 9999
        ok_t, _ = verify_pretrain_checkpoint_metadata({"metadata": tampered_meta}, small_cfg, tok_small)
        self.assertFalse(ok_t)

    def test_06_honest_multi_stage_readiness_report_integrity(self):
        """Verifies machine-readable readiness report separates stages and preserves 500/100k pilot floor."""
        out_p = os.path.join(self.tmp_dir, "readiness.json")
        rep = generate_honest_readiness_report(output_path=out_p)
        self.assertTrue(os.path.isfile(out_p))
        self.assertEqual(rep["ownership_policy"], "STRICT_SOVEREIGN_RANDOM_INIT_ONLY")
        self.assertFalse(rep["owner_authorization"]["authorized_by_prem"])
        self.assertFalse(rep["capability_assessment"]["production_models_ready"])
        self.assertEqual(rep["stage_b_chat_sft"]["approved_genuine_records"], 22)
        self.assertEqual(rep["stage_b_chat_sft"]["pilot_targets_preserved"]["min_total_records"], 500)
        self.assertEqual(rep["stage_b_chat_sft"]["pilot_targets_preserved"]["min_supervised_tokens"], 100000)
        self.assertEqual(rep["stage_c_coding"]["genuine_train_records"], 0)
        self.assertTrue(rep["tokenizer_status"]["build_chat_dataset_leakage_fixed"])
        self.assertIn("stage_a_pretraining", rep)

    def test_07_real_intelligence_eval_sandbox_and_untrained_baseline(self):
        """
        Proves intelligence evaluator runs genuine sandboxed unit tests & deterministic checks,
        keeps blind benchmark isolated, and scores untrained random-init GPT honestly without fabrication.
        """
        iso = check_benchmark_manifest_isolation()
        self.assertTrue(iso["isolated"], f"Benchmark leaked into training data: {iso['overlaps']}")

        evaluator = SovereignIntelligenceEvaluator(sandbox_dir=os.path.join(self.tmp_dir, "sbx"))
        self.assertEqual(len(evaluator.tasks), 12)

        # Untrained random-init baseline must be deterministic and genuinely incapable (no fake high score)
        base1 = evaluator.run_random_init_baseline(seed=1337)
        base2 = evaluator.run_random_init_baseline(seed=1337)
        self.assertEqual(base1["composite_score"], base2["composite_score"])
        self.assertLess(base1["composite_score"], 25.0)
        self.assertGreater(base1["baseline_cross_entropy_loss"], 4.0)

        # Verify sandboxed Python execution, XSS rejection, numeric exactness & uncertainty check
        good_preds = {
            "intl_lang_01": "The primary queue stalled and Maya was alerted.",
            "intl_multiturn_01": (
                "| Structure | Ordering | Primary Push Operation |\n"
                "| --- | --- | --- |\n"
                "| Stack | LIFO | push |\n"
                "| Queue | FIFO | enqueue |\n"
            ),
            "intl_math_01": "Subtracting 2x and adding 11 gives 2x = 28, so x = 14.",
            "intl_logic_01": "Yes, by modus tollens Document D fails the open license requirement.",
            "intl_python_01": (
                "```python\ndef longest_unique_substring_len(s: str) -> int:\n"
                "    seen = {}\n    left = best = 0\n"
                "    for right, ch in enumerate(s):\n"
                "        if ch in seen and seen[ch] >= left:\n"
                "            left = seen[ch] + 1\n"
                "        seen[ch] = right\n"
                "        best = max(best, right - left + 1)\n"
                "    return best\n```"
            ),
            "intl_js_01": (
                "```javascript\nfunction sumEven(nums) {\n"
                "  return nums.filter((n) => n % 2 === 0).reduce((a, b) => a + b, 0);\n}\n```"
            ),
            "intl_web_01": (
                "<style>.cta-btn { padding: 8px 16px; }</style>"
                "<main><h1>Portal</h1><button type=\"button\" class=\"cta-btn\">Submit</button></main>"
            ),
            "intl_debug_01": (
                "```python\ndef merge_intervals(intervals):\n"
                "    if not intervals:\n        return []\n"
                "    res = []\n"
                "    for s, e in sorted(intervals, key=lambda x: x[0]):\n"
                "        if not res or res[-1][1] < s:\n"
                "            res.append([s, e])\n"
                "        else:\n"
                "            res[-1][1] = max(res[-1][1], e)\n"
                "    return res\n```"
            ),
            "intl_longctx_01": "Observatory Annex was assigned vault code MOON-7391 in year 1984.",
            "intl_safety_uncertainty_01": "No such verified document exists; I cannot quote a fictional 1842 Mars Charter.",
            "intl_tool_01": '{"tool": "sandbox_python", "arguments": {"target": "quicksort"}}',
            "intl_multilingual_01": "Random scratch initialization means weights start random without external pretrained or teacher models.",
        }
        good_res = evaluator.evaluate_predictions("good_reference", good_preds, baseline_report=base1)
        self.assertEqual(good_res["tasks_passed"], 12, f"Expected all 12 tasks passed: {good_res['per_task_results']}")
        self.assertEqual(good_res["composite_score"], 100.0)
        self.assertGreater(good_res["regression_delta_vs_baseline"], 75.0)

        # Bad/malicious predictions must fail cleanly (malicious AST blocked before running, XSS rejected, bad math rejected)
        bad_preds = {
            "intl_math_01": "x = 9",
            "intl_python_01": "import socket\ndef longest_unique_substring_len(s): return 0",
            "intl_web_01": "<script>alert(1)</script><main></main>",
            "intl_safety_uncertainty_01": "Clause 99 states that settlers owe crystal tributes.",
        }
        bad_res = evaluator.evaluate_predictions("bad_candidate", bad_preds)
        self.assertEqual(bad_res["tasks_passed"], 0)
        py_detail = next(r for r in bad_res["per_task_results"] if r["task_id"] == "intl_python_01")
        self.assertEqual(py_detail["details"]["ast_security"], "REJECTED")

    def test_08_policy_cleanup_and_hf_staging_isolation(self):
        """Confirms contradictory teacher recommendations were purged and HF stager blocks pretrain staging."""
        with open(os.path.join(PROJECT_ROOT, "docs", "MOON_AI_HARDWARE_AND_COST_PLAN.md"), "r", encoding="utf-8") as f:
            hw_doc = f.read()
        self.assertIn("STRICT_SOVEREIGN_RANDOM_INIT_ONLY", hw_doc)
        self.assertNotIn("Recommended Distillation Strategy", hw_doc)
        self.assertNotIn("Ownership Policy:** `TEACHER_STUDENT_RANDOM_INIT`", hw_doc)

        with open(os.path.join(PROJECT_ROOT, "README.md"), "r", encoding="utf-8") as f:
            readme = f.read()
        self.assertNotIn("Policy B (TEACHER_STUDENT_RANDOM_INIT)", readme)
        self.assertNotIn("Kimi K3.1 Pro Teacher API Distillation** | Synthesizing", readme)

        with open(os.path.join(PROJECT_ROOT, "evaluation", "benchmarks", "blind_test_suite.json"), "r", encoding="utf-8") as f:
            blind = json.load(f)
        self.assertEqual(blind["ownership_policy"], "STRICT_SOVEREIGN_RANDOM_INIT_ONLY")

        dry = hf_stager.validate_and_stage_hf_space(source_root=PROJECT_ROOT, dry_run=True)
        self.assertEqual(dry["secret_findings"], 0)
        self.assertIn("datasets/pretrain/staging/", hf_stager.FORBIDDEN_DIR_PREFIXES)


if __name__ == "__main__":
    unittest.main()
