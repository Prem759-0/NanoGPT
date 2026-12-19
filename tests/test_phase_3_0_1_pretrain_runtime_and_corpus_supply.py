"""
tests/test_phase_3_0_1_pretrain_runtime_and_corpus_supply.py
Comprehensive Verification Suite for Phase 3.0.1:
Scalable Pretraining Runtime, Train-Only Tokenizer Build & Corpus Supply Chain.

Chief ML Systems Architect: Prem Gaikwad (India)
Ownership Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY
"""
from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core import policy
from datasets.chat.tokenizer import SovereignTokenizer
from datasets.pretrain.acquisition import (
    import_permissive_source_blob,
    import_verified_wikimedia_payload,
)
from datasets.pretrain.dedup import MinHashLSHIndex, compute_minhash_signature, minhash_estimated_jaccard
from datasets.pretrain.pipeline import PretrainCorpusPipeline, audit_pretrain_corpus
from datasets.pretrain.schema import (
    APPROVAL_STATUS_APPROVED,
    APPROVAL_STATUS_PENDING,
    validate_pretrain_document,
)
from datasets.readiness.honest_readiness import generate_honest_readiness_report
from model import GPT, GPTConfig
from scripts.build_pretrain_tokenizer import PretrainTokenizerBuildError, build_pretrain_tokenizer
import scripts.stage_hf_space as hf_stager
from training.common.checkpoint import compute_file_sha256
from training.pretrain.config_validator import (
    DEFAULT_PRETRAIN_CONFIG_PATH,
    load_pretrain_config,
    resolve_repo_path,
    validate_pretrain_config,
)
from training.pretrain.dataset import SovereignPretrainDataset, build_pretrain_shards
from training.pretrain.trainer import (
    evaluate_pretrain_loss,
    run_pretrain_dry_run,
    train_sovereign_pretrain,
    verify_pretrain_checkpoint_metadata,
)


def _submit_and_approve_doc(
    pipe: PretrainCorpusPipeline,
    doc_id: str,
    text: str,
    split: str = "train",
    domain: str = "computer_science",
    group_id: str | None = None,
) -> dict:
    pipe.submit_candidate(
        doc_id=doc_id,
        document_group_id=group_id or f"grp_{doc_id}",
        raw_text=text,
        source_id=f"src_{doc_id}",
        original_url=f"https://example.org/open/{doc_id}",
        revision_or_version="v1.0",
        publisher_or_author="Prem Gaikwad",
        license_id="MIT",
        license_url="https://opensource.org/license/mit",
        attribution_required=True,
        attribution_text="Copyright 2026 Prem Gaikwad (MIT)",
        share_alike_required=False,
        language="en",
        domain=domain,
    )
    return pipe.approve_candidate(doc_id, reviewer="Prem Gaikwad", split_override=split)


class TestPhase301PretrainRuntimeAndCorpusSupply(unittest.TestCase):

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = self._tmp.name

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build_temp_pretrain_fixture(self, n_train: int = 4, n_val: int = 2) -> tuple[PretrainCorpusPipeline, dict]:
        staging = os.path.join(self.tmp_dir, "staging")
        manifests = os.path.join(self.tmp_dir, "manifests")
        snapshots = os.path.join(self.tmp_dir, "snapshots")
        pipe = PretrainCorpusPipeline(
            staging_dir=staging,
            manifests_dir=manifests,
            snapshots_dir=snapshots,
            base_dir=self.tmp_dir,
        )

        # Completely distinct topical train paragraphs (far below near-dup threshold)
        topics = [
            "Quantum mechanics describes energy quantization, wave-particle duality, and Hilbert space operators in microscopic physics.",
            "Relational database engines implement B-tree indexing, write-ahead logging, and multiversion concurrency control transactions.",
            "Botanical photosynthesis converts solar photons inside chloroplast thylakoid membranes into ATP and reduced NADPH carriers.",
            "Classical compiler frontends build lexical token streams, recursive descent syntax trees, and static type environments.",
            "Differential geometry defines smooth manifolds, tangent bundles, Riemannian metrics, and geodesic curvature tensors cleanly.",
            "Distributed consensus protocols tolerate network partitions through deterministic term elections and replicated state logs.",
        ]
        for i in range(n_train):
            txt = f"Train document alpha_{i}: {topics[i % len(topics)]} " * 4
            _submit_and_approve_doc(pipe, f"tr_{i:03d}", txt, split="train")
        for j in range(n_val):
            txt = f"Validation document beta_{j}: {topics[(j + 3) % len(topics)]} " * 4
            _submit_and_approve_doc(pipe, f"va_{j:03d}", txt, split="val")

        # Also add 1 held-out test doc so we can prove training NEVER touches it!
        _submit_and_approve_doc(
            pipe,
            "te_000",
            ("Blind test document gamma_0: Orbital mechanics calculates Keplerian ellipses and delta-v transfer budgets. " * 4),
            split="test",
        )
        return pipe, {"staging": staging, "manifests": manifests, "snapshots": snapshots}

    def test_01_stage_a_train_only_tokenizer_builder_and_binding(self):
        """
        Proves build_pretrain_tokenizer:
        - Fails cleanly on missing or empty manifests and insufficient bytes
        - Never pads vocabulary past real corpus merges
        - Ignores val/test & PENDING_REVIEW records bit-for-bit
        - Binds train_manifest_sha256 & refuses wrong manifest or model vocab_size
        """
        cfg = load_pretrain_config(DEFAULT_PRETRAIN_CONFIG_PATH)
        missing_manifest = os.path.join(self.tmp_dir, "missing_train.jsonl")
        tok_out = os.path.join(self.tmp_dir, "models", "tokenizer.json")
        with self.assertRaises(PretrainTokenizerBuildError):
            build_pretrain_tokenizer(train_manifest_path=missing_manifest, tokenizer_out_path=tok_out)

        pipe, _ = self._build_temp_pretrain_fixture(n_train=3, n_val=1)
        # Empty manifest fail-closed
        empty_m = os.path.join(self.tmp_dir, "empty_train.jsonl")
        with open(empty_m, "w", encoding="utf-8"):
            pass
        with self.assertRaises(PretrainTokenizerBuildError):
            build_pretrain_tokenizer(train_manifest_path=empty_m, tokenizer_out_path=tok_out)

        # Small corpus cannot reach 8192 without fake padding -> must fail strictly!
        small_cfg = copy.deepcopy(cfg)
        small_cfg["model"].update({"n_layer": 2, "n_head": 2, "n_embd": 64, "block_size": 32, "vocab_size": 8192})
        small_cfg["tokenizer"]["vocab_size"] = 8192
        small_cfg_path = os.path.join(self.tmp_dir, "cfg_8k.yaml")
        with open(small_cfg_path, "w", encoding="utf-8") as cf:
            yaml.safe_dump(small_cfg, cf)
        with self.assertRaises(PretrainTokenizerBuildError):
            build_pretrain_tokenizer(
                train_manifest_path=pipe.manifest_path("train"),
                tokenizer_out_path=tok_out,
                config_path=small_cfg_path,
                target_vocab_size=8192,
                min_corpus_bytes=100,
                strict_vocab_symmetry=True,
                base_dir=self.tmp_dir,
            )
        self.assertFalse(os.path.exists(tok_out))  # Must never write partial artifact on fail

        # Build aligned 300-vocab train-only tokenizer cleanly
        aligned_cfg = copy.deepcopy(small_cfg)
        aligned_cfg["model"]["vocab_size"] = 300
        aligned_cfg["tokenizer"]["vocab_size"] = 300
        aligned_cfg_path = os.path.join(self.tmp_dir, "cfg_300.yaml")
        with open(aligned_cfg_path, "w", encoding="utf-8") as cf:
            yaml.safe_dump(aligned_cfg, cf)

        res1 = build_pretrain_tokenizer(
            train_manifest_path=pipe.manifest_path("train"),
            tokenizer_out_path=tok_out,
            config_path=aligned_cfg_path,
            target_vocab_size=300,
            min_frequency=2,
            min_corpus_bytes=200,
            strict_vocab_symmetry=True,
            base_dir=self.tmp_dir,
        )
        self.assertEqual(res1["achieved_vocab_size"], 300)
        self.assertEqual(res1["trained_split"], "train")
        self.assertEqual(res1["document_count"], 3)

        # Add distinctive val/test & PENDING_REVIEW docs and verify rebuild hash is 100% invariant!
        pipe.submit_candidate(
            doc_id="pending_noise_99",
            raw_text=("zzzzzz_pending_unapproved_merge_bait " * 25),
            source_id="src_pend",
            original_url="https://example.org/pend",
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
        _submit_and_approve_doc(pipe, "va_leak_probe", ("qqqqqq_val_leak_bait " * 25), split="val")
        _submit_and_approve_doc(pipe, "te_leak_probe", ("wwwwww_test_leak_bait " * 25), split="test")

        tok_out2 = os.path.join(self.tmp_dir, "models", "tokenizer2.json")
        res2 = build_pretrain_tokenizer(
            train_manifest_path=pipe.manifest_path("train"),
            tokenizer_out_path=tok_out2,
            config_path=aligned_cfg_path,
            target_vocab_size=300,
            min_frequency=2,
            min_corpus_bytes=200,
            strict_vocab_symmetry=True,
            base_dir=self.tmp_dir,
        )
        self.assertEqual(res1["tokenizer_config_hash"], res2["tokenizer_config_hash"])

        loaded = SovereignTokenizer.load(tok_out)
        ok_b, errs_b, _ = validate_pretrain_config(
            aligned_cfg,
            tokenizer=loaded,
            train_manifest_path=pipe.manifest_path("train"),
            require_tokenizer_binding=True,
        )
        self.assertTrue(ok_b, f"Expected valid binding: {errs_b}")

        # Using same tokenizer with val manifest instead of train manifest must fail closed!
        bad_ok, bad_errs, _ = validate_pretrain_config(
            aligned_cfg,
            tokenizer=loaded,
            train_manifest_path=pipe.manifest_path("val"),
            require_tokenizer_binding=True,
        )
        self.assertFalse(bad_ok)
        self.assertTrue(any("mismatch" in e.lower() for e in bad_errs))

        # Mismatched model vocab_size must fail closed!
        wrong_vocab_cfg = copy.deepcopy(aligned_cfg)
        wrong_vocab_cfg["model"]["vocab_size"] = 320
        wrong_vocab_cfg["tokenizer"]["vocab_size"] = 320
        bad_v_ok, _, _ = validate_pretrain_config(wrong_vocab_cfg, tokenizer=loaded)
        self.assertFalse(bad_v_ok)

    def test_02_mmap_sharded_dataset_lazy_access_and_doc_boundary_isolation(self):
        """
        Tests compact uint32 binary shards + numpy.memmap lazy access, multi-shard boundary carry-over,
        zero in-memory Python sample list, causal boundary masking, and tamper rejection.
        """
        pipe, _ = self._build_temp_pretrain_fixture(n_train=4, n_val=1)
        tok = SovereignTokenizer()
        tok.train_from_iterator(["Moon AI sovereign binary shards " * 10], target_vocab_size=300, min_frequency=2)

        shard_dir = os.path.join(self.tmp_dir, "shards_train")
        meta = build_pretrain_shards(
            manifest_path=pipe.manifest_path("train"),
            tokenizer=tok,
            shard_dir=shard_dir,
            block_size=32,
            expected_split="train",
            max_tokens_per_shard=96,  # Force multiple shards on small fixture
            base_dir=self.tmp_dir,
            require_snapshot=True,
        )
        self.assertGreaterEqual(meta["shard_count"], 2)
        self.assertTrue(os.path.isfile(os.path.join(shard_dir, "doc_offsets.jsonl")))
        self.assertTrue(os.path.isfile(os.path.join(shard_dir, "shard_manifest.json")))

        with SovereignPretrainDataset(
            manifest_path=pipe.manifest_path("train"),
            tokenizer=tok,
            block_size=32,
            expected_split="train",
            shard_dir=shard_dir,
        ) as ds:
            self.assertGreater(len(ds), 2)
            # Confirm zero Python sample list materialization
            self.assertFalse(hasattr(ds, "samples"))
            self.assertGreaterEqual(len(ds._shard_tokens), 2)

            # Verify every window strictly obeys doc-boundary target masking and produces valid GPT logits
            cfg = GPTConfig(block_size=32, vocab_size=tok.vocab_size, n_layer=1, n_head=2, n_embd=32, bias=False)
            model = GPT(cfg)
            model.eval()
            for idx in range(min(len(ds), 6)):
                x, y, d = ds[idx]
                self.assertEqual(x.shape, (32,))
                self.assertEqual(y.shape, (32,))
                self.assertEqual(d.shape, (32,))
                # Padding rows and intra-sequence inter-document boundaries must always have target y == -1
                for t in range(31):
                    if d[t] < 0:
                        self.assertEqual(int(y[t].item()), -1)
                    elif d[t + 1] >= 0 and d[t + 1] != d[t]:
                        self.assertEqual(int(y[t].item()), -1)
                if d[31] < 0:
                    self.assertEqual(int(y[31].item()), -1)
                with torch.no_grad():
                    logits, loss = model(x.unsqueeze(0), targets=y.unsqueeze(0), doc_ids=d.unsqueeze(0))
                    self.assertTrue(torch.isfinite(logits).all())
                    if (y >= 0).any():
                        self.assertTrue(torch.isfinite(loss))

        # Verify opening & lazy indexing via memmap does NOT scale Python heap with binary shard size
        import gc
        import tracemalloc

        # Warm up numpy/torch/memmap lazy internals once before measuring steady-state delta
        with SovereignPretrainDataset(
            manifest_path=pipe.manifest_path("train"),
            tokenizer=tok,
            block_size=32,
            expected_split="train",
            shard_dir=shard_dir,
        ) as ds_warm:
            _ = ds_warm[0]

        gc.collect()
        tracemalloc.start()
        snap_before = tracemalloc.take_snapshot()
        with SovereignPretrainDataset(
            manifest_path=pipe.manifest_path("train"),
            tokenizer=tok,
            block_size=32,
            expected_split="train",
            shard_dir=shard_dir,
        ) as ds_mem:
            _x, _y, _d = ds_mem[0]
            _x2, _y2, _d2 = ds_mem[len(ds_mem) - 1]
            snap_after = tracemalloc.take_snapshot()
            diffs = snap_after.compare_to(snap_before, "lineno")
            python_alloc_kb = sum(max(0, st.size_diff) for st in diffs) / 1024.0
        tracemalloc.stop()
        # After warm-up, metadata + handles + two 32-int tensor slices stays tiny regardless of binary shard count
        self.assertLess(python_alloc_kb, 512.0)

        # Test split cannot masquerade as train shards
        with self.assertRaises(ValueError):
            SovereignPretrainDataset(
                manifest_path=pipe.manifest_path("test"),
                tokenizer=tok,
                block_size=32,
                expected_split="train",
                shard_dir=shard_dir,
            )

        # Corrupting binary shard bytes must fail SHA-256 verification on open
        first_bin = os.path.join(shard_dir, meta["shards"][0]["tokens_file"])
        with open(first_bin, "r+b") as bf:
            bf.seek(0)
            bf.write(b"\xff\xff\xff\xff")
        with self.assertRaises(ValueError):
            SovereignPretrainDataset(
                manifest_path=pipe.manifest_path("train"),
                tokenizer=tok,
                block_size=32,
                expected_split="train",
                shard_dir=shard_dir,
            )

    def test_03_minhash_lsh_scalable_dedup_and_streaming_audit(self):
        """Tests deterministic MinHash LSH indexing, known dup/non-dup behavior & honest audit limitations."""
        idx = MinHashLSHIndex(jaccard_threshold=0.85)
        doc_a = (
            "Modular arithmetic plays a central role in public key cryptography, lattice reductions, "
            "polynomial residue rings, elliptic curve scalar multiplication, and prime factorization "
            "algorithms implemented safely across clean systems software libraries worldwide."
        )
        doc_a_near = doc_a.replace("worldwide.", "cleanly.")
        doc_b = (
            "Continental plate tectonics drives subduction trenches, basaltic mid-ocean ridges, "
            "orogenic mountain uplift, volcanic island arcs, and mantle convection cells across Earth."
        )
        idx.add_document("train:a", text=doc_a)
        idx.add_document("val:b", text=doc_b)

        match_near = idx.find_near_duplicate(doc_a_near, load_text_fn=lambda k: doc_a if k == "train:a" else doc_b)
        self.assertIsNotNone(match_near)
        self.assertEqual(match_near["matched_doc_key"], "train:a")
        self.assertGreaterEqual(match_near["confirmed_jaccard"], 0.85)

        no_match = idx.find_near_duplicate(
            "Purely distinct cooking recipe involving cardamom, toasted cumin, coriander seeds, and tomatoes."
        )
        self.assertIsNone(no_match)

        # Determinism check
        from datasets.pretrain.schema import compute_word_shingles

        s1 = compute_minhash_signature(compute_word_shingles(doc_a))
        s2 = compute_minhash_signature(compute_word_shingles(doc_a))
        self.assertEqual(s1, s2)
        self.assertLess(minhash_estimated_jaccard(s1, compute_minhash_signature(compute_word_shingles(doc_b))), 0.25)

        pipe, dirs = self._build_temp_pretrain_fixture(n_train=3, n_val=1)
        audit = audit_pretrain_corpus(
            manifests_dir=dirs["manifests"],
            staging_dir=dirs["staging"],
            base_dir=self.tmp_dir,
            require_snapshots=True,
        )
        self.assertEqual(audit["near_duplicates"]["method"], "deterministic_minhash_lsh_two_stage")
        self.assertIn("approximate", audit["near_duplicates"]["limitations_note"].lower())
        self.assertEqual(audit["immutable_snapshots_verification_status"], "VERIFIED")
        self.assertEqual(audit["immutable_snapshots_verified_pct"], 100.0)
        self.assertEqual(audit["approved_docs_with_human_verified_license_evidence"], 5)
        self.assertTrue(audit["clean_zero_leakage"])

    def test_04_immutable_snapshots_license_evidence_and_non_generative_adapters(self):
        """
        Verifies immutable raw snapshots, source-specific license_evidence verification,
        and non-generative Wikimedia + SPDX adapters (staging ONLY as PENDING_REVIEW).
        """
        staging = os.path.join(self.tmp_dir, "acq_staging")
        manifests = os.path.join(self.tmp_dir, "acq_manifests")
        snapshots = os.path.join(self.tmp_dir, "acq_snapshots")
        pipe = PretrainCorpusPipeline(
            staging_dir=staging,
            manifests_dir=manifests,
            snapshots_dir=snapshots,
            base_dir=self.tmp_dir,
        )

        wiki_payload = json.dumps(
            {
                "title": "Binary search algorithm",
                "revision": "1390001234",
                "timestamp": "2026-11-20T00:00:00Z",
                "license": {
                    "url": "https://creativecommons.org/licenses/by-sa/4.0/deed.en",
                    "title": "Creative Commons Attribution-Share Alike 4.0",
                },
                "extract": "In computer science, binary search finds the position of a target value within a sorted array by halving intervals iteratively.",
            }
        ).encode("utf-8")
        staged_wiki = import_verified_wikimedia_payload(
            pipeline=pipe,
            doc_id="wiki_bsearch_01",
            raw_json_bytes=wiki_payload,
            page_url="https://en.wikipedia.org/w/index.php?title=Binary_search&oldid=1390001234",
            revision_id="1390001234",
            domain="computer_science",
        )
        self.assertEqual(staged_wiki["approval_status"], APPROVAL_STATUS_PENDING)
        self.assertFalse(staged_wiki["license_evidence"]["human_verified"])
        snap_abs = os.path.join(self.tmp_dir, staged_wiki["raw_snapshot_relpath"])
        self.assertTrue(os.path.isfile(snap_abs))

        # Approved manifest must still be empty until explicit human review!
        self.assertFalse(os.path.exists(pipe.manifest_path("train")))

        # Audit with 0 approved docs must report N/A (None), NOT 100% snapshots verified,
        # and distinguish attached license evidence from human-verified evidence.
        pre_audit = audit_pretrain_corpus(
            manifests_dir=manifests,
            staging_dir=staging,
            base_dir=self.tmp_dir,
            require_snapshots=True,
        )
        self.assertEqual(pre_audit["approved_documents"], 0)
        self.assertEqual(pre_audit["immutable_snapshots_verification_status"], "NOT_APPLICABLE_NO_APPROVED_DOCS")
        self.assertIsNone(pre_audit["immutable_snapshots_verified_pct"])
        self.assertIsNone(pre_audit["provenance_completeness_pct"])
        self.assertEqual(pre_audit["candidates_with_attached_license_evidence"], 1)
        self.assertEqual(pre_audit["candidates_with_human_verified_license_evidence"], 0)
        self.assertEqual(pre_audit["approved_docs_with_human_verified_license_evidence"], 0)
        self.assertNotIn("candidates_with_verified_license_evidence", pre_audit)

        # SPDX mismatch must fail closed
        with self.assertRaises(ValueError):
            import_permissive_source_blob(
                pipeline=pipe,
                doc_id="bad_spdx",
                raw_bytes=b"# SPDX-License-Identifier: GPL-3.0\nprint('hello world test python file more bytes here!')\n",
                source_id="bad_repo",
                original_url="https://github.com/example/repo/blob/main/a.py",
                revision_or_version="abc123",
                publisher_or_author="Example Org",
                license_id="MIT",
                license_url="https://opensource.org/license/mit",
                evidence_url="https://github.com/example/repo/blob/main/LICENSE",
                evidence_excerpt="MIT",
                language="code",
                domain="programming",
                require_spdx_header=True,
            )

        # Valid SPDX MIT blob stages as PENDING_REVIEW cleanly with raw bytes preserved
        good_code = (
            b"# SPDX-License-Identifier: MIT\r\n"
            b"def fib(n: int) -> int:\r\n"
            b"    a, b = 0, 1\r\n"
            b"    for _ in range(n):\r\n"
            b"        a, b = b, a + b\r\n"
            b"    return a\r\n"
        )
        staged_code = import_permissive_source_blob(
            pipeline=pipe,
            doc_id="spdx_fib_01",
            raw_bytes=good_code,
            source_id="open_algo_repo",
            original_url="https://github.com/example/open_algo/blob/main/fib.py",
            revision_or_version="commit_deadbeef",
            publisher_or_author="Open Algo Contributors",
            license_id="MIT",
            license_url="https://opensource.org/license/mit",
            evidence_url="https://github.com/example/open_algo/blob/main/LICENSE",
            evidence_excerpt="SPDX-License-Identifier: MIT in header + repo LICENSE file",
            language="code",
            domain="programming",
            require_spdx_header=True,
        )
        self.assertEqual(staged_code["approval_status"], APPROVAL_STATUS_PENDING)

        # Manual approval without license verification flag refused
        with self.assertRaises(ValueError):
            pipe.approve_candidate("wiki_bsearch_01", reviewer="Prem Gaikwad", verify_human_license=False)

        # Tampering raw snapshot bytes on disk blocks approval fail-closed!
        code_snap = os.path.join(self.tmp_dir, staged_code["raw_snapshot_relpath"])
        with open(code_snap, "ab") as sf:
            sf.write(b"tampered")
        with self.assertRaises(ValueError):
            pipe.approve_candidate("spdx_fib_01", reviewer="Prem Gaikwad")

        # Valid un-tampered wiki approves cleanly with human_verified=True
        approved_wiki = pipe.approve_candidate(
            "wiki_bsearch_01",
            reviewer="Prem Gaikwad",
            review_notes="Verified CC-BY-SA-4.0 Terms + oldid 1390001234",
            split_override="train",
        )
        self.assertEqual(approved_wiki["approval_status"], APPROVAL_STATUS_APPROVED)
        self.assertTrue(approved_wiki["license_evidence"]["human_verified"])

        post_audit = audit_pretrain_corpus(
            manifests_dir=manifests,
            staging_dir=staging,
            base_dir=self.tmp_dir,
            require_snapshots=True,
        )
        self.assertEqual(post_audit["immutable_snapshots_verification_status"], "VERIFIED")
        self.assertEqual(post_audit["immutable_snapshots_verified_pct"], 100.0)
        self.assertEqual(post_audit["approved_docs_with_human_verified_license_evidence"], 1)
        self.assertEqual(post_audit["candidates_with_human_verified_license_evidence"], 0)

    def test_05_trainer_scheduling_atomicity_rng_resume_and_guards(self):
        """
        Tests ALL trainer schedule & resume controls on isolated temp configs/checkpoints:
        - Production gate keeps AUTHORIZED_BY_PREM=False lock intact
        - Working-dir independence via resolve_repo_path
        - eval_interval & eval_iters execution, save_interval, latest + best checkpoint creation
        - Resuming mid-run reproduces uninterrupted run weights & RNG states deterministically
        - Tampered seals, manifest drift, invalid overrides, and test-set non-access verified
        """
        self.assertFalse(policy.AUTHORIZED_BY_PREM)
        with self.assertRaises(PermissionError):
            train_sovereign_pretrain(config_path=DEFAULT_PRETRAIN_CONFIG_PATH)

        # Confirm relative config resolution independent of CWD
        prev_cwd = os.getcwd()
        try:
            os.chdir(self.tmp_dir)
            dry = run_pretrain_dry_run("training/pretrain/config.yaml")
            self.assertEqual(dry["checkpoints_written"], 0)
            self.assertTrue(dry["training_locked"])
        finally:
            os.chdir(prev_cwd)

        pipe, dirs = self._build_temp_pretrain_fixture(n_train=4, n_val=2)
        tok_path = os.path.join(self.tmp_dir, "tok.json")

        cfg = load_pretrain_config(DEFAULT_PRETRAIN_CONFIG_PATH)
        cfg["model"].update({"n_layer": 2, "n_head": 2, "n_embd": 32, "block_size": 32, "vocab_size": 300, "dropout": 0.0, "bias": False})
        cfg["tokenizer"].update({"vocab_size": 300, "tokenizer_path": tok_path})
        cfg["training"].update({
            "batch_size": 2,
            "gradient_accumulation_steps": 1,
            "max_iters": 4,
            "eval_interval": 2,
            "eval_iters": 1,
            "save_interval": 2,
            "warmup_iters": 1,
            "lr_decay_iters": 4,
            "learning_rate": 1e-3,
            "min_lr": 1e-4,
            "seed": 777,
        })
        cfg_path = os.path.join(self.tmp_dir, "run_cfg.yaml")
        ckpt_dir_full = os.path.join(self.tmp_dir, "ckpts_full")
        ckpt_dir_res = os.path.join(self.tmp_dir, "ckpts_resume")
        # Deliberately corrupt/delete test_manifest path in test config to prove trainer NEVER touches test_manifest!
        cfg["paths"] = {
            "train_manifest": pipe.manifest_path("train"),
            "val_manifest": pipe.manifest_path("val"),
            "test_manifest": os.path.join(self.tmp_dir, "NONEXISTENT_TEST_MUST_NOT_BE_READ.jsonl"),
            "checkpoint_dir": ckpt_dir_full,
            "checkpoint_name": "latest.pt",
            "best_checkpoint_name": "best.pt",
        }
        with open(cfg_path, "w", encoding="utf-8") as cf:
            yaml.safe_dump(cfg, cf)

        build_pretrain_tokenizer(
            train_manifest_path=pipe.manifest_path("train"),
            tokenizer_out_path=tok_path,
            config_path=cfg_path,
            target_vocab_size=300,
            min_frequency=2,
            min_corpus_bytes=200,
            strict_vocab_symmetry=True,
            base_dir=self.tmp_dir,
        )

        # Patch auth gates strictly inside this isolated unit test (core.policy.AUTHORIZED_BY_PREM remains False!)
        with (
            patch("training.pretrain.trainer.assert_production_training_authorized", return_value=None),
            patch("core.policy.assert_production_training_authorized", return_value=None),
        ):
            # 1) Invalid max_iters_override must fail closed
            with self.assertRaises(ValueError):
                train_sovereign_pretrain(config_path=cfg_path, max_iters_override=0)

            # 2) Full 4-step uninterrupted run
            res_full = train_sovereign_pretrain(config_path=cfg_path, max_iters_override=4)
            self.assertEqual(res_full["optimizer_steps_executed"], 4)
            self.assertEqual(len(res_full["eval_history"]), 2)  # steps 2 and 4
            self.assertEqual([e["step"] for e in res_full["eval_history"]], [2, 4])
            # eval_iters=1 * batch_size=2 * block_size=32 => <= 64 evaluated tokens per eval
            self.assertLessEqual(res_full["eval_tokens_evaluated"], 64)
            self.assertEqual(res_full["latest_saves_count"], 2)
            self.assertTrue(os.path.isfile(res_full["latest_checkpoint_path"]))
            self.assertTrue(os.path.isfile(res_full["best_checkpoint_path"]))

            # 3) Interrupted 2-step run + resume cleanly to step 4 -> exact weight & metric parity!
            cfg_res = copy.deepcopy(cfg)
            cfg_res["paths"]["checkpoint_dir"] = ckpt_dir_res
            cfg_res_path = os.path.join(self.tmp_dir, "run_cfg_resume.yaml")
            with open(cfg_res_path, "w", encoding="utf-8") as cf:
                yaml.safe_dump(cfg_res, cf)

            res_half = train_sovereign_pretrain(config_path=cfg_res_path, max_iters_override=2)
            self.assertEqual(res_half["step"], 2)
            ckpt_mid = os.path.join(ckpt_dir_res, "latest.pt")

            # Verify start_step > max_iters fails closed
            with self.assertRaises(ValueError):
                train_sovereign_pretrain(config_path=cfg_res_path, resume_from=ckpt_mid, max_iters_override=1)

            # Complete steps 2 -> 4 via resume
            res_resumed = train_sovereign_pretrain(
                config_path=cfg_res_path,
                resume_from=ckpt_mid,
                max_iters_override=4,
            )
            self.assertEqual(res_resumed["start_step"], 2)
            self.assertEqual(res_resumed["optimizer_steps_executed"], 2)
            self.assertEqual(res_resumed["tokens_seen"], res_full["tokens_seen"])
            self.assertEqual(res_resumed["train_loss"], res_full["train_loss"])
            self.assertEqual(res_resumed["val_loss"], res_full["val_loss"])

            w_full = torch.load(res_full["latest_checkpoint_path"], map_location="cpu", weights_only=True)["model"]
            w_res = torch.load(res_resumed["latest_checkpoint_path"], map_location="cpu", weights_only=True)["model"]
            for k in w_full:
                self.assertTrue(torch.allclose(w_full[k], w_res[k], atol=1e-7), f"Weight drift after resume on {k}")

            # 4) Corrupting checkpoint metadata seal must fail resume cleanly
            loaded_ckpt = torch.load(ckpt_mid, map_location="cpu", weights_only=True)
            tampered_ckpt = copy.deepcopy(loaded_ckpt)
            tampered_ckpt["metadata"]["tokens_seen"] = 9999999
            bad_ckpt_path = os.path.join(self.tmp_dir, "tampered.pt")
            torch.save(tampered_ckpt, bad_ckpt_path)
            with self.assertRaises(ValueError):
                train_sovereign_pretrain(config_path=cfg_res_path, resume_from=bad_ckpt_path, max_iters_override=4)

            # 5) Validation manifest drift after checkpoint save must fail resume!
            _submit_and_approve_doc(pipe, "va_drift_extra", ("Drifted validation record text " * 6), split="val")
            with self.assertRaises(ValueError):
                train_sovereign_pretrain(config_path=cfg_res_path, resume_from=ckpt_mid, max_iters_override=4)

    def test_06_honest_readiness_supply_chain_distinctions_and_hf_exclusions(self):
        """Confirms updated readiness report accurately distinguishes all supply stages and runtime blocks."""
        out_p = os.path.join(self.tmp_dir, "readiness_v2.json")
        rep = generate_honest_readiness_report(output_path=out_p)
        self.assertEqual(rep["schema_version"], "moon_phase3_honest_readiness_v2")
        self.assertFalse(rep["owner_authorization"]["authorized_by_prem"])
        self.assertFalse(rep["training_engine_readiness"]["ready_to_execute_production_training"])
        self.assertEqual(rep["stage_a_pretraining"]["approved_documents"], 0)
        self.assertEqual(rep["stage_a_pretraining"]["status"], "PRETRAIN_DATA_INSUFFICIENT")
        self.assertEqual(
            rep["stage_a_pretraining"]["immutable_snapshots_verification_status"],
            "NOT_APPLICABLE_NO_APPROVED_DOCS",
        )
        self.assertIsNone(rep["stage_a_pretraining"]["immutable_snapshots_verified_pct"])
        self.assertIsNone(rep["stage_a_pretraining"]["provenance_completeness_pct"])
        self.assertIn("candidates_with_attached_license_evidence", rep["corpus_supply_chain"])
        self.assertIn("candidates_with_human_verified_license_evidence", rep["corpus_supply_chain"])
        self.assertIn("approved_docs_with_human_verified_license_evidence", rep["corpus_supply_chain"])
        self.assertNotIn("candidates_with_verified_license_evidence", rep["corpus_supply_chain"])
        self.assertNotIn("candidates_with_verified_license_evidence", rep["stage_a_pretraining"])
        self.assertEqual(rep["stage_a_pretraining"]["targets"]["pilot_min_docs"], 1000)
        self.assertEqual(rep["stage_a_pretraining"]["targets"]["pilot_min_tokens"], 5000000)
        self.assertEqual(rep["stage_b_chat_sft"]["approved_genuine_records"], 22)
        self.assertEqual(rep["stage_b_chat_sft"]["pilot_targets_preserved"]["min_total_records"], 500)
        self.assertEqual(rep["stage_b_chat_sft"]["pilot_targets_preserved"]["min_supervised_tokens"], 100000)
        self.assertIn("corpus_supply_chain", rep)
        self.assertEqual(rep["tokenizer_status"]["stage_a_tokenizer_build_status"], "MISSING")
        self.assertEqual(rep["tokenized_shard_status"]["status"], "NOT_BUILT")

        # HF Space staging still blocks raw snapshots, shards, and manifests
        dry = hf_stager.validate_and_stage_hf_space(source_root=PROJECT_ROOT, dry_run=True)
        self.assertEqual(dry["secret_findings"], 0)
        self.assertIn("datasets/pretrain/snapshots/", hf_stager.FORBIDDEN_DIR_PREFIXES)
        self.assertIn("datasets/pretrain/shards/", hf_stager.FORBIDDEN_DIR_PREFIXES)


if __name__ == "__main__":
    unittest.main()
