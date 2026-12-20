"""
tests/test_phase_3_2_experimental_first_model.py
Comprehensive Verification Suite for Phase 3.2:
Isolated Experimental First Model v0 Trainer, One-Shot Replay-Proof Authorization,
Distinct Metadata Schema, Shard CLI, and Production Promotion Blocking.

Chief ML Systems Architect: Prem Gaikwad (India)
Ownership Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY

All tests use isolated temporary fixtures only (NEVER touch real manifests or checkpoints).
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

import torch
import yaml

from core import policy
from datasets.chat.tokenizer import SovereignTokenizer
from datasets.pretrain.pipeline import PretrainCorpusPipeline
from scripts import build_pretrain_shards as shard_cli
from scripts.build_pretrain_tokenizer import build_pretrain_tokenizer
from training.common.checkpoint import compute_file_sha256
from training.pretrain.config_validator import load_pretrain_config, validate_pretrain_config
from training.pretrain.experimental import (
    DEFAULT_EXP_CONFIG_PATH,
    EXP_LEARNING_STAGE,
    EXP_META_SCHEMA_VERSION,
    EXP_MODEL_TRACK,
    EXP_PROMOTION_STATUS,
    generate_experimental_sample,
    promote_experimental_checkpoint,
    run_experimental_timing_probe,
    train_experimental_first_model,
    validate_experimental_config,
    verify_and_consume_experimental_authorization,
    verify_experimental_checkpoint_metadata,
)
from training.pretrain.trainer import train_sovereign_pretrain, verify_pretrain_checkpoint_metadata
from webapp.model_service import classify_checkpoint, is_verified_genuine_checkpoint


def _submit_and_approve(pipe: PretrainCorpusPipeline, doc_id: str, text: str, split: str) -> None:
    pipe.submit_candidate(
        doc_id=doc_id,
        document_group_id=f"grp_{doc_id}",
        raw_text=text,
        source_id=f"src_{doc_id}",
        original_url=f"https://example.org/exp/{doc_id}",
        revision_or_version="v1",
        publisher_or_author="Fixture Author",
        license_id="MIT",
        license_url="https://opensource.org/license/mit",
        attribution_required=True,
        attribution_text="Fixture MIT",
        share_alike_required=False,
        language="en",
        domain="computer_science",
    )
    pipe.approve_candidate(doc_id, reviewer="Prem Gaikwad", split_override=split)


class TestPhase32ExperimentalFirstModel(unittest.TestCase):

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = self._tmp.name
        self.exp_root = os.path.join(self.tmp_dir, "models", "checkpoints", "experimental")
        os.makedirs(self.exp_root, exist_ok=True)
        self.pipe = PretrainCorpusPipeline(
            staging_dir=os.path.join(self.tmp_dir, "staging"),
            manifests_dir=os.path.join(self.tmp_dir, "manifests"),
            snapshots_dir=os.path.join(self.tmp_dir, "snapshots"),
            base_dir=self.tmp_dir,
        )
        # Small isolated temporary fixture corpus (never written to real repo manifests)
        topics = [
            "Python web frameworks manage request routing, application contexts, middleware hooks, and clean JSON serialization.",
            "Gradient descent updates neural parameters iteratively using backpropagation across causal attention layers and embeddings.",
            "HTTP clients pool persistent sockets, verify TLS certificates, apply retry backoff, and parse structured response headers.",
            "Matrix decomposition exposes eigenvalues, singular vectors, orthogonal projections, and low-rank approximations clearly.",
        ]
        for i in range(4):
            _submit_and_approve(self.pipe, f"exp_tr_{i}", f"Training passage {i}: {topics[i]} " * 6, "train")
        for j in range(2):
            _submit_and_approve(self.pipe, f"exp_va_{j}", f"Validation passage {j}: {topics[(j + 1) % 4]} " * 5, "val")

        # Build isolated tiny experimental config + train-only tokenizer + shards via CLI
        self.tok_path = os.path.join(self.tmp_dir, "exp_tok.json")
        self.cfg_path = os.path.join(self.tmp_dir, "exp_cfg.yaml")
        base_cfg = load_pretrain_config(DEFAULT_EXP_CONFIG_PATH)
        cfg = copy.deepcopy(base_cfg)
        cfg["model"].update({
            "name": "moon-exp-unit-tiny",
            "n_layer": 2,
            "n_head": 2,
            "n_embd": 32,
            "block_size": 32,
            "vocab_size": 300,
            "dropout": 0.0,
            "bias": False,
        })
        cfg["tokenizer"].update({"tokenizer_path": self.tok_path, "vocab_size": 300})
        cfg["training"].update({
            "batch_size": 2,
            "gradient_accumulation_steps": 1,
            "max_iters": 4,
            "eval_interval": 2,
            "eval_iters": 1,
            "save_interval": 2,
            "warmup_iters": 1,
            "lr_decay_iters": 4,
        })
        cfg["paths"] = {
            "train_manifest": self.pipe.manifest_path("train"),
            "val_manifest": self.pipe.manifest_path("val"),
            # Deliberately non-existent test manifest proves trainer NEVER reads test split!
            "test_manifest": os.path.join(self.tmp_dir, "DO_NOT_READ_TEST.jsonl"),
            "train_shard_dir": os.path.join(self.tmp_dir, "shards", "train"),
            "val_shard_dir": os.path.join(self.tmp_dir, "shards", "val"),
            "checkpoint_dir": self.exp_root,
            "checkpoint_name": "moon_exp_v0_latest.pt",
            "best_checkpoint_name": "moon_exp_v0_best.pt",
            "consumed_auth_dir": os.path.join(self.exp_root, ".consumed_authorizations"),
        }
        with open(self.cfg_path, "w", encoding="utf-8") as cf:
            yaml.safe_dump(cfg, cf)
        self.cfg = cfg

        build_pretrain_tokenizer(
            train_manifest_path=self.pipe.manifest_path("train"),
            tokenizer_out_path=self.tok_path,
            config_path=self.cfg_path,
            target_vocab_size=300,
            min_frequency=2,
            min_corpus_bytes=200,
            strict_vocab_symmetry=True,
            base_dir=self.tmp_dir,
        )
        self.tok = SovereignTokenizer.load(self.tok_path)
        rc_tr = shard_cli.main([
            "--manifest", self.pipe.manifest_path("train"),
            "--tokenizer", self.tok_path,
            "--shard-dir", cfg["paths"]["train_shard_dir"],
            "--split", "train",
            "--block-size", "32",
            "--base-dir", self.tmp_dir,
        ])
        rc_va = shard_cli.main([
            "--manifest", self.pipe.manifest_path("val"),
            "--tokenizer", self.tok_path,
            "--shard-dir", cfg["paths"]["val_shard_dir"],
            "--split", "val",
            "--block-size", "32",
            "--base-dir", self.tmp_dir,
        ])
        self.assertEqual(rc_tr, 0)
        self.assertEqual(rc_va, 0)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write_auth(self, filename: str = "auth.json", **overrides) -> str:
        payload = {
            "schema_version": "moon_exp_owner_authorization_v1",
            "authorization_id": f"exp_auth_{filename.replace('.', '_')}_001",
            "authorized_by": "Prem Gaikwad",
            "authorized": True,
            "purpose": "initial_experimental_run",
            "ownership_policy": "STRICT_SOVEREIGN_RANDOM_INIT_ONLY",
            "learning_stage": EXP_LEARNING_STAGE,
            "config_sha256": compute_file_sha256(self.cfg_path),
            "train_manifest_sha256": compute_file_sha256(self.pipe.manifest_path("train")),
            "val_manifest_sha256": compute_file_sha256(self.pipe.manifest_path("val")),
            "tokenizer_sha256": compute_file_sha256(self.tok_path),
            "checkpoint_dir": self.exp_root,
            "max_iters_cap": 100,
            "max_params_cap": 10_000_000,
            "expires_at_utc": (datetime.now(timezone.utc) + timedelta(hours=2)).isoformat(),
            "statement": "One-shot experimental scratch training only; does not authorize production training.",
        }
        payload.update(overrides)
        out_p = os.path.join(self.tmp_dir, filename)
        with open(out_p, "w", encoding="utf-8") as af:
            json.dump(payload, af, indent=2)
        return out_p

    def test_01_default_exp_config_valid_and_production_rejects_it(self):
        self.assertFalse(policy.AUTHORIZED_BY_PREM)
        with self.assertRaises(PermissionError):
            train_sovereign_pretrain()

        default_cfg = load_pretrain_config(DEFAULT_EXP_CONFIG_PATH)
        ok_e, errs_e, det_e = validate_experimental_config(default_cfg)
        self.assertTrue(ok_e, f"Default experimental config invalid: {errs_e}")
        self.assertEqual(det_e["exact_parameters"], 3_737_856)
        self.assertTrue(det_e["is_experimental"])
        self.assertFalse(det_e["production_eligible"])

        # Negative #1: Production config validator MUST reject experimental config
        ok_p, errs_p, _ = validate_pretrain_config(default_cfg)
        self.assertFalse(ok_p)
        self.assertTrue(any("STAGE_A_RAW_TEXT_CAUSAL_PRETRAINING" in e for e in errs_p))

        # Negative #9: Parameters > 10M rejected by experimental validator
        big_cfg = copy.deepcopy(default_cfg)
        big_cfg["model"].update({"n_layer": 8, "n_head": 8, "n_embd": 512, "vocab_size": 8192})
        big_cfg["tokenizer"]["vocab_size"] = 8192
        ok_b, errs_b, _ = validate_experimental_config(big_cfg)
        self.assertFalse(ok_b)
        self.assertTrue(any("10,000,000" in e for e in errs_b))

        # Negative #8: Escaping experimental checkpoint directory rejected
        esc_cfg = copy.deepcopy(default_cfg)
        esc_cfg["paths"]["checkpoint_dir"] = "models/checkpoints/pretrain"
        ok_esc, errs_esc, _ = validate_experimental_config(esc_cfg)
        self.assertFalse(ok_esc)
        self.assertTrue(any("escape" in e.lower() for e in errs_esc))

    def test_02_authorization_failures_expiry_replay_sha_drift_and_escape(self):
        # Negative #5: Missing or authorized=false fails closed
        with self.assertRaises(PermissionError):
            train_experimental_first_model(
                config_path=self.cfg_path,
                auth_file_path=os.path.join(self.tmp_dir, "missing_auth.json"),
                allowed_checkpoint_root=self.exp_root,
            )
        auth_off = self._write_auth("auth_off.json", authorized=False)
        with self.assertRaises(PermissionError):
            train_experimental_first_model(
                config_path=self.cfg_path, auth_file_path=auth_off, allowed_checkpoint_root=self.exp_root
            )

        # Negative #6: Expired authorization fails closed
        auth_exp = self._write_auth(
            "auth_exp.json",
            expires_at_utc=(datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat(),
        )
        with self.assertRaises(PermissionError):
            train_experimental_first_model(
                config_path=self.cfg_path, auth_file_path=auth_exp, allowed_checkpoint_root=self.exp_root
            )

        # Negative #7: SHA-256 mismatch rejected
        auth_sha = self._write_auth("auth_sha.json", train_manifest_sha256="0" * 64)
        with self.assertRaises(PermissionError):
            train_experimental_first_model(
                config_path=self.cfg_path, auth_file_path=auth_sha, allowed_checkpoint_root=self.exp_root
            )

        # Negative #8: Authorization checkpoint_dir escape rejected
        prod_dir = os.path.join(self.tmp_dir, "models", "checkpoints", "pretrain")
        os.makedirs(prod_dir, exist_ok=True)
        auth_esc = self._write_auth("auth_esc.json", checkpoint_dir=prod_dir)
        with self.assertRaises(PermissionError):
            train_experimental_first_model(
                config_path=self.cfg_path, auth_file_path=auth_esc, allowed_checkpoint_root=self.exp_root
            )

        # Initial cap > 100 rejected
        auth_cap = self._write_auth("auth_cap.json", max_iters_cap=150)
        with self.assertRaises(PermissionError):
            train_experimental_first_model(
                config_path=self.cfg_path, auth_file_path=auth_cap, allowed_checkpoint_root=self.exp_root
            )

    def test_03_probe_train_replay_block_resume_generation_and_prod_rejection(self):
        # 5-step (capped to 2 here) real-data timing probe writes 0 checkpoints and consumes its auth ID
        probe_auth = self._write_auth("probe_auth.json", purpose="timing_probe", max_iters_cap=5)
        probe_res = run_experimental_timing_probe(
            config_path=self.cfg_path,
            auth_file_path=probe_auth,
            device="cpu",
            probe_steps=2,
            allowed_checkpoint_root=self.exp_root,
        )
        self.assertEqual(probe_res["checkpoints_written"], 0)
        self.assertGreater(probe_res["ms_per_step"], 0.0)
        # Replaying consumed probe auth MUST fail closed!
        with self.assertRaises(PermissionError):
            run_experimental_timing_probe(
                config_path=self.cfg_path,
                auth_file_path=probe_auth,
                device="cpu",
                probe_steps=2,
                allowed_checkpoint_root=self.exp_root,
            )

        # Authorized initial run (steps 0 -> 4)
        init_auth = self._write_auth("init_auth.json", purpose="initial_experimental_run", max_iters_cap=4)
        run_res = train_experimental_first_model(
            config_path=self.cfg_path,
            auth_file_path=init_auth,
            device="cpu",
            max_iters_override=4,
            allowed_checkpoint_root=self.exp_root,
        )
        self.assertEqual(run_res["step"], 4)
        self.assertEqual(run_res["optimizer_steps_executed"], 4)
        self.assertTrue(run_res["is_experimental"])
        self.assertFalse(run_res["production_eligible"])
        self.assertEqual(run_res["learning_stage"], EXP_LEARNING_STAGE)
        ckpt_path = run_res["latest_checkpoint_path"]
        self.assertTrue(os.path.isfile(ckpt_path))
        self.assertTrue(os.path.isfile(run_res["best_checkpoint_path"]))

        # Negative #6b: Replaying consumed training authorization MUST fail closed!
        with self.assertRaises(PermissionError):
            train_experimental_first_model(
                config_path=self.cfg_path,
                auth_file_path=init_auth,
                device="cpu",
                max_iters_override=4,
                allowed_checkpoint_root=self.exp_root,
            )

        # Inspect sealed experimental metadata directly
        loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        meta = loaded["metadata"]
        self.assertEqual(meta["schema_version"], EXP_META_SCHEMA_VERSION)
        self.assertEqual(meta["model_track"], EXP_MODEL_TRACK)
        self.assertTrue(meta["is_experimental"])
        self.assertFalse(meta["production_eligible"])
        self.assertEqual(meta["promotion_status"], EXP_PROMOTION_STATUS)
        self.assertFalse(meta["teacher_checkpoint_weights_transferred"])
        self.assertGreater(meta["train_loss"], 0.0)
        self.assertGreater(meta["val_loss"], 0.0)
        ok_exp, errs_exp = verify_experimental_checkpoint_metadata(loaded, expected_config=self.cfg, tokenizer=self.tok)
        self.assertTrue(ok_exp, f"Valid experimental checkpoint failed verification: {errs_exp}")

        # Negative #2: Production pretrain checkpoint verifier MUST reject experimental checkpoint!
        ok_prod_meta, _errs_pm = verify_pretrain_checkpoint_metadata(loaded, self.cfg, self.tok)
        self.assertFalse(ok_prod_meta)

        # Negative #3: Production model_service MUST reject experimental checkpoint even if copied into prod dir!
        fake_prod_copy = os.path.join(self.tmp_dir, "copied_into_prod_moon_chat_v0.pt")
        shutil.copy2(ckpt_path, fake_prod_copy)
        self.assertEqual(classify_checkpoint(fake_prod_copy), "EXPERIMENTAL_NOT_ELIGIBLE_FOR_PRODUCTION")
        self.assertEqual(
            classify_checkpoint(fake_prod_copy, allow_test_fixture_classification=True),
            "EXPERIMENTAL_NOT_ELIGIBLE_FOR_PRODUCTION",
        )
        self.assertFalse(is_verified_genuine_checkpoint(fake_prod_copy))

        # Negative #4: Promotion helper permanently refuses experimental checkpoints
        with self.assertRaises(PermissionError):
            promote_experimental_checkpoint(ckpt_path)

        # Generate text strictly from Moon's own saved experimental weights
        gen = generate_experimental_sample(
            checkpoint_path=ckpt_path,
            tokenizer_path=self.tok_path,
            prompt="Python web",
            max_new_tokens=12,
            device="cpu",
        )
        self.assertTrue(gen["is_experimental"])
        self.assertFalse(gen["production_eligible"])
        self.assertIsInstance(gen["generated_text"], str)

        # Separate resume authorization bound to exact checkpoint SHA-256 succeeds (4 -> 6)
        bad_resume_auth = self._write_auth(
            "bad_resume_auth.json",
            purpose="resume_experimental_run",
            max_iters_cap=6,
            resume_checkpoint_sha256="f" * 64,
        )
        with self.assertRaises(PermissionError):
            train_experimental_first_model(
                config_path=self.cfg_path,
                auth_file_path=bad_resume_auth,
                device="cpu",
                resume_from=ckpt_path,
                max_iters_override=6,
                allowed_checkpoint_root=self.exp_root,
            )

        good_resume_auth = self._write_auth(
            "good_resume_auth.json",
            purpose="resume_experimental_run",
            max_iters_cap=6,
            resume_checkpoint_sha256=compute_file_sha256(ckpt_path),
        )
        res_resume = train_experimental_first_model(
            config_path=self.cfg_path,
            auth_file_path=good_resume_auth,
            device="cpu",
            resume_from=ckpt_path,
            max_iters_override=6,
            allowed_checkpoint_root=self.exp_root,
        )
        self.assertEqual(res_resume["start_step"], 4)
        self.assertEqual(res_resume["step"], 6)
        self.assertEqual(res_resume["optimizer_steps_executed"], 2)

        # Negative #10: Production authorization MUST remain False throughout
        self.assertFalse(policy.AUTHORIZED_BY_PREM)

    def test_04_hardening_guards_metadata_prebuilt_manifest_and_consumption_order(self):
        # 1. Malformed authorization JSON rejected
        bad_json = os.path.join(self.tmp_dir, "malformed.json")
        with open(bad_json, "w", encoding="utf-8") as bf:
            bf.write("{not valid json")
        with self.assertRaises(PermissionError):
            train_experimental_first_model(
                config_path=self.cfg_path,
                auth_file_path=bad_json,
                allowed_checkpoint_root=self.exp_root,
            )

        # 2 & 3. requested_max_iters = 0 and negative rejected
        valid_auth = self._write_auth("zero_neg_auth.json", max_iters_cap=10)
        for bad_iters in (0, -5):
            with self.assertRaises(PermissionError):
                train_experimental_first_model(
                    config_path=self.cfg_path,
                    auth_file_path=valid_auth,
                    max_iters_override=bad_iters,
                    allowed_checkpoint_root=self.exp_root,
                )

        # 4. timing_probe authorization with cap > 5 rejected
        bad_probe_auth = self._write_auth("bad_probe_cap.json", purpose="timing_probe", max_iters_cap=6)
        with self.assertRaises(PermissionError):
            run_experimental_timing_probe(
                config_path=self.cfg_path,
                auth_file_path=bad_probe_auth,
                device="cpu",
                probe_steps=2,
                allowed_checkpoint_root=self.exp_root,
            )

        # 5. authorization_id containing '..' rejected
        dotdot_auth = self._write_auth("dotdot_auth.json", authorization_id="auth..bad_001")
        with self.assertRaises(PermissionError):
            train_experimental_first_model(
                config_path=self.cfg_path,
                auth_file_path=dotdot_auth,
                allowed_checkpoint_root=self.exp_root,
            )

        # Build a valid experimental checkpoint to mutate metadata fields against
        init_auth = self._write_auth("meta_init_auth.json", max_iters_cap=2)
        res = train_experimental_first_model(
            config_path=self.cfg_path,
            auth_file_path=init_auth,
            device="cpu",
            max_iters_override=2,
            allowed_checkpoint_root=self.exp_root,
        )
        ckpt_path = res["latest_checkpoint_path"]
        base_loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        from training.pretrain.experimental import _compute_exp_metadata_seal

        def _reseal(mutator):
            c = copy.deepcopy(base_loaded)
            mutator(c["metadata"])
            c["metadata"]["metadata_sha256"] = _compute_exp_metadata_seal(c["metadata"])
            return c

        # 6. Incorrect config_sha256
        ok6, _ = verify_experimental_checkpoint_metadata(
            _reseal(lambda m: m.__setitem__("config_sha256", "0" * 64)),
            expected_config=self.cfg,
            config_path=self.cfg_path,
        )
        self.assertFalse(ok6)

        # 7. Incorrect tokenizer_sha256
        ok7, _ = verify_experimental_checkpoint_metadata(
            _reseal(lambda m: m.__setitem__("tokenizer_sha256", "1" * 64)),
            tokenizer=self.tok,
            tokenizer_path=self.tok_path,
        )
        self.assertFalse(ok7)

        # 8. Incorrect exact_parameters
        ok8, _ = verify_experimental_checkpoint_metadata(
            _reseal(lambda m: m.__setitem__("exact_parameters", 999999)),
            expected_config=self.cfg,
        )
        self.assertFalse(ok8)

        # 9. step == 0 rejected
        ok9, _ = verify_experimental_checkpoint_metadata(_reseal(lambda m: m.__setitem__("step", 0)))
        self.assertFalse(ok9)

        # 10. step > 200 rejected
        ok10, _ = verify_experimental_checkpoint_metadata(_reseal(lambda m: m.__setitem__("step", 201)))
        self.assertFalse(ok10)

        # 11 & 12. Unapproved record in manifest fails prebuilt-shard training AND leaves auth UNCONSUMED!
        corrupt_resume_auth = self._write_auth(
            "corrupt_resume_auth.json",
            purpose="resume_experimental_run",
            max_iters_cap=4,
            resume_checkpoint_sha256="2" * 64,  # intentionally fails resume SHA check
        )
        # First confirm invalid resume fails without creating consumption receipt
        with self.assertRaises(PermissionError):
            train_experimental_first_model(
                config_path=self.cfg_path,
                auth_file_path=corrupt_resume_auth,
                device="cpu",
                resume_from=ckpt_path,
                max_iters_override=4,
                allowed_checkpoint_root=self.exp_root,
            )
        consumed_dir = self.cfg["paths"]["consumed_auth_dir"]
        self.assertFalse(os.path.exists(os.path.join(consumed_dir, "exp_auth_corrupt_resume_auth_json_001.json")))

        # Tamper manifest to PENDING_REVIEW while keeping auth bound to tampered manifest SHA
        train_mp = self.pipe.manifest_path("train")
        with open(train_mp, "rb") as tf:
            orig_bytes = tf.read()
        try:
            lines = [json.loads(ln) for ln in orig_bytes.decode("utf-8").splitlines() if ln.strip()]
            lines[0]["approval_status"] = "PENDING_REVIEW"
            with open(train_mp, "w", encoding="utf-8", newline="\n") as mf:
                for rec in lines:
                    mf.write(json.dumps(rec) + "\n")
            unapproved_auth = self._write_auth(
                "unapproved_manifest_auth.json",
                authorization_id="auth_unapproved_001",
                max_iters_cap=4,
            )
            with self.assertRaises(ValueError):
                train_experimental_first_model(
                    config_path=self.cfg_path,
                    auth_file_path=unapproved_auth,
                    device="cpu",
                    max_iters_override=4,
                    allowed_checkpoint_root=self.exp_root,
                )
            # Recoverable preflight failure MUST leave authorization unconsumed!
            self.assertFalse(os.path.exists(os.path.join(consumed_dir, "auth_unapproved_001.json")))
        finally:
            with open(train_mp, "wb") as mf:
                mf.write(orig_bytes)

        # 14. Resume cannot exceed cumulative 200 hard cap or reset step below start_step
        over_cap_auth = self._write_auth(
            "over_200_auth.json",
            purpose="resume_experimental_run",
            max_iters_cap=201,
            resume_checkpoint_sha256=compute_file_sha256(ckpt_path),
        )
        with self.assertRaises(PermissionError):
            train_experimental_first_model(
                config_path=self.cfg_path,
                auth_file_path=over_cap_auth,
                device="cpu",
                resume_from=ckpt_path,
                max_iters_override=201,
                allowed_checkpoint_root=self.exp_root,
            )
        reset_step_auth = self._write_auth(
            "reset_step_auth.json",
            purpose="resume_experimental_run",
            max_iters_cap=2,
            resume_checkpoint_sha256=compute_file_sha256(ckpt_path),
        )
        with self.assertRaises(ValueError):
            train_experimental_first_model(
                config_path=self.cfg_path,
                auth_file_path=reset_step_auth,
                device="cpu",
                resume_from=ckpt_path,
                max_iters_override=2,
                allowed_checkpoint_root=self.exp_root,
            )

    def test_05_symlink_escape_rejected(self):
        outside_dir = os.path.join(self.tmp_dir, "outside_prod_dir")
        os.makedirs(outside_dir, exist_ok=True)
        link_path = os.path.join(self.exp_root, "escape_link")
        try:
            os.symlink(outside_dir, link_path, target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"OS does not permit creating directory symlinks in this environment: {exc}")

        esc_cfg = copy.deepcopy(self.cfg)
        esc_cfg["paths"]["checkpoint_dir"] = link_path
        ok_esc, errs_esc, _ = validate_experimental_config(esc_cfg, allowed_checkpoint_root=self.exp_root)
        self.assertFalse(ok_esc)
        self.assertTrue(any("escape" in e.lower() for e in errs_esc))


if __name__ == "__main__":
    unittest.main()
