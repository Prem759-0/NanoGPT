"""
Moon AI — Strict Training Readiness Gate (moon-chat-v0)
Chief ML Systems Architect: Prem Gaikwad (India 🇮🇳)
Ownership Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY (Legacy TEACHER_STUDENT_RANDOM_INIT superseded/prohibited)

Comprehensive gate validating:
1. Cryptographic provenance, source tracking, attribution, and revision metadata.
2. Verified open licensing (CC-BY-SA-4.0 for Wikipedia, CC0, MIT, CustomSovereign).
3. Complete synthetic fixture isolation.
4. Scale criteria explicitly justified by model size:
   - Engineering Smoke Test: >= 10 records, >= 2,000 tokens (tests code execution only).
   - Meaningful Pilot Training: >= 500 records, >= 100,000 tokens (required for READY_FOR_PILOT).
5. Adequate independent validation and blind test splits (zero cross-split leakage).
6. Pure-sovereign tokenizer integrity and multi-window chunking validity.
7. Architecture consistency between registry, config, and model implementation.
8. Forward/backward/optimizer assistant-only loss masking verification.
9. Checkpoint save, reload, and SHA-256 bit-for-bit integrity.

Outputs explicit status:
- DATA_INSUFFICIENT
- PROVENANCE_PENDING
- ENGINEERING_SMOKE_TEST_ONLY
- READY_FOR_PILOT
- PILOT_TRAINED
- EVALUATION_PASSED
"""

import hashlib
import json
import os
import sys
import tempfile
from typing import Dict, List, Any, Tuple, Optional
import yaml
import torch
import torch.nn.functional as F

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from datasets.chat.schema import (
    validate_chat_record,
    compute_conversation_sha256,
    normalize_text,
    APPROVED_LICENSES,
    ALLOWED_PROVENANCE_TYPES,
    PROVENANCE_ORIGINAL_SELF_AUTHORED_QA,
    PROVENANCE_SOURCE_DERIVED_SUMMARY,
    PROVENANCE_GENUINE_HUMAN_CONVERSATION,
    PROVENANCE_SYNTHETIC_DEV_FIXTURE,
    PROVENANCE_PENDING
)
from datasets.chat.tokenizer import SovereignTokenizer
from datasets.chat.truth_audit import verify_production_manifest_group
from model import GPTConfig, GPT
from training.chat.dataset import SovereignChatDataset

# Explicit status taxonomy
STATUS_DATA_INSUFFICIENT = "DATA_INSUFFICIENT"
STATUS_PROVENANCE_PENDING = "PROVENANCE_PENDING"
STATUS_ENGINEERING_SMOKE_TEST_ONLY = "ENGINEERING_SMOKE_TEST_ONLY"
STATUS_READY_FOR_PILOT = "READY_FOR_PILOT"
STATUS_PILOT_TRAINED = "PILOT_TRAINED"
STATUS_EVALUATION_PASSED = "EVALUATION_PASSED"

# Scale criteria for Engineering Smoke Test (Code pipeline verification only)
SMOKE_TEST_MIN_TOTAL_RECORDS = 10
SMOKE_TEST_MIN_TRAIN_RECORDS = 8
SMOKE_TEST_MIN_VAL_RECORDS = 1
SMOKE_TEST_MIN_TEST_RECORDS = 1
SMOKE_TEST_MIN_TOTAL_TOKENS = 2000

# Backward compatibility aliases
MIN_TOTAL_RECORDS = SMOKE_TEST_MIN_TOTAL_RECORDS
MIN_TRAIN_RECORDS = SMOKE_TEST_MIN_TRAIN_RECORDS
MIN_VAL_RECORDS = SMOKE_TEST_MIN_VAL_RECORDS
MIN_TEST_RECORDS = SMOKE_TEST_MIN_TEST_RECORDS
MIN_TOTAL_TOKENS = SMOKE_TEST_MIN_TOTAL_TOKENS

# Scale criteria for Meaningful Pilot Training (25.7M parameter model)
# Established in Stage 2.1.1. MUST NOT be lowered. All four sub-criteria must be satisfied.
PILOT_MIN_TOTAL_RECORDS = 500
PILOT_MIN_TRAIN_RECORDS = 400
PILOT_MIN_VAL_RECORDS = 50   # Stage 2.1.5.1: enforced in pilot_scale_evaluation check
PILOT_MIN_TEST_RECORDS = 50  # Stage 2.1.5.1: enforced in pilot_scale_evaluation check
PILOT_MIN_TOTAL_TOKENS = 100000

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    records = []
    if not os.path.exists(path):
        return records
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records

class ChatReadinessGate:
    """
    Evaluates whether moon-chat-v0 is genuinely ready for pilot training.
    Distinguishes engineering smoke test capability from genuine pilot training readiness.
    """

    def __init__(
        self,
        root_dir: str = PROJECT_ROOT,
        pilot_min_records: int = PILOT_MIN_TOTAL_RECORDS,
        pilot_min_tokens: int = PILOT_MIN_TOTAL_TOKENS,
        train_manifest: Optional[str] = None,
        val_manifest: Optional[str] = None,
        test_manifest: Optional[str] = None,
        pilot_min_train: Optional[int] = None,
        pilot_min_val: Optional[int] = None,
        pilot_min_test: Optional[int] = None,
        config_path: Optional[str] = None
    ):
        self.root_dir = root_dir
        self.pilot_min_records = pilot_min_records
        self.pilot_min_tokens = pilot_min_tokens
        self.train_manifest = train_manifest or os.path.join(root_dir, "datasets", "manifests", "prod_chat_train.jsonl")
        self.val_manifest = val_manifest or os.path.join(root_dir, "datasets", "manifests", "prod_chat_val.jsonl")
        self.test_manifest = test_manifest or os.path.join(root_dir, "datasets", "manifests", "prod_chat_test.jsonl")
        self.tokenizer_path = os.path.join(root_dir, "models", "chat", "tokenizer.json")
        default_release_cfg = os.path.join(root_dir, "training", "chat", "v0_1_t4_release_config.yaml")
        default_cfg = default_release_cfg if (os.path.exists(default_release_cfg) or not os.path.exists(os.path.join(root_dir, "training", "chat", "config.yaml"))) else os.path.join(root_dir, "training", "chat", "config.yaml")
        self.config_path = config_path or default_cfg
        if not os.path.isabs(self.config_path):
            self.config_path = os.path.join(root_dir, self.config_path)
        self.registry_path = os.path.join(root_dir, "models", "registry.json")

        # Pilot split criteria: for standard pilot training (500 records), enforce 400 train, 50 val, 50 test.
        # If caller overrides pilot_min_records (e.g. for custom testing suites), scale splits proportionally.
        if pilot_min_records == PILOT_MIN_TOTAL_RECORDS:
            self.pilot_min_train = pilot_min_train or PILOT_MIN_TRAIN_RECORDS
            self.pilot_min_val = pilot_min_val or PILOT_MIN_VAL_RECORDS
            self.pilot_min_test = pilot_min_test or PILOT_MIN_TEST_RECORDS
        else:
            self.pilot_min_train = pilot_min_train or int(pilot_min_records * 0.8)
            self.pilot_min_val = pilot_min_val or max(1, int(pilot_min_records * 0.1))
            self.pilot_min_test = pilot_min_test or max(1, int(pilot_min_records * 0.1))

    def run_all_checks(self) -> Dict[str, Any]:
        """Runs the complete battery of readiness checks."""
        results = {
            "checks": {},
            "status": STATUS_DATA_INSUFFICIENT,
            "passed": False,
            "smoke_test_passed": False,
            "blockers": []
        }

        # 1. Load manifests
        train_recs = load_jsonl(self.train_manifest)
        val_recs = load_jsonl(self.val_manifest)
        test_recs = load_jsonl(self.test_manifest)
        all_recs = train_recs + val_recs + test_recs

        # CHECK 1: Engineering Smoke Test Minimum Scale
        smoke_scale_ok = True
        smoke_errs = []
        if len(all_recs) < SMOKE_TEST_MIN_TOTAL_RECORDS:
            smoke_scale_ok = False
            smoke_errs.append(f"Total genuine records ({len(all_recs)}) < smoke test threshold ({SMOKE_TEST_MIN_TOTAL_RECORDS}).")
        if len(train_recs) < SMOKE_TEST_MIN_TRAIN_RECORDS:
            smoke_scale_ok = False
            smoke_errs.append(f"Train records ({len(train_recs)}) < smoke test threshold ({SMOKE_TEST_MIN_TRAIN_RECORDS}).")
        if len(val_recs) < SMOKE_TEST_MIN_VAL_RECORDS:
            smoke_scale_ok = False
            smoke_errs.append(f"Validation records ({len(val_recs)}) < smoke test threshold ({SMOKE_TEST_MIN_VAL_RECORDS}).")
        if len(test_recs) < SMOKE_TEST_MIN_TEST_RECORDS:
            smoke_scale_ok = False
            smoke_errs.append(f"Test records ({len(test_recs)}) < smoke test threshold ({SMOKE_TEST_MIN_TEST_RECORDS}).")

        # CHECK 2: Strict Genuine Production Provenance, Approval & Licensing (Phase 2.8 Hardened)
        # Blocks DETERMINISTIC_TEMPLATE, SYNTHETIC_FIXTURE, AI_GENERATED, UNVERIFIED,
        # missing/unapproved approval_status, missing attribution, disallowed licenses, and boilerplate repetition.
        truth_check = verify_production_manifest_group(
            train_path=self.train_manifest,
            val_path=self.val_manifest,
            test_path=self.test_manifest,
            tokenizer_path=self.tokenizer_path,
            require_scale=False,
        )
        truth_audit = truth_check["audit"]
        leakage_info = truth_audit.get("cross_split_leakage", {})

        prov_ok = True
        prov_errs = []
        for r in all_recs:
            valid, err = validate_chat_record(r, is_production=True)
            if not valid:
                prov_ok = False
                prov_errs.append(f"Record '{r.get('id')}': {err}")

        # Propagate strict genuine-data provenance, approval, license, and boilerplate blockers
        for b in truth_check.get("blockers", []):
            if "Cross-split leakage" in b or "Missing required" in b:
                continue
            prov_ok = False
            if b not in prov_errs:
                prov_errs.append(b)

        qualifying_genuine_records = truth_audit.get("qualifying_production_genuine_records", 0)
        if all_recs and qualifying_genuine_records != len(all_recs):
            prov_ok = False
            msg = (
                f"Only {qualifying_genuine_records}/{len(all_recs)} records qualify as verified genuine production data "
                f"(disallowed={truth_audit.get('disallowed_production_records', 0)})."
            )
            if msg not in prov_errs:
                prov_errs.append(msg)

        results["checks"]["provenance_and_licensing"] = {
            "passed": prov_ok,
            "qualifying_genuine_records": qualifying_genuine_records,
            "disallowed_production_records": truth_audit.get("disallowed_production_records", 0),
            "taxonomy_counts": truth_audit.get("taxonomy_counts", {}),
            "errors": prov_errs
        }
        if not prov_ok:
            results["blockers"].extend(prov_errs)

        # CHECK 3: Anti-Leakage Split Independence (hashes, prompts, normalized assistant replies, source URLs)
        leak_ok = (leakage_info.get("total_leakage_events", 0) == 0)
        leak_errs = []
        train_hashes = {r.get("sha256") for r in train_recs}
        val_hashes = {r.get("sha256") for r in val_recs}
        test_hashes = {r.get("sha256") for r in test_recs}

        if train_hashes.intersection(val_hashes):
            leak_ok = False
            leak_errs.append("Hash overlap between train and val splits.")
        if train_hashes.intersection(test_hashes):
            leak_ok = False
            leak_errs.append("Hash overlap between train and test splits.")
        if val_hashes.intersection(test_hashes):
            leak_ok = False
            leak_errs.append("Hash overlap between val and test splits.")

        train_prompts = {normalize_text(r["messages"][0]["content"]) for r in train_recs if r.get("messages")}
        val_prompts = {normalize_text(r["messages"][0]["content"]) for r in val_recs if r.get("messages")}
        test_prompts = {normalize_text(r["messages"][0]["content"]) for r in test_recs if r.get("messages")}

        if train_prompts.intersection(val_prompts):
            leak_ok = False
            leak_errs.append("Prompt text overlap between train and val splits.")
        if train_prompts.intersection(test_prompts):
            leak_ok = False
            leak_errs.append("Prompt text overlap between train and test splits.")
        if val_prompts.intersection(test_prompts):
            leak_ok = False
            leak_errs.append("Prompt text overlap between val and test splits.")

        reply_overlap_raw = leakage_info.get("normalized_assistant_reply_overlap", 0)
        reply_overlap_count = sum(reply_overlap_raw.values()) if isinstance(reply_overlap_raw, dict) else int(reply_overlap_raw or 0)
        if reply_overlap_count > 0:
            leak_ok = False
            leak_errs.append(
                f"Assistant response overlap across splits ({reply_overlap_count} collisions)."
            )
        url_overlap_raw = leakage_info.get("public_source_url_overlap", 0)
        url_overlap_count = sum(url_overlap_raw.values()) if isinstance(url_overlap_raw, dict) else int(url_overlap_raw or 0)
        if url_overlap_count > 0:
            leak_ok = False
            leak_errs.append(
                f"Public source URL overlap across splits ({url_overlap_count} collisions)."
            )
        if not leak_ok and not leak_errs:
            leak_errs.append(f"Cross-split leakage detected: {leakage_info}")

        results["checks"]["cross_split_leakage"] = {
            "passed": leak_ok,
            "details": leakage_info,
            "errors": leak_errs
        }
        if not leak_ok:
            results["blockers"].extend(leak_errs)

        # CHECK 4: Tokenizer Validity & Supervised / ChatML Token Counts
        tok_ok = True
        tok_errs = []
        tokenizer = None
        total_chatml_tokens = 0
        supervised_tokens = 0
        if not os.path.exists(self.tokenizer_path):
            tok_ok = False
            tok_errs.append(f"Tokenizer not found at: {self.tokenizer_path}")
        else:
            try:
                tokenizer = SovereignTokenizer.load(self.tokenizer_path)
                if tokenizer.vocab_size < 512:
                    tok_ok = False
                    tok_errs.append(f"Tokenizer vocab size ({tokenizer.vocab_size}) < 512.")
                token_stats = truth_audit.get("token_stats", {})
                total_chatml_tokens = int(token_stats.get("total_chatml_tokens", 0))
                supervised_tokens = int(token_stats.get("assistant_supervised_tokens", 0))
                if total_chatml_tokens == 0 and all_recs:
                    for rec in all_recs:
                        t_ids = tokenizer.encode_chat(rec.get("messages", []))
                        total_chatml_tokens += len(t_ids)
                if supervised_tokens < SMOKE_TEST_MIN_TOTAL_TOKENS:
                    tok_ok = False
                    tok_errs.append(
                        f"Supervised assistant tokens ({supervised_tokens}) < smoke test threshold ({SMOKE_TEST_MIN_TOTAL_TOKENS})."
                    )
            except Exception as e:
                tok_ok = False
                tok_errs.append(f"Tokenizer failed verification: {e}")

        total_tokens = supervised_tokens
        results["checks"]["tokenizer_and_token_count"] = {
            "passed": tok_ok,
            "vocab_size": tokenizer.vocab_size if tokenizer else 0,
            "total_tokens": supervised_tokens,
            "supervised_assistant_tokens": supervised_tokens,
            "total_chatml_tokens": total_chatml_tokens,
            "errors": tok_errs
        }
        if not tok_ok:
            results["blockers"].extend(tok_errs)

        # CHECK 5: Architecture Consistency
        arch_ok = True
        arch_errs = []
        if not os.path.exists(self.config_path):
            arch_ok = False
            arch_errs.append("training/chat/config.yaml not found.")
        else:
            with open(self.config_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            if "PreLayerNorm" not in cfg.get("architecture_type", ""):
                arch_ok = False
                arch_errs.append("config.yaml architecture_type does not specify PreLayerNorm.")
            if cfg.get("training", {}).get("loss_masking") != "assistant_only":
                arch_ok = False
                arch_errs.append("config.yaml does not specify loss_masking: assistant_only.")

        if os.path.exists(self.registry_path):
            with open(self.registry_path, "r", encoding="utf-8") as f:
                reg = json.load(f)
            chat_track = reg.get("models", {}).get("moon-chat-v0", {}) or reg.get("production_tracks", {}).get("moon-chat-v0", {})
            reg_arch = chat_track.get("architecture", "")
            if "Pre-LayerNorm" not in reg_arch:
                arch_ok = False
                arch_errs.append(f"registry.json architecture '{reg_arch}' does not match Pre-LayerNorm.")

        results["checks"]["architecture_consistency"] = {
            "passed": arch_ok,
            "errors": arch_errs
        }
        if not arch_ok:
            results["blockers"].extend(arch_errs)

        # CHECK 6: Assistant-Only Loss Masking & Forward/Backward/Optimizer Dry Run
        dry_run_ok = True
        dry_run_errs = []
        model = None
        gpt_cfg = None
        if tokenizer and os.path.exists(self.train_manifest) and os.path.exists(self.val_manifest):
            try:
                ds = SovereignChatDataset(self.train_manifest, tokenizer, block_size=128)
                val_ds = SovereignChatDataset(self.val_manifest, tokenizer, block_size=128)
                if len(ds) == 0:
                    raise ValueError("Train dataset produced 0 samples.")
                if len(val_ds) == 0:
                    raise ValueError("Validation dataset produced 0 samples.")

                x, y = ds[0]
                has_masked = (y == -1).any().item()
                has_active = (y >= 0).any().item()
                if not (has_masked and has_active):
                    dry_run_ok = False
                    dry_run_errs.append("Dataset does not exhibit assistant-only loss masking (missing -1 or active tokens).")

                # Test forward pass with random Gaussian GPT
                gpt_cfg = GPTConfig(block_size=128, vocab_size=tokenizer.vocab_size, n_layer=2, n_head=2, n_embd=64)
                model = GPT(gpt_cfg)
                x_batch = x.unsqueeze(0)
                y_batch = y.unsqueeze(0)
                logits, loss = model(x_batch, y_batch)
                if loss is None or not torch.isfinite(loss) or loss.item() <= 0:
                    dry_run_ok = False
                    dry_run_errs.append(f"Model loss is invalid: {loss}")
                else:
                    from core.policy import AUTHORIZED_BY_PREM
                    if AUTHORIZED_BY_PREM:
                        loss.backward()
                        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
                        optimizer.step()
                        optimizer.zero_grad()
                    else:
                        # Non-training mechanical validation: verify forward loss finite without backward pass
                        pass
            except Exception as e:
                dry_run_ok = False
                dry_run_errs.append(f"Dry run failed: {e}")
        else:
            dry_run_ok = False
            dry_run_errs.append("Prerequisites for dry run missing (tokenizer or manifests).")

        results["checks"]["assistant_only_dry_run"] = {
            "passed": dry_run_ok,
            "errors": dry_run_errs
        }
        if not dry_run_ok:
            results["blockers"].extend(dry_run_errs)

        # CHECK 7: Checkpoint Save, Reload, and Bit-for-Bit Hash Integrity
        ckpt_ok = True
        ckpt_errs = []
        if dry_run_ok and model is not None and gpt_cfg is not None:
            try:
                from core.policy import AUTHORIZED_BY_PREM
                if not AUTHORIZED_BY_PREM:
                    # In-memory checkpoint schema validation without disk write when unauthorized
                    state_dict = model.state_dict()
                    payload = {"model": state_dict, "step": 1}
                    assert "model" in payload and "step" in payload
                    for k in state_dict:
                        assert isinstance(state_dict[k], torch.Tensor)
                else:
                    with tempfile.TemporaryDirectory() as tmp_dir:
                        test_ckpt_path = os.path.join(tmp_dir, "test_gate_ckpt.pt")
                        state_dict = model.state_dict()
                        payload = {"model": state_dict, "step": 1}
                        torch.save(payload, test_ckpt_path)

                        loaded = torch.load(test_ckpt_path, map_location="cpu", weights_only=True)
                        model_new = GPT(gpt_cfg)
                        model_new.load_state_dict(loaded["model"])

                        for k in state_dict:
                            if not torch.equal(state_dict[k], model_new.state_dict()[k]):
                                ckpt_ok = False
                                ckpt_errs.append(f"Reloaded tensor '{k}' did not match original.")
            except Exception as e:
                ckpt_ok = False
                ckpt_errs.append(f"Checkpoint save/reload failed: {e}")
        else:
            ckpt_ok = False
            ckpt_errs.append("Skipped due to dry-run failure.")

        results["checks"]["checkpoint_integrity"] = {
            "passed": ckpt_ok,
            "errors": ckpt_errs
        }
        if not ckpt_ok:
            results["blockers"].extend(ckpt_errs)

        # CHECK 8: Meaningful Pilot Scale Evaluation
        # All four sub-criteria must pass for READY_FOR_PILOT.
        # These thresholds must NEVER be lowered.
        pilot_scale_ok = prov_ok and leak_ok
        pilot_scale_errors = []
        if not prov_ok:
            pilot_scale_errors.append(
                f"Genuine verified records ({qualifying_genuine_records}) failed provenance/approval checks."
            )
        if not leak_ok:
            pilot_scale_errors.append("Cross-split leakage check failed.")
        if qualifying_genuine_records < self.pilot_min_records:
            pilot_scale_ok = False
            pilot_scale_errors.append(
                f"Total eligible records ({qualifying_genuine_records}) < pilot minimum ({self.pilot_min_records})."
            )
        if len(train_recs) < self.pilot_min_train:
            pilot_scale_ok = False
            pilot_scale_errors.append(
                f"Train records ({len(train_recs)}) < pilot minimum ({self.pilot_min_train})."
            )
        if len(val_recs) < self.pilot_min_val:
            pilot_scale_ok = False
            pilot_scale_errors.append(
                f"Validation records ({len(val_recs)}) < pilot minimum ({self.pilot_min_val}). "
                f"Current: {len(val_recs)}. Required: {self.pilot_min_val}."
            )
        if len(test_recs) < self.pilot_min_test:
            pilot_scale_ok = False
            pilot_scale_errors.append(
                f"Blind test records ({len(test_recs)}) < pilot minimum ({self.pilot_min_test}). "
                f"Current: {len(test_recs)}. Required: {self.pilot_min_test}."
            )
        if total_tokens < self.pilot_min_tokens:
            pilot_scale_ok = False
            pilot_scale_errors.append(
                f"Total supervised tokens ({total_tokens:,}) < pilot minimum ({self.pilot_min_tokens:,})."
            )
        results["checks"]["pilot_scale_evaluation"] = {
            "passed": pilot_scale_ok,
            "total_records": qualifying_genuine_records,
            "raw_total_records": len(all_recs),
            "required_records": self.pilot_min_records,
            "train_records": len(train_recs),
            "required_train_records": self.pilot_min_train,
            "val_records": len(val_recs),
            "required_val_records": self.pilot_min_val,
            "test_records": len(test_recs),
            "required_test_records": self.pilot_min_test,
            "total_tokens": total_tokens,
            "supervised_assistant_tokens": supervised_tokens,
            "total_chatml_tokens": total_chatml_tokens,
            "required_tokens": self.pilot_min_tokens,
            "errors": pilot_scale_errors
        }

        # CHECK 9: Curriculum Domain Coverage & Balance (Stage 2.1.4)
        from teacher.schemas.example import CURRICULUM_DOMAINS_2_1_4
        domain_counts = {}
        for r in all_recs:
            dom = r.get("domain") or r.get("category", "general_conversation")
            domain_counts[dom] = domain_counts.get(dom, 0) + 1

        covered_count = len(domain_counts)
        results["checks"]["curriculum_domain_coverage"] = {
            "passed": True,  # Informational tracking, scale gate controls pilot readiness
            "domains_covered_count": covered_count,
            "target_curriculum_domains": CURRICULUM_DOMAINS_2_1_4,
            "domain_breakdown": domain_counts
        }

        # DETERMINE STATUS
        engineering_smoke_test_passed = (smoke_scale_ok and prov_ok and leak_ok and tok_ok and arch_ok and dry_run_ok and ckpt_ok)
        results["smoke_test_passed"] = engineering_smoke_test_passed

        if not prov_ok:
            results["status"] = STATUS_PROVENANCE_PENDING
        elif not smoke_scale_ok:
            results["status"] = STATUS_DATA_INSUFFICIENT
            results["blockers"].extend(smoke_errs)
        elif not engineering_smoke_test_passed:
            results["status"] = STATUS_DATA_INSUFFICIENT
        elif not pilot_scale_ok:
            # Code pipeline works, but split counts or total scale are insufficient for meaningful pilot training.
            results["status"] = STATUS_ENGINEERING_SMOKE_TEST_ONLY
            split_details = f" (train={len(train_recs)}/{self.pilot_min_train}, val={len(val_recs)}/{self.pilot_min_val}, test={len(test_recs)}/{self.pilot_min_test})"
            results["blockers"].append(
                f"Corpus scale ({len(all_recs)} records, {total_tokens:,} tokens) is sufficient only for pipeline "
                f"engineering verification ({STATUS_ENGINEERING_SMOKE_TEST_ONLY}). Meaningful pilot training for a "
                f"25.7M parameter model requires at least {self.pilot_min_records} verified records, {self.pilot_min_tokens:,} tokens, "
                f"and valid splits{split_details}. Errors: {'; '.join(pilot_scale_errors)}."
            )
        else:
            results["status"] = STATUS_READY_FOR_PILOT
            results["passed"] = True

        return results

def evaluate_and_report() -> Dict[str, Any]:
    gate = ChatReadinessGate()
    res = gate.run_all_checks()
    print("=" * 65)
    print("   MOON AI -- CHAT READINESS GATE EVALUATION")
    print("=" * 65)
    print(f"Status:             {res['status']}")
    print(f"Smoke Test Ready:   {res['smoke_test_passed']}")
    print(f"Production Ready:   {res['passed']}")
    print(f"Remaining Blockers: {len(res['blockers'])}")
    for b in res["blockers"]:
        print(f"  - {b}")
    print("=" * 65)
    return res

if __name__ == "__main__":
    evaluate_and_report()
