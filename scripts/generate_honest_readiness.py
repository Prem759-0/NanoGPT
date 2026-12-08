#!/usr/bin/env python3
"""
scripts/generate_honest_readiness.py
Generates data/reports/moon_phase3_readiness_report.json honestly across Stages A, B, C, and corpus supply.
"""
from __future__ import annotations

import json
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from datasets.readiness.honest_readiness import generate_honest_readiness_report


def main():
    report = generate_honest_readiness_report()
    print("=" * 72)
    print("  MOON AI -- HONEST MULTI-STAGE TRAINING READINESS REPORT (PHASE 3.0.1)")
    print("=" * 72)
    print(f"Capability Status:          {report['capability_assessment']['current_model_capability']}")
    print(f"Stage A Raw Pretrain:       {report['stage_a_pretraining']['status']} (approved={report['stage_a_pretraining']['approved_documents']} docs)")
    print(f"Stage A Tokenizer Status:   {report['tokenizer_status']['stage_a_tokenizer_build_status']}")
    print(f"Stage A Binary Shards:      {report['tokenized_shard_status']['status']}")
    print(f"Stage B Chat SFT:           {report['stage_b_chat_sft']['status']} (approved={report['stage_b_chat_sft']['approved_genuine_records']}, supervised_tokens={report['stage_b_chat_sft']['assistant_supervised_tokens']})")
    print(f"Stage C Coding:             {report['stage_c_coding']['status']} (genuine={report['stage_c_coding']['genuine_train_records'] + report['stage_c_coding']['genuine_val_records']})")
    print(f"Authorized by Prem:         {report['owner_authorization']['authorized_by_prem']}")
    print(json.dumps({"blockers": report["blockers"]}, indent=2))


if __name__ == "__main__":
    main()
