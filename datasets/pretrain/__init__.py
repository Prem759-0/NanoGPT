"""
datasets/pretrain
Sovereign Raw-Text Pretraining Corpus Pipeline (Stage A).
Chief ML Systems Architect: Prem Gaikwad (India)
Ownership Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY
"""
from datasets.pretrain.schema import (
    APPROVAL_STATUS_APPROVED,
    APPROVAL_STATUS_PENDING,
    APPROVAL_STATUS_REJECTED,
    PRETRAIN_APPROVED_LICENSES,
    PRETRAIN_PROHIBITED_LICENSES,
    compute_normalized_sha256,
    compute_raw_sha256,
    compute_word_shingles,
    normalize_pretrain_text,
    shingle_jaccard_similarity,
    validate_pretrain_document,
)
from datasets.pretrain.dedup import (
    MinHashLSHIndex,
    compute_minhash_signature,
    minhash_estimated_jaccard,
)
from datasets.pretrain.pipeline import (
    PretrainCorpusPipeline,
    assign_document_group_split,
    audit_pretrain_corpus,
    iter_pretrain_manifest,
)

__all__ = [
    "APPROVAL_STATUS_APPROVED",
    "APPROVAL_STATUS_PENDING",
    "APPROVAL_STATUS_REJECTED",
    "PRETRAIN_APPROVED_LICENSES",
    "PRETRAIN_PROHIBITED_LICENSES",
    "MinHashLSHIndex",
    "compute_normalized_sha256",
    "compute_raw_sha256",
    "compute_word_shingles",
    "normalize_pretrain_text",
    "shingle_jaccard_similarity",
    "validate_pretrain_document",
    "PretrainCorpusPipeline",
    "assign_document_group_split",
    "audit_pretrain_corpus",
    "iter_pretrain_manifest",
]
