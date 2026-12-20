# Moon AI — Phase 3.4c Open Education & Hindi/Multilingual Expansion Report

> **Generated (UTC):** `2026-12-20T16:40:51.904725+00:00` | **Starting Commit:** `39b0984f9d64d8ceac7b48fc0e95876f6bfe5213` (`feature/phase-3-4-corpus-expansion`)
> **New Branch:** `feature/phase-3-4c-open-education` | **Worktree:** `D:\Downloads\linkden post\ai-phase-3-4c` | **Policy:** `STRICT_SOVEREIGN_RANDOM_INIT_ONLY` | **`AUTHORIZED_BY_PREM`:** `False`
> **Status:** Zero documents approved. Zero tokenizer/shards/checkpoints built. Human-review docket ready with all reviewer fields blank.

## 1. Baseline 399-Candidate Preservation

- Copied & verified exact match vs `D:\Downloads\linkden post\ai-phase-3-4`: **`399 / 399`** (`missing: 0`, `metadata_changed: 0`, `snapshot_sha256_mismatches: 0`).

## 2. Combined Corpus Summary

| Cohort | Docs | UTF-8 Bytes | Chars | Words | `QUALIFIED_RECOMMENDATION` | `HOLD` | `REJECTED_RECOMMENDATION` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **New Open Education (Permissive)** (`CC-BY-4.0` / `MIT`) | 165 | 2,620,300 | 2,616,621 | 364,962 | 165 | 0 | 0 |
| **New Wikimedia Hindi & Marathi** (Separate `CC-BY-SA-4.0`) | 42 | 767,985 | 298,674 | 50,026 | 0 | 42 | 0 |
| **Combined Permissive Pool** (`CC-BY-4.0`, `MIT`, `BSD-3`, `Apache-2.0`) | 490 | 7,792,755 | 7,787,929 | 981,027 | 488 | 2 | 0 |
| **Combined Separate Share-Alike Pool** (`CC-BY-SA-4.0`) | 116 | 2,882,042 | 2,119,168 | 337,914 | 0 | 116 | 0 |
| **Total Combined Staging** | **606** | **10,674,797** | **9,907,097** | **1,318,941** | **488** | **118** | **0** |

## 3. Quality, Integrity & Distribution Findings

- **Open-ed batch execution:** `165` downloaded, `0` failed/rejected
- **Wikimedia HI/MR batch execution:** `42` downloaded, `3` failed/rejected
- **Snapshots verified:** `606/606` | **Normalized SHA-256 verified:** `606/606` | **Secrets:** `0`
- **Exact duplicates:** `0` (cross-source: `0`) | **Near-dup LSH pairs:** `0` (cross-source: `0`) | **Split anomalies:** `0`
- **Permissive source concentration:** `{'unique_groups': 39, 'top_group': 'gh_pallets_click', 'top_group_docs': 25, 'top_group_share_pct': 5.1, 'hhi': 0.0342}`
- **Languages:** `{'en': 540, 'hi': 47, 'mr': 19}`
- **Subjects:** `{'computer_science': 285, 'mathematics': 114, 'physics': 73, 'biology': 66, 'general_technical': 14, 'chemistry': 23, 'general_science': 19, 'engineering': 12}`
- **Licenses:** `{'BSD-3-Clause': 205, 'MIT': 148, 'Apache-2.0': 28, 'CC-BY-SA-4.0': 116, 'CC-BY-4.0': 109}`
- **Hard rejects:** `0` | **Conservative keyword holds:** `2`

## 4. Excluded During Live License & Provenance Audit

- `openstax/osbooks-university-physics-bundle` — Actual LICENSE is CC-BY-NC-SA-4.0 (NonCommercial prohibited).
- `openstax/osbooks-chemistry-bundle` — Actual LICENSE is CC-BY-NC-SA-4.0 (NonCommercial prohibited).
- `openstax/osbooks-biology-bundle` — Actual LICENSE is CC-BY-NC-SA-4.0 (NonCommercial prohibited).
- `openstax/osbooks-calculus-bundle` — Actual LICENSE is CC-BY-NC-SA-4.0 (NonCommercial prohibited).
- `openstax/osbooks-astronomy` — Actual LICENSE is CC-BY-NC-SA-4.0 (NonCommercial prohibited).
- `harvard-edge/cs249r_book` — Actual LICENSE.md is CC-BY-NC-SA-4.0 / CC-BY-NC-ND-4.0 (prohibited).
- `AllenDowney/ThinkStats2` — Actual LICENSE is GPL-3.0 (not on approved allowlist).
- `d2l-ai/d2l-en` — Actual LICENSE is CC-BY-SA-4.0 (kept out of permissive batch).
- `microsoft/*-For-Beginners/translations/{hi,mr}/` — READMEs confirm translations maintained via Azure Co-op Translator (automated AI translation prohibited!).
- `samir2692087/ScienceShastra-AI-Agent` — AI content generator (prohibited).

## 5. Official Stage A Gap & Human-Review Docket

- **Approved documents:** `0` / `1,000` (gap: `1,000` approved docs)
- **Actual tokenizer-derived tokens:** `null` / `5,000,000` (unmeasured until human approval + train-only fit)
- **Human-review docket:** `data/reports/phase_3_4c_human_review_docket.json` and `.md`

## 6. Unresolved Questions & Recommended Next Phase

- Permissive (non-SA) Hindi & Marathi original textbooks remain at 0 documents; StoryWeaver (Pratham Books, CC-BY-4.0 for books; videos/readalongs are CC-BY-NC-ND-4.0) is the strongest future candidate if official access and chapter-level licensing permit.
- All 116 Wikimedia CC-BY-SA-4.0 articles (EN/HI/MR) remain strictly segregated on HOLD pending owner/legal share-alike decision.
- The Carpentries repositories are dual-licensed (prose CC-BY-4.0, code MIT); human reviewers should confirm embedded figure/third-party exclusions during docket review.
- 2 permissive candidates held conservatively for keyword context review (listed in integrity_and_quality.permissive_keyword_holds).

**Next phase:** Phase 3.5 — First Human Review Batch & Repository-Grouped Approved Manifests (starting with permissive CC-BY-4.0 + MIT + BSD-3-Clause/Apache-2.0 docket items), plus investigating StoryWeaver CC-BY-4.0 access for genuine permissive Hindi/Marathi prose.
