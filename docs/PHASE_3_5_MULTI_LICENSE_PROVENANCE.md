# Moon AI — Phase 3.5 Multi-License Provenance Specification

> **Ownership Policy:** `STRICT_SOVEREIGN_RANDOM_INIT_ONLY` | **`AUTHORIZED_BY_PREM`:** `False`
> **Scope:** Engineering provenance mechanism only — **not legal advice** and **does not grant automatic approval**.

## 1. Why This Feature Was Necessary

During the Phase 3.5 manual review audit of Candidate 1 (`oe34c_python_novice_infl_01_intro`), Moon AI confirmed that The Carpentries repositories use a **dual license** inside a single `LICENSE.md`:

- **Instructional prose & teaching material:** `CC-BY-4.0`
- **Example programs & code snippets:** `MIT`

Previously, `datasets/pretrain/schema.py` validated only a single scalar `license_id`, `audit_pretrain_corpus()` aggregated only primary `license_id` counts, and `training/pretrain/dataset.py` emitted `doc_offsets.jsonl` without license or attribution metadata. That caused secondary component licenses (such as `MIT` example code) and verbatim notice obligations to be dropped downstream.

## 2. Backward-Compatible Schema (`datasets/pretrain/schema.py`)

Existing top-level fields remain unchanged and mandatory:

- `license_id` (primary compatibility license, e.g. `"CC-BY-4.0"`)
- `license_url`
- `attribution_required`
- `attribution_text`
- `share_alike_required`
- `license_evidence`

An **optional** structured field `license_components` may be attached to mixed-license documents (when omitted, older single-license records validate identically to before):

```json
{
  "license_components": [
    {
      "component_id": "instructional_prose",
      "scope": "instructional_material",
      "license_id": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "source_evidence_url": "https://github.com/.../blob/<sha40>/LICENSE.md",
      "attribution_required": true,
      "attribution_text": "...",
      "notice_text": "...",
      "included_in_training_text": true,
      "share_alike_required": false
    }
  ]
}
```

### Validation Rules (`validate_license_components()` & `validate_excluded_assets()`)

Fail-closed whenever `"license_components"` is present on a record:

1. Must be a **non-empty** list of JSON objects (explicit `[]` or `null` fails).
2. Unknown keys inside component objects are rejected (no silent stripping).
3. `component_id` must match `^[a-z0-9][a-z0-9_-]{0,63}$` and be unique within the document.
4. `scope` must be an actual string in `VALID_LICENSE_COMPONENT_SCOPES` (malformed types such as `[]`, `{}`, `None`, or `123` fail cleanly without `TypeError`):
   `instructional_material`, `example_programs_and_code`, `prose_and_documentation`, `source_code`, `reference_data`, `excluded_embedded_asset`.
5. `license_id` is checked against `PRETRAIN_APPROVED_LICENSES` and `PRETRAIN_PROHIBITED_LICENSES`; `NC`, `ND`, proprietary, and unknown identifiers are rejected.
6. **Mandatory component-level `share_alike_required` bool:** every component must declare an explicit boolean `share_alike_required`. Share-alike licenses (`CC-BY-SA-4.0`, etc.) must set `True`; non-share-alike licenses (`CC-BY-4.0`, `MIT`, etc.) must set `False`.
7. **Primary / component consistency:** the document's scalar primary `license_id` must match at least one component's `license_id` (without double-counting the primary license as an extra component).
8. **Document-level aggregate share-alike semantics:** top-level `share_alike_required` represents the aggregate requirement across the primary license **and every component where `included_in_training_text is True`**. If any included component requires share-alike, top-level `share_alike_required` must be `True` (validation fails closed otherwise). Components explicitly excluded from training text (`included_in_training_text=False`) do not independently trigger the aggregate flag.
9. `license_url` and `source_evidence_url` must be actual `str` values passing URI validation (`https`, `http`, or `sovereign`) — non-string types (`None`, numbers, lists, dicts) are rejected without coercion.
10. `attribution_required` and `included_in_training_text` must be booleans.
11. Non-empty `attribution_text` is mandatory when `attribution_required=True`.
12. Non-empty `notice_text` is mandatory for `NOTICE_REQUIRED_LICENSES` (`MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `Apache-2.0`, `ISC`, `PSF-2.0`) when `included_in_training_text=True`.

Optional `excluded_assets` records explicitly document referenced assets (such as SVG diagram binaries) that are **not** included in the staged dataset or snapshot and have **not** been independently license-verified. When present, `validate_excluded_assets()` requires a non-empty list of objects with known keys only, non-empty string `reference`, boolean `included_in_dataset` (must be `False`), and boolean `license_verified`. `build_document_license_metadata()` raises `ValueError` instead of silently dropping malformed `license_components` or `excluded_assets`.

Older single-license records omitting `license_components` and `excluded_assets` validate identically to before.

## 3. Primary vs Component Licenses & Pending Warnings in Audits (`datasets/pretrain/pipeline.py`)

`audit_pretrain_corpus()` keeps document-level and component-level counts strictly separate to prevent double-counting:

- `license_distribution` — existing document-level count by primary `license_id` (1 count per approved document).
- `license_component_distribution` — count of `license_components` records per component `license_id` across approved documents.
- `documents_with_multiple_license_components` — count of approved documents containing more than one component.
- `pending_license_component_distribution` / `pending_documents_with_multiple_license_components` — equivalent staging-queue visibility.
- `candidates_requiring_share_alike_review` — counts pending candidates flagged at top level, via `license_evidence.share_alike_review_required`, **or** via any included share-alike component (`included_in_training_text=True`), without double-counting the same document.
- `pending_license_component_warnings` & `pending_license_component_warning_count` — explicit read-only diagnostics identifying `doc_id` and `component_index` for invalid/empty/non-list `license_components`, non-dict entries, or schema validation errors in pending candidates (never silently skipped or auto-repaired).

## 4. Document Offsets Preserve Provenance (`training/pretrain/dataset.py`)

`build_doc_offset_record()` attaches a self-contained `license_metadata` object (built by `build_document_license_metadata()` in `schema.py`) to every row of `doc_offsets.jsonl`, carrying:

- Primary `license_id`, `license_url`, `attribution_required`, `attribution_text`, `share_alike_required`
- `evidence_url`, `verification_method`, `human_verified`
- Full `license_components` list (when present)
- Full `excluded_assets` list (when present)

All existing offset fields (`local_doc_idx`, `doc_id`, `source_id`, `document_group_id`, `shard_index`, `shard_token_start`, `token_count`) remain unchanged.

## 5. Manual Review & Safety Policy

- **No auto-inference:** `datasets/pretrain/acquisition.py` does not guess secondary licenses from repository names.
- **No bulk edits or approvals:** Only `oe34c_python_novice_infl_01_intro` received `license_components` metadata; the other 96 Carpentries candidates are inventoried read-only in `data/reports/phase_3_5_carpentries_inventory.{json,md}` and require individual file-level review.
- **Human gate preserved:** Secondary license metadata never sets `human_verified=True` or bypasses `scripts/review_pretrain_corpus.py approve --reviewer ... --notes ... --confirm-license-verified`.
- **Policy unchanged:** `STRICT_SOVEREIGN_RANDOM_INIT_ONLY`, `AUTHORIZED_BY_PREM = False`. No tokenizer, shards, checkpoints, or training updates are created by this mechanism.
