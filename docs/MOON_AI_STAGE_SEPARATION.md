# Moon AI — Learning Stage Separation Architecture (Phase 3.0+)

**Chief ML Systems Architect:** Prem Gaikwad (India)  
**Active Ownership Policy:** `STRICT_SOVEREIGN_RANDOM_INIT_ONLY`  
**Execution Gate:** `core.policy.AUTHORIZED_BY_PREM = False` (All production training locked until authorized)

---

## 1. Why Stage Separation Matters

A tiny multi-turn chat SFT corpus (currently 22 approved pilot records / 9,445 ChatML tokens) cannot teach a randomly initialized transformer broad language competence, factual world knowledge, syntax across programming languages, or mathematical fluency.

Conflating **foundation pretraining** with **instruction fine-tuning (SFT)** previously distorted readiness reporting and starved raw language modeling. Moon AI cleanly separates five explicit learning stages:

| Stage | Track / Directory | Data Format & Supervision | Loss Objective | Sovereign Governance Boundary |
| :--- | :--- | :--- | :--- | :--- |
| **Stage A: Raw-Text Causal Pretraining** | `datasets/pretrain/` & `training/pretrain/` | Approved, open-licensed plain-text books, encyclopedia articles, verified permissively licensed source files, and sovereign prose separated by `<|endoftext|>`. | Causal next-token prediction over **all non-pad tokens** with document-boundary attention masking (`doc_ids`). | 100% random Gaussian init $\mathcal{N}(0, 0.02^2)$; human-approved docs only; zero synthetic/teacher text; train-only BPE fit. |
| **Stage B: Supervised Instruction Fine-Tuning (SFT)** | `datasets/chat/` & `training/chat/` | Multi-turn ChatML dialogues (`<|im_start|>role\ncontent<|im_end|>`). | **Assistant-only** loss masking (`user` & headers masked `-1`; `assistant` content supervised). | Starts from Stage A sovereign checkpoint (or random scratch for pilot tests); requires >= 500 records / >= 100k supervised tokens for pilot readiness. |
| **Stage C: Coding Specialization & Sandbox Verification** | `training/code/` (planned), `sandbox/` | Verified MIT/Apache-2.0/BSD/CustomSovereign Python, JavaScript, HTML/CSS repositories and unit-tested patches. | Causal FIM / multi-file code prediction + AST & isolated sandbox execution pass rates. | Executed in `sandbox/code_sandbox.py` (never trusted blind execution without OS isolation); evaluated on real tests rather than syntax alone. |
| **Stage D: Verified Reasoning & Tool Use** | `evaluation/intelligence/` | Deterministic math derivations, symbolic logic proofs, debugging diagnostics, structured JSON, tool routing schemas. | Step-verified exact derivations & schema/tool call correctness without unverified teacher APIs. | Evaluates deterministic exact verifiers; zero hardcoded scores. |
| **Stage E: Multimodal Generation Tracks** | `training/image/` & `training/video/` | Verified genuinely photographed/filmed image & video manifests (`datasets/manifests/{image,video}_*.jsonl`). | Latent diffusion MSE (2D UNet) & spatiotemporal diffusion (3D UNet). | Procedural/synthetic visual fixtures isolated to `synthetic_*_dev.jsonl`; currently 0 genuine production samples (`DATA_INSUFFICIENT`). |

---

## 2. Explicit Scale Honesty: Engineering Pilot vs. General Capability

- **Engineering Pilot Floor (`500` chat records / `100,000` supervised tokens):** Sufficient to verify end-to-end training mechanics, loss convergence on small sequences, checkpoint serialization, and pipeline regression checks on a single Google Colab Free T4 GPU. **It is NOT sufficient for fluent general conversation, deep coding, or reasoning competence.**
- **Meaningful Stage A Sovereign Pretraining Targets (25M–124M Scratch Models):**
  - Chinchilla compute-optimal rule of thumb ($\approx 20 \times \text{parameters}$ tokens):
    - **25M–30M Pilot Model:** Requires **~500M – 1B approved raw tokens** (2,500x–5,000x larger than 200k tokens) for coherent general English/code grammar.
    - **86M–124M Baseline Model:** Requires **~1.7B – 2.5B approved raw tokens**, moving beyond Colab Free T4 single-session training (~50–150+ hours on A100/L4 class GPUs depending on precision and batch throughput).
- Moon AI **never** claims frontier capability from pilot infrastructure readiness or deployment passes.
