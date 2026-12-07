# Moon AI — Hardware, Compute & Storage Cost Planning Blueprint
### Practical Infrastructure Sizing for Sovereign Scratch Pretraining (Stage A), SFT (Stage B) & Multimodal Engines

**Project Architect:** Prem Gaikwad (India)  
**Active Ownership Policy:** `STRICT_SOVEREIGN_RANDOM_INIT_ONLY` (Zero Teacher Distillation, Zero External Weights)  
**Date:** December 2026  
**Document Revision:** 2.0.0 (Phase 3.0 Sovereign Pretraining Alignment)

---

> [!IMPORTANT]
> **Policy Supersession Notice:** Legacy references in v1.0.0 to `TEACHER_STUDENT_RANDOM_INIT` and Kimi K3.1 Pro API distillation are **superseded and prohibited** under the active `STRICT_SOVEREIGN_RANDOM_INIT_ONLY` policy (`core/policy.py`). All active training stages start exclusively from random Gaussian weights $\mathcal{N}(0, 0.02^2)$ trained on verified, open-licensed or owner-authored sovereign corpora.

---

## 1. EXECUTIVE SUMMARY & INFRASTRUCTURE PRINCIPLES

Moon AI is engineered to transition from a focused conversational pilot to a full-scale multimodal intelligence platform (Chat, Code, Image, Video, Documents, Research, and Core Orchestration).

To achieve maximum cost efficiency and accessibility for the project, infrastructure is planned across practical tiers:
1. **Tier 1 (Zero-Cost Baseline)**: Local Windows Laptop (development, unit tests, schema validation) + Google Colab Free T4 (pilot student training and engineering verification).
2. **Tier 2 (Affordable Cloud Compute)**: Google Colab Pro / Pro+ ($10 - $50/mo) with NVIDIA L4 (24GB) or A100 (40GB) for accelerated student training.
3. **Tier 3 (Production Cloud Serving)**: Hugging Face Spaces / Serverless GPU endpoints for public deployment.
4. **Tier 4 (Dedicated Multimodal Cluster)**: Multi-node A100/H100 clusters for large-scale video diffusion and foundation training.

---

## 2. SOVEREIGN DATA & TOKENIZER INFRASTRUCTURE SIZING (ZERO TEACHER API DISTILLATION)

> [!CAUTION]
> **Teacher API Distillation Prohibited:** Third-party teacher demonstration generation (such as Kimi K3.1 Pro API or Qwen-2.5-Coder outputs) is **disabled, quarantined, and rejected fail-closed** by active dataset gates (`datasets/chat/truth_audit.py`, `datasets/pretrain/schema.py`, `core/policy.py`).

### 2.1 Stage A Raw-Text Pretraining & Stage B SFT Corpus Scale Targets

| Learning Stage | Target Artifact | Pilot Threshold (Engineering Verification Only) | Meaningful General Competence Target (Chinchilla ~20N) | API / License Cost |
| :--- | :--- | :--- | :--- | :--- |
| **Stage A: Raw-Text Pretraining** | `datasets/pretrain/manifests/` | >= 1,000 docs / 5,000,000 raw tokens | **500,000,000 – 2,500,000,000+ approved open-licensed tokens** | **\$0.00** (open/public/owner corpora) |
| **Stage B: Chat Instruction SFT** | `datasets/manifests/prod_chat_*.jsonl` | >= 500 records / 100,000 supervised tokens | 10,000 – 100,000+ multi-turn curated verified examples | **\$0.00** (zero teacher APIs) |
| **Stage C: Coding Specialization** | `datasets/manifests/code_*.jsonl` | Executable verified MIT/Apache/BSD/CustomSovereign repos | Multi-million-token permissively licensed source code + sandbox tests | **\$0.00** |

### 2.2 Hardware Memory & Chinchilla Scaling Reality Check

> [!NOTE]
> **Engineering Pilot vs. Meaningful Pretraining:** A 16 GB NVIDIA T4 easily fits a 25M–30M parameter forward/backward step (~1.3–1.8 GB VRAM peak), making single-session **pipeline verification and small pilot SFT** feasible for \$0.00. However, pretraining a 30M scratch model to Chinchilla-optimal ~600M tokens takes ~15–20 hours on T4 or ~3–6 hours on A100/L4, while an 86M–124M model requires multi-billion tokens and L4/A100-class GPUs (`docs/MOON_AI_STAGE_SEPARATION.md`).

---

## 3. MOON STUDENT MODEL TRAINING (MOON CHAT & MOON CODE)

### 3.1 Pilot Model (25.7M Parameters)
- **Architecture**: 8 layers, 8 heads, 512 embedding dimension, 512 context window.
- **Hardware Target**: Google Colab Free NVIDIA T4 (15.3 GB VRAM).
- **Analytical Peak VRAM**: **1,312.1 MB** (8.5% utilization, 14,047.9 MB headroom).
- **OOM Risk**: `LOW` (Zero risk with batch size 4 and gradient accumulation 8).
- **Training Time (500 iters)**: 45–60 seconds on T4 GPU; 25–30 minutes on CPU.
- **Cost**: **\$0.00 (Free Colab)**.

### 3.2 Baseline Model (86.1M Parameters)
- **Architecture**: 12 layers, 12 heads, 768 embedding dimension, 1024 context window.
- **Hardware Target**: Google Colab Free NVIDIA T4 (15.3 GB VRAM).
- **Analytical Peak VRAM**: **2,730.3 MB** (17.8% utilization, 12,629.7 MB headroom).
- **OOM Risk**: `LOW`.
- **Training Time (2,000 iters)**: ~8–12 minutes on T4 GPU.
- **Cost**: **\$0.00 (Free Colab)**.

### 3.3 Intermediate Model (124M Parameters)
- **Architecture**: 12 layers, 12 heads, 768 embedding dimension, 2048 context window.
- **Hardware Target**: Google Colab T4 or L4 (24GB).
- **Analytical Peak VRAM**: ~4.2 GB VRAM.
- **Training Time (10,000 iters)**: ~45–60 minutes on T4; ~15 minutes on L4.
- **Cost**: **\$0.00 (Free T4) or ~\$1.00 (Colab Pro compute units)**.

---

## 4. MOON IMAGE & MOON VIDEO COMPUTE SIZING

### 4.1 Moon Image (Latent Diffusion — 23.7M Parameters)
- **Inference**: Can run in ~1.8 GB VRAM at 256x256 resolution on a local laptop (NVIDIA GTX/RTX) or Free Colab T4.
- **Training (100k steps)**: Requires ~6–8 GB VRAM. Feasible on Colab T4 over 4–6 hours.
- **Cost**: **\$0.00 (Free Colab)** or **\$5–10 on RunPod/Vast.ai RTX 4090**.

### 4.2 Moon Video (Spatiotemporal Diffusion — Ambition Comparable to Higgsfield AI)
- **Understanding Higgsfield Scale**: Commercial video generation models (like Higgsfield, Runway Gen-2, or Sora) employ multi-billion parameter 3D spatiotemporal transformers and latent video autoencoders trained on millions of high-resolution video clips with optical flow supervision.
- **Moon Video Phase 1 (16-frame 128x128 preview clip)**:
  - Architecture: MoonUNet3D (17.0M parameters).
  - VRAM: ~8.5 GB VRAM on Colab T4.
  - Compute: ~8 hours training on Colab T4.
- **Moon Video Phase 2 (720p 4-second video generation at 24fps)**:
  - Requires dedicated multi-GPU setup: 4x NVIDIA A100 (80GB) or 4x RTX 4090.
  - Training Cost: ~$150 – $400 on decentralized GPU clouds (RunPod/Lambda).

---

## 5. DOCUMENT PROCESSING & RESEARCH ENGINES

- **Moon Documents (PDF, DOCX, PPTX, XLSX, CSV)**:
  - Runs 100% on CPU using standard Python parsing and synthesis libraries (`pypdf`, `python-docx`, `python-pptx`, `openpyxl`).
  - Compute: Negligible (< 200 MB RAM, < 0.5s per document).
  - Cost: **\$0.00**.
- **Moon Research (Web Search, Citation Verification, Summarization)**:
  - Operates via agentic search and Moon Chat summarization.
  - Compute: Standard CPU/light GPU inference.
  - Cost: Free search APIs (DuckDuckGo / SearXNG) or low-cost search APIs ($5 / 10,000 queries).

---

## 6. PRACTICAL ENVIRONMENT FEASIBILITY MATRIX

| Environment | Supported Workloads | Unsupported Workloads | Monthly Cost |
| :--- | :--- | :--- | :--- |
| **Local Windows Laptop (16GB RAM, CPU / light GPU)** | Unit testing, frontend build, schema validation, document parsing, small CPU dry runs. | Live full model training, large video rendering. | **\$0.00** |
| **Google Colab Free (1x NVIDIA T4 16GB)** | Stage A pilot validation, Moon Chat Pilot (25.7M) SFT, Baseline (86.1M) short runs, Image pilot inference. | Large multi-billion-token pretraining, commercial high-res video generation. | **\$0.00** |
| **Google Colab Pro ($10/mo, L4 24GB / A100 40GB)** | 124M-350M Chat/Code training, Moon Image SFT training, short video clip training. | Large distributed multi-node pre-training. | **\$10.00 / mo** |
| **Hugging Face Spaces (Free / Basic GPU)** | Web backend deployment, live user chat demo, API hosting. | Heavy batch training runs. | **\$0.00 - \$9.00 / mo** |
| **Decentralized GPU Cloud (RunPod / Vast.ai RTX 4090)** | High-throughput video generation, fast image diffusion training. | None (highly cost-effective at $0.40/hr). | **Pay-as-you-go ($10-$50)** |

---

## 7. SUMMARY OF RECOMMENDATIONS

1. **Enforce strict sovereign random initialization (`STRICT_SOVEREIGN_RANDOM_INIT_ONLY`)** across all active datasets, tokenizers, and training loops — zero teacher API distillation or external weights.
2. **Collect and human-approve sovereign Stage A raw-text pretraining data (`datasets/pretrain/`)** before expecting general fluency or reasoning from SFT.
3. **Keep document processing completely local and CPU-bound** (\$0 cost).
4. **Advance Moon Video systematically**: master 16-frame architectural previews before renting expensive multi-A100 clusters.

