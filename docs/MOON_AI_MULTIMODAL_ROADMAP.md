# Moon AI — Multimodal Platform Roadmap & Canonical Architecture
### Sovereign Foundation Models, Specialist Engines, Agentic Web Intelligence & Capability Progression

**Chief ML Systems Architect & Repository Owner:** Prem Gaikwad (India 🇮🇳)  
**Ownership Policy:** `STRICT_SOVEREIGN_RANDOM_INIT_ONLY`  
**Training Authorization:** `AUTHORIZED_BY_PREM = False` (Hard-Locked across all pipelines)  
**Date:** November 2026 (Phase 2.6.4.13 Canonical Milestone)

---

## 1. THE SOVEREIGN VISION: BEYOND A TEXT CHATBOT

Moon AI is designed as a unified, autonomous, multimodal intelligence platform coordinating eleven (11) core capability modules under the direct command of **Moon Platform** and **Moon Core**:

```
                              +--------------------+
                              |   MOON PLATFORM    |
                              | Unified Interface  |
                              +--------------------+
                                         │
                              +--------------------+
                              |     MOON CORE      |
                              | Unified Dispatcher |
                              +--------------------+
                                         │
     ┌───────────────┬───────────────────┼───────────────────┬───────────────┐
     │               │                   │                   │               │
     ▼               ▼                   ▼                   ▼               ▼
+----------+   +-----------+       +-----------+       +-----------+   +-----------+
|   MOON   |   |   MOON    |       | MOON WEB  |       |   MOON    |   |   MOON    |
|FOUNDATION|   |   CHAT    |       |INTELLIGENCE       |   CODE    |   | DOCUMENTS |
+----------+   +-----------+       +-----------+       +-----------+   +-----------+
     │               │                   │                   │               │
     ▼               ▼                   ▼                   ▼               ▼
+----------+   +-----------+       +-----------+       +-----------+   +-----------+
|   MOON   |   |   MOON    |       |   MOON    |       |   MOON    |   |   MOON    |
|  VISION  |   |   VIDEO   |       |   VOICE   |       |  AGENTS   |   |  MEMORY   |
+----------+   +-----------+       +-----------+       +-----------+   +-----------+
```

### Core Sovereign Invariant:
- **Zero Third-Party Pretrained Weights:** All weights initialize strictly from pure random Gaussian distributions (`random_gaussian_scratch`).
- **Zero Teacher-Distilled Weights:** No teacher models, foundation models, or third-party checkpoints are permitted into runtime weights.
- **Zero External Generative AI APIs:** All reasoning, generation, and inference are self-hosted and independently evaluated.
- **Fail-Closed Launch Control:** All training pipelines are locked under `AUTHORIZED_BY_PREM = False`.

---

## 2. THE ELEVEN PLANNED CAPABILITY MODULES

### 1. Moon Foundation Model (Priority 1)
- **Role:** The foundational bedrock of the Moon AI ecosystem.
- **Focus:** 100% self-owned architecture, scratch Gaussian initialization, and independently evaluated pre-training.
- **Architecture:** Causal Decoder-Only Transformer (25.7M parametersNon-Embedding non-sparse architecture, Pre-LayerNorm, GELU activation, rotary/learned positional encodings).
- **Evaluation Gate:** Evaluated strictly against deterministic benchmarks without external foundation model teachers.
- **Status:** `ARCHITECTURE_VERIFIED` (Mechanical validation passed, production training hard-locked under `AUTHORIZED_BY_PREM = False`).

### 2. Moon Chat
- **Role:** Conversational intelligence, multi-turn reasoning, and contextual synthesis.
- **Focus:** Deep reasoning, contextual follow-ups, step-by-step problem breakdown, and instruction following.
- **Context Handling:** Integrated with Moon Memory and scratchpad reasoning contexts.
- **Status:** `INTERFACE_ESTABLISHED` (Mechanical pipeline verified).

### 3. Moon Web Intelligence
- **Role:** Real-time web discovery, live-source comprehension, and objective fact verification.
- **Crucial Architectural Principle:** **Browsing itself is a tool system connected to Moon, NOT a separate foundation model.**
- **Current Milestone Status (Phase 2.9.1 — Working URL & YouTube Content Reader Vertical Slice):**
  - **Implemented & Wired End-to-End:**
    - **SSRF & Network Isolation Layer:** `core/tools/web/ssrf_guard.py` and `core/tools/web/client.py` (IPv4/IPv6 CIDR blacklists, DNS pinning against rebinding, strict redirect validation up to 3 hops, TLS verification, 2 MB stream cap, connect/read timeouts, bounded `get()` and `post_json()`).
    - **Untrusted Content Prompt-Injection Boundary:** `core/tools/web/prompt_guard.py` (`wrap_untrusted_content`, `sanitize_untrusted_text`, `<untrusted_external_content>` isolation, delimiter spoofing neutralization).
    - **Website URL Reading & Content Extraction:** `core/tools/web/extractor.py` (`WebPageReader` pure-Python HTML DOM extraction stripping scripts/nav/footer/ads, plain text/markdown/JSON/CSV/XML/RSS + basic uncompressed literal-text PDF extraction, 16,000-char limit, paywall/login/empty-SPA detection).
    - **YouTube Transcript & Metadata Reader:** `core/tools/web/youtube.py` (`YouTubeReader` extracting captions/transcripts via SSRF-safe InnerTube ANDROID JSON + HTML fallback & XML TimedText parser without downloading full video files or bypassing login/DRM, reporting manual vs auto-generated ASR, languages, timestamps, and incomplete flags).
    - **Model-Independent Grounded Synthesis & Backend API:** `core/tools/web/grounded_answer.py`, `POST /api/web/read-url`, `POST /api/web/read-youtube`, and URL/YouTube intent handling in `POST /api/chat`, plus React UI panel/citations (`frontend/src/App.jsx`).
  - **Not Yet Implemented (Deferred beyond Phase 2.9.1):**
    - General Web Search (`search.py`), autonomous multi-source query planning/discovery, Reddit thread ingestion (`reddit.py`), autonomous multi-step Research Agent synthesis, and trained neural model tool-calling (`MODEL_NOT_READY` / `AUTHORIZED_BY_PREM = False`).
  - **Known Provider & Technical Limitations:**
    - Static HTTP retrieval only — JavaScript-rendered SPAs execute zero JS and return `EXTRACTION_EMPTY`.
    - Paywalls, login gates, CAPTCHAs, and age/private restrictions are never bypassed (`PAYWALL_OR_GATED` / `LOGIN_REQUIRED`).
    - YouTube reader interprets text captions/transcripts only — video frames are **not** watched; videos with disabled, private, age-gated, or rate-limited captions report explicit unavailability rather than guessing.
    - Compressed PDF object streams or scanned image-only PDFs may return empty extracted text.
- **Architectural Flow:**
  ```
  User URL / Prompt ──► FastAPI / Moon Chat Intent Router (or Web Modal)
                             │
                             ├─► [SafeHTTPClient] (SSRF Guard + DNS Pinning + 2MB Cap)
                             │        │
                             │        ▼
                             │   [Extractor / YouTube Reader] (No JS Execution, Timestamped Captions)
                             │        │
                             │        ▼
                             │   [Prompt Guard] (<untrusted_external_content> Sanitization)
                             │        │
                             ▼        ▼
                         Grounded Citation Synthesizer (Distinguishes Facts vs Interpretation)
                             │
                             ▼
                         Response with Clickable Verified Source URLs & Honest Failure Reporting
  ```

### 4. Moon Code
- **Role:** Autonomous software engineering and code intelligence.
- **Focus:** Multi-language code generation, algorithmic optimization, bug diagnosis, repository-level structural analysis, test synthesis, and refactoring.
- **Sandbox Integration:** Executed and validated inside Moon's isolated execution sandbox (`sandbox/code_sandbox.py`) with strict timeout, memory, and process isolation.
- **Status:** `ARCHITECTURE_DEFINED`.

### 5. Moon Documents
- **Role:** Deep document comprehension, structured extraction, and automated publication.
- **Focus:** Parsing, summarization, and report generation across PDF, DOCX, XLSX, CSV, and Markdown.
- **Output:** Native generation of structured technical reports, executive briefs, and mathematical audits with formal LaTeX equations.
- **Status:** `PROVIDER_CONNECTED`.

### 6. Moon Vision
- **Role:** Visual intelligence and spatial scene comprehension.
- **Focus:** Image understanding, visual question answering, diagram parsing, and future independently developed image generation.
- **Architecture:** Latent Diffusion (MoonUNet2D + MoonImageAutoencoder, 23.7M parameters).
- **Sovereign Invariant:** No third-party image checkpoints (e.g. Stable Diffusion weights). Trained strictly from scratch on verified datasets.
- **Status:** `ARCHITECTURE_DEFINED`.

### 7. Moon Video
- **Role:** Spatiotemporal cinematic generation and dynamic video comprehension.
- **Focus:** Text-to-video synthesis, image-to-video dynamics, temporal consistency, camera motion control.
- **Product Ambition:** High-fidelity, cinematic spatiotemporal dynamics comparable to **Higgsfield AI**.
- **Architecture:** Spatiotemporal Diffusion (MoonUNet3D + MoonVideoAutoencoder, 17.0M parameters).
- **Status:** `ARCHITECTURE_DEFINED`.

### 8. Moon Voice
- **Role:** Auditory perception and natural speech synthesis.
- **Focus:** Fast, low-latency speech-to-text recognition and expressive, human-like text-to-speech generation.
- **Operation:** Local acoustic model processing with streaming audio buffers, zero cloud voice API leakage.
- **Status:** `PLANNED`.

### 9. Moon Agents
- **Role:** Autonomous planning, tool orchestration, and multi-step task execution.
- **Focus:** Goal decomposition, tool selection, iterative execution loops, fail-safe permission gates, and automated self-verification of output against ground truth.
- **Security:** Granular user confirmation before file modifications, network requests, or environment changes.
- **Status:** `ARCHITECTURE_DEFINED`.

### 10. Moon Memory
- **Role:** Persistent, privacy-preserving user context and personalization.
- **Focus:** Long-term memory across sessions, user preferences, project context, and interaction history.
- **Privacy Boundary:** Decoupled from model weights (`core/memory/user_memory.py`). Stored in local, isolated, user-approved storage with sensitive credential filtering. Memory is never trained into weights without explicit user donation consent (`moon-learning-donation-v1`).
- **Status:** `ACTIVE_ISOLATED`.

### 11. Moon Platform
- **Role:** The unified operating environment and operational command center.
- **Focus:** Unified web/desktop interface, enterprise privacy controls, security auditing, real-time telemetry, model versioning, continuous automated regression testing, and 100% supported offline/local execution.
- **Status:** `ACTIVE_DEVELOPMENT`.

---

## 3. MULTIMODAL PROGRESSION PHASES

```
Phase 2.6 (Current)   Phase 2.7             Phase 3.0             Phase 3.5
┌─────────────────┐   ┌─────────────────┐   ┌─────────────────┐   ┌─────────────────┐
│ Sovereign Core  │──►│ Web Intelligence│──►│ Multimodal      │──►│ Autonomous      │
│ & Training Gate │   │ & Code Sandbox  │   │ Foundation Model│   │ Agent Fleet     │
│ Decoupling      │   │ Automation      │   │ (Vision/Video)  │   │ & Higgsfield    │
└─────────────────┘   └─────────────────┘   └─────────────────┘   └─────────────────┘
```

1. **Phase 2.6 (Current — Security & Gate Hardening):**
   - 100% parameter and buffer freezing in mechanical validation.
   - Mutual exclusivity of `dry_run` and `smoke_test`.
   - Defense-in-depth optimizer barrier blocking unauthorized execution.
   - 501+ automated regression and security tests passing.
2. **Phase 2.7 / 2.9.1 (Web Intelligence Foundation & Vertical Slice):**
   - **Phase 2.7 (Completed):** Anti-SSRF URL/DNS-pinning guard (`ssrf_guard.py`) and hardened streaming `SafeHTTPClient` (`client.py`).
   - **Phase 2.9.1 (Completed — URL & YouTube Vertical Slice):** Pure-Python website `WebPageReader` (`extractor.py`), `YouTubeReader` transcript/caption reader (`youtube.py`), `<untrusted_external_content>` prompt-injection sanitizer (`prompt_guard.py`), grounded answer synthesizer (`grounded_answer.py`), FastAPI endpoints (`/api/web/read-url`, `/api/web/read-youtube`, `/api/chat`), and React modal + citations UI.
   - **Remaining Future Scope (Not Implemented Yet):** Web search (`search.py`), Reddit reader (`reddit.py`), multi-source research synthesizer, and autonomous neural-model tool invocation after authorized training.
3. **Phase 3.0 (Sovereign Pre-Training Pilot):**
   - Authorized launch of 25.7M Moon Foundation Model from pure random Gaussian scratch on authenticated T4 GPU.
   - Full evaluation suite execution and validation against independent baselines.
4. **Phase 3.5 (Multimodal Visual & Video Scaling):**
   - Train Moon Vision diffusion backbone.
   - Scale Moon Video spatiotemporal diffusion model toward Higgsfield-grade cinematic motion generation.
