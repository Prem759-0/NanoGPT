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
- **Role:** Real-time automatic web discovery, multi-source retrieval, and evidence-grounded verification.
- **Crucial Architectural Principle:** **Browsing itself is a deterministic tool subsystem connected to Moon Chat, NOT a trained generative language model.** Moon's own foundation weights remain `MODEL_NOT_READY` (`AUTHORIZED_BY_PREM = False`); retrieved evidence is summarized deterministically with citations rather than claiming neural reasoning.
- **Current Milestone Status (Phase 2.9.2 — Automatic Web Search, Multi-Source Research & Unified Chat Experience):**
  - **Implemented & Unit-Tested:**
    - **Automatic Intent Router (`core/tools/web/intent.py`):** Deterministic multi-signal routing separating normal local chat (greetings, concepts, math, coding, creative prompts) from direct URL/YouTube/Reddit inspection, contextual session follow-ups, and live web search / multi-source research without requiring a separate Moon Web model or modal.
    - **Provider-Independent Search Subsystem (`core/tools/web/search.py`, `search_providers/`):** Supports `BraveSearchProvider` (`BRAVE_SEARCH_API_KEY`), `SearXNGSearchProvider` (`SEARXNG_URL` + optional `SEARXNG_ALLOW_LOCALHOST`), `CuratedNewsRSSProvider` (official India/World/Tech RSS feeds & HN Algolia API), and `OfficialRegistrySearchProvider` (`npm` Registry JSON, PyPI JSON, GitHub Releases Atom, arXiv Atom, Wikimedia Action API), with URL SSRF filtering, canonicalization, date validation, deduplication, and domain-diversity ranking (`ranking.py`, `source_registry.py`, `query_planner.py`).
    - **Multi-Source Research & Grounded Comparison (`core/tools/web/research.py`):** Bounded parallel SSRF-safe extraction across `WebPageReader`, `YouTubeReader`, and `RedditReader` (`reddit.py`), cross-source corroboration/conflict checks, explicit `full_article` vs `snippet_only` vs `transcript_only` vs `community_discussion` distinction, and per-user/session isolated follow-up synthesis.
    - **Streaming Progress API & Unified React Chat UI (`webapp/main.py`, `frontend/src/App.jsx`):** `POST /api/chat/stream` (SSE real stage events with `AbortController` cancel support), `GET /api/web/providers`, `POST /api/web/search`, `POST /api/web/read-reddit`, expandable source citation cards, Markdown heading/blockquote rendering, retry action, and removal of the required Moon Web model selector / primary URL button clutter.
  - **Live Verified (No-Key Compliant Public Endpoints):**
    - Verified live HTTP 200 discovery & extraction across curated India/World/Tech RSS feeds (`The Hindu`, `The Indian Express`, `LiveMint`, `TechCrunch`, `NPR`, `BBC India/World`), `HN Algolia`, `npm`, `PyPI`, `GitHub Releases`, `arXiv`, `Wikimedia Action API`, official Python docs/PEPs, and YouTube TimedText captions.
  - **Not Configured by Default (Backend Env Only):**
    - `BRAVE_SEARCH_API_KEY` and `SEARXNG_URL` are not hardcoded or preconfigured. Open-web search adapters are implemented and tested via deterministic fixtures; queries outside zero-key curated feeds/registries return `SEARCH_PROVIDER_NOT_CONFIGURED` honestly rather than fabricating open-web search results.
  - **Not Implemented Yet (Deferred to Phases 2.9.3+):**
    - Connection of multi-step web evidence into Moon's own sovereign neural transformer weights (blocked until training is authorized and completed under `AUTHORIZED_BY_PREM = False`), and deeper autonomous Phase 2.9.3 multi-hop research workflows.
  - **Known Provider & Technical Limitations:**
    - Zero JavaScript execution (JS-rendered SPAs like raw BBC article HTML yield snippet-only or `EXTRACTION_EMPTY`).
    - Paywalls, login gates, CAPTCHAs, private YouTube videos, and HTTP 403 endpoints (including unauthenticated `reddit.com/*.json` when rate-limited/blocked) fail closed cleanly without bypass.
    - YouTube inspection reads captions/transcripts only (`visual_frames_watched = False`).
    - Summary/comparison synthesis is deterministic and model-independent — NOT equivalent to GPT, Claude, or Gemini neural reasoning.
- **Architectural Flow:**
  ```
  Normal Chat Composer ──► Automatic Intent Classifier (intent.py)
                                │
             ┌──────────────────┼──────────────────────┐
             ▼                  ▼                      ▼
       Normal Local       Direct URL / YT /      Web Search / Research Plan
       Tools / Notice     Reddit Reader          (query_planner.py + search.py)
                                                        │
                                                        ▼
                                          Parallel SSRF-Safe Extraction (research.py)
                                          + <untrusted_external_content> Sanitization
                                                        │
                                                        ▼
                                          Cross-Source Comparison & Cited Answer (POST SSE)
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
2. **Phase 2.7 / 2.9.1 / 2.9.2 (Automatic Web Search, Multi-Source Research & Unified Chat):**
   - **Phase 2.7 (Completed):** Anti-SSRF URL/DNS-pinning guard (`ssrf_guard.py`) and hardened streaming `SafeHTTPClient` (`client.py`).
   - **Phase 2.9.1 (Completed — URL & YouTube Vertical Slice):** Website `WebPageReader`, `YouTubeReader`, `<untrusted_external_content>` prompt-injection isolation, grounded synthesis, and URL/YouTube API routes.
   - **Phase 2.9.2 (Completed — Automatic Search & Research Experience):** Context-aware automatic routing (`intent.py`), provider-independent search engine (`search.py`, `BraveSearchProvider`, `SearXNGSearchProvider`, `CuratedNewsRSSProvider`, `OfficialRegistrySearchProvider`), query planning & deduplication/ranking (`query_planner.py`, `ranking.py`, `source_registry.py`), `RedditReader` (`reddit.py`), `MultiSourceResearcher` (`research.py`) with real POST-SSE streaming (`POST /api/chat/stream`) and unified chat UI with citation cards, cancellation, and retry.
   - **Remaining Future Scope (Phases 2.9.3–2.9.5 / 3.0):** Deeper autonomous multi-hop research workflows, wiring retrieved evidence into the sovereign Moon neural model once `AUTHORIZED_BY_PREM = True` training completes (`MODEL_NOT_READY`).
3. **Phase 3.0 (Sovereign Pre-Training Pilot):**
   - Authorized launch of 25.7M Moon Foundation Model from pure random Gaussian scratch on authenticated T4 GPU.
   - Full evaluation suite execution and validation against independent baselines.
4. **Phase 3.5 (Multimodal Visual & Video Scaling):**
   - Train Moon Vision diffusion backbone.
   - Scale Moon Video spatiotemporal diffusion model toward Higgsfield-grade cinematic motion generation.
