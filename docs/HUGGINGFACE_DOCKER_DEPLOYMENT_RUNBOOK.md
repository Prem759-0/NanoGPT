# Moon AI — Hugging Face Docker Deployment Runbook

> **Scope & Status**: This runbook covers the hardened FastAPI Docker backend (`webapp.main:app`) for Hugging Face Docker Spaces. Neural weights remain in honest `MODEL_NOT_READY` status (`STRICT_SOVEREIGN_RANDOM_INIT_ONLY`, `AUTHORIZED_BY_PREM = False`).

---

## 1. Space Architecture & Bundle Layout

The Hugging Face Docker Space builds directly from the repository `Dockerfile` on port `7860`:

- **Space Manifest**: [`README_SPACES.md`](../README_SPACES.md) (staged as root `README.md` with `sdk: docker`, `app_port: 7860`)
- **Container Definition**: [`Dockerfile`](../Dockerfile) (`python:3.11-slim`, CPU-only PyTorch, non-root `USER user`, `uvicorn webapp.main:app --host 0.0.0.0 --port 7860 --workers 1`, `HEALTHCHECK` on `/api/health`)
- **Build Context Filter**: [`.dockerignore`](../.dockerignore) (excludes `.git/`, `.env*`, SQLite `*.db`, checkpoints `*.pt`/`*.gguf`, `frontend/`, `tests/`, `docs/`, generated media, and legacy `app.py`)
- **Production Python Dependencies**: [`requirements-webapp.txt`](../requirements-webapp.txt) (audited FastAPI runtime deps without `transformers`, `gradio`, or `llama-cpp-python`)
- **Deterministic Stager**: [`scripts/stage_hf_space.py`](../scripts/stage_hf_space.py) (enforces strict file allowlist + blocklist + secret scan before any upload)

---

## 2. Production Configuration Contract (Vercel + Hugging Face + Clerk + Neon)

> **Routing Architecture**: Direct HTTPS browser requests from Vercel (`moon-ai.vercel.app`) to the Hugging Face Docker FastAPI origin (`https://a7006418-moon-ai-backend.hf.space`). Vercel `vercel.json` / `frontend/vercel.json` only perform SPA catch-all rewrites (`/:path* -> /index.html`); local Vite dev routes `/api` and `/static` through `frontend/vite.config.js` proxy (`127.0.0.1:8000`).

### 2A. Vercel Frontend Environment Variables

Configure in **Vercel Project -> Settings -> Environment Variables** (NEVER put backend secrets, `sk_*` keys, DB URLs, or `HF_TOKEN` into `VITE_*` variables):

| Variable | Required | Production Value / Contract |
| --- | --- | --- |
| `VITE_CLERK_PUBLISHABLE_KEY` | Yes | Clerk publishable key (`pk_live_*` or `pk_test_*`; rejected if used as JWT) |
| `VITE_API_URL` | Yes | Exact HTTPS Hugging Face backend origin: `https://a7006418-moon-ai-backend.hf.space` |
| `VITE_TRUSTED_API_ORIGINS` | Optional | Comma-separated additional HTTPS trusted backend origins if overriding default Space URL |
| `VITE_DEV_AUTH_BYPASS` | Never in prod | Leave unset / `false`; permanently disabled in Vite production builds (`PROD === true`) |

### 2B. Hugging Face Backend Variables & Secrets (`a7006418/moon-ai-backend`)

Configure these in **Hugging Face Space -> Settings -> Variables and secrets**:

| Variable | Subsystem | Kind | Required | Value / Notes |
| --- | --- | --- | --- | --- |
| `MOON_ENV` | Backend Runtime | Variable | Yes | `production` (default in `Dockerfile`; disables dev auth bypass & enforces `CLERK_ISSUER`) |
| `MOON_CORS_ORIGINS` | CORS | Variable | Yes | Exact deployed Vercel origin(s), e.g. `https://moon-ai.vercel.app` (`*` is rejected) |
| `CLERK_ISSUER` | Clerk Auth | Variable | Yes | Exact Clerk instance issuer HTTPS URL; missing in production fails protected routes (`503`) |
| `CLERK_JWKS_URL` | Clerk Auth | Variable | Recommended | Explicit HTTPS JWKS URL (auto-derived from HTTPS `CLERK_ISSUER/.well-known/jwks.json` if omitted) |
| `CLERK_AUTHORIZED_PARTIES` | Clerk Auth | Variable | Recommended | Exact Vercel frontend origin(s) permitted in `azp` claim (e.g. `https://moon-ai.vercel.app`) |
| `CLERK_AUDIENCE` | Clerk Auth | Variable | Optional | Expected JWT `aud` claim if using a custom Clerk JWT template |
| `MOON_REQUIRE_CLERK_AUDIENCE` | Clerk Auth | Variable | Optional | Set `true` to fail closed (`503`) if `CLERK_AUDIENCE` is omitted |
| `MOON_REQUIRE_CLERK_AZP` | Clerk Auth | Variable | Optional | Set `true` to fail closed (`503`) if `CLERK_AUTHORIZED_PARTIES` is omitted |
| `DATABASE_URL` | Neon Postgres | Secret | Recommended | Neon PostgreSQL pooled URI (`?sslmode=require`); if unset, ephemeral local SQLite is used |
| `MOON_REQUIRE_DATABASE_URL` | Neon Postgres | Variable | Optional | Set `true` with `MOON_STRICT_PRODUCTION_STARTUP=true` to refuse boot without external DB |
| `BRAVE_SEARCH_API_KEY` | Web Search | Secret | Optional | Enables live open-web Brave search integration |
| `SEARXNG_URL` | Web Search | Variable | Optional | HTTPS SearXNG instance URL for metasearch |

> **Security Rule**: Never set `MOON_DEV_AUTH_BYPASS=true` in production Spaces. Runtime checks permanently disable it in production (`is_dev_auth_bypass_enabled() -> False`) and `validate_production_configuration()` flags it as invalid.

---

## 3. Manual CI Staging & Space Sync Workflow

[`sync_to_hf.yml`](../.github/workflows/sync_to_hf.yml) triggers **only via manual `workflow_dispatch`** (never automatically on push to `main` or feature branches) and is **strictly locked** to target Space `a7006418/moon-ai-backend` and approved branch `feature/phase-2-7-5-training-lock-audit-closure`. All dispatch inputs (`source_branch`, `expected_commit_sha`, `dry_run`, `confirm_deploy`) pass strictly via step `env:` variables into [`verify_hf_dispatch_env.py`](../scripts/verify_hf_dispatch_env.py) (zero `${{ ... }}` interpolation in shell scripts):

1. **Dry-run verification** (default `dry_run: true`):
   - Validates branch, SHA, input hygiene, and sovereign policy (`AUTHORIZED_BY_PREM is False`) via `python scripts/verify_hf_dispatch_env.py`
   - Executes `python scripts/stage_hf_space.py --dry-run` (whitelist excluding `datasets/staging/pending_review_queue.jsonl`, blocklist, YAML frontmatter, `Dockerfile`, and `secret_hygiene` scan)
   - Does not require `HF_TOKEN` or upload anything.
2. **Deliberate live deployment** (`dry_run: false`, `confirm_deploy: DEPLOY_HF_DOCKER`, `expected_commit_sha: <7-40 hex SHA>`):
   - Re-validates `GITHUB_SHA` against the operator-pinned `expected_commit_sha` via `verify_hf_dispatch_env.py`
   - Runs inside protected GitHub Environment `huggingface-production`
   - Fails non-zero (`exit 1`) if `HF_TOKEN` is missing
   - Stages verified files via `python scripts/stage_hf_space.py --output-dir /tmp/hf_space_bundle`
   - Uploads staged folder to locked `a7006418/moon-ai-backend` via `HfApi.upload_folder` (explicitly removing legacy `app.py`, `spaces_app.py`, `requirements.txt`, and `datasets/staging/*` if present).

Additionally, [`ci.yml`](../.github/workflows/ci.yml) executes `docker-release-candidate` on pushes/PRs: staging `/tmp/hf_space_bundle`, building `moon-ai-backend:rc` using the production `Dockerfile`, and running live container smoke probes via [`verify_docker_rc_container.py`](../scripts/verify_docker_rc_container.py) without pushing to any registry.

---

## 4. Verification Commands

### Local Pre-Deploy Checks

```bash
# 1. Validate whitelist bundle and scan staged files for secrets
python scripts/stage_hf_space.py --dry-run

# 2. Materialize bundle locally to inspect exact upload contents
python scripts/stage_hf_space.py --output-dir /tmp/hf_space_bundle

# 3. Local Docker image build & smoke test (requires Docker Desktop / Engine running)
docker build -t moon-ai-backend:rc /tmp/hf_space_bundle
python scripts/verify_docker_rc_container.py --image moon-ai-backend:rc --bundle-dir /tmp/hf_space_bundle
```

### Post-Deploy Endpoint Checks

```bash
# Public health check: expects HTTP 200, status="ok", model_status="MODEL_NOT_READY"
curl -fsS https://<your-space-subdomain>.hf.space/api/health

# Protected endpoint without token: expects HTTP 401 Unauthorized
curl -i https://<your-space-subdomain>.hf.space/api/sessions

# CORS preflight check for Vercel origin: expects Access-Control-Allow-Origin header match
curl -i -X OPTIONS https://<your-space-subdomain>.hf.space/api/chat \
  -H "Origin: https://<your-vercel-app>.vercel.app" \
  -H "Access-Control-Request-Method: POST"
```

---

## 5. Troubleshooting

- **Protected routes return `503 Service Unavailable`**:
  Check Space logs for `Runtime config incomplete`. Most commonly `CLERK_ISSUER` is missing or `CLERK_JWKS_URL` cannot reach Clerk's HTTPS JWKS endpoint.
- **Protected routes return `401 Invalid JWT issuer / audience / azp`**:
  Confirm `CLERK_ISSUER` matches the Clerk JWT `iss` claim exactly and `CLERK_AUTHORIZED_PARTIES` (if set) matches the frontend origin.
- **Browser blocks requests with CORS error**:
  Confirm `MOON_CORS_ORIGINS` contains the exact `https://...` Vercel origin (no trailing slash, no wildcard `*`).
- **Chat sessions disappear after Space restarts**:
  `DATABASE_URL` is unset and SQLite fell back to container-local storage. Set `DATABASE_URL` in HF Space Secrets to a rotated Neon PostgreSQL URL.
- **Chat responses report `MODEL_NOT_READY`**:
  Expected sovereign behavior until genuine datasets and owner-authorized training (`AUTHORIZED_BY_PREM = True`) produce a signed checkpoint.

---

## 6. Rollback Procedure

1. In GitHub Actions, run **Sync to Hugging Face Docker Space** against the prior known-good commit/branch, **or**
2. Open the Hugging Face Space **Files -> History** tab (`huggingface.co/spaces/<owner>/<space>/commits/main`) and revert the Space commit.

---

## 7. Owner-Only Actions Required Outside This Repo

These steps require Prem's GitHub, Hugging Face, Clerk, and Vercel account access and are **not** automated in code:

1. Create/configure GitHub Environment `huggingface-production` and store secret `HF_TOKEN` (fine-grained write token scoped only to the Space repo).
2. Configure Secrets & Variables on Hugging Face Space `a7006418/moon-ai-backend` (`MOON_CORS_ORIGINS`, `CLERK_ISSUER`, `CLERK_JWKS_URL`, `CLERK_AUTHORIZED_PARTIES`, `DATABASE_URL`, etc.).
3. Manually dispatch **Sync to Hugging Face Docker Space** (`dry_run: true` first to verify, then `dry_run: false` + `confirm_deploy: DEPLOY_HF_DOCKER`).
4. Verify Space build logs + `/api/health`, then update Vercel routing (`VITE_API_URL` / frontend proxy) in the dedicated frontend integration step.
