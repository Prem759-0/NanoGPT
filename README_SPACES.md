---
title: Moon AI Backend
emoji: 🚀
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Moon AI Sovereign FastAPI Backend

Production Docker backend for Moon AI hosted on Hugging Face Spaces (`sdk: docker`, `app_port: 7860`).

## Runtime Architecture & Guarantees
- **API Server**: `uvicorn webapp.main:app --host 0.0.0.0 --port 7860`
- **Health Check**: `GET /api/health` returns liveness (`status: "ok"`) and honest neural readiness (`model_status: "MODEL_NOT_READY"`).
- **Authentication**: Fail-closed server-side Clerk JWT verification (`CLERK_ISSUER`, `CLERK_JWKS_URL` / `CLERK_JWT_PUBLIC_KEY`).
- **CORS Policy**: Explicit allowlist configured via `MOON_CORS_ORIGINS` (wildcards prohibited with credentials).
- **Database**: External PostgreSQL configured via `DATABASE_URL` (recommended for persistent production sessions).
- **Sovereign Policy**: `STRICT_SOVEREIGN_RANDOM_INIT_ONLY` with `AUTHORIZED_BY_PREM = False`.
