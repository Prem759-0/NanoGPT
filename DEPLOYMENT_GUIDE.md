# 🚀 Moon AI: Complete Production Deployment Guide

This guide will walk you through deploying **Moon AI** to the cloud so it runs at lightning speed (1–2 second responses) with **zero load on your laptop**.

---

## 🏛️ System Architecture

```
[ User Mobile / Laptop Browser ]
              │
              ▼
   [ Vercel Edge Network ]
   (Frontend: React + Vite + Clerk Auth)
   URL: https://moon-ai.vercel.app
              │
              │ REST API Calls (VITE_API_URL)
              ▼
    [ Cloud GPU Backend ]
   (FastAPI + Python + CUDA / NVIDIA GPU)
   • Free Colab T4 GPU (via ngrok)
   • Hugging Face Spaces Docker
   • RunPod / Render Cloud Pod
```

---

## Part 1: Deploy Frontend to Vercel (Free)

1. **Push your code to GitHub**:
   If not already pushed, commit and push your repo to GitHub:
   ```bash
   git add .
   git commit -m "Configure Vercel and CORS for cloud deployment"
   git push origin main
   ```

2. **Open Vercel**:
   * Go to [vercel.com](https://vercel.com) and Sign In (with GitHub).
   * Click **"Add New..."** → **"Project"**.
   * Import your **`NanoGPT`** / Moon AI repository.

3. **Configure Project Settings**:
   * **Framework Preset**: `Vite`
   * **Root Directory**: Click *Edit* and select **`frontend`** (Important!).
   * **Build Command**: `npm run build`
   * **Output Directory**: `dist`

4. **Add Environment Variables**:
   Under **Environment Variables**, add:
   * `VITE_CLERK_PUBLISHABLE_KEY`: `pk_test_your_clerk_publishable_key_here`
   * `VITE_API_URL`: `https://a7006418-moon-ai-backend.hf.space` *(direct HTTPS Hugging Face Docker FastAPI origin; see [HUGGINGFACE_DOCKER_DEPLOYMENT_RUNBOOK.md](docs/HUGGINGFACE_DOCKER_DEPLOYMENT_RUNBOOK.md))*

5. Click **"Deploy"**!
   * Within 60 seconds, your frontend will be live at `https://your-app-name.vercel.app`!

---

## Part 2: Deploy Backend on Cloud GPU (Free via Google Colab + ngrok)

Because 7.6B models need an NVIDIA GPU to respond in seconds, you can run the backend for **100% free** using Google Colab's cloud GPU:

1. Open [Google Colab](https://colab.research.google.com).
2. Upload and open the provided notebook:
   **[`Deploy_Moon_AI_Cloud_GPU.ipynb`](file:///d:/Downloads/linkden%20post/ai/Deploy_Moon_AI_Cloud_GPU.ipynb)**
3. Go to **Runtime** → **Change runtime type** → Select **T4 GPU**.
4. Get a free ngrok token:
   * Sign up free at [ngrok.com](https://dashboard.ngrok.com/signup).
   * Copy your **Authtoken** from the ngrok dashboard.
   * Paste it into Step 5 in the Colab notebook.
5. Click **Run All** in Google Colab.
6. The notebook will display your public HTTPS backend link:
   ```
   🚀 MOON AI PUBLIC CLOUD BACKEND URL:
   https://xxxx-xx-xx-xx.ngrok-free.app
   ```

---

## Part 3: Connect Frontend to Backend

1. Go back to your [Vercel Dashboard](https://vercel.com).
2. Click your project → **Settings** → **Environment Variables**.
3. Configure:
   * **Key**: `VITE_API_URL` → **Value**: `https://a7006418-moon-ai-backend.hf.space`
   * **Key**: `VITE_CLERK_PUBLISHABLE_KEY` → **Value**: your Clerk `pk_*` publishable key
4. On Hugging Face Space `a7006418/moon-ai-backend`, ensure `MOON_CORS_ORIGINS` and `CLERK_AUTHORIZED_PARTIES` contain your exact Vercel origin (e.g. `https://moon-ai.vercel.app`) alongside `CLERK_ISSUER` and `DATABASE_URL`.
5. Go to Vercel **Deployments** → Click **"Redeploy"**.

---

## Alternative Backend: Hugging Face Spaces (24/7 Docker Hosting)

If you prefer 24/7 hosting without keeping Colab open, follow the full Phase 2.9.3.3 runbook in [`docs/HUGGINGFACE_DOCKER_DEPLOYMENT_RUNBOOK.md`](docs/HUGGINGFACE_DOCKER_DEPLOYMENT_RUNBOOK.md):
1. Target a Hugging Face **Docker Space** (`sdk: docker`, `app_port: 7860`) using [`README_SPACES.md`](README_SPACES.md), [`Dockerfile`](Dockerfile), [`.dockerignore`](.dockerignore), and [`requirements-webapp.txt`](requirements-webapp.txt).
2. Configure required Space Secrets/Variables (`MOON_ENV=production`, `MOON_CORS_ORIGINS`, `CLERK_ISSUER`, `CLERK_JWKS_URL`, `CLERK_AUTHORIZED_PARTIES`, and external Neon `DATABASE_URL`).
3. Validate locally with `python scripts/stage_hf_space.py --dry-run` and deploy deliberately via manual `workflow_dispatch` in [`.github/workflows/sync_to_hf.yml`](.github/workflows/sync_to_hf.yml) (never push secrets or `.env` files).
