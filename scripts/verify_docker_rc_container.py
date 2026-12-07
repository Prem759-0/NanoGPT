#!/usr/bin/env python3
"""
scripts/verify_docker_rc_container.py
Live Docker Release Candidate runtime & bundle verification runner.

Verifies a locally built image from the staged Hugging Face bundle:
  1. Validates staged bundle directory invariants (Dockerfile, README.md, no staging/secrets/weights).
  2. Boots container under production defaults (non-root user 'user', uid 1000, port 7860).
  3. Verifies /api/health (MODEL_NOT_READY), /api/model-info, read-only /api/dataset/progress,
     fail-closed auth (401/503), X-User-Id spoof rejection, /api/self-train lock, and
     strict CORS origin allowlisting without wildcard '*' headers.
  4. Confirms zero checkpoint/training/optimizer artifacts written during container startup & probes.
  5. Prints container logs cleanly and always tears down temporary containers.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class ContainerSmokeError(RuntimeError):
    """Raised when staged bundle or running Docker container fails smoke assertions."""


def verify_staged_bundle_dir(bundle_dir: str) -> None:
    root = Path(bundle_dir).resolve()
    if not root.is_dir():
        raise ContainerSmokeError(f"Staged bundle directory does not exist: {root}")

    for req_file in (
        "Dockerfile",
        "README.md",
        ".dockerignore",
        "requirements-webapp.txt",
        "model.py",
        "webapp/main.py",
        "core/security/clerk_auth.py",
        "datasets/manifests/prod_chat_train.jsonl",
        "models/chat/tokenizer.json",
    ):
        if not (root / req_file).is_file():
            raise ContainerSmokeError(f"Missing required staged file: {req_file}")

    for forbidden_dir in ("datasets/staging", "models/checkpoints", "models/teachers", "frontend", "tests", ".git"):
        if (root / forbidden_dir).exists():
            raise ContainerSmokeError(f"Forbidden directory leaked into staged bundle: {forbidden_dir}")

    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        name = path.name.lower()
        if name == ".env" or name.startswith(".env."):
            raise ContainerSmokeError(f"Forbidden environment file in bundle: {rel}")
        if rel in ("app.py", "spaces_app.py", "datasets/staging/pending_review_queue.jsonl"):
            raise ContainerSmokeError(f"Forbidden file in bundle: {rel}")
        if rel.endswith((".db", ".sqlite", ".sqlite3", ".pt", ".pth", ".gguf", ".ckpt", ".safetensors")):
            raise ContainerSmokeError(f"Forbidden checkpoint/database artifact in bundle: {rel}")


def _run_cmd(cmd: List[str], *, check: bool = True, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if check and proc.returncode != 0:
        raise ContainerSmokeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _http_request(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    headers: Optional[Dict[str, str]] = None,
    body_obj: Optional[dict] = None,
    timeout: float = 10.0,
) -> Tuple[int, Dict[str, str], str]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        req_headers = dict(headers or {})
        body_bytes = None
        if body_obj is not None:
            body_bytes = json.dumps(body_obj).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=body_bytes, headers=req_headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_hdrs, raw
    finally:
        conn.close()


def _wait_container_healthy(container_name: str, port: int, timeout_sec: float = 45.0) -> Tuple[int, dict]:
    deadline = time.monotonic() + timeout_sec
    last_err = "container did not answer"
    while time.monotonic() < deadline:
        ps = _run_cmd(["docker", "inspect", "-f", "{{.State.Running}}", container_name], check=False, timeout=15)
        if ps.returncode != 0 or ps.stdout.strip().lower() != "true":
            raise ContainerSmokeError(f"Container '{container_name}' exited unexpectedly before health ready.")
        try:
            code, _, body = _http_request("127.0.0.1", port, "GET", "/api/health", timeout=5.0)
            if code == 200:
                return code, json.loads(body)
            last_err = f"HTTP {code}: {body[:200]}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.75)
    raise ContainerSmokeError(f"Timed out waiting for container '{container_name}' /api/health on port {port}: {last_err}")


def _dump_container_logs(container_name: str) -> str:
    res = _run_cmd(["docker", "logs", container_name], check=False, timeout=20)
    return (res.stdout or "") + ("\n" + res.stderr if res.stderr else "")


def run_container_smoke_tests(
    *,
    image: str,
    bundle_dir: Optional[str] = None,
    host_port: int = 17860,
) -> Dict[str, object]:
    if bundle_dir:
        verify_staged_bundle_dir(bundle_dir)

    default_name = f"moon_rc_default_{os.getpid()}"
    cors_name = f"moon_rc_cors_{os.getpid()}"

    try:
        # 1. Start default production container (no env overrides; relies on Dockerfile defaults)
        _run_cmd(
            [
                "docker",
                "run",
                "-d",
                "--name",
                default_name,
                "-p",
                f"127.0.0.1:{host_port}:7860",
                image,
            ],
            timeout=30,
        )

        code, health_json = _wait_container_healthy(default_name, host_port)
        assert code == 200
        if health_json.get("status") != "ok":
            raise ContainerSmokeError(f"Unexpected /api/health status: {health_json}")
        if health_json.get("model_status") != "MODEL_NOT_READY":
            raise ContainerSmokeError(f"Expected MODEL_NOT_READY, got: {health_json}")
        if health_json.get("is_sovereign_ready") is not False:
            raise ContainerSmokeError(f"Expected is_sovereign_ready=False, got: {health_json}")
        if health_json.get("checkpoint_exists") is not False or health_json.get("model_loaded") is not False:
            raise ContainerSmokeError(f"Unexpected checkpoint/loaded state: {health_json}")

        # Verify container runs as non-root user (uid 1000 'user') on internal port 7860
        uid_res = _run_cmd(["docker", "exec", default_name, "id", "-u"], timeout=15)
        uname_res = _run_cmd(["docker", "exec", default_name, "id", "-un"], timeout=15)
        if uid_res.stdout.strip() != "1000" or uname_res.stdout.strip() != "user":
            raise ContainerSmokeError(f"Expected uid=1000 user=user, got uid={uid_res.stdout!r} user={uname_res.stdout!r}")

        # Verify container internals: port 7860 socket, policy lock, absence of excluded files/packages
        container_probe = (
            "import os, socket, importlib.util; "
            "import core.policy as p; "
            "assert os.environ.get('MOON_ENV') == 'production'; "
            "assert os.environ.get('PORT') == '7860'; "
            "assert p.AUTHORIZED_BY_PREM is False; "
            "assert p.get_active_policy() == 'STRICT_SOVEREIGN_RANDOM_INIT_ONLY'; "
            "assert not os.path.exists('/home/user/app/.env'); "
            "assert not os.path.exists('/home/user/app/datasets/staging'); "
            "assert not os.path.exists('/home/user/app/models/checkpoints'); "
            "assert importlib.util.find_spec('gradio') is None; "
            "assert importlib.util.find_spec('transformers') is None; "
            "s = socket.create_connection(('127.0.0.1', 7860), timeout=3); s.close(); "
            "print('CONTAINER_INTERNALS_OK')"
        )
        _run_cmd(["docker", "exec", default_name, "python", "-c", container_probe], timeout=20)

        # Public model-info check
        mi_code, _, mi_raw = _http_request("127.0.0.1", host_port, "GET", "/api/model-info")
        if mi_code != 200:
            raise ContainerSmokeError(f"/api/model-info returned HTTP {mi_code}: {mi_raw}")
        mi_json = json.loads(mi_raw)
        if mi_json.get("model_status") != "MODEL_NOT_READY":
            raise ContainerSmokeError(f"Expected model_status=MODEL_NOT_READY on /api/model-info: {mi_json}")

        # Read-only dataset progress check
        dp_code, _, dp_raw = _http_request("127.0.0.1", host_port, "GET", "/api/dataset/progress")
        if dp_code != 200:
            raise ContainerSmokeError(f"/api/dataset/progress returned HTTP {dp_code}: {dp_raw}")
        dp_json = json.loads(dp_raw)
        if dp_json.get("read_only") is not True or dp_json.get("training_locked") is not True:
            raise ContainerSmokeError(f"Expected read_only=True & training_locked=True: {dp_json}")
        if dp_json.get("authorized_by_prem") is not False:
            raise ContainerSmokeError(f"Expected authorized_by_prem=False: {dp_json}")
        if (dp_json.get("review_queue") or {}).get("pending_review_count", -1) != 0:
            raise ContainerSmokeError(f"Expected pending_review_count=0 (excluded staging): {dp_json.get('review_queue')}")

        dp_post_code, _, _ = _http_request("127.0.0.1", host_port, "POST", "/api/dataset/progress", body_obj={})
        if dp_post_code != 405:
            raise ContainerSmokeError(f"POST /api/dataset/progress expected HTTP 405, got {dp_post_code}")

        # Fail-closed auth checks
        s1_code, _, _ = _http_request("127.0.0.1", host_port, "GET", "/api/sessions")
        if s1_code != 401:
            raise ContainerSmokeError(f"Unauthenticated GET /api/sessions expected 401, got {s1_code}")

        s2_code, _, _ = _http_request(
            "127.0.0.1", host_port, "GET", "/api/sessions", headers={"X-User-Id": "spoofed_user"}
        )
        if s2_code != 401:
            raise ContainerSmokeError(f"X-User-Id spoofed GET /api/sessions expected 401, got {s2_code}")

        chat_code, _, _ = _http_request("127.0.0.1", host_port, "POST", "/api/chat", body_obj={"message": "hi"})
        if chat_code != 401:
            raise ContainerSmokeError(f"Unauthenticated POST /api/chat expected 401, got {chat_code}")

        bearer_unconf_code, _, _ = _http_request(
            "127.0.0.1",
            host_port,
            "GET",
            "/api/sessions",
            headers={"Authorization": "Bearer header.payload.signature"},
        )
        if bearer_unconf_code != 503:
            raise ContainerSmokeError(
                f"Bearer call without CLERK_ISSUER expected 503 fail-closed, got {bearer_unconf_code}"
            )

        train_code, _, _ = _http_request("127.0.0.1", host_port, "POST", "/api/self-train", body_obj={"epochs": 1})
        if train_code not in (401, 403):
            raise ContainerSmokeError(f"POST /api/self-train expected 401/403 locked, got {train_code}")

        # Empty CORS fails closed without wildcard
        opt_code, opt_hdrs, _ = _http_request(
            "127.0.0.1",
            host_port,
            "OPTIONS",
            "/api/chat",
            headers={"Origin": "https://moon-ai.vercel.app", "Access-Control-Request-Method": "POST"},
        )
        if opt_hdrs.get("access-control-allow-origin") is not None:
            raise ContainerSmokeError(
                f"Expected no Access-Control-Allow-Origin when MOON_CORS_ORIGINS unset (status={opt_code}), got {opt_hdrs}"
            )

        # Verify zero checkpoint / training artifacts written during startup/probes
        post_probe = (
            "import pathlib; "
            "pts = list(pathlib.Path('/home/user/app').rglob('*.pt')) + list(pathlib.Path('/home/user/app').rglob('*.ckpt')); "
            "assert not pts, f'Unexpected checkpoints created: {pts}'; "
            "print('ZERO_CHECKPOINTS_OK')"
        )
        _run_cmd(["docker", "exec", default_name, "python", "-c", post_probe], timeout=15)

        default_logs = _dump_container_logs(default_name)

        # 2. Second short container check with explicit production CORS & Clerk issuer config
        cors_port = host_port + 1
        _run_cmd(
            [
                "docker",
                "run",
                "-d",
                "--name",
                cors_name,
                "-p",
                f"127.0.0.1:{cors_port}:7860",
                "-e",
                "MOON_ENV=production",
                "-e",
                "MOON_CORS_ORIGINS=https://moon-ai.vercel.app",
                "-e",
                "CLERK_ISSUER=https://clerk.moon-rc-check.example.dev",
                image,
            ],
            timeout=30,
        )
        _wait_container_healthy(cors_name, cors_port)

        ok_preflight, ok_hdrs, _ = _http_request(
            "127.0.0.1",
            cors_port,
            "OPTIONS",
            "/api/chat/stream",
            headers={
                "Origin": "https://moon-ai.vercel.app",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Authorization,Content-Type",
            },
        )
        if ok_preflight != 200 or ok_hdrs.get("access-control-allow-origin") != "https://moon-ai.vercel.app":
            raise ContainerSmokeError(f"Expected explicit CORS match on 200, got status={ok_preflight} headers={ok_hdrs}")
        if ok_hdrs.get("access-control-allow-credentials") != "true":
            raise ContainerSmokeError(f"Expected Allow-Credentials=true, got {ok_hdrs}")

        evil_code, evil_hdrs, _ = _http_request(
            "127.0.0.1", cors_port, "GET", "/api/health", headers={"Origin": "https://evil.example.com"}
        )
        if evil_code != 200 or evil_hdrs.get("access-control-allow-origin") is not None:
            raise ContainerSmokeError(f"Expected unapproved Origin blocked cleanly, got {evil_hdrs}")

        forged_code, _, _ = _http_request(
            "127.0.0.1",
            cors_port,
            "GET",
            "/api/sessions",
            headers={"Authorization": "Bearer eyJhbGciOiJub25lIn0.eyJzdWIiOiJ1MSJ9."},
        )
        if forged_code not in (401, 503):
            raise ContainerSmokeError(f"Expected forged JWT rejected 401/503, got {forged_code}")

        print("[DOCKER-RC-SMOKE-OK] Image:", image)
        print("[DOCKER-RC-SMOKE-OK] Non-root uid=1000(user), port=7860, MODEL_NOT_READY, /api/dataset/progress=200 (read-only)")
        print("[DOCKER-RC-SMOKE-OK] Fail-closed auth (401/503), CORS allowlist (https://moon-ai.vercel.app), zero checkpoints.")
        print("--- CONTAINER STARTUP LOGS (default container) ---")
        print(default_logs.strip())

        return {
            "image": image,
            "health": health_json,
            "dataset_progress_total_records": (dp_json.get("current_approved_production") or {}).get("total_records"),
            "uid": "1000",
        }
    except Exception:
        for cname in (default_name, cors_name):
            chk = _run_cmd(["docker", "ps", "-a", "--filter", f"name={cname}"], check=False, timeout=10)
            if chk.stdout and cname in chk.stdout:
                print(f"\n=== CONTAINER LOGS ON FAILURE ({cname}) ===", file=sys.stderr)
                print(_dump_container_logs(cname), file=sys.stderr)
        raise
    finally:
        for cname in (default_name, cors_name):
            subprocess.run(["docker", "rm", "-f", cname], capture_output=True, text=True, timeout=20)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Moon AI staged Docker Release Candidate container.")
    parser.add_argument("--image", default="moon-ai-backend:rc", help="Built local Docker image tag")
    parser.add_argument("--bundle-dir", default=None, help="Staged Hugging Face bundle directory to validate")
    parser.add_argument("--host-port", type=int, default=17860, help="Host loopback port mapped to container 7860")
    args = parser.parse_args(argv)

    run_container_smoke_tests(image=args.image, bundle_dir=args.bundle_dir, host_port=args.host_port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
