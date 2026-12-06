"""
Moon AI — Phase 2.9.2 LIVE Search & Automatic Chat Research Verification

NOTE:
  This script intentionally lives under `scripts/` (NOT `tests/test_*.py`) so offline
  GitHub Actions CI never depends on external website/API availability or API keys.

Run manually with:
  .venv\\Scripts\\python.exe scripts\\verify_phase_2_9_2_live.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from fastapi.testclient import TestClient  # noqa: E402
from webapp.database import Database  # noqa: E402
import webapp.main as web_main  # noqa: E402


def main() -> int:
    tmp_dir = tempfile.TemporaryDirectory()
    orig_db = web_main.db
    tmp_db_path = os.path.join(tmp_dir.name, "live_292.sqlite").replace("\\", "/")
    web_main.db = Database(db_url=f"sqlite:///{tmp_db_path}")

    report = {"provider_status": None, "queries": [], "non_web_controls": []}

    try:
        client = TestClient(web_main.app)
        report["provider_status"] = client.get("/api/web/providers").json()

        live_prompts = [
            "What are the top news stories in India today?",
            "What are the latest AI developments?",
            "What is the latest stable React version?",
            "Compare recent announcements from two technology companies OpenAI and Anthropic",
            "Compare the latest OnePlus phones",
        ]

        for prompt in live_prompts:
            stream_res = client.post("/api/chat/stream", json={"message": prompt, "user_id": "live-292"})
            progress_stages = []
            final_data = None
            for block in stream_res.text.split("\n\n"):
                lines = block.strip().splitlines()
                ev_name = None
                data_raw = None
                for ln in lines:
                    if ln.startswith("event:"):
                        ev_name = ln[6:].strip()
                    elif ln.startswith("data:"):
                        data_raw = ln[5:].strip()
                if not data_raw:
                    continue
                parsed = json.loads(data_raw)
                if ev_name == "progress":
                    progress_stages.append({"stage": parsed.get("stage"), "detail": parsed.get("detail")})
                elif ev_name == "result":
                    final_data = parsed.get("data")

            final_data = final_data or {}
            report["queries"].append({
                "prompt": prompt,
                "status_code": stream_res.status_code,
                "provenance_status": final_data.get("provenance_status"),
                "is_web_retrieval": final_data.get("is_web_retrieval"),
                "progress_stage_count": len(progress_stages),
                "stages_seen": [p["stage"] for p in progress_stages],
                "sources_count": len(final_data.get("research_sources") or []),
                "sources": [
                    {
                        "title": c.get("title"),
                        "domain": c.get("domain"),
                        "publication_date": c.get("publication_date"),
                        "read_depth": c.get("read_depth"),
                        "url": c.get("url"),
                    }
                    for c in (final_data.get("research_sources") or [])[:5]
                ],
                "providers_used": (final_data.get("research_meta") or {}).get("providers_used"),
                "full_web_search_configured": (final_data.get("research_meta") or {}).get("full_web_search_configured"),
                "reply_preview": (final_data.get("reply") or "")[:450],
            })

        # Also test follow-up right after India news in a fresh session
        s1 = client.post("/api/chat", json={"message": "What are the top news stories in India today?", "user_id": "live-followup"}).json()
        s2 = client.post("/api/chat", json={"session_id": s1["session_id"], "message": "Explain the second story", "user_id": "live-followup"}).json()
        report["followup_test"] = {
            "initial_status": s1.get("provenance_status"),
            "initial_sources_count": len(s1.get("research_sources") or []),
            "followup_status": s2.get("provenance_status"),
            "followup_sources_count": len(s2.get("research_sources") or []),
            "followup_reply_preview": (s2.get("reply") or "")[:360],
        }

        # Non-web controls must NEVER run search
        for ctrl in ("Hi", "Explain photosynthesis", "Write a poem about the ocean"):
            c_res = client.post("/api/chat", json={"message": ctrl, "user_id": "live-ctrl"}).json()
            report["non_web_controls"].append({
                "prompt": ctrl,
                "engine_type": c_res.get("engine_type"),
                "is_web_retrieval": c_res.get("is_web_retrieval"),
                "model_status": c_res.get("model_status"),
            })

        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    finally:
        web_main.db = orig_db
        tmp_dir.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
