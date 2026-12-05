"""
Moon AI — Phase 2.9.1 LIVE Integration Check (Public Websites & Live YouTube Videos)

NOTE:
  This script intentionally lives under `scripts/` (NOT `tests/test_*.py`) so automated
  offline CI (`unittest discover -s tests -p "test_*.py"`) remains deterministic and
  independent of external website/YouTube availability or rate limits.

Run manually with:
  .venv\\Scripts\\python.exe scripts\\verify_phase_2_9_1_live.py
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
    tmp_db_path = os.path.join(tmp_dir.name, "live_verify.sqlite").replace("\\", "/")
    web_main.db = Database(db_url=f"sqlite:///{tmp_db_path}")

    report = {"website_checks": [], "youtube_checks": [], "chat_checks": []}
    all_passed = True

    try:
        client = TestClient(web_main.app)

        # 1. Live Website Read + QA via /api/web/read-url (Python Official Docs)
        r1 = client.post(
            "/api/web/read-url",
            json={
                "url": "https://docs.python.org/3/tutorial/introduction.html",
                "question": "How do comments start in Python and what character begins a comment?",
                "mode": "qa",
            },
        )
        d1 = r1.json()
        ok1 = (
            r1.status_code == 200
            and d1.get("retrieval_status") == "ACCESSIBLE"
            and d1.get("content_length_chars", 0) > 1000
            and "hash" in (d1.get("extracted_content") or "").lower()
        )
        all_passed = all_passed and ok1
        report["website_checks"].append({
            "url": d1.get("source_url"),
            "final_url": d1.get("final_url"),
            "http_status_code": d1.get("http_status_code"),
            "retrieval_status": d1.get("retrieval_status"),
            "title": d1.get("title"),
            "content_length_chars": d1.get("content_length_chars"),
            "headings_count": len(d1.get("headings") or []),
            "truncated": d1.get("truncated"),
            "answer_preview": (d1.get("summary_or_answer") or "")[:360],
            "passed": ok1,
        })

        # 2. Live Website Summary via /api/web/read-url (Python Official About Page or PEP 8)
        r2 = client.post(
            "/api/web/read-url",
            json={
                "url": "https://peps.python.org/pep-0008/",
                "question": "Who authored PEP 8 and what does it cover?",
                "mode": "qa",
            },
        )
        d2 = r2.json()
        ok2 = (
            r2.status_code == 200
            and d2.get("retrieval_status") == "ACCESSIBLE"
            and d2.get("content_length_chars", 0) > 1000
        )
        all_passed = all_passed and ok2
        report["website_checks"].append({
            "url": d2.get("source_url"),
            "final_url": d2.get("final_url"),
            "http_status_code": d2.get("http_status_code"),
            "retrieval_status": d2.get("retrieval_status"),
            "title": d2.get("title"),
            "content_length_chars": d2.get("content_length_chars"),
            "headings_count": len(d2.get("headings") or []),
            "answer_preview": (d2.get("summary_or_answer") or "")[:360],
            "passed": ok2,
        })

        # 3. Live YouTube Short Link + ?t= Timestamp + QA ("Me at the zoo")
        r3 = client.post(
            "/api/web/read-youtube",
            json={
                "url": "https://youtu.be/jNQXAC9IVRw?t=5",
                "question": "What does the speaker say about the trunks?",
                "mode": "qa",
                "include_transcript": True,
            },
        )
        d3 = r3.json()
        ok3 = (
            r3.status_code == 200
            and d3.get("retrieval_status") == "ACCESSIBLE"
            and d3.get("video_id") == "jNQXAC9IVRw"
            and d3.get("start_seconds") == 5
            and len(d3.get("transcript_segments") or []) > 0
            and "elephant" in (d3.get("extracted_transcript") or "").lower()
        )
        all_passed = all_passed and ok3
        report["youtube_checks"].append({
            "url": d3.get("source_url"),
            "canonical_url": d3.get("canonical_url"),
            "video_id": d3.get("video_id"),
            "start_seconds": d3.get("start_seconds"),
            "retrieval_status": d3.get("retrieval_status"),
            "retrieval_method": d3.get("retrieval_method"),
            "title": d3.get("title"),
            "channel": d3.get("channel"),
            "selected_language": d3.get("selected_language"),
            "is_auto_generated": d3.get("is_auto_generated"),
            "available_languages_count": len(d3.get("available_languages") or []),
            "segment_count": len(d3.get("transcript_segments") or []),
            "first_segment": (d3.get("transcript_segments") or [None])[0],
            "answer_preview": (d3.get("summary_or_answer") or "")[:320],
            "passed": ok3,
        })

        # 4. Live YouTube Multi-language / Key Points ("3Blue1Brown Neural Networks")
        r4 = client.post(
            "/api/web/read-youtube",
            json={
                "url": "https://www.youtube.com/watch?v=aircAruvnKk",
                "mode": "key_points",
                "language": "en",
                "include_transcript": True,
            },
        )
        d4 = r4.json()
        ok4 = (
            r4.status_code == 200
            and d4.get("retrieval_status") == "ACCESSIBLE"
            and d4.get("video_id") == "aircAruvnKk"
            and len(d4.get("transcript_segments") or []) > 50
            and len(d4.get("available_languages") or []) >= 5
        )
        all_passed = all_passed and ok4
        report["youtube_checks"].append({
            "url": d4.get("source_url"),
            "canonical_url": d4.get("canonical_url"),
            "video_id": d4.get("video_id"),
            "retrieval_status": d4.get("retrieval_status"),
            "retrieval_method": d4.get("retrieval_method"),
            "title": d4.get("title"),
            "channel": d4.get("channel"),
            "selected_language": d4.get("selected_language"),
            "is_auto_generated": d4.get("is_auto_generated"),
            "available_languages_count": len(d4.get("available_languages") or []),
            "segment_count": len(d4.get("transcript_segments") or []),
            "answer_preview": (d4.get("summary_or_answer") or "")[:360],
            "passed": ok4,
        })

        # 5. Live /api/chat + Follow-up Question in Same Session
        r5 = client.post(
            "/api/chat",
            json={
                "message": "Read https://youtu.be/jNQXAC9IVRw and tell me what this video is about.",
                "user_id": "live-verify",
            },
        )
        d5 = r5.json()
        sess_id = d5.get("session_id")
        r6 = client.post(
            "/api/chat",
            json={
                "session_id": sess_id,
                "message": "What does that video say about trunks?",
                "user_id": "live-verify",
            },
        )
        d6 = r6.json()
        ok_chat = (
            r5.status_code == 200
            and d5.get("is_web_retrieval") is True
            and d5.get("engine_type") == "web_retrieval"
            and "https://www.youtube.com/watch?v=jNQXAC9IVRw" in (d5.get("sources") or [])
            and r6.status_code == 200
            and d6.get("is_web_retrieval") is True
            and "trunk" in (d6.get("reply") or "").lower()
        )
        all_passed = all_passed and ok_chat
        report["chat_checks"].append({
            "initial_status": d5.get("provenance_status"),
            "initial_sources": d5.get("sources"),
            "followup_status": d6.get("provenance_status"),
            "followup_sources": d6.get("sources"),
            "followup_reply_preview": (d6.get("reply") or "")[:320],
            "passed": ok_chat,
        })

        report["overall_passed"] = all_passed
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if all_passed else 1
    finally:
        web_main.db = orig_db
        tmp_dir.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
