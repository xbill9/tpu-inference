"""End-to-end check of the running stack (./run_local.sh): one course request per topic through the
web app on :$APP_PORT (8000 by default), then the orchestrator's session is read back and scored by code.

    python3 scripts/smoke.py ["topic" ...]
    SMOKE_OUT=results/x.jsonl SMOKE_REPS=2 SMOKE_ARM=name python3 scripts/smoke.py  (also keeps each course)

Per topic: seconds, research rounds, whether the researcher called search_wikipedia, the judge's last
status (and whether it was valid JSON), whether the course has an H1 and at least one H2, the
content builder's prompt tokens (its log line from agents/content_builder) and the count of numbers
in the course.
"""

import json
import os
import re
import sys
import time

import httpx

APP = f"http://localhost:{os.environ.get('APP_PORT', '8000')}"
ORCH = "http://localhost:8004"
BUILDER_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs", "content_builder.log")
TOPICS = sys.argv[1:] or [
    "the history of the Erie Canal",
    "how vaccines train the immune system",
    "the basics of photosynthesis",
]


def builder_log_size() -> int:
    return os.path.getsize(BUILDER_LOG) if os.path.exists(BUILDER_LOG) else 0


def builder_prompt_tokens(since: int) -> list[int]:
    if not os.path.exists(BUILDER_LOG):
        return []
    with open(BUILDER_LOG, "rb") as f:
        f.seek(since)
        text = f.read().decode(errors="replace")
    return [int(n) for n in re.findall(r"\[content_builder\] prompt_tokens=(\d+)", text)]


def run(topic: str, user: str) -> dict:
    log_at = builder_log_size()
    t0 = time.monotonic()
    course = ""
    with httpx.stream("POST", f"{APP}/api/chat_stream", timeout=900,
                      json={"message": f"Create a short course about {topic}.", "user_id": user}) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if line.strip():
                ev = json.loads(line)
                if ev.get("type") == "result":
                    course = ev.get("text", "")
    secs = time.monotonic() - t0
    sid = httpx.get(f"{ORCH}/apps/orchestrator/users/{user}/sessions").json()[-1]["id"]
    s = httpx.get(f"{ORCH}/apps/orchestrator/users/{user}/sessions/{sid}").json()
    calls = [p["functionCall"]["name"] for e in s["events"] if e["author"] == "researcher"
             for p in (e.get("content") or {}).get("parts") or [] if p.get("functionCall")]
    rounds = sum(1 for e in s["events"] if e["author"] == "escalation_checker")
    fb = s["state"].get("judge_feedback")
    lines = course.splitlines()
    time.sleep(0.5)  # let the builder's log line land
    return {
        "arm": os.environ.get("SMOKE_ARM", ""),
        "topic": topic,
        "seconds": round(secs, 1),
        "rounds": rounds,
        "wiki_calls": calls.count("search_wikipedia"),
        "judge": fb.get("status") if isinstance(fb, dict) else "not-json",
        "course_chars": len(course),
        "h1": any(ln.startswith("# ") for ln in lines),
        "h2": sum(ln.startswith("## ") for ln in lines),
        "builder_prompt_tokens": builder_prompt_tokens(log_at),
        "numbers": len(re.findall(r"\b\d[\d,.]*\b", course)),
        "course": course,
    }


def main() -> int:
    stamp = int(time.time())
    reps = int(os.environ.get("SMOKE_REPS", "1"))
    out = os.environ.get("SMOKE_OUT")
    rows = []
    for r in range(reps):
        for i, t in enumerate(TOPICS):
            row = run(t, f"smoke-{stamp}-{r}-{i}")
            rows.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "course"}), flush=True)
            if out:
                with open(out, "a") as f:
                    f.write(json.dumps(row) + "\n")
    ok = [r for r in rows if r["course_chars"] and r["h1"] and r["h2"] and r["wiki_calls"]]
    print(f"{len(ok)} of {len(rows)} topics: course with H1 and H2, researcher searched Wikipedia")
    return 0 if len(ok) == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
