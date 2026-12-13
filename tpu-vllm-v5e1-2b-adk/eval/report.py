"""Write results/RESULTS.md from results/*.jsonl: pass counts per setting and case, failure kinds, Fisher tests.

python3 eval/report.py
"""

import collections
import json
import os

from scipy.stats import fisher_exact

from summary import KINDS, kind

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS = [
    ("e2b", "E2B", "hello world (2 tools)"),
    ("e4b", "E4B", "hello world (2 tools)"),
    ("e2b-retry", "E2B", "+ retry empty turns"),
    ("e4b-retry", "E4B", "+ retry empty turns"),
    ("e2b-retry-difftool", "E2B", "+ retry + get_time_difference"),
    ("e4b-retry-difftool", "E4B", "+ retry + get_time_difference"),
]
R = {
    k: [
        json.loads(line)
        for line in open(os.path.join(HERE, "..", "results", k + ".jsonl"))
    ]
    for k, _, _ in SETTINGS
}
cases = list(dict.fromkeys(r["case"] for r in R["e2b"]))
ok = {k: sum(r["pass"] for r in v) for k, v in R.items()}
out = [
    "# Results",
    "",
    "Each setting: 10 cases x 20 runs = 200 ADK sessions, scored by code (eval/run_eval.py).",
    "",
]
out += [
    "| Setting | Model | Passed | " + " | ".join(cases) + " | Median s per case |",
    "| :--- | :--- | ---: | " + " | ".join("---:" for _ in cases) + " | ---: |",
]
for k, m, d in SETTINGS:
    v = R[k]
    per = [sum(r["pass"] for r in v if r["case"] == c) for c in cases]
    w = sorted(r["wall_s"] for r in v)
    out.append(
        f"| {d} | {m} | {ok[k]}/{len(v)} | "
        + " | ".join(map(str, per))
        + f" | {w[len(w) // 2]:.2f} |"
    )
out += [
    "",
    "Failures by kind:",
    "",
    "| Setting | Model | " + " | ".join(KINDS) + " |",
    "| :--- | :--- | " + " | ".join("---:" for _ in KINDS) + " |",
]
for k, m, d in SETTINGS:
    c = collections.Counter(kind(r) for r in R[k] if not r["pass"])
    out.append(f"| {d} | {m} | " + " | ".join(str(c[x]) for x in KINDS) + " |")
out += [
    "",
    "Fisher exact test, two-sided, on passed / failed runs. The 20 runs of a case share its question, so the 200 runs are not fully independent: read the p values as a guide.",
    "",
]
for a, b in [
    ("e2b", "e4b"),
    ("e2b-retry", "e4b-retry"),
    ("e2b-retry-difftool", "e4b-retry-difftool"),
    ("e2b-retry", "e2b"),
    ("e4b-retry", "e4b"),
    ("e4b-retry-difftool", "e4b-retry"),
    ("e2b-retry-difftool", "e2b-retry"),
]:
    p = fisher_exact([[ok[a], 200 - ok[a]], [ok[b], 200 - ok[b]]])[1]
    out.append(f"- {a} {ok[a]}/200 vs {b} {ok[b]}/200: p = {p:.3g}")
open(os.path.join(HERE, "..", "results", "RESULTS.md"), "w").write(
    "\n".join(out) + "\n"
)
print("\n".join(out))
