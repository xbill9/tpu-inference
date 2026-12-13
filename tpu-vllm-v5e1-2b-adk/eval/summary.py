"""Pass counts per model and case, and every failure sorted into one kind, from results/*.jsonl."""

import json
import collections
import glob
import os
import re

KINDS = [
    "empty reply after tool calls",
    "no tool call",
    "wrong hour difference",
    "tool-call markup in the reply",
    "wrong or extra tool calls",
    "other",
]


def kind(r):
    c = r["checks"]
    text = r["final"][-1] if r["final"] else ""
    if "<|" in text or "tool_call" in text:
        return KINDS[3]
    if not c["reply"] and r["calls"]:
        return KINDS[0]
    if not r["calls"] and r["case"] != "no-tool":
        return KINDS[1]
    if c.get("diff") is False:
        return KINDS[2]
    if not c["calls"]:
        return KINDS[4]
    return KINDS[5]


def main():
    for f in sorted(
        glob.glob(
            os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "..", "results", "*.jsonl"
            )
        )
    ):
        R = [json.loads(line) for line in open(f)]
        name = os.path.basename(f)[:-6]
        cases = list(dict.fromkeys(r["case"] for r in R))
        n = collections.Counter(r["case"] for r in R)
        print(
            f"== {name}: {sum(r['pass'] for r in R)} of {len(R)} passed, median {sorted(r['wall_s'] for r in R)[len(R) // 2]:.2f} s per case"
        )
        print(
            "   "
            + "  ".join(
                f"{c} {sum(r['pass'] for r in R if r['case'] == c)}/{n[c]}"
                for c in cases
            )
        )
        k = collections.Counter(kind(r) for r in R if not r["pass"])
        print("   failures: " + ", ".join(f"{x} {k[x]}" for x in KINDS if k[x]))
        d = collections.Counter(
            m.group(1)
            for r in R
            if r["case"] == "difference"
            for m in [re.search(r"(\d+)\s*(?:\*\*)?\s*hours?", r["final"][-1] or "")]
            if m
        )
        print(
            f"   hour differences stated: {dict(d)} (expected {next((r['checks']['diff_expected'] for r in R if r['case'] == 'difference'), None)})"
        )
        w = [r for r in R if r["case"] == "weather" and not r["calls"]]
        print(
            f"   weather answered without calling the tool: {len(w)}, of which no weather given: {sum(r['checks'].get('no_weather', False) for r in w)}"
        )


if __name__ == "__main__":
    main()
