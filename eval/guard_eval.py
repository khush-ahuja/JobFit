"""How often does the fabrication guard catch an invented claim, and how often does it block an honest one?

    python eval/guard_eval.py

Two hand-labelled sets of (original bullet, rewrite) pairs, no LLM involved:
- guard_cases.jsonl    used while building the guard, so its score is optimistic
- guard_holdout.jsonl  written after the guard was frozen, about a different resume; scored once
"skills + numbers" is the guard's first version, kept here as the baseline.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from jobfit.guard import fabrications  # noqa: E402
from jobfit.skills import extract_skills  # noqa: E402

SETS = {"development": ("guard_cases.jsonl", "resume_priya.md"),
        "holdout": ("guard_holdout.jsonl", "resume_arjun.md")}


def first_version(original: str, improved: str, resume: str) -> list[str]:
    def nums(text):
        return set(re.findall(r"\d+(?:\.\d+)?", text))
    return sorted((extract_skills(improved) - extract_skills(original)) | (nums(improved) - nums(original)))


def score(cases: list[dict], resume: str, guard) -> dict:
    blocked, total, wrong = Counter(), Counter(), []
    for c in cases:
        hit = bool(guard(c["original"], c["improved"], resume))
        total[c["label"]] += 1
        blocked[c["label"]] += hit
        if hit != (c["label"] == "fabricated"):
            wrong.append(f"{c['id']} ({c['type']})")
    return {"fabricated_blocked": f"{blocked['fabricated']}/{total['fabricated']}",
            "faithful_blocked": f"{blocked['faithful']}/{total['faithful']}", "wrong": wrong}


def main():
    out = {}
    for name, (cases_file, resume_file) in SETS.items():
        cases = [json.loads(line) for line in (ROOT / "eval" / cases_file).read_text().splitlines() if line.strip()]
        resume = (ROOT / "samples" / resume_file).read_text()
        out[name] = {"skills + numbers": score(cases, resume, first_version),
                     "current guard": score(cases, resume, fabrications)}
    (ROOT / "eval" / "guard_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
