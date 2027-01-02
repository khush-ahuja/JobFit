# JobFit: honest resume ↔ job-description matching

![tests](https://github.com/khush-ahuja/JobFit/actions/workflows/tests.yml/badge.svg) [![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://jobfit-khush.streamlit.app)

**Try it live: [jobfit-khush.streamlit.app](https://jobfit-khush.streamlit.app)** (one click runs it on a sample resume and job post; or paste your own)

Paste a job post, upload your resume, and JobFit tells you how well you fit. For every requirement it shows **the exact resume line that proves it**, flags skills you only *listed* but never showed using, rewrites your bullets in the job's language, and plans how to close the gaps.

Most resume tools pad resumes with keywords you don't have. JobFit has a **fabrication guard**: deterministic checks that block a suggested rewrite when it claims more than your original bullet did. On 20 fabricated rewrites it had never seen, it blocked 14 ([how it was measured](#how-good-is-the-fabrication-guard)).

## How it works

```mermaid
flowchart LR
    S([Resume + JD]) --> J[Extract JD requirements<br/>LLM]
    S --> R[Extract resume facts<br/>LLM, verified against text]
    J --> M[Match + score<br/>deterministic]
    R --> M
    M --> A[Hiring-manager analysis<br/>LLM]
    A --> G[Suggest rewrites<br/>LLM]
    G --> F{Fabrication guard}
    F --> O([Report])
```

| Step | What it does |
|---|---|
| **Parallel extraction** | Two LangGraph branches structure the JD and the resume at the same time |
| **Hallucination check** | Skills the LLM claims are kept only if they literally appear in the resume |
| **Deterministic matching** | 40+ canonical skills with aliases (Qdrant/Pinecone → Vector Databases, k8s → Kubernetes); the same extracted requirements always give the same score |
| **Evidence** | Each matched requirement links to the bullet that proves it; skills seen only in a skills list count as 🟡 *listed* (partial credit) |
| **Transparent score** | 60% must-have coverage + 25% nice-to-have + 15% years of experience |
| **Fabrication guard** | Drops rewrites that quote a bullet not in the resume, or add a skill, product, number, name, bigger role or new kind of outcome. Also drops rewrites that change fewer than 3 words, which are noise rather than advice |

## Real-model run

[`eval/run_eval.py`](eval/run_eval.py) runs the full pipeline 3 times per job on the sample resume, with `openai/gpt-oss-120b` on Groq (25 Nov 2026). Run it yourself with [`eval_colab.ipynb`](eval_colab.ipynb).

| Job | Fit score (3 runs) | Rewrites suggested | Blocked by the guard | LLM calls / run | Tokens / run |
|---|---|---|---|---|---|
| GenAI Engineer | 97, 97, 97 | 21 | 0 | 4 | 2,842 |
| Computer Vision Engineer | 29, 29, 29 | 21 | 0 | 4 | 3,087 |

- **Scoring is deterministic; reading the job post is not.** The same extracted requirements always give the same score, and these runs agreed. The model can still pull different requirements from the same post: a later demo run on the GenAI job scored 88, because the model listed "LLMs" as a must-have and the matcher did not count RAG and LangChain work as evidence of it. It now does.
- **The guard blocked none of the 42 rewrites.** That run used its first version, which only compared skills and numbers. A guard that never fires is either unnecessary or blind, so it was tested directly (next section). It turned out to be mostly blind.
- A typical run takes about 3 seconds. The Computer Vision runs averaged 22 seconds because they hit API rate limits and waited.

## How good is the fabrication guard?

[`eval/guard_eval.py`](eval/guard_eval.py) scores the guard on hand-labelled (original, rewrite) pairs: honest rephrasings, and rewrites that invent a number, a tool, seniority, impact, a client, or the "original" bullet itself. No LLM is involved, so it runs in CI.

| | Fabricated, blocked | Honest, wrongly blocked |
|---|---|---|
| First version (skills + numbers), holdout | 5 / 20 | 2 / 12 |
| **Current guard, holdout** | **14 / 20** | **2 / 12** |
| Current guard, development set | 20 / 20 | 0 / 12 |

The development cases were used while building the guard, so 20/20 says little. The holdout was written after the code was frozen, about a different resume, and scored once. The gap between the two rows is the honest estimate of how it does on text it wasn't built for.

What still gets through, all from the holdout: "halving the time staff spend" and "in real time" (impact without a listed word), "highly scalable", a lower-case tool name ("oauth"), "drove the migration of all engineering teams", and numbers moved to a different claim (4,500 photos becoming 4,500 parcels). Those need meaning, not word lists: an entailment model is the natural next step, with this guard kept as the cheap first pass. Both sets are small and written by one person, so read the rates as rough.

## Quick start

```bash
git clone https://github.com/khush-ahuja/JobFit.git
cd JobFit
pip install -r requirements.txt
cp .env.example .env            # add GROQ_API_KEY (from console.groq.com)

python cli.py samples/resume_priya.md samples/jd_genai_engineer.md
streamlit run app.py            # web UI
uvicorn api:app --reload        # REST API at localhost:8000/docs
```

Runs on Groq, OpenAI or a fully local Ollama model (`LLM_PROVIDER=ollama`).

### API

```bash
curl -F "resume=@resume.pdf" -F "jd_text=$(cat job.txt)" localhost:8000/analyze
```

Returns the score breakdown, per-requirement status with evidence, analysis, rewrites, blocked rewrites and a Markdown report.

## Project structure

```
jobfit/
  graph.py    LangGraph pipeline: parallel extraction, match, analyze, suggest, guard
  guard.py    fabrication guard: deterministic claim checks
  skills.py   canonical skill vocabulary, aliases, context-aware extraction
  parse.py    PDF/Markdown loading, evidence lines, years-of-experience parsing
  report.py   Markdown report
  prompts.py  all prompts
cli.py · api.py · app.py
samples/      fictional resumes and two job descriptions
eval/         real-model run and the labelled guard evaluation
tests/        offline tests with a scripted LLM (no API key needed)
```

## Tests

```bash
pytest
```

30 offline tests cover alias matching, ambiguous-word handling ("rest" vs REST APIs), skills-section detection, scoring, the hallucination check, the fabrication guard, dropping rewrites that change nothing, JSON with a missing bracket, the fallback when JD extraction fails, and the API.
