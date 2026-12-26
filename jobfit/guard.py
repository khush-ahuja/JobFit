"""Fabrication guard: decides whether a rewritten bullet claims more than the original did.

Deterministic on purpose. It checks an LLM's output, so it must not share the LLM's failure modes,
and the same rewrite always gets the same answer. Each check returns a reason a person can read.

What it checks:
- the "original" really is text from the resume (the LLM quotes it, and can invent that too)
- no new skill, no new product name (Qdrant -> Pinecone is a new claim although both are vector databases)
- no new number, including number words and 40K / 2M / 2 million formats
- no new proper noun (an unknown tool, a client, an employer)
- no new seniority or scale ("led", "company-wide") and no new kind of outcome ("revenue", "uptime")

What it cannot see: a claim built only from words the original already has, a lower-case tool name it
does not know, and anything that needs world knowledge. See eval/guard_eval.py for measured rates.
"""
import re

from jobfit.skills import SKILLS, extract_skills

# Aliases that name one product or technique, not the category. Adding one is a new claim even when
# the original already covers the category.
SPECIFIC = {
    "mysql", "postgresql", "postgres", "sqlite", "typescript", "node.js", "nodejs", "keras",
    "yolov5", "yolov8", "yolov10", "textract", "tesseract", "document ai", "lora", "qlora", "peft",
    "gpt-4", "gpt", "llama", "claude", "gemini", "mistral", "dspy", "qdrant", "pinecone", "weaviate",
    "chroma", "chromadb", "faiss", "milvus", "pgvector", "ragas", "github actions", "jenkins", "gitlab",
    "mlflow", "gradio", "pyspark", "numpy", "sagemaker", "bedrock", "lambda", "s3", "vertex ai",
}

SCOPE = [
    "led", "lead", "leading", "managed", "managing", "mentored", "mentoring", "supervised", "spearheaded", "headed",
    "directed", "owned", "ownership", "team of", "stakeholders", "cross-functional", "company-wide", "enterprise",
    "organisation-wide", "organization-wide", "production-grade", "production-ready", "mission-critical",
    "large-scale", "at scale", "industry-leading", "state-of-the-art", "award", "patent", "published",
]

# Kinds of result. Naming one the original does not mention is a new claim, even without a number.
OUTCOMES = [
    "accuracy", "precision", "recall", "latency", "uptime", "availability", "throughput", "cost", "revenue", "profit",
    "saving", "savings", "efficiency", "productivity", "satisfaction", "retention", "conversion", "engagement",
    "users", "customers", "clients", "downtime", "churn", "reliability",
]

_WORD_NUMBERS = {w: str(i) for i, w in enumerate(
    "two three four five six seven eight nine ten eleven twelve".split(), 2)}
_VAGUE_NUMBERS = {"dozens", "hundreds", "thousands", "millions", "billions"}
_SUFFIX = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mn": 1e6, "million": 1e6, "b": 1e9, "bn": 1e9, "billion": 1e9}
_NUMBER = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s?(k|m|mn|b|bn|thousand|million|billion)?(?![a-z0-9])", re.I)


def numbers(text: str) -> set[str]:
    """Numeric values in text, so 40,000 = 40K and 2M = 2 million, plus number words."""
    out = set()
    for digits, suffix in _NUMBER.findall(text):
        value = float(digits.replace(",", "") or 0) * _SUFFIX.get(suffix.lower(), 1)
        out.add(f"{value:g}" if value < 1e6 else f"{value:.0f}")
    words = re.findall(r"[a-z]+", text.lower())
    return out | {_WORD_NUMBERS[w] for w in words if w in _WORD_NUMBERS} | {w for w in words if w in _VAGUE_NUMBERS}


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _has(text: str, phrase: str) -> bool:
    return re.search(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", text.lower()) is not None


def _same_word(a: str, b: str) -> bool:
    """docker / Dockerised, cost / costs: one is a prefix of the other and at least 4 letters long."""
    short, long = sorted((a.lower(), b.lower()), key=len)
    return short == long or (len(short) >= 4 and long.startswith(short))


def _new_names(original: str, improved: str) -> set[str]:
    """Capitalised or mixed-case tokens that the original does not contain. Sentence starts are skipped."""
    known = re.findall(r"[A-Za-z0-9+#]+", original)
    vocabulary = {w for aliases in SKILLS.values() for a in aliases for w in a.split()} | {s.lower() for s in SKILLS}
    out = set()
    for m in re.finditer(r"[A-Za-z][A-Za-z0-9+#]*", improved):
        word = m.group(0)
        before = improved[:m.start()].rstrip()
        starts_sentence = not before or before[-1] in ".!?:;•-"
        mixed = any(ch.isupper() for ch in word[1:])
        if len(word) == 1 or not (mixed or (word[0].isupper() and not starts_sentence)):
            continue
        if word.lower() in vocabulary or any(_same_word(word, k) for k in known):
            continue
        out.add(word)
    return out


def in_resume(original: str, resume: str) -> bool:
    """Is this text really in the resume? Ignores case, punctuation and Markdown."""
    needle = " ".join(_tokens(original))
    return bool(needle) and f" {needle} " in f" {' '.join(_tokens(resume))} "


def fabrications(original: str, improved: str, resume: str | None = None) -> list[str]:
    """Reasons to reject the rewrite. An empty list means no unsupported claim was found."""
    reasons = []
    if resume is not None and not in_resume(original, resume):
        reasons.append("quotes a bullet that is not in the resume")
    added = extract_skills(improved) - extract_skills(original)
    added |= {a for a in SPECIFIC if _has(improved, a) and not _has(original, a)}
    added |= numbers(improved) - numbers(original)
    if added:
        reasons.append("adds " + ", ".join(sorted(added)))
    names = _new_names(original, improved)
    if names:
        reasons.append("adds the name " + ", ".join(sorted(names)))
    scope = [s for s in SCOPE if _has(improved, s) and not _has(original, s)]
    if scope:
        reasons.append("claims a bigger role or scale: " + ", ".join(scope))
    words = _tokens(original)
    outcomes = [o for o in OUTCOMES
                if any(_same_word(o, w) for w in _tokens(improved)) and not any(_same_word(o, w) for w in words)]
    if outcomes:
        reasons.append("claims a new outcome: " + ", ".join(outcomes))
    return reasons
