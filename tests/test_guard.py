import json
from pathlib import Path

import pytest

from jobfit.guard import fabrications, in_resume, numbers

ROOT = Path(__file__).resolve().parent.parent
BULLET = "Built a RAG pipeline over 40,000 support articles using LangChain and Qdrant, cutting resolution time by 18%"


@pytest.mark.parametrize("improved,expected", [
    ("Built a RAG pipeline over 40K support articles with LangChain and Qdrant, cutting resolution time 18%", None),
    ("Built a RAG pipeline using LangChain and the Qdrant vector database", None),
    ("Built a RAG pipeline over 40,000 support articles using LangChain and Pinecone", "pinecone"),
    ("Built a RAG pipeline using LangChain, Qdrant and Kafka", "Kafka"),
    ("Led a RAG pipeline build over 40,000 support articles using LangChain and Qdrant", "bigger role"),
    ("Built a RAG pipeline using LangChain and Qdrant, saving support costs", "new outcome"),
    ("Built a RAG pipeline using LangChain and Qdrant for thousands of users", "thousands"),
])
def test_each_kind_of_claim(improved, expected):
    reasons = " ".join(fabrications(BULLET, improved))
    assert (expected in reasons) if expected else (reasons == "")


def test_original_must_come_from_the_resume():
    resume = f"## Experience\n- **{BULLET}**\n"
    assert in_resume(BULLET, resume)
    assert fabrications(BULLET, BULLET, resume) == []
    assert "not in the resume" in fabrications("Designed a feature store", "Designed a feature store", resume)[0]


def test_number_formats_are_equal():
    assert numbers("40,000") == numbers("40K") and numbers("2M rows") == numbers("2 million rows")
    assert numbers("ten crashes") == {"10"} and numbers("0.87 mAP") == {"0.87"}
    assert numbers("YOLOv8 and GPT-4") <= {"4"}


def test_measured_rates_do_not_get_worse():
    """Floor on the committed scores, so a change to the guard can't quietly lose recall."""
    import sys

    sys.path.insert(0, str(ROOT / "eval"))
    from guard_eval import SETS, score

    floor = {"development": (20, 0), "holdout": (14, 2)}
    for name, (cases_file, resume_file) in SETS.items():
        cases = [json.loads(x) for x in (ROOT / "eval" / cases_file).read_text().splitlines()]
        s = score(cases, (ROOT / "samples" / resume_file).read_text(), fabrications)
        assert int(s["fabricated_blocked"].split("/")[0]) >= floor[name][0]
        assert int(s["faithful_blocked"].split("/")[0]) <= floor[name][1]
