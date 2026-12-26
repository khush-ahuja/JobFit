"""Streamlit UI.

    streamlit run app.py
"""
import tempfile
from pathlib import Path

import streamlit as st

from jobfit import analyze
from jobfit.parse import load_text
from jobfit.report import to_markdown

SAMPLES = Path(__file__).parent / "samples"
MAX_RESUME_CHARS = 15_000
MAX_JD_CHARS = 8_000
MAX_RUNS_PER_SESSION = 5  # protects the shared API quota on the public demo

st.set_page_config(page_title="JobFit", page_icon="🎯", layout="wide")
st.title("🎯 JobFit")
st.caption("Score your resume against a job description, see the evidence, "
           "and get rewrites checked for invented claims. "
           "[Code and evaluation on GitHub](https://github.com/khush-ahuja/JobFit)")

st.session_state.setdefault("runs", 0)
st.session_state.setdefault("resume_text", "")
st.session_state.setdefault("jd", "")

if st.button("Try it with the sample resume and a GenAI Engineer job post"):
    st.session_state.resume_text = (SAMPLES / "resume_priya.md").read_text(encoding="utf-8")
    st.session_state.jd = (SAMPLES / "jd_genai_engineer.md").read_text(encoding="utf-8")

left, right = st.columns(2)
with left:
    up = st.file_uploader("Your resume (PDF, Markdown or text)", type=["pdf", "md", "txt"])
    st.text_area("...or paste it here", key="resume_text", height=160,
                 placeholder="Paste your resume text")
with right:
    st.text_area("Job description", key="jd", height=290, placeholder="Paste the job post here")


def resume_text() -> str:
    if up is not None:
        with tempfile.NamedTemporaryFile(suffix=Path(up.name).suffix, delete=False) as tmp:
            tmp.write(up.getvalue())
        return load_text(tmp.name)
    return st.session_state.resume_text


jd = st.session_state.jd
ready = (up is not None or st.session_state.resume_text.strip()) and jd.strip()
if st.button("Analyze", type="primary", disabled=not ready):
    resume = resume_text()
    if len(resume) > MAX_RESUME_CHARS or len(jd) > MAX_JD_CHARS:
        st.error(f"Please keep the resume under {MAX_RESUME_CHARS:,} characters "
                 f"and the job post under {MAX_JD_CHARS:,}.")
        st.stop()
    if st.session_state.runs >= MAX_RUNS_PER_SESSION:
        st.error("This public demo allows a few analyses per visit. "
                 "Run it locally for unlimited use (see GitHub).")
        st.stop()
    st.session_state.runs += 1
    with st.spinner("Reading the resume and the job post..."):
        result = analyze(resume, jd)

    s = result["score"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Fit score", f"{s['total']}/100")
    c2.metric("Must-have coverage", f"{s['must']:.0%}")
    c3.metric("Nice-to-have", f"{s['nice']:.0%}")
    c4.metric("Experience", f"{s['years']:.0%}")
    report = to_markdown(result)
    st.markdown(report)
    st.download_button("Download report (.md)", report, file_name="jobfit_report.md")
