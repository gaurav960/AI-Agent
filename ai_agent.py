"""
AI Interview Prep Agent
- Upload Job Description (text or .txt/.pdf)
- Upload Candidate Resume (text or .txt/.pdf)
- Agent extracts key skills & requirements, maps resume strengths/gaps
- Generates tailored interview questions (easy/medium/hard)
- Provides ideal answer outlines and scoring rubric
- Mock-interview mode: ask questions one-by-one, accept candidate answers, score/save session
- Long-term memory: stores past sessions in Chroma local vector DB

Run:
streamlit run interview_agent_app.py
"""

import os
import json
import streamlit as st
from datetime import datetime
from typing import List, Dict, Any
from langchain_openai import OpenAI
from langchain_core.prompts import PromptTemplate
from langchain_openai import OpenAIEmbeddings
# from langchain_community.vectorstores import Chroma
# from langchain_core.documents import Document
import pickle
import glob

# Load environment variables from .env file if it exists
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    # dotenv not installed, try to load manually
    if os.path.exists('.env'):
        with open('.env', 'r') as f:
            for line in f:
                if line.strip() and not line.startswith('#'):
                    key, value = line.strip().split('=', 1)
                    os.environ[key] = value

# Optional PDF reading (if installed)
try:
    import pdfplumber
except Exception:
    pdfplumber = None

# -------- CONFIG ----------
OPENAI_API_KEY =  os.getenv("OPENAI_API_KEY")
print("OPENAI_API_KEY: ", OPENAI_API_KEY)
#exit()
if not OPENAI_API_KEY:
    st.error("Please set OPENAI_API_KEY environment variable and restart.")
    st.stop()

llm = OpenAI(model_name="gpt-4o-mini" if os.getenv("PREFERRED_MODEL") is None else os.getenv("PREFERRED_MODEL"),
             temperature=0.2, openai_api_key=OPENAI_API_KEY)

embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
MEMORY_DIR = "./interview_memory"
# Create memory directory if it doesn't exist
os.makedirs(MEMORY_DIR, exist_ok=True)

# --------- Helper functions ----------

def read_text_from_uploaded(uploaded_file) -> str:
    """Read text from uploaded Streamlit file (txt or pdf)."""
    if uploaded_file is None:
        return ""
    name = uploaded_file.name.lower()
    if name.endswith(".txt"):
        return uploaded_file.getvalue().decode("utf-8")
    if name.endswith(".pdf"):
        if pdfplumber is None:
            st.warning("pdfplumber not installed — PDF parsing disabled. Install pdfplumber for PDF resumes.")
            return ""
        text = []
        with pdfplumber.open(uploaded_file) as pdf:
            for page in pdf.pages:
                text.append(page.extract_text() or "")
        return "\n".join(text)
    # default try decode
    try:
        return uploaded_file.getvalue().decode("utf-8")
    except Exception:
        return ""

# -------- LLM prompt utilities --------

parse_jd_template = PromptTemplate(
    input_variables=["jd_text"],
    template="""
You are a talent specialist. Given the following job description, extract:
1) Top 8 required skills (technical + soft), ranked by importance.
2) Top 5 responsibilities.
3) Ideal seniority level and years of experience.
4) Keywords to emphasize in resume/interview.

Job Description:
{jd_text}

Return JSON with keys: skills (list), responsibilities (list), seniority (string), keywords (list).
"""
)

analyze_resume_template = PromptTemplate(
    input_variables=["resume_text", "skills_list"],
    template="""
You are a recruiter. Given this resume text and the important skills from a target job,
output:
1) Matched skills (subset of skills_list found in resume) with example lines from resume.
2) Missing skills (from skills_list).
3) Strengths and red flags in candidate profile.
4) A short candidate summary (2 lines).

Return JSON: matched_skills (dict skill -> example), missing_skills (list), strengths (list), redflags (list), summary (string).
Resume:
{resume_text}

Skills to check:
{skills_list}
"""
)

generate_questions_template = PromptTemplate(
    input_variables=["skills", "responsibilities", "seniority"],
    template="""
You are an expert interviewer. Given the job's top skills, responsibilities and the seniority, generate:
- 8 interview questions total:
  - 3 Easy (conceptual / behavioral)
  - 3 Medium (applied / scenario)
  - 2 Hard (deep technical / system design)
For each question, provide:
  - question_text
  - skill_tag (which skill it tests)
  - difficulty (Easy/Medium/Hard)
  - ideal_answer_outline (3-6 bullet points)
  - scoring_rubric (3 levels: Excellent/Good/Poor with short criteria)

Return a JSON list of question objects.
Skills: {skills}
Responsibilities: {responsibilities}
Seniority: {seniority}
"""
)

score_answer_template = PromptTemplate(
    input_variables=["candidate_answer", "ideal_outline"],
    template="""
You are an objective evaluator. Score the candidate's answer (text) against the ideal answer outline.
Return JSON: {{"score": int_between_0_and_10, "rationale": "brief explanation", "suggested_improvements": ["item1","item2"]}}
Candidate Answer:
{candidate_answer}

Ideal Outline (bullets):
{ideal_outline}
"""
)

# -------- Core functions --------

def parse_job_description(jd_text: str) -> Dict[str, Any]:
    prompt = parse_jd_template.format(jd_text=jd_text)
    resp = llm.invoke(prompt)
    # Extract content from response object
    resp_text = resp.content if hasattr(resp, 'content') else str(resp)
    # Try to parse JSON from LLM output
    try:
        parsed = json.loads(resp_text)
        return parsed
    except Exception:
        # attempt to find JSON within text
        import re
        m = re.search(r"\{.*\}", resp_text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
    # fallback: naive extraction
    return {"skills": [], "responsibilities": [], "seniority": "Not specified", "keywords": []}

def analyze_resume(resume_text: str, skills: List[str]) -> Dict[str, Any]:
    prompt = analyze_resume_template.format(resume_text=resume_text, skills_list=json.dumps(skills))
    resp = llm.invoke(prompt)
    resp_text = resp.content if hasattr(resp, 'content') else str(resp)
    try:
        return json.loads(resp_text)
    except Exception:
        # fallback basic matching
        matched = {}
        missing = []
        low = resume_text.lower()
        for s in skills:
            if s.lower() in low:
                # grab snippet
                idx = low.find(s.lower())
                snippet = resume_text[max(0, idx-80): idx+len(s)+80].replace("\n", " ")
                matched[s] = snippet
            else:
                missing.append(s)
        return {"matched_skills": matched, "missing_skills": missing, "strengths": [], "redflags": [], "summary": ""}

def generate_questions(skills: List[str], responsibilities: List[str], seniority: str) -> List[Dict[str, Any]]:
    prompt = generate_questions_template.format(skills=json.dumps(skills), responsibilities=json.dumps(responsibilities), seniority=seniority)
    resp = llm.invoke(prompt)
    resp_text = resp.content if hasattr(resp, 'content') else str(resp)
    try:
        questions = json.loads(resp_text)
        return questions
    except Exception:
        # naive fallback: create simple questions
        qs = []
        for i, s in enumerate(skills[:8]):
            q = {
                "question_text": f"Explain {s} and how you used it in a project.",
                "skill_tag": s,
                "difficulty": "Medium" if i%3 else "Easy",
                "ideal_answer_outline": ["definition", "how used", "example"],
                "scoring_rubric": {"Excellent":"Clear example and metrics","Good":"Adequate explanation","Poor":"No example"}
            }
            qs.append(q)
        return qs

def evaluate_answer(candidate_answer: str, ideal_outline: List[str]) -> Dict[str, Any]:
    prompt = score_answer_template.format(candidate_answer=candidate_answer, ideal_outline="\n".join(ideal_outline))
    resp = llm.invoke(prompt)
    resp_text = resp.content if hasattr(resp, 'content') else str(resp)
    try:
        return json.loads(resp_text)
    except Exception:
        # fallback simple scoring: presence of keywords
        score = 0
        for bullet in ideal_outline:
            if bullet.lower().split()[0] in candidate_answer.lower():
                score += 3
        return {"score": min(10, score), "rationale": "Auto fallback scoring", "suggested_improvements": []}

# -------- Memory helpers (File-based) --------

def save_session_to_memory(candidate_name: str, job_title: str, session_obj: Dict[str, Any]):
    """
    Save session to a pickle file for simple storage and retrieval.
    """
    timestamp = datetime.utcnow().isoformat()
    session_data = {
        "candidate_name": candidate_name,
        "job_title": job_title,
        "timestamp": timestamp,
        "session_obj": session_obj
    }
    
    # Create a safe filename
    safe_name = "".join(c for c in candidate_name if c.isalnum() or c in (' ', '-', '_')).rstrip()
    safe_job = "".join(c for c in job_title if c.isalnum() or c in (' ', '-', '_')).rstrip()
    filename = f"{safe_name}_{safe_job}_{timestamp.replace(':', '-')}.pkl"
    filepath = os.path.join(MEMORY_DIR, filename)
    
    with open(filepath, 'wb') as f:
        pickle.dump(session_data, f)

def retrieve_past_sessions(candidate_name: str, question: str = "", k: int = 3) -> List[str]:
    """
    Retrieve past sessions by searching through saved pickle files.
    """
    results = []
    pattern = os.path.join(MEMORY_DIR, "*.pkl")
    
    for filepath in glob.glob(pattern):
        try:
            with open(filepath, 'rb') as f:
                session_data = pickle.load(f)
            
            # Simple text matching for now
            session_text = f"Candidate: {session_data['candidate_name']}\nJob: {session_data['job_title']}\nWhen: {session_data['timestamp']}\nSession: {json.dumps(session_data['session_obj'], ensure_ascii=False)}"
            
            # Check if candidate name matches
            if candidate_name.lower() in session_data['candidate_name'].lower():
                results.append(session_text)
            
            # If we have enough results, break
            if len(results) >= k:
                break
                
        except Exception as e:
            # Skip corrupted files
            continue
    
    return results[:k]

# -------- Streamlit UI --------

st.set_page_config(page_title="Interview Prep Agent", layout="wide")
st.title("🤖 Interview Prep AI Agent — Generate Mock Interviews from JD + Resume")

with st.sidebar:
    st.header("Upload inputs")
    uploaded_jd = st.file_uploader("Upload Job Description (.txt or .pdf)", type=["txt", "pdf"])
    uploaded_resume = st.file_uploader("Upload Resume (.txt or .pdf)", type=["txt", "pdf"])
    job_title = st.text_input("Job Title (optional)")
    candidate_name = st.text_input("Candidate Name", "Candidate")
    load_example = st.button("Load Example JD + Resume")

if load_example:
    example_jd = """We are hiring a Backend Engineer (Python) with 3-5 years experience.
Responsibilities: Build REST APIs, data modelling, optimize DB queries, mentor juniors.
Skills: Python, FastAPI, Postgres, SQL, Redis, Docker, unit testing, design patterns."""
    example_resume = """Experienced backend developer with 4 years at Acme. Worked on Python, Django, FastAPI, Postgres, Redis. Built auth systems and APIs."""
    st.session_state["jd_text"] = example_jd
    st.session_state["resume_text"] = example_resume

# if uploaded files, read them into session_state
if uploaded_jd:
    text = read_text_from_uploaded(uploaded_jd)
    st.session_state["jd_text"] = text

if uploaded_resume:
    text = read_text_from_uploaded(uploaded_resume)
    st.session_state["resume_text"] = text

st.header("Preview / Edit Inputs")
jd_text = st.text_area("Job Description", value=st.session_state.get("jd_text", ""), height=150)
resume_text = st.text_area("Resume", value=st.session_state.get("resume_text", ""), height=150)

if st.button("Analyze & Generate Interview Plan"):
    if not jd_text.strip() or not resume_text.strip():
        st.error("Please provide both job description and resume.")
    else:
        with st.spinner("Parsing job description..."):
            jd_info = parse_job_description(jd_text)
        st.success("Parsed JD")

        with st.spinner("Analyzing resume against JD..."):
            resume_analysis = analyze_resume(resume_text, jd_info.get("skills", []))
        st.success("Resume analyzed")

        st.subheader("Job Summary (parsed)")
        st.json(jd_info)

        st.subheader("Resume Analysis")
        st.json(resume_analysis)

        with st.spinner("Generating questions..."):
            questions = generate_questions(jd_info.get("skills", []), jd_info.get("responsibilities", []), jd_info.get("seniority",""))
        st.success("Questions generated")

        # Save generated questions into session
        st.session_state["generated_questions"] = questions
        st.session_state["jd_info"] = jd_info
        st.session_state["resume_analysis"] = resume_analysis
        st.session_state["jd_text"] = jd_text
        st.session_state["resume_text"] = resume_text
        st.session_state["job_title"] = job_title or "Unknown Role"
        st.session_state["candidate_name"] = candidate_name

# Show generated questions if present
if "generated_questions" in st.session_state:
    st.subheader("Generated Interview Questions")
    questions = st.session_state["generated_questions"]
    for i, q in enumerate(questions, start=1):
        st.markdown(f"**Q{i}. ({q.get('difficulty','')}) {q.get('question_text','')}**")
        st.write("Skill:", q.get("skill_tag",""))
        st.write("Ideal outline:", q.get("ideal_answer_outline",""))
        st.write("Scoring rubric:", q.get("scoring_rubric",""))
        st.write("---")

    st.subheader("Mock Interview Mode")
    # iterate through questions via index in session_state
    idx = st.session_state.get("mock_idx", 0)
    if idx >= len(questions):
        st.info("Mock interview finished. You can review results below.")
    else:
        current_q = questions[idx]
        st.markdown(f"**Question {idx+1}/{len(questions)} — {current_q.get('difficulty','')}**")
        st.write(current_q.get("question_text"))
        candidate_answer = st.text_area("Type candidate's answer here", key=f"answer_{idx}")
        if st.button("Submit Answer"):
            # evaluate
            eval_res = evaluate_answer(candidate_answer, current_q.get("ideal_answer_outline", []))
            # store in session results
            results = st.session_state.get("mock_results", [])
            results.append({
                "question": current_q.get("question_text"),
                "skill": current_q.get("skill_tag"),
                "difficulty": current_q.get("difficulty"),
                "candidate_answer": candidate_answer,
                "eval": eval_res
            })
            st.session_state["mock_results"] = results
            st.session_state["mock_idx"] = idx + 1
            st.rerun()

# After mock interview: show summary & option to save session
if "mock_results" in st.session_state and st.session_state.get("mock_results"):
    st.subheader("Mock Interview Results")
    total_score = 0
    for r in st.session_state["mock_results"]:
        score = r["eval"].get("score", 0)
        total_score += score
        st.markdown(f"**Q:** {r['question']}")
        st.write("Score:", score)
        st.write("Rationale:", r["eval"].get("rationale"))
        st.write("Suggested improvements:", r["eval"].get("suggested_improvements"))
        st.write("---")
    avg_score = total_score / len(st.session_state["mock_results"])
    st.metric("Average score (0-10)", round(avg_score, 2))

    if st.button("Save session to memory"):
        session_obj = {
            "jd_text": st.session_state.get("jd_text"),
            "resume_text": st.session_state.get("resume_text"),
            "questions": st.session_state.get("generated_questions"),
            "results": st.session_state.get("mock_results"),
            "average_score": avg_score,
            "timestamp": datetime.utcnow().isoformat()
        }
        save_session_to_memory(st.session_state.get("candidate_name","Candidate"), st.session_state.get("job_title","Role"), session_obj)
        st.success("Session saved to local memory.")

# Optionally retrieve past sessions
st.sidebar.markdown("---")
st.sidebar.header("Memory / Recall")
recall_name = st.sidebar.text_input("Recall sessions for candidate (name):")
if st.sidebar.button("Retrieve past sessions"):
    if recall_name.strip():
        with st.spinner("Searching memory..."):
            hits = retrieve_past_sessions(recall_name, "", k=5)
        if not hits:
            st.info("No past sessions found.")
        else:
            st.sidebar.subheader("Top memory hits")
            for h in hits:
                st.sidebar.write(h[:500] + "...")
