"""HTTP client for the Streamlit frontend. All application work runs in FastAPI."""
import os

import requests

from placementpilot.models import Job, JobRequirements, StudentProfile

API_URL = os.getenv("PLACEMENTPILOT_API_URL", "http://127.0.0.1:8000").rstrip("/")
STATUSES = ("Saved", "Applied", "Interview", "Offer", "Rejected", "Closed")


def request(method: str, path: str, *, timeout: int = 90, **kwargs):
    try:
        response = requests.request(method, API_URL + path, timeout=timeout, **kwargs)
        response.raise_for_status()
        return response.json()
    except requests.ConnectionError:
        raise ValueError("FastAPI is offline. Start it with: python -m uvicorn api.main:app --reload") from None
    except requests.Timeout:
        raise ValueError("Backend request timed out. Try again or reduce the number of AI jobs.") from None
    except requests.HTTPError as exc:
        try:
            detail = exc.response.json().get("detail", "Backend request failed.")
            if not isinstance(detail, str):
                detail = "Invalid request; check your inputs."
        except ValueError:
            detail = "Backend request failed."
        raise ValueError(detail) from None
    except ValueError:
        raise ValueError("Backend returned invalid JSON. Check the FastAPI terminal.") from None


def health():
    return request("GET", "/health", timeout=5)


def fetch_jobs():
    data = request("GET", "/jobs", timeout=70)
    return [Job.model_validate(j) for j in data["jobs"]], data["errors"]


def fetch_job_description(job: Job):
    return request("POST", "/jobs/description", json={"job": job.model_dump()})["description"]


def extract_resume_text(pdf_bytes: bytes):
    files = {"file": ("resume.pdf", pdf_bytes, "application/pdf")}
    return request("POST", "/resume/extract", files=files)["text"]


def analyze_resume(text: str):
    return StudentProfile.model_validate(
        request("POST", "/resume/analyze", json={"text": text})
    )


def analyze_job_requirements(text: str):
    return JobRequirements.model_validate(
        request("POST", "/jobs/requirements", json={"text": text})
    )


def match_skills(student_skills: list[str], required_skills: list[str]):
    return request("POST", "/jobs/match", json={
        "skills": student_skills,
        "required_skills": required_skills,
    })


def recommend_jobs(skills: list[str], role: str, location: str,
                   scan_limit: int = 12, ai_limit: int = 4):
    return request("POST", "/jobs/recommend", timeout=240, json={
        "skills": skills, "role": role, "location": location,
        "scan_limit": scan_limit, "ai_limit": ai_limit,
    })


def index_job_descriptions(jobs: list[Job], limit: int = 5):
    return request("POST", "/rag/index/jobs", timeout=240, json={
        "jobs": [j.model_dump() for j in jobs[:limit]], "limit": limit,
    })


def index_policy_pdf(filename: str, pdf_bytes: bytes):
    return request("POST", "/rag/index/pdf", timeout=240, files={
        "file": (filename, pdf_bytes, "application/pdf"),
    })


def answer_knowledge_question(question: str, k: int = 5, kind: str = "all"):
    return request("POST", "/rag/ask", timeout=150, json={
        "question": question, "k": k, "kind": kind,
    })


def list_saved_jobs():
    return request("GET", "/saved-jobs")["jobs"]


def save_job(job: Job):
    return request("POST", "/saved-jobs", json=job.model_dump())


def update_status(job_key: str, status: str):
    return request("PATCH", "/saved-jobs/" + requests.utils.quote(job_key, safe=""),
                   json={"status": status})


def remove_job(job_key: str):
    return request("DELETE", "/saved-jobs/" + requests.utils.quote(job_key, safe=""))


def ask_career_agent(question: str, skills: list[str] | None = None,
                     role: str = "", location: str = "") -> dict:
    return request("POST", "/agent/chat", timeout=240, json={
        "question": question,
        "skills": skills or [],
        "role": role,
        "location": location,
    })
