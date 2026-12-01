"""PlacementPilot AI HTTP backend. Run: python -m uvicorn api.main:app --reload"""
from functools import lru_cache
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field, StringConstraints

from placementpilot.ai_service import analyze_job_requirements, analyze_resume
from placementpilot.agent import ask_career_agent
from placementpilot.config import GREENHOUSE_BOARDS, LEVER_BOARDS
from placementpilot.database import (
    STATUSES, list_saved_jobs, remove_job, save_job, update_status,
)
from placementpilot.job_sources import fetch_job_description, fetch_jobs
from placementpilot.matching import match_skills
from placementpilot.models import Job
from placementpilot.recommendations import recommend_jobs
from placementpilot.rag import index_job_descriptions, index_policy_pdf
from placementpilot.rag_answers import answer_knowledge_question
from placementpilot.resume import extract_resume_text

app = FastAPI(title="PlacementPilot AI API", version="0.5.0")


class TextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20000)


class DescriptionRequest(BaseModel):
    job: Job


class MatchRequest(BaseModel):
    skills: list[str]
    required_skills: list[str]


class RecommendationRequest(BaseModel):
    skills: list[str]
    role: str = ""
    location: str = ""
    scan_limit: int = Field(default=12, ge=1, le=30)
    ai_limit: int = Field(default=4, ge=1, le=8)


class IndexJobsRequest(BaseModel):
    jobs: list[Job]
    limit: int = Field(default=5, ge=1, le=15)


class RagQuestion(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=5, ge=1, le=10)
    kind: str = Field(default="all", pattern="^(all|job|pdf)$")


SkillName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]


class AgentRequest(BaseModel):
    question: str = Field(min_length=2, max_length=800)
    skills: list[SkillName] = Field(default_factory=list, max_length=40)
    role: str = Field(default="", max_length=80)
    location: str = Field(default="", max_length=80)


class StatusRequest(BaseModel):
    status: str


def check_board(job: Job) -> None:
    """Only access the public job boards configured in the project."""
    boards = GREENHOUSE_BOARDS.values() if job.source == "Greenhouse" else (
        LEVER_BOARDS.values() if job.source == "Lever" else []
    )
    if job.board not in boards:
        raise HTTPException(status_code=400, detail="Unknown or unsupported job board.")
    if not job.job_id or any(char in job.job_id for char in "/?#"):
        raise HTTPException(status_code=400, detail="Invalid job identifier.")


@lru_cache(maxsize=128)
def cached_description(source: str, board: str, job_id: str) -> str:
    job = Job(source=source, board=board, job_id=job_id,
              company="", title="", location="", apply_url="")
    return fetch_job_description(job)


@lru_cache(maxsize=128)
def cached_requirements(description: str):
    # Only cache PUBLIC job descriptions, never resume text.
    return analyze_job_requirements(description)


@app.get("/health")
def health():
    return {"status": "ok", "service": "PlacementPilot AI"}


@app.get("/jobs")
def jobs():
    found, errors = fetch_jobs()
    return {"jobs": [job.model_dump() for job in found], "errors": errors}


@app.post("/jobs/description")
def job_description(payload: DescriptionRequest):
    check_board(payload.job)
    try:
        return {"description": cached_description(
            payload.job.source, payload.job.board, payload.job.job_id
        )}
    except Exception:
        raise HTTPException(status_code=502, detail="Could not load the job description.") from None


@app.post("/resume/extract")
def resume_extract(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Upload a PDF resume.")
    raw = file.file.read(8 * 1024 * 1024 + 1)
    if not raw or len(raw) > 8 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Resume must be a PDF under 8 MB.")
    try:
        return {"text": extract_resume_text(raw)}
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the PDF. Use a text-based PDF.") from None


@app.post("/resume/analyze")
def resume_analyze(payload: TextRequest):
    try:
        return analyze_resume(payload.text).model_dump()
    except Exception:
        # Don't expose raw LLM errors that might include the student's resume.
        raise HTTPException(status_code=502, detail="Resume analysis failed. Check Groq setup or quota.") from None


@app.post("/jobs/requirements")
def job_requirements(payload: TextRequest):
    try:
        return cached_requirements(payload.text).model_dump()
    except Exception:
        raise HTTPException(status_code=502, detail="Job requirement analysis failed.") from None


@app.post("/jobs/match")
def jobs_match(payload: MatchRequest):
    return match_skills(payload.skills, payload.required_skills)


@app.post("/jobs/recommend")
def jobs_recommend(payload: RecommendationRequest):
    if payload.ai_limit > payload.scan_limit:
        raise HTTPException(status_code=422, detail="AI limit cannot exceed screening limit.")
    available, source_errors = fetch_jobs()

    def get_description(job: Job) -> str:
        check_board(job)
        return cached_description(job.source, job.board, job.job_id)

    result = recommend_jobs(
        jobs=available,
        student_skills=payload.skills,
        role=payload.role,
        location=payload.location,
        get_description=get_description,
        extract_requirements=cached_requirements,
        scan_limit=payload.scan_limit,
        ai_limit=payload.ai_limit,
    )
    result["errors"] = source_errors + result["errors"]
    return result


@app.post("/rag/index/jobs")
def rag_index_jobs(payload: IndexJobsRequest):
    for job in payload.jobs[:payload.limit]:
        check_board(job)
    return index_job_descriptions(
        payload.jobs,
        lambda job: cached_description(job.source, job.board, job.job_id),
        limit=payload.limit,
    )


@app.post("/rag/index/pdf")
def rag_index_pdf(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Upload a placement-policy PDF.")
    raw = file.file.read(8 * 1024 * 1024 + 1)
    if not raw or len(raw) > 8 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="PDF must be under 8 MB.")
    try:
        return index_policy_pdf(file.filename, raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except Exception:
        raise HTTPException(status_code=502, detail="PDF indexing failed.") from None


@app.post("/rag/ask")
def rag_ask(payload: RagQuestion):
    try:
        return answer_knowledge_question(payload.question, k=payload.k, kind=payload.kind)
    except Exception:
        raise HTTPException(status_code=502, detail="RAG answer failed. Check ChromaDB and Groq.") from None


@app.post("/agent/chat")
def agent_chat(payload: AgentRequest):
    try:
        return ask_career_agent(
            question=payload.question, skills=payload.skills,
            role=payload.role, location=payload.location,
        )
    except ValueError as exc:
        # Agent functions return only intentionally sanitized ValueErrors.
        raise HTTPException(status_code=502, detail=str(exc)) from None
    except Exception:
        raise HTTPException(
            status_code=502,
            detail="Career agent failed. Check the FastAPI terminal and Groq setup.",
        ) from None


@app.get("/saved-jobs")
def saved_jobs():
    return {"jobs": list_saved_jobs(), "statuses": list(STATUSES)}


@app.post("/saved-jobs", status_code=201)
def saved_job_create(job: Job):
    check_board(job)
    save_job(job)
    return {"saved": True, "key": job.key}


@app.patch("/saved-jobs/{job_key}")
def saved_job_update(job_key: str, payload: StatusRequest):
    if payload.status not in STATUSES:
        raise HTTPException(status_code=422, detail="Invalid application status.")
    update_status(job_key, payload.status)
    return {"updated": True}


@app.delete("/saved-jobs/{job_key}")
def saved_job_remove(job_key: str):
    remove_job(job_key)
    return {"removed": True}
