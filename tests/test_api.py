"""Offline HTTP tests. External job/Groq/RAG calls are mocked."""
from fastapi.testclient import TestClient

from api import main
from placementpilot.models import Job, StudentProfile

client = TestClient(main.app)

SAMPLE_JOB = Job(
    source="Greenhouse", board="lynxanalytics", job_id="1234",
    company="Example", title="AI Engineer", location="Pune",
    apply_url="https://job-boards.greenhouse.io/example/jobs/1234",
)


def test_health_and_docs():
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/openapi.json").status_code == 200


def test_jobs(monkeypatch):
    monkeypatch.setattr(main, "fetch_jobs", lambda: ([SAMPLE_JOB], []))
    data = client.get("/jobs").json()
    assert data["jobs"][0]["title"] == "AI Engineer"
    assert not data["errors"]


def test_match(monkeypatch):
    response = client.post("/jobs/match", json={
        "skills": ["Python", "LangChain"],
        "required_skills": ["Python", "LangChain", "Docker"],
    })
    assert response.status_code == 200
    assert response.json()["score"] == 66.7


def test_bad_board_rejected():
    bad = SAMPLE_JOB.model_copy(update={"board": "notapproved"})
    response = client.post("/jobs/description", json={"job": bad.model_dump()})
    assert response.status_code == 400


def test_resume_analysis(monkeypatch):
    fake_profile = StudentProfile(
        name="Example", education="B.Tech", graduation_year="2027", cgpa="",
        skills=["Python"], projects=[], research=[], work_experience=[],
    )
    monkeypatch.setattr(main, "analyze_resume", lambda text: fake_profile)
    response = client.post("/resume/analyze", json={"text": "Python B.Tech"})
    assert response.status_code == 200
    assert response.json()["skills"] == ["Python"]


def test_resume_error_is_sanitized(monkeypatch):
    def fail(text):
        raise RuntimeError("PRIVATE RESUME TEXT")
    monkeypatch.setattr(main, "analyze_resume", fail)
    response = client.post("/resume/analyze", json={"text": "example private text"})
    assert response.status_code == 502
    assert "PRIVATE" not in response.text


def test_rag_ask(monkeypatch):
    monkeypatch.setattr(main, "answer_knowledge_question", lambda q, k, kind: {
        "answer": "Python appears in job [1].", "sources": [], "model_called": True,
    })
    response = client.post("/rag/ask", json={"question": "Which jobs?", "k": 2, "kind": "job"})
    assert response.status_code == 200
    assert response.json()["model_called"] is True


def test_recommend_jobs(monkeypatch):
    monkeypatch.setattr(main, "fetch_jobs", lambda: ([SAMPLE_JOB], []))
    monkeypatch.setattr(main, "cached_description", lambda *args: "Python required")
    fake_requirements = type("Requirements", (), {
        "required_skills": ["Python"],
        "model_dump": lambda self: {"required_skills": ["Python"],
            "preferred_skills": [], "experience_requirement": "",
            "education_requirement": "", "other_requirements": []},
    })()
    monkeypatch.setattr(main, "cached_requirements", lambda description: fake_requirements)
    response = client.post("/jobs/recommend", json={
        "skills": ["Python"], "role": "AI", "location": "Pune",
        "scan_limit": 1, "ai_limit": 1,
    })
    assert response.status_code == 200
    assert response.json()["ranked"][0]["skill_result"]["score"] == 100


def test_invalid_recommendation_limits():
    response = client.post("/jobs/recommend", json={
        "skills": [], "scan_limit": 2, "ai_limit": 3,
    })
    assert response.status_code == 422


def test_index_jobs(monkeypatch):
    monkeypatch.setattr(main, "index_job_descriptions", lambda jobs, getter, limit: {
        "indexed": len(jobs[:limit]), "chunks": 3, "errors": [],
    })
    response = client.post("/rag/index/jobs", json={"jobs": [SAMPLE_JOB.model_dump()], "limit": 1})
    assert response.json()["chunks"] == 3


def test_save_job_endpoints(monkeypatch):
    saved = []
    monkeypatch.setattr(main, "save_job", lambda job: saved.append(job.key))
    monkeypatch.setattr(main, "list_saved_jobs", lambda: [{"job_key": saved[0]}] if saved else [])
    monkeypatch.setattr(main, "update_status", lambda key, status: saved.append(status))
    monkeypatch.setattr(main, "remove_job", lambda key: saved.clear())
    assert client.post("/saved-jobs", json=SAMPLE_JOB.model_dump()).status_code == 201
    assert len(client.get("/saved-jobs").json()["jobs"]) == 1
    assert client.patch("/saved-jobs/Greenhouse:lynxanalytics:1234", json={"status": "Applied"}).status_code == 200
    assert client.delete("/saved-jobs/Greenhouse:lynxanalytics:1234").status_code == 200
