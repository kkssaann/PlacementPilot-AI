"""LangGraph agent tests: external APIs and retrieval are mocked."""

from fastapi.testclient import TestClient

from api import main
from placementpilot import agent, agent_tools


SAMPLE = {
    "source": "Greenhouse", "board": "lynxanalytics", "job_id": "123",
    "company": "Sample", "title": "AI Engineer", "location": "Pune",
    "apply_url": "https://job-boards.greenhouse.io/sample/jobs/123",
}


def test_router_selects_both_jobs_and_matching(monkeypatch):
    monkeypatch.setattr(agent, "_complete", lambda *args, **kwargs: (
        '{"search_jobs":true,"match_skills":true,"use_rag":false,'
        '"study_plan":true,"role":"AI","location":""}'
    ))
    plan = agent.route_question("Find AI jobs and compare my skills")
    assert plan.match_skills is True
    assert plan.search_jobs is True
    assert plan.study_plan is True


def test_router_invalid_response_is_safe(monkeypatch):
    monkeypatch.setattr(agent, "_complete", lambda *args, **kwargs: "not JSON")
    try:
        agent.route_question("Help me with career preparation")
    except ValueError as exc:
        assert "could not choose" in str(exc)
    else:
        raise AssertionError("Invalid router JSON should not be accepted")


def test_matching_without_resume_does_not_call_groq(monkeypatch):
    def should_not_fetch(job):
        raise AssertionError("Do not fetch descriptions without resume skills")
    monkeypatch.setattr(agent_tools, "fetch_job_description", should_not_fetch)
    result = agent_tools.compare_openings([SAMPLE], [])
    assert result["matches"] == []
    assert "Analyze a resume" in result["warnings"][0]


def test_study_steps_are_based_on_missing_skills():
    matches = [{"skill_result": {"not_verified": ["Docker", "Python", "Docker"]}}]
    steps = agent_tools.build_study_steps(matches, ["Git"])
    assert len(steps) == 3
    assert "Docker" in steps[0]
    assert "Python" in steps[1]


def test_decide_respects_user_role_and_location(monkeypatch):
    monkeypatch.setattr(agent, "route_question", lambda question: agent.AgentPlan(
        search_jobs=True, role="Data", location="Remote",
    ))
    result = agent.decide({
        "question": "Find jobs", "preferred_role": "AI Engineer",
        "preferred_location": "Pune",
    })
    assert result["plan"]["role"] == "AI Engineer"
    assert result["plan"]["location"] == "Pune"


def test_conditional_graph_routes():
    state = {"plan": {"search_jobs": True, "match_skills": True,
                      "use_rag": True, "study_plan": True}}
    assert agent.after_decide(state) == "find_jobs"
    assert agent.after_jobs(state) == "match_jobs"
    assert agent.after_matching(state) == "read_index"
    assert agent.after_index(state) == "prepare_plan"


def test_graph_runs_selected_tools_only(monkeypatch):
    # Requires langgraph installed from requirements.txt.
    agent.get_agent.cache_clear()
    monkeypatch.setattr(agent, "route_question", lambda question: agent.AgentPlan(
        search_jobs=True, match_skills=True, study_plan=True,
    ))
    monkeypatch.setattr(agent, "search_public_jobs", lambda role, location: {
        "jobs": [SAMPLE], "warnings": [],
    })
    monkeypatch.setattr(agent, "compare_openings", lambda jobs, skills: {
        "matches": [{"skill_result": {"not_verified": ["Docker"]}, "job": SAMPLE}],
        "warnings": [],
    })
    monkeypatch.setattr(agent, "generate_answer", lambda state: "Matched Python; learn Docker.")
    result = agent.ask_career_agent("Find jobs and compare skills", ["Python"])
    assert result["answer"].startswith("Matched")
    assert result["tools_used"] == ["search_jobs", "match_skills", "study_plan"]
    assert len(result["study_steps"]) == 2
    agent.get_agent.cache_clear()


def test_agent_endpoint(monkeypatch):
    monkeypatch.setattr(main, "ask_career_agent", lambda **kwargs: {
        "answer": "Example", "tools_used": ["search_jobs"], "jobs": [],
    })
    client = TestClient(main.app)
    response = client.post("/agent/chat", json={"question": "Find jobs", "skills": ["Python"]})
    assert response.status_code == 200
    assert response.json()["answer"] == "Example"
    assert client.post("/agent/chat", json={"question": ""}).status_code == 422


def test_agent_endpoint_sanitizes_unexpected_errors(monkeypatch):
    def fail(**kwargs):
        raise RuntimeError("PRIVATE RESUME STRING")
    monkeypatch.setattr(main, "ask_career_agent", fail)
    response = TestClient(main.app).post("/agent/chat", json={"question": "Find jobs"})
    assert response.status_code == 502
    assert "PRIVATE" not in response.text
