from placementpilot.models import Job, JobRequirements
from placementpilot.recommendations import (
    filter_jobs, mentioned_resume_skills, recommend_jobs,
)


def job(job_id, title="AI Engineer", location="Pune"):
    return Job(source="Greenhouse", board="demo", job_id=str(job_id),
               company="Demo", title=title, location=location,
               apply_url=f"https://example.com/{job_id}")


def req(skills):
    return JobRequirements(required_skills=skills, preferred_skills=[],
                           experience_requirement="2 years", education_requirement="",
                           other_requirements=[])


def test_filters_role_and_location():
    jobs = [job(1), job(2, "Data Analyst", "Mumbai"), job(3, "AI Engineer", "Remote India")]
    assert [j.job_id for j in filter_jobs(jobs, "ai", "pune")] == ["1"]
    assert len(filter_jobs(jobs, "", "")) == 3


def test_skill_mentions_are_whole_phrases():
    assert mentioned_resume_skills(["Git", "Python", "RAG"], "Python with a RAG pipeline") == ["Python", "RAG"]


def test_multiple_jobs_ranked_and_scored():
    jobs = [job(1), job(2), job(3)]
    descriptions = {
        "1": "Build Python LangChain RAG pipelines",
        "2": "Build dashboards using Excel",
        "3": "Build Python services and Git workflows",
    }
    def get_description(j):
        return descriptions[j.job_id]
    def analyze(text):
        if "LangChain" in text:
            return req(["Python", "LangChain"])
        if "Git" in text:
            return req(["Python", "Git", "Docker"])
        return req(["Excel"])

    result = recommend_jobs(jobs, ["Python", "LangChain", "Git"], "AI", "Pune",
                            get_description, analyze, scan_limit=3, ai_limit=2)
    assert len(result["ranked"]) == 2
    assert result["ranked"][0]["job"]["job_id"] == "1"
    assert result["ranked"][0]["skill_result"]["score"] == 100.0
    assert len(result["preliminary"]) == 1
    assert not result["errors"]


def test_failed_job_does_not_stop_other_jobs():
    def get_description(j):
        if j.job_id == "1":
            raise RuntimeError("network down")
        return "Python"
    result = recommend_jobs([job(1), job(2)], ["Python"], "", "",
                            get_description, lambda text: req(["Python"]),
                            scan_limit=2, ai_limit=1)
    assert len(result["ranked"]) == 1
    assert len(result["errors"]) == 1


def test_limit_keeps_unscreened_jobs_visible():
    result = recommend_jobs([job(1), job(2), job(3)], ["Python"], "", "",
                            lambda j: "Python", lambda text: req(["Python"]),
                            scan_limit=1, ai_limit=1)
    assert result["total_candidates"] == 3
    assert len(result["not_screened"]) == 2
