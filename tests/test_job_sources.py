from unittest.mock import Mock, patch

from placementpilot.job_sources import fetch_job_description, fetch_jobs, html_to_text
from placementpilot.models import Job


def test_html_to_text():
    assert html_to_text("<p>Python &amp; SQL</p>") == "Python & SQL"


def test_greenhouse_detail():
    job = Job(source="Greenhouse", board="example", job_id="123",
              company="Example", title="Engineer", location="Pune", apply_url="https://example.com")
    fake = Mock()
    fake.json.return_value = {"content": "<p>Python &amp; SQL</p>"}
    with patch("placementpilot.job_sources.requests.get", return_value=fake) as request:
        assert fetch_job_description(job) == "Python & SQL"
        assert request.call_args[0][0].endswith("/boards/example/jobs/123")


def test_fetch_jobs_normalizes_two_sources(monkeypatch):
    from placementpilot import job_sources
    monkeypatch.setattr(job_sources, "GREENHOUSE_BOARDS", {"Example": "example"})
    monkeypatch.setattr(job_sources, "LEVER_BOARDS", {"Demo": "demo"})

    def fake_get(url, **kwargs):
        fake = Mock()
        if "greenhouse" in url:
            fake.json.return_value = {"jobs": [{"id": 123, "title": "AI Engineer",
                                                    "location": {"name": "Pune"},
                                                    "absolute_url": "https://example.org/a"}]}
        else:
            fake.json.return_value = [{"id": "abc", "text": "Data Analyst",
                                       "categories": {"location": "Remote"},
                                       "applyUrl": "https://example.org/b"}]
        return fake

    with patch("placementpilot.job_sources.requests.get", side_effect=fake_get):
        jobs, errors = fetch_jobs()
    assert not errors
    assert len(jobs) == 2
    assert {job.source for job in jobs} == {"Greenhouse", "Lever"}
