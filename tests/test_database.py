from placementpilot import database
from placementpilot.models import Job


def test_local_tracker(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DATA_DIR", tmp_path)
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "test.db")
    job = Job(source="Lever", board="demo", job_id="abc", company="Demo",
              title="AI Engineer", location="Remote India", apply_url="https://example.com")
    database.save_job(job)
    database.save_job(job)  # Saving twice should not create duplicates.
    saved = database.list_saved_jobs()
    assert len(saved) == 1
    assert saved[0]["status"] == "Saved"
    database.update_status(job.key, "Applied")
    assert database.list_saved_jobs()[0]["status"] == "Applied"
    database.remove_job(job.key)
    assert database.list_saved_jobs() == []
