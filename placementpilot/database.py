"""Local-only SQLite application tracker. Add authentication for multi-user hosting."""
import sqlite3
from contextlib import contextmanager

from placementpilot.config import DATA_DIR, DB_PATH
from placementpilot.models import Job

STATUSES = ("Saved", "Applied", "Interview", "Offer", "Rejected", "Closed")


@contextmanager
def connection():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    db.execute("""
        CREATE TABLE IF NOT EXISTS saved_jobs (
            job_key TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            board TEXT NOT NULL,
            job_id TEXT NOT NULL,
            company TEXT NOT NULL,
            title TEXT NOT NULL,
            location TEXT NOT NULL,
            apply_url TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'Saved',
            saved_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)
    db.commit()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def save_job(job: Job) -> None:
    with connection() as db:
        db.execute("""
            INSERT OR IGNORE INTO saved_jobs
            (job_key, source, board, job_id, company, title, location, apply_url)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (job.key, job.source, job.board, job.job_id,
              job.company, job.title, job.location, job.apply_url))


def list_saved_jobs() -> list[dict]:
    with connection() as db:
        rows = db.execute(
            "SELECT * FROM saved_jobs ORDER BY saved_at DESC, job_key"
        ).fetchall()
    return [dict(row) for row in rows]


def update_status(job_key: str, status: str) -> None:
    if status not in STATUSES:
        raise ValueError("Invalid application status.")
    with connection() as db:
        db.execute("UPDATE saved_jobs SET status = ? WHERE job_key = ?", (status, job_key))


def remove_job(job_key: str) -> None:
    with connection() as db:
        db.execute("DELETE FROM saved_jobs WHERE job_key = ?", (job_key,))
