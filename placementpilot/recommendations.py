"""Rank a bounded shortlist of live jobs against resume skills.

Two stages keep free API usage reasonable:
1. Read job descriptions and find explicit overlaps with resume skills.
2. Ask Groq to extract requirements for only the strongest candidates.

A mention is NOT a verified job requirement; only structured extraction is scored.
"""
from collections.abc import Callable

from placementpilot.matching import match_skills, normalize
from placementpilot.models import Job, JobRequirements


def filter_jobs(jobs: list[Job], role: str = "", location: str = "") -> list[Job]:
    """Filter the board listings without hiding non-matching companies silently."""
    role = role.strip().lower()
    location = location.strip().lower()
    ignored = {"don't see what you're looking for?", "general application"}
    return [
        job for job in jobs
        if role in job.title.lower()
        and location in job.location.lower()
        and job.title.strip().lower() not in ignored
    ]


def mentioned_resume_skills(skills: list[str], description: str) -> list[str]:
    """Return explicitly named resume skills in text; only a screening signal."""
    words = f" {normalize(description)} "
    found = []
    seen = set()
    for skill in skills:
        key = normalize(skill)
        if len(key) < 3 or key in seen:
            continue
        seen.add(key)
        if f" {key} " in words:
            found.append(skill)
    return found


def recommend_jobs(
    jobs: list[Job],
    student_skills: list[str],
    role: str,
    location: str,
    get_description: Callable[[Job], str],
    extract_requirements: Callable[[str], JobRequirements],
    scan_limit: int = 12,
    ai_limit: int = 4,
) -> dict:
    """Analyze several jobs, returning scored and explicitly unscored results.

    Network/LLM functions are injected so they can be cached by Streamlit
    and replaced by test doubles during unit tests.
    """
    if not 1 <= scan_limit <= 30:
        raise ValueError("scan_limit must be 1–30")
    if not 1 <= ai_limit <= scan_limit:
        raise ValueError("ai_limit must be between 1 and scan_limit")

    candidates = filter_jobs(jobs, role, location)
    screened = []
    errors = []

    for job in candidates[:scan_limit]:
        try:
            description = get_description(job)
            if not description.strip():
                errors.append(f"{job.company} — {job.title}: empty job description")
                screened.append({"job": job, "description": "", "mentions": []})
                continue
            screened.append({
                "job": job,
                "description": description,
                "mentions": mentioned_resume_skills(student_skills, description),
            })
        except Exception as exc:
            errors.append(f"{job.company} — {job.title}: {exc}")
            screened.append({"job": job, "description": "", "mentions": []})

    # Higher explicit overlap is a *shortlisting heuristic*, not a match score.
    screened.sort(key=lambda item: len(item["mentions"]), reverse=True)
    ranked = []
    preliminary = []
    analyzed_count = 0

    for item in screened:
        job = item["job"]
        row = {"job": job.model_dump(), "mentioned_skills": item["mentions"]}
        if not item["description"] or analyzed_count >= ai_limit:
            preliminary.append(row)
            continue

        analyzed_count += 1
        try:
            requirements = extract_requirements(item["description"])
            if isinstance(requirements, dict):
                requirements = JobRequirements.model_validate(requirements)
            result = match_skills(student_skills, requirements.required_skills)
            ranked.append({
                **row,
                "requirements": requirements.model_dump(),
                "skill_result": result,
            })
        except Exception as exc:
            errors.append(f"AI analysis failed for {job.company} — {job.title}: {exc}")
            preliminary.append(row)

    ranked.sort(
        key=lambda item: (
            item["skill_result"]["score"] is not None,
            item["skill_result"]["score"] or 0,
            len(item["mentioned_skills"]),
        ),
        reverse=True,
    )
    return {
        "ranked": ranked,
        "preliminary": preliminary,
        "not_screened": [job.model_dump() for job in candidates[scan_limit:]],
        "total_candidates": len(candidates),
        "screened_count": len(screened),
        "errors": errors,
    }
