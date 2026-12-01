"""Read-only tools for the LangGraph career agent.

Job results come from configured company boards, not every vacancy online.
"""
import re

from placementpilot.ai_service import analyze_job_requirements
from placementpilot.job_sources import fetch_job_description, fetch_jobs
from placementpilot.matching import match_skills
from placementpilot.models import Job
from placementpilot.rag_answers import retrieve_evidence


# Titles using these terms can be relevant to a broad AI/ML career search.
# Use word boundaries so "AI" does not match unrelated words like "paid".
AI_ROLE_TERMS = re.compile(
    r"\b(?:ai|ml|gen\s?ai|llm|nlp|artificial intelligence|"
    r"generative ai|machine learning|deep learning|"
    r"applied scientist|data scientist)\b",
    flags=re.IGNORECASE,
)


def _normalized_location(text: str) -> str:
    """Handle common city spelling variants without assuming remote/India = city."""
    cleaned = " ".join(text.casefold().strip().split())
    return re.sub(r"\bbangalore\b", "bengaluru", cleaned)


def _literal_role_match(title: str, role: str) -> bool:
    """Prevent short role terms like AI from matching unrelated words."""
    role = role.strip()
    if not role:
        return True
    if len(role) <= 3:
        return bool(re.search(rf"\b{re.escape(role)}\b", title, re.IGNORECASE))
    return role.casefold() in title.casefold()


def _relevant_role(title: str, role: str) -> bool:
    """Exact role text OR an AI-related title for broad AI/ML queries."""
    if _literal_role_match(title, role):
        return True
    return bool(AI_ROLE_TERMS.search(role) and AI_ROLE_TERMS.search(title))


def search_public_jobs(role: str = "", location: str = "") -> dict:
    """Search available boards with AI title variants and transparent fallbacks.

    Results from other cities are clearly marked as such in the warnings.
    Never mislabel an India-wide or remote posting as city-specific.
    """
    jobs, errors = fetch_jobs()
    role = role.strip()
    location = location.strip()
    warnings = []

    if errors:
        warnings.append(
            f"{len(errors)} configured job board(s) could not be reached; "
            "results may be incomplete."
        )

    # Prefer literal title matches; consider related AI/ML titles too.
    exact_role = [job for job in jobs if _literal_role_match(job.title, role)]
    related_role = [
        job for job in jobs
        if _relevant_role(job.title, role) and job not in exact_role
    ]
    candidates = exact_role + related_role

    if not candidates:
        warnings.append(
            f"No titles matching '{role or 'any role'}' among "
            f"{len(jobs)} postings fetched from the configured company boards. "
            "This is not a search of every job website."
        )
        return {"jobs": [], "warnings": warnings}

    if location:
        wanted = _normalized_location(location)
        in_city = [
            job for job in candidates
            if wanted in _normalized_location(job.location)
        ]
        if in_city:
            selected = in_city[:5]
        else:
            selected = candidates[:5]
            warnings.append(
                f"No matching postings in '{location}' were found on the "
                "configured boards. Showing related roles in OTHER locations; "
                "check each posting's actual location."
            )
    else:
        selected = candidates[:5]

    return {
        "jobs": [job.model_dump() for job in selected],
        "warnings": warnings,
    }


def compare_openings(jobs: list[dict], skills: list[str]) -> dict:
    """Check skill coverage for at most two fetched jobs (not eligibility)."""
    if not skills:
        return {
            "matches": [],
            "warnings": ["Analyze a resume first to enable skill matching."],
        }

    matches = []
    warnings = []
    for raw_job in jobs[:2]:
        job = Job.model_validate(raw_job)
        try:
            description = fetch_job_description(job)
            if not description.strip():
                warnings.append(f"No description available for {job.title}.")
                continue
            requirements = analyze_job_requirements(description)
            comparison = match_skills(skills, requirements.required_skills)
            matches.append({
                "job": job.model_dump(),
                "requirements": requirements.model_dump(),
                "skill_result": comparison,
            })
        except Exception:
            # Groq/HTTP errors may contain data from the description or prompt.
            warnings.append(f"Could not analyze requirements for {job.title}.")
    return {"matches": matches, "warnings": warnings}


def retrieve_agent_evidence(question: str) -> dict:
    """Retrieve up to three local document chunks; no extra RAG LLM call."""
    try:
        return {"sources": retrieve_evidence(question, k=3), "warnings": []}
    except Exception:
        return {
            "sources": [],
            "warnings": ["Knowledge retrieval is unavailable. Check the local ChromaDB index."],
        }


def build_study_steps(matches: list[dict], skills: list[str]) -> list[str]:
    """Give explicit practice steps without fabricating employer requirements."""
    gaps = []
    for match in matches:
        gaps.extend(match["skill_result"]["not_verified"])
    distinct = list(dict.fromkeys(gaps))[:3]

    if distinct:
        return [
            f"Learn {skill} fundamentals, then build a small working example."
            for skill in distinct
        ] + ["Add evidence of completed work to your resume and GitHub projects."]

    if skills:
        return [
            "Choose a specific target job and review its published requirements.",
            "Build one small project using skills already demonstrated in your resume.",
            "Recheck missing skills against a real job description before prioritizing study.",
        ]

    return [
        "Analyze a resume in the Resume Analyzer page to obtain your skills.",
        "Choose a target role and review published job descriptions.",
        "Practice the technical skills actually requested for that role.",
    ]
