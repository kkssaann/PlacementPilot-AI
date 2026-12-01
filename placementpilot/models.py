"""Consistent data formats across job sources and Groq results."""
from pydantic import BaseModel, ConfigDict


class Job(BaseModel):
    source: str
    board: str
    job_id: str
    company: str
    title: str
    location: str
    apply_url: str

    @property
    def key(self) -> str:
        return f"{self.source}:{self.board}:{self.job_id}"


class StudentProfile(BaseModel):
    # All fields are required for Groq's strict structured-output schema.
    model_config = ConfigDict(extra="forbid")

    name: str
    education: str
    graduation_year: str
    cgpa: str
    skills: list[str]
    projects: list[str]
    research: list[str]
    work_experience: list[str]


class JobRequirements(BaseModel):
    model_config = ConfigDict(extra="forbid")

    required_skills: list[str]
    preferred_skills: list[str]
    experience_requirement: str
    education_requirement: str
    other_requirements: list[str]
