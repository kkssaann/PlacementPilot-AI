from placementpilot.matching import match_skills, matching_evidence


def test_exact_and_alternative_skills():
    result = match_skills(
        ["Python", "LangChain", "Git"],
        ["Python", "LangChain or LlamaIndex", "Git", "Docker"],
    )
    assert result["score"] == 75.0
    assert result["matched"] == ["Python", "LangChain or LlamaIndex", "Git"]
    assert result["not_verified"] == ["Docker"]


def test_category_alias_is_supported():
    assert matching_evidence("Vector Database", ["ChromaDB"]) == "ChromaDB"
    assert matching_evidence("LLM APIs", ["Groq API"]) == "Groq API"


def test_no_fabricated_matches_or_experience_decision():
    result = match_skills(["RAG", "Python"], ["REST APIs", "Testing", "Python"])
    assert result["matched"] == ["Python"]
    assert result["score"] == 33.3


def test_empty_job_requirements():
    assert match_skills(["Python"], [])["score"] is None
