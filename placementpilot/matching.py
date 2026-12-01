"""Explainable, conservative technical skill matching (not hiring probability)."""
import re

# Equivalences used only when the evidence truly represents the same skill/category.
ALIASES = {
    "python": {"python"},
    "git": {"git", "version control", "version control git"},
    "version control": {"git", "version control", "version control git"},
    "rag framework": {"langchain", "llamaindex", "langgraph", "haystack"},
    "agentic framework": {"langgraph", "langchain", "llamaindex"},
    "rag agent framework": {"langchain", "llamaindex", "langgraph"},
    "vector database": {"chromadb", "chroma", "faiss", "pinecone", "qdrant", "weaviate", "milvus", "vector database"},
    "vector databases": {"chromadb", "chroma", "faiss", "pinecone", "qdrant", "weaviate", "milvus", "vector database"},
    "llm api": {"openai api", "anthropic api", "groq api", "llm api"},
    "llm apis": {"openai api", "anthropic api", "groq api", "llm api"},
    "rest api": {"rest api", "restful api"},
    "rest apis": {"rest api", "restful api"},
    "testing": {"pytest", "unittest", "software testing", "testing"},
    "scikit learn": {"scikit learn", "sklearn"},
    "chroma": {"chroma", "chromadb"},
    "chromadb": {"chroma", "chromadb"},
}


def normalize(skill: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", skill.lower()).strip()


def matching_evidence(requirement: str, student_skills: list[str]) -> str | None:
    """Return a resume skill demonstrating the requirement, or None."""
    normalized = {normalize(s): s for s in student_skills}
    # Exact requirements and explicitly offered alternatives.
    options = re.split(r"\s+or\s+", requirement, flags=re.IGNORECASE)
    for option in options:
        key = normalize(option)
        if key in normalized:
            return normalized[key]
        for equivalent in ALIASES.get(key, {key}):
            if equivalent in normalized:
                return normalized[equivalent]
    return None


def match_skills(student_skills: list[str], required_skills: list[str]) -> dict:
    matched = []
    not_verified = []
    evidence = {}

    for requirement in required_skills:
        proof = matching_evidence(requirement, student_skills)
        if proof:
            matched.append(requirement)
            evidence[requirement] = proof
        else:
            not_verified.append(requirement)

    score = round(100 * len(matched) / len(required_skills), 1) if required_skills else None
    return {
        "matched": matched,
        "not_verified": not_verified,
        "evidence": evidence,
        "score": score,
    }
