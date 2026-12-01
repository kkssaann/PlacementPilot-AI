"""Local LangChain document indexing and Chroma semantic retrieval.

Step 2 provides retrieval only. Groq-grounded answers are added in Step 3.
Documents stay in data/chroma on this computer (not in Groq).
"""
import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Callable

from placementpilot.config import DATA_DIR
from placementpilot.embeddings import get_embeddings
from placementpilot.models import Job

COLLECTION_NAME = "placementpilot_knowledge_v1"
CHROMA_PATH = DATA_DIR / "chroma"


@lru_cache(maxsize=1)
def get_store():
    """Open or create the on-disk vector database."""
    from langchain_chroma import Chroma

    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_PATH),
        embedding_function=get_embeddings(),
    )


def split_content(text: str) -> list[str]:
    """Keep passages small enough for useful semantic retrieval."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=850,
        chunk_overlap=120,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return [chunk.strip() for chunk in splitter.split_text(text) if chunk.strip()]


def stable_chunk_id(source_id: str, part: int) -> str:
    """Re-indexing a document updates existing chunks rather than duplicating them."""
    return hashlib.sha256(f"{source_id}:{part}".encode("utf-8")).hexdigest()


def index_text(text: str, source_id: str, metadata: dict, store=None) -> int:
    """Upsert chunks and delete stale chunks from an older copy of this source."""
    if not text.strip():
        return 0
    from langchain_core.documents import Document

    chunks = split_content(text)
    if not chunks:
        return 0

    db = store if store is not None else get_store()
    previous_ids = db.get(where={"source_id": source_id}).get("ids", [])
    ids = [stable_chunk_id(source_id, n) for n in range(len(chunks))]
    documents = [
        Document(
            page_content=chunk,
            metadata={**metadata, "source_id": source_id, "chunk": n + 1},
        )
        for n, chunk in enumerate(chunks)
    ]
    db.add_documents(documents=documents, ids=ids)
    # Delete only after saving the replacement, so failures don't lose old data.
    obsolete = list(set(previous_ids) - set(ids))
    if obsolete:
        db.delete(ids=obsolete)
    return len(ids)


def index_job_descriptions(
    jobs: list[Job], get_description: Callable[[Job], str], limit: int = 5
) -> dict:
    """Index a small, user-selected shortlist of publicly posted jobs."""
    if not 1 <= limit <= 15:
        raise ValueError("Choose 1 to 15 jobs per indexing batch.")
    indexed, total_chunks, errors = 0, 0, []
    for job in jobs[:limit]:
        try:
            description = get_description(job)
            if not description.strip():
                errors.append(f"{job.company} — {job.title}: empty description")
                continue
            chunks = index_text(
                text=f"{job.title}\n{job.company}\n{job.location}\n\n{description}",
                source_id=f"job:{job.key}",
                metadata={
                    "kind": "job", "title": job.title, "company": job.company,
                    "location": job.location, "url": job.apply_url,
                    "source_name": f"{job.company} — {job.title}",
                },
            )
            indexed += 1
            total_chunks += chunks
        except Exception as exc:
            # The other jobs should still be indexed if one board fails.
            errors.append(f"{job.company} — {job.title}: {type(exc).__name__}: {str(exc)[:130]}")
    return {"indexed": indexed, "chunks": total_chunks, "errors": errors}


def index_policy_pdf(filename: str, pdf_bytes: bytes) -> dict:
    """Index an uploaded text-based placement-policy PDF, preserving page references."""
    import pymupdf

    if not pdf_bytes or len(pdf_bytes) > 8 * 1024 * 1024:
        raise ValueError("Choose a nonempty PDF of at most 8 MB.")
    source_name = Path(filename).name[:150]
    file_hash = hashlib.sha256(pdf_bytes).hexdigest()

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf:
        if pdf.needs_pass:
            raise ValueError("Password-protected PDFs are not supported.")
        if len(pdf) > 25:
            raise ValueError("Choose a placement PDF of at most 25 pages.")
        pages = [(page.number + 1, page.get_text(sort=True)) for page in pdf]

    indexed_pages = 0
    chunks = 0
    for page_number, text in pages:
        if not text.strip():
            continue
        chunks += index_text(
            text=text,
            source_id=f"pdf:{file_hash}:page:{page_number}",
            metadata={
                "kind": "pdf", "title": source_name, "company": "",
                "location": "", "url": "", "source_name": source_name,
                "page": page_number,
            },
        )
        indexed_pages += 1
    return {"pages": indexed_pages, "chunks": chunks}


def search_knowledge(question: str, k: int = 5) -> list[dict]:
    """Find passages with similar meaning; does not generate an AI answer."""
    if not question.strip():
        return []
    if not 1 <= k <= 10:
        raise ValueError("k must be between 1 and 10.")
    db = get_store()
    # A new collection can be empty; avoid an unnecessary query.
    if not db.get(include=[]).get("ids"):
        return []
    matches = db.similarity_search(question.strip(), k=k)
    return [
        {"text": document.page_content, "metadata": dict(document.metadata)}
        for document in matches
    ]
