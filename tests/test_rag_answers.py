
"""Offline tests for LangChain RAG answers."""

from types import SimpleNamespace

import pytest

from placementpilot import rag_answers


class FakeRetriever:

    def __init__(self, docs):
        self.docs = docs
        self.last_question = None

    def invoke(self, question):
        self.last_question = question
        return self.docs


class FakeDB:

    def __init__(self, docs):
        self.docs = docs
        self.kwargs = None

    def get(self, include=None):
        return {
            "ids": [
                str(i)
                for i in range(len(self.docs))
            ]
        }

    def as_retriever(self, search_kwargs):
        self.kwargs = search_kwargs
        return FakeRetriever(self.docs)


class FakeChain:

    def __init__(self):
        self.payload = None

    def invoke(self, payload):
        self.payload = payload
        return (
            "Python and RAG are mentioned "
            "in the posting [1]."
        )


def make_doc(
    text="Python and RAG",
    kind="job"
):
    return SimpleNamespace(
        page_content=text,
        metadata={
            "source_name": "Example Ltd — AI Engineer",
            "kind": kind,
            "url": "https://example.org/job",
            "page": 2,
        },
    )


def test_retrieve_uses_filter(monkeypatch):

    store = FakeDB([make_doc()])

    monkeypatch.setattr(
        rag_answers,
        "get_store",
        lambda: store,
    )

    result = rag_answers.retrieve_evidence(
        "RAG roles",
        k=3,
        kind="job",
    )

    assert store.kwargs == {
        "k": 3,
        "filter": {"kind": "job"},
    }

    assert result[0]["metadata"]["kind"] == "job"


def test_retrieve_all_sources_has_no_filter(monkeypatch):

    store = FakeDB([make_doc()])

    monkeypatch.setattr(
        rag_answers,
        "get_store",
        lambda: store,
    )

    rag_answers.retrieve_evidence(
        "RAG",
        kind="all",
    )

    assert store.kwargs == {"k": 5}


def test_empty_index_skips_retriever(monkeypatch):

    monkeypatch.setattr(
        rag_answers,
        "get_store",
        lambda: FakeDB([]),
    )

    assert rag_answers.retrieve_evidence("anything") == []


def test_input_validation():

    assert rag_answers.retrieve_evidence("   ") == []

    with pytest.raises(
        ValueError,
        match="between",
    ):
        rag_answers.retrieve_evidence(
            "test",
            k=11,
        )

    with pytest.raises(
        ValueError,
        match="source",
    ):
        rag_answers.retrieve_evidence(
            "test",
            kind="other",
        )


def test_evidence_has_numbers_and_pdf_page():

    text = rag_answers.format_evidence([
        {
            "text": "A sample policy",
            "metadata": {
                "source_name": "policy.pdf",
                "page": 4,
            },
        }
    ])

    assert "[Source 1] policy.pdf (page 4)" in text
    assert "A sample policy" in text


def test_answer_uses_evidence_and_citations(monkeypatch):

    chain = FakeChain()

    monkeypatch.setattr(
        rag_answers,
        "GROQ_API_KEY",
        "fake-key",
    )

    monkeypatch.setattr(
        rag_answers,
        "retrieve_evidence",
        lambda *a, **kw: [
            {
                "text": "Python and RAG",
                "metadata": {
                    "source_name": "Sample"
                },
            }
        ],
    )

    monkeypatch.setattr(
        rag_answers,
        "get_answer_chain",
        lambda: chain,
    )

    response = rag_answers.answer_knowledge_question(
        "Which jobs involve RAG?"
    )

    assert "[1]" in response["answer"]
    assert response["model_called"] is True
    assert "[Source 1]" in chain.payload["context"]

    assert (
        response["sources"][0]["metadata"]["source_name"]
        == "Sample"
    )


def test_no_sources_means_no_model_call(monkeypatch):

    monkeypatch.setattr(
        rag_answers,
        "GROQ_API_KEY",
        "fake-key",
    )

    monkeypatch.setattr(
        rag_answers,
        "retrieve_evidence",
        lambda *a, **kw: [],
    )

    monkeypatch.setattr(
        rag_answers,
        "get_answer_chain",
        lambda: pytest.fail(
            "Should not call LLM"
        ),
    )

    result = rag_answers.answer_knowledge_question(
        "What is the policy?",
        kind="pdf",
    )

    assert result["model_called"] is False
    assert result["sources"] == []


def test_missing_key(monkeypatch):

    monkeypatch.setattr(
        rag_answers,
        "GROQ_API_KEY",
        "",
    )

    with pytest.raises(
        ValueError,
        match="GROQ_API_KEY",
    ):
        rag_answers.answer_knowledge_question(
            "Question"
        )


def test_provider_error_is_sanitized(monkeypatch):

    class BrokenChain:
        def invoke(self, payload):
            raise RuntimeError(
                "SENSITIVE RESUME TEXT inside raw error"
            )

    monkeypatch.setattr(
        rag_answers,
        "GROQ_API_KEY",
        "fake-key",
    )

    monkeypatch.setattr(
        rag_answers,
        "retrieve_evidence",
        lambda *a, **kw: [
            {
                "text": "some text",
                "metadata": {
                    "source_name": "Sample"
                },
            }
        ],
    )

    monkeypatch.setattr(
        rag_answers,
        "get_answer_chain",
        lambda: BrokenChain(),
    )

    with pytest.raises(
        ValueError,
        match="couldn't generate",
    ) as exc:
        rag_answers.answer_knowledge_question(
            "Question"
        )

    assert "SENSITIVE" not in str(exc.value)
