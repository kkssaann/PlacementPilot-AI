"""Offline unit tests. No Groq, ChromaDB or live jobs required."""
import json

import pytest

from placementpilot import evaluation as ev


RAG_CASE = {
    "id": "policy_1", "question": "What CGPA is needed?", "kind": "pdf",
    "k": 3, "expected_sources": ["campus_rules.pdf", "placements.pdf"],
    "expected_answer_terms": ["7.5", "CGPA"],
}


def passage(name: str) -> dict:
    return {"text": "The eligibility threshold is 7.5 CGPA.",
            "metadata": {"source_name": name, "kind": "pdf"}}


def test_rag_scores_retrieval_precision_recall_mrr():
    result = ev.score_rag_case(RAG_CASE, [passage("irrelevant.pdf"), passage("CAMPUS_RULES.PDF"), passage("placements.pdf")])
    assert result["hit_at_k"] == 1
    assert result["precision_at_k"] == pytest.approx(.667, abs=.001)
    assert result["recall_at_k"] == 1
    assert result["reciprocal_rank"] == .5


def test_rag_no_matches_are_zero():
    result = ev.score_rag_case(RAG_CASE, [])
    assert all(result[key] == 0 for key in ("hit_at_k", "precision_at_k", "recall_at_k", "reciprocal_rank"))


def test_rag_checks_citation_number_and_lexical_coverage():
    result = ev.score_rag_case(RAG_CASE, [passage("campus_rules.pdf")],
                               answer="Minimum 7.5 CGPA [1]", model_called=True)
    assert result["citation_numbers_valid"] is True
    assert result["citations_present"] is True
    assert result["answer_term_coverage"] == 1
    invalid = ev.score_rag_case(RAG_CASE, [passage("campus_rules.pdf")], answer="See [2]")
    assert invalid["citation_numbers_valid"] is False
    missing = ev.score_rag_case(RAG_CASE, [passage("campus_rules.pdf")], answer="7.5 CGPA")
    assert missing["citations_present"] is False
    assert missing["citation_numbers_valid"] is False


def test_rag_evaluate_with_mocked_retriever():
    calls = []

    def retrieve(question, k, kind):
        calls.append((question, k, kind))
        return [passage("campus_rules.pdf")]

    report = ev.evaluate_rag([RAG_CASE], retrieve_fn=retrieve)
    assert calls == [("What CGPA is needed?", 3, "pdf")]
    assert report["summary"]["evaluated"] == 1
    assert report["summary"]["recall_at_k"] == .5
    assert "citations_present" not in report["summary"]
    assert report["mode"] == "retrieval_only"


def test_rag_evaluate_answers_from_single_service_call():
    def answer(question, k, kind):
        return {"answer": "Requirement is 7.5 CGPA [1]", "sources": [passage("campus_rules.pdf")], "model_called": True}

    def should_not_run(*args, **kwargs):
        raise AssertionError("Do not retrieve twice when generating an answer")

    report = ev.evaluate_rag([RAG_CASE], retrieve_fn=should_not_run, answer_fn=answer)
    assert report["mode"] == "retrieval_and_answers"
    assert report["summary"]["citation_numbers_valid"] == 1
    assert report["summary"]["answer_term_coverage"] == 1


def test_rag_error_sanitizes_private_text():
    def fail(*args, **kwargs):
        raise RuntimeError("PRIVATE UPLOADED DOCUMENT CONTENT")

    report = ev.evaluate_rag([RAG_CASE], retrieve_fn=fail)
    assert report["summary"]["failed_cases"] == 1
    assert "PRIVATE" not in json.dumps(report)


def test_agent_scores_route_precision_recall_and_exact():
    case = {"id": "tools", "expected_tools": ["search_jobs", "match_skills", "study_plan"]}
    record = ev.score_agent_case(case, ["search_jobs", "rag_retrieval"])
    assert record["exact_tool_match"] == 0
    assert record["tool_precision"] == .5
    assert record["tool_recall"] == pytest.approx(.333, abs=.001)
    assert record["tool_f1"] == .4
    assert record["trace_order_valid"] is True


def test_agent_trace_rejects_duplicates_and_wrong_order():
    case = {"id": "trace", "expected_tools": ["search_jobs", "study_plan"]}
    assert ev.score_agent_case(case, ["study_plan", "search_jobs"])["trace_order_valid"] is False
    assert ev.score_agent_case(case, ["search_jobs", "search_jobs"])["trace_order_valid"] is False
    assert ev.score_agent_case(case, ["search_jobs", "study_plan"])["exact_tool_match"] == 1


def test_agent_route_normalizes_match_requires_search():
    cases = [{"id": "match", "question": "Match my skills", "expected_tools": ["match_skills", "search_jobs"]}]
    report = ev.evaluate_agent(cases, route_fn=lambda question: {
        "match_skills": True, "search_jobs": False,
    })
    assert report["summary"]["exact_tool_match"] == 1
    assert report["cases"][0]["observed_tools"] == ["search_jobs", "match_skills"]


def test_agent_evaluate_full_graph_with_mocked_backend():
    case = {"id": "full", "question": "Find and plan", "skills": ["Python"],
            "role": "AI", "location": "Bengaluru", "expected_tools": ["search_jobs", "study_plan"]}
    seen = []

    def run(**kwargs):
        seen.append(kwargs)
        return {"tools_used": ["search_jobs", "study_plan"]}

    report = ev.evaluate_agent([case], agent_fn=run)
    assert report["mode"] == "full_graph"
    assert seen[0]["role"] == "AI"
    assert report["summary"]["micro_tool_precision"] == 1


def test_load_cases_accepts_gold_and_rejects_placeholders(tmp_path):
    path = tmp_path / "rag.json"
    path.write_text(json.dumps([RAG_CASE]), encoding="utf-8")
    assert ev.load_cases(path, "rag")[0]["id"] == "policy_1"
    path.write_text(json.dumps([{**RAG_CASE, "expected_sources": ["REPLACE_WITH_POLICY.pdf"]}]))
    with pytest.raises(ValueError, match="Edit the expected_sources"):
        ev.load_cases(path, "rag")


def test_load_cases_rejects_invalid_agent_tools(tmp_path):
    path = tmp_path / "agent.json"
    path.write_text(json.dumps([{"id": "bad", "question": "Find jobs", "expected_tools": ["delete_jobs"]}]))
    with pytest.raises(ValueError, match="expected_tools"):
        ev.load_cases(path, "agent")


def test_load_cases_accepts_agent_gold_dataset():
    from placementpilot.config import ROOT
    cases = ev.load_cases(ROOT / "eval_cases" / "agent_cases.json", "agent")
    assert len(cases) == 5
    assert cases[0]["expected_tools"] == ["search_jobs"]


def test_cli_report_on_mocked_agent(tmp_path, monkeypatch, capsys):
    import sys
    from types import ModuleType
    fake_agent = ModuleType("placementpilot.agent")
    fake_agent.route_question = lambda question: {"search_jobs": True}
    monkeypatch.setitem(sys.modules, "placementpilot.agent", fake_agent)
    file_path = tmp_path / "cases.json"
    output = tmp_path / "results.json"
    file_path.write_text(json.dumps([
        {"id": "test", "question": "Find AI jobs", "expected_tools": ["search_jobs"]}
    ]), encoding="utf-8")
    assert ev.main(["agent", "--cases", str(file_path), "--output", str(output)]) == 0
    assert json.loads(output.read_text())["summary"]["exact_tool_match"] == 1
    assert "Saved agent evaluation report" in capsys.readouterr().out
