"""Offline checks for 30-case gold datasets, with no Groq or Chroma calls."""
from pathlib import Path
from placementpilot.gold_audit import audit_files, audit_index, normalize
from placementpilot.config import ROOT
from placementpilot.evaluation import load_cases


def test_both_datasets_have_30_cases_and_correct_holdout_split():
    summary = audit_files()
    assert summary["rag"]["total"] == 30
    assert summary["agent"]["total"] == 30
    assert summary["rag"]["heldout"] == 20
    assert summary["agent"]["development"] == 10


def test_labels_are_compatible_with_the_current_evaluation_runner():
    for kind in ("rag", "agent"):
        cases = load_cases(ROOT / "eval_cases" / f"{kind}_cases_30.json", kind)
        assert len(cases) == 30


def test_normalization_handles_different_hyphen_and_dash_characters():
    assert normalize("2–4 years") == normalize("2-4 years")
    assert normalize("LYNX   Analytics") == normalize("Lynx Analytics")


def test_index_audit_reports_missing_terms_and_sources():
    cases = [
        {"id": "a", "expected_sources": ["Example — Role"], "expected_answer_terms": ["Python", "FastAPI"]},
        {"id": "b", "expected_sources": ["Missing — Role"], "expected_answer_terms": ["Python"]},
    ]
    result = audit_index(cases, ["We use Python for applications"], [{"source_name": "Example — Role"}])
    assert result["checked"] == 2
    assert result["cases_with_verification_issues"] == 2
    assert result["issues"][0]["missing_answer_terms"] == ["FastAPI"]
    assert result["issues"][1]["missing_sources"] == ["Missing — Role"]
