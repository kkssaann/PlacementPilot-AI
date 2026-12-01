"""Audit PlacementPilot's 30-case RAG and agent gold datasets.

Run from project root:
    python -m placementpilot.gold_audit
    python -m placementpilot.gold_audit --check-index

--check-index compares expected RAG sources and expected answer terms
against YOUR local ChromaDB texts. It does not send documents to a service.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import unicodedata

from placementpilot.config import ROOT
from placementpilot.evaluation import load_cases

CASES_DIR = ROOT / "eval_cases"
SPLITS = {
    "rag": ("rag_cases_30.json", "rag_dev_10.json", "rag_heldout_20.json"),
    "agent": ("agent_cases_30.json", "agent_dev_10.json", "agent_heldout_20.json"),
}


def normalize(value: str) -> str:
    text = unicodedata.normalize("NFKC", value).casefold()
    for character in "–—−‑":
        text = text.replace(character, "-")
    return " ".join(text.split())


def audit_files(base: Path = CASES_DIR) -> dict:
    """Verify unique labels, correct 10/20 split, and valid gold schema."""
    summary = {}
    for kind, filenames in SPLITS.items():
        full = load_cases(base / filenames[0], kind)
        dev = load_cases(base / filenames[1], kind)
        test = load_cases(base / filenames[2], kind)
        assert (len(full), len(dev), len(test)) == (30, 10, 20), (
            f"Wrong {kind} dataset sizes; expected 30 total, 10 dev, 20 held-out."
        )
        ids = [c["id"] for c in full]
        id_dev = {c["id"] for c in dev}
        id_test = {c["id"] for c in test}
        assert id_dev.isdisjoint(id_test), f"{kind} split has duplicated IDs"
        assert set(ids) == id_dev | id_test, f"{kind} split does not cover all questions"
        questions = [normalize(c["question"]) for c in full]
        assert len(set(questions)) == len(questions), f"{kind} has identical questions"
        full_by_id = {c["id"]: c for c in full}
        for c in dev + test:
            assert full_by_id[c["id"]] == c, f"{kind} split changed {c['id']}"
        if kind == "rag":
            src = Counter(x for case in full for x in case["expected_sources"])
            assert all(case.get("kind") == "job" for case in full)
            assert all(case.get("expected_answer_terms") for case in full)
            summary[kind] = {
                "total": len(full), "development": len(dev), "heldout": len(test),
                "distinct_gold_sources": len(src),
                "source_counts": dict(src),
                "question_categories": dict(Counter(c["category"] for c in full)),
            }
        else:
            dist = Counter("+".join(c["expected_tools"]) or "no_tools" for c in full)
            summary[kind] = {
                "total": len(full), "development": len(dev), "heldout": len(test),
                "tool_patterns": dict(dist),
            }
    return summary


def audit_index(rag_cases: list[dict], documents: list[str], metadatas: list[dict]) -> dict:
    """Verify that label evidence occurs in this actual local Chroma index.

    Source/term checks are lexical and cannot by themselves establish that a
    passage fully answers a question; manually review hard/comparison cases.
    """
    corpus = {}
    for text, meta in zip(documents, metadatas):
        if not isinstance(meta, dict):
            continue
        source = meta.get("source_name") or meta.get("title")
        if not source:
            continue
        corpus.setdefault(normalize(str(source)), []).append(normalize(str(text)))

    problems = []
    for case in rag_cases:
        names = [normalize(src) for src in case["expected_sources"]]
        missing_sources = [s for s in case["expected_sources"] if normalize(s) not in corpus]
        joined = " ".join(" ".join(corpus.get(s, [])) for s in names)
        missing_terms = [t for t in case.get("expected_answer_terms", []) if normalize(t) not in joined]
        if missing_sources or missing_terms:
            problems.append({
                "case": case["id"], "missing_sources": missing_sources,
                "missing_answer_terms": missing_terms,
            })
    return {
        "checked": len(rag_cases),
        "cases_with_verification_issues": len(problems),
        "issues": problems,
        "note": "Lexical audit only, not RAG performance, answer correctness or faithfulness.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-index", action="store_true", help="Check gold labels against local ChromaDB document text")
    args = parser.parse_args()
    try:
        print(json.dumps({"dataset_validation": audit_files()}, ensure_ascii=False, indent=2))
    except (AssertionError, ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"Gold dataset validation failed: {exc}")
        return 1
    if not args.check_index:
        return 0
    try:
        from placementpilot.rag import get_store
        store = get_store()
        result = store.get(include=["metadatas", "documents"], limit=10000)
        cases = load_cases(CASES_DIR / SPLITS["rag"][0], "rag")
        report = audit_index(cases, result.get("documents", []), result.get("metadatas", []))
        print(json.dumps({"local_index_audit": report}, ensure_ascii=False, indent=2))
        return 0 if not report["cases_with_verification_issues"] else 1
    except Exception as exc:
        print(f"Local index audit could not run: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
