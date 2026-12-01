"""Gold-label evaluation for PlacementPilot RAG and LangGraph routing.

CLI, from the project root:
  python -m placementpilot.evaluation rag --cases eval_cases/rag_cases.json
  python -m placementpilot.evaluation agent --cases eval_cases/agent_cases.json
  python -m placementpilot.evaluation rag --cases ... --with-answers
  python -m placementpilot.evaluation agent --cases ... --execute-agent

Default runs use the REAL Chroma retriever or REAL Groq planner, respectively.
No implicit LLM judge: answer checks are simple deterministic diagnostics.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Callable

from placementpilot.config import ROOT

VALID_TOOLS = frozenset({"search_jobs", "match_skills", "rag_retrieval", "study_plan"})
TOOL_ORDER = ("search_jobs", "match_skills", "rag_retrieval", "study_plan")
KINDS = frozenset({"all", "pdf", "job"})
_CITATIONS = re.compile(r"\[(\d+)\]")


def _normal(value: str) -> str:
    return " ".join(value.casefold().split())


def _round(value: float) -> float:
    return round(value, 3)


def _ratio(a: int, b: int) -> float:
    return a / b if b else 0.0


def _average(numbers: list[float]) -> float | None:
    return _round(sum(numbers) / len(numbers)) if numbers else None


def load_cases(path: str | Path, kind: str) -> list[dict]:
    """Read manually labeled cases; fail fast on unusable gold labels."""
    with open(path, encoding="utf-8") as f:
        cases = json.load(f)
    if not isinstance(cases, list) or not 1 <= len(cases) <= 50:
        raise ValueError("Case file must be a JSON list containing 1-50 labeled cases.")
    seen = set()
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("Every evaluation case must be an object.")
        case_id, question = case.get("id"), case.get("question")
        if not isinstance(case_id, str) or not case_id.strip() or case_id in seen:
            raise ValueError("Each case needs a non-empty, unique string id.")
        seen.add(case_id)
        if not isinstance(question, str) or not 2 <= len(question.strip()) <= 1000:
            raise ValueError(f"Case '{case_id}' needs a 2-1000 character question.")
        if kind == "rag":
            names = case.get("expected_sources")
            if (not isinstance(names, list) or not names or
                    any(not isinstance(s, str) or not s.strip() for s in names)):
                raise ValueError(f"Case '{case_id}' needs expected_sources: [indexed filename(s)].")
            if any("REPLACE_WITH" in name for name in names):
                raise ValueError(
                    f"Edit the expected_sources in '{case_id}' to match actual indexed "
                    "source_name values before running an evaluation."
                )
            if case.get("kind", "all") not in KINDS:
                raise ValueError(f"Unknown knowledge kind in case '{case_id}'.")
            if not isinstance(case.get("k", 5), int) or not 1 <= case.get("k", 5) <= 10:
                raise ValueError(f"Case '{case_id}' needs k between 1 and 10.")
            terms = case.get("expected_answer_terms", [])
            if not isinstance(terms, list) or any(not isinstance(x, str) or not x.strip() for x in terms):
                raise ValueError(f"Case '{case_id}' needs a list of expected_answer_terms.")
        elif kind == "agent":
            tools = case.get("expected_tools")
            if not isinstance(tools, list) or len(tools) != len(set(tools)) or not set(tools) <= VALID_TOOLS:
                raise ValueError(f"Case '{case_id}' needs unique expected_tools from {sorted(VALID_TOOLS)}.")
            if any(not isinstance(case.get(s, ""), str) or len(case.get(s, "")) > 80 for s in ("role", "location")):
                raise ValueError(f"Invalid role/location in '{case_id}'.")
            skills = case.get("skills", [])
            if (not isinstance(skills, list) or len(skills) > 40 or
                    any(not isinstance(x, str) or not x.strip() or len(x) > 80 for x in skills)):
                raise ValueError(f"Invalid skills in '{case_id}'.")
        else:
            raise ValueError("kind must be 'rag' or 'agent'.")
    return cases


def _source_name(passage: dict) -> str:
    meta = passage.get("metadata", {})
    return str(meta.get("source_name") or meta.get("title") or "")


def score_rag_case(case: dict, passages: list[dict], *, answer: str | None = None,
                   model_called: bool = False) -> dict:
    """Evaluate actual retrieved source names against manual gold labels.

    Recall@k is over unique expected source names. Precision@k counts passages,
    which can contain multiple chunks from the same relevant document.
    Citation validity only checks number ranges, NOT factual support.
    """
    expected = {_normal(x) for x in case["expected_sources"]}
    k = case.get("k", 5)
    found = [_normal(_source_name(p)) for p in passages[:k]]
    matches = [index + 1 for index, source in enumerate(found) if source in expected]
    matched_sources = expected.intersection(found)
    first_rank = matches[0] if matches else None
    record = {
        "id": case["id"],
        "expected_sources": list(case["expected_sources"]),
        "retrieved_sources": [_source_name(p) for p in passages[:k]],
        "hit_at_k": int(bool(matches)),
        "precision_at_k": _round(len(matches) / k),
        "recall_at_k": _round(len(matched_sources) / len(expected)),
        "reciprocal_rank": _round(1 / first_rank) if first_rank else 0.0,
    }
    if answer is not None:
        citations = [int(n) for n in _CITATIONS.findall(answer)]
        valid = all(1 <= n <= len(passages) for n in citations)
        terms = case.get("expected_answer_terms", [])
        record.update({
            "model_called": model_called,
            "citations_present": bool(citations),
            "citation_numbers_valid": valid and bool(citations),
            "answer_term_coverage": _round(sum(_normal(t) in _normal(answer) for t in terms) / len(terms)) if terms else None,
        })
    return record


def _tools_from_plan(plan) -> set[str]:
    """Mirror the LangGraph graph's normalization of match_skills -> search_jobs."""
    if hasattr(plan, "model_dump"):
        plan = plan.model_dump()
    if not isinstance(plan, dict):
        raise ValueError("Agent returned an invalid routing plan.")
    found = set()
    if plan.get("search_jobs") or plan.get("match_skills"):
        found.add("search_jobs")
    if plan.get("match_skills"):
        found.add("match_skills")
    if plan.get("use_rag"):
        found.add("rag_retrieval")
    if plan.get("study_plan"):
        found.add("study_plan")
    return found


def score_agent_case(case: dict, observed_tools: list[str]) -> dict:
    expected = set(case["expected_tools"])
    observed = set(observed_tools)
    tp = len(expected & observed)
    precision = _ratio(tp, len(observed)) if observed else (1.0 if not expected else 0.0)
    recall = _ratio(tp, len(expected)) if expected else (1.0 if not observed else 0.0)
    f1 = _ratio(2 * precision * recall, precision + recall)
    order_positions = [TOOL_ORDER.index(t) for t in observed_tools if t in VALID_TOOLS]
    trace_valid = (len(observed) == len(observed_tools) and observed <= VALID_TOOLS
                   and order_positions == sorted(order_positions))
    return {
        "id": case["id"],
        "expected_tools": sorted(expected),
        "observed_tools": list(observed_tools),
        "exact_tool_match": int(expected == observed),
        "tool_precision": _round(precision),
        "tool_recall": _round(recall),
        "tool_f1": _round(f1),
        "trace_order_valid": trace_valid,
        "true_positive": tp,
        "false_positive": len(observed - expected),
        "false_negative": len(expected - observed),
    }


def summarize(kind: str, records: list[dict], mode: str) -> dict:
    ok = [record for record in records if "error" not in record]
    summary = {"evaluated": len(ok), "failed_cases": len(records) - len(ok)}
    if kind == "rag":
        for field in ("hit_at_k", "precision_at_k", "recall_at_k", "reciprocal_rank",
                      "citations_present", "citation_numbers_valid", "answer_term_coverage"):
            numbers = [r[field] for r in ok if r.get(field) is not None]
            if numbers:
                summary[field] = _average(numbers)
    else:
        for field in ("exact_tool_match", "tool_precision", "tool_recall", "tool_f1",
                      "trace_order_valid"):
            summary[field] = _average([float(r[field]) for r in ok])
        tp = sum(r["true_positive"] for r in ok)
        fp = sum(r["false_positive"] for r in ok)
        fn = sum(r["false_negative"] for r in ok)
        summary["micro_tool_precision"] = _round(_ratio(tp, tp + fp)) if tp + fp else 1.0
        summary["micro_tool_recall"] = _round(_ratio(tp, tp + fn)) if tp + fn else 1.0
    return {
        "kind": kind,
        "mode": mode,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "note": (
            "Manual source labels; no LLM-as-judge. Citation validity checks numbering only. "
            "Answer-term coverage is lexical, not semantic correctness or faithfulness."
            if kind == "rag" else
            "Tool selection/trace metrics only; do not interpret as final-answer quality "
            "or real-world job-search coverage."
        ),
        "summary": summary,
        "cases": records,
    }


def evaluate_rag(cases: list[dict], *, retrieve_fn: Callable | None = None,
                 answer_fn: Callable | None = None) -> dict:
    """Default uses real Chroma. Set answer_fn to use actual RAG generation."""
    if retrieve_fn is None:
        from placementpilot.rag_answers import retrieve_evidence
        retrieve_fn = retrieve_evidence
    records = []
    for case in cases:
        try:
            if answer_fn is not None:
                result = answer_fn(case["question"], k=case.get("k", 5),
                                   kind=case.get("kind", "all"))
                passages = result["sources"]
                record = score_rag_case(
                    case, passages, answer=result["answer"],
                    model_called=bool(result.get("model_called", False)),
                )
            else:
                passages = retrieve_fn(case["question"], k=case.get("k", 5),
                                       kind=case.get("kind", "all"))
                record = score_rag_case(case, passages)
            records.append(record)
        except Exception as exc:
            # Avoid putting exceptions from Groq, uploaded documents or HTTP in JSON.
            records.append({"id": case["id"], "error": type(exc).__name__})
    return summarize("rag", records, "retrieval_and_answers" if answer_fn else "retrieval_only")


def evaluate_agent(cases: list[dict], *, route_fn: Callable | None = None,
                   agent_fn: Callable | None = None) -> dict:
    """Default invokes real Groq tool router. Optional full LangGraph execution."""
    if route_fn is None and agent_fn is None:
        from placementpilot.agent import route_question
        route_fn = route_question
    records = []
    for case in cases:
        try:
            if agent_fn is None:
                observed = sorted(_tools_from_plan(route_fn(case["question"])),
                                  key=TOOL_ORDER.index)
            else:
                result = agent_fn(
                    question=case["question"], skills=case.get("skills", []),
                    role=case.get("role", ""), location=case.get("location", ""),
                )
                observed = result["tools_used"]
            records.append(score_agent_case(case, observed))
        except Exception as exc:
            records.append({"id": case["id"], "error": type(exc).__name__})
    return summarize("agent", records, "full_graph" if agent_fn else "groq_routing_only")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["rag", "agent", "sources"], help="What to evaluate (or list indexed sources)")
    parser.add_argument("--cases", help="Path to labeled JSON cases")
    parser.add_argument("--with-answers", action="store_true",
                        help="RAG only: call Groq and check citations/answer terms")
    parser.add_argument("--execute-agent", action="store_true",
                        help="Agent only: execute complete LangGraph graph and tools")
    parser.add_argument("--output", help="Save a JSON report at this path")
    args = parser.parse_args(argv)
    if args.kind == "sources":
        from placementpilot.rag import get_store
        try:
            metadatas = get_store().get(include=["metadatas"], limit=5000).get("metadatas", [])
            names = sorted({_source_name({"metadata": m}) for m in metadatas if m})
            print("Indexed source_name values (use these in expected_sources):")
            for name in names:
                print(f"  {name}")
            if not names:
                print("  No indexed sources yet; add jobs/PDFs in Streamlit RAG Assistant.")
            return 0
        except Exception:
            print("Could not open the local ChromaDB index. Check installation and index setup.")
            return 1
    if not args.cases:
        parser.error("--cases is required for rag and agent")
    if args.with_answers and args.kind != "rag":
        parser.error("--with-answers is only valid for rag")
    if args.execute_agent and args.kind != "agent":
        parser.error("--execute-agent is only valid for agent")
    try:
        cases = load_cases(args.cases, args.kind)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    if args.kind == "rag":
        answer_fn = None
        if args.with_answers:
            from placementpilot.rag_answers import answer_knowledge_question
            answer_fn = answer_knowledge_question
        report = evaluate_rag(cases, answer_fn=answer_fn)
    else:
        agent_fn = None
        if args.execute_agent:
            from placementpilot.agent import ask_career_agent
            agent_fn = ask_career_agent
        report = evaluate_agent(cases, agent_fn=agent_fn)
    path = Path(args.output) if args.output else ROOT / "data" / "evaluations" / f"{args.kind}_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(f"Saved {args.kind} evaluation report to: {path}")
    if report["summary"]["failed_cases"]:
        print("Some cases failed; inspect the report for their case IDs and error types.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
