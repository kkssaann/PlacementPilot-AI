"""Offline tests: simulate Groq/DeepEval so no API keys or Chroma are needed."""
from types import SimpleNamespace

from placementpilot.deepeval_runner import (
    evaluate_cases,
    measure_metrics,
    summarize_judges,
)


class FakeMetric:
    def __init__(self, score=0.75, fails=False):
        self.score = None if fails else score
        self.reason = "ok"
        self.fails = fails

    def measure(self, _case):
        if self.fails:
            raise RuntimeError("test error")

    def is_successful(self):
        return self.score >= 0.7


class FakeTestCase:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class FakeToolCall:
    def __init__(self, name):
        self.name = name


class FakeJudge:
    def get_model_name(self):
        return "fake-judge"


def test_rag_combines_golden_and_deepeval():
    case = {"id": "q", "question": "What is Python?", "expected_sources": ["doc"], "k": 2}
    def fake_answer(question, k, kind):
        return {"answer": "Python [1]", "sources": [
            {"text": "Python is a programming language", "metadata": {"source_name": "doc"}},
            {"text": "Unrelated", "metadata": {"source_name": "other"}},
        ], "model_called": True}
    result = evaluate_cases(
        "rag", [case], judge=FakeJudge(), rag_answer_fn=fake_answer,
        make_test_case=(FakeTestCase, FakeToolCall),
        metrics_factory=lambda _: {"faithfulness": FakeMetric(0.8),
                                    "answer_relevancy": FakeMetric(0.9)},
    )
    assert result["custom_summary"]["precision_at_k"] == 0.5
    assert result["custom_summary"]["hit_at_k"] == 1.0
    assert result["deepeval_summary"]["faithfulness"]["mean"] == 0.8
    assert result["deepeval_summary"]["answer_relevancy"]["judged"] == 1


def test_agent_combines_golden_and_deepeval():
    case = {"id": "t", "question": "Find jobs", "expected_tools": ["search_jobs"]}
    result = evaluate_cases(
        "agent", [case], judge=FakeJudge(),
        agent_fn=lambda **kwargs: {"answer": "Found jobs", "tools_used": ["search_jobs"], "warnings": []},
        make_test_case=(FakeTestCase, FakeToolCall),
        metrics_factory=lambda _: {"tool_correctness": FakeMetric(1),
                                    "answer_quality": FakeMetric(0.6)},
    )
    assert result["custom_summary"]["exact_tool_match"] == 1.0
    assert result["deepeval_summary"]["answer_quality"]["mean"] == 0.6
    assert result["cases"][0]["deepeval"]["answer_quality"]["passed"] is False


def test_judge_failure_is_not_recorded_as_zero():
    d = measure_metrics({"faithfulness": FakeMetric(fails=True)}, FakeTestCase())
    assert d["faithfulness"]["score"] is None
    assert d["faithfulness"]["error"] == "RuntimeError"
    agg = summarize_judges([{"deepeval": d}], "rag")
    assert agg["faithfulness"]["judged"] == 0
    assert agg["faithfulness"]["mean"] is None


def test_rag_without_evidence_skips_judge():
    case = {"id": "none", "question": "Unknown topic", "expected_sources": ["doc"], "k": 2}
    result = evaluate_cases(
        "rag", [case], judge=FakeJudge(),
        rag_answer_fn=lambda *args, **kwargs: {"answer": "No info", "sources": [], "model_called": False},
        make_test_case=(FakeTestCase, FakeToolCall),
        metrics_factory=lambda _: {"faithfulness": FakeMetric(),
                                    "answer_relevancy": FakeMetric()},
    )
    assert result["custom_summary"]["hit_at_k"] == 0
    assert result["deepeval_summary"]["faithfulness"]["judged"] == 0


def test_error_case_does_not_fabricate_scores():
    case = {"id": "api-error", "question": "Find jobs", "expected_tools": ["search_jobs"]}
    def failed(**_kwargs):
        raise ConnectionError("private details should not be logged")
    result = evaluate_cases(
        "agent", [case], judge=FakeJudge(), agent_fn=failed,
        make_test_case=(FakeTestCase, FakeToolCall),
        metrics_factory=lambda _: {"tool_correctness": FakeMetric(),
                                    "answer_quality": FakeMetric()},
    )
    assert result["custom_summary"]["failed_cases"] == 1
    assert result["deepeval_summary"]["answer_quality"]["mean"] is None
    assert result["cases"][0]["error"] == "ConnectionError"


def test_groq_judge_supports_deepeval_pydantic_schema(monkeypatch):
    import json
    import sys
    import types
    from pydantic import BaseModel
    import placementpilot.deepeval_runner as module

    class Output(BaseModel):
        answer: str

    class FakeBase:
        pass

    class FakeGroq:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kwargs: SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(
                        content=json.dumps({"answer": "yes"})
                    ))]
                ))
            )

    monkeypatch.setattr(module, 'GROQ_API_KEY', 'fake', raising=False)
    monkeypatch.setitem(sys.modules, 'deepeval', types.ModuleType('deepeval'))
    m = types.ModuleType('deepeval.models')
    m.DeepEvalBaseLLM = FakeBase
    monkeypatch.setitem(sys.modules, 'deepeval.models', m)
    g = types.ModuleType('groq')
    g.Groq = FakeGroq
    monkeypatch.setitem(sys.modules, 'groq', g)
    judge = module.build_groq_judge()
    result = judge.generate('Judge this', schema=Output)
    assert isinstance(result, Output)
    assert result.answer == 'yes'


def test_groq_judge_reports_bad_json_without_leaking_prompt(monkeypatch):
    import sys
    import types
    from pydantic import BaseModel
    import placementpilot.deepeval_runner as module
    import pytest

    class Output(BaseModel):
        answer: str

    class FakeGroq:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kwargs: SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content='{}'))]
                ))
            )

    monkeypatch.setattr(module, 'GROQ_API_KEY', 'fake', raising=False)
    monkeypatch.setitem(sys.modules, 'deepeval', types.ModuleType('deepeval'))
    m = types.ModuleType('deepeval.models')
    m.DeepEvalBaseLLM = type('FakeBase', (), {})
    monkeypatch.setitem(sys.modules, 'deepeval.models', m)
    g = types.ModuleType('groq')
    g.Groq = FakeGroq
    monkeypatch.setitem(sys.modules, 'groq', g)
    judge = module.build_groq_judge()
    with pytest.raises(ValueError, match='schema-invalid JSON twice') as err:
        judge.generate('PRIVATE_SENSITIVE_PROMPT', schema=Output)
    assert 'PRIVATE_SENSITIVE_PROMPT' not in str(err.value)


def test_make_agent_metrics_explicitly_uses_groq_judge(monkeypatch):
    """Regression: ToolCorrectness must not initialize default OpenAI judge."""
    import sys
    import types
    import placementpilot.deepeval_runner as runner

    seen = {}
    judge = FakeJudge()

    def tool_metric(**kwargs):
        seen['tool'] = kwargs
        return FakeMetric()

    def quality_metric(**kwargs):
        seen['quality'] = kwargs
        return FakeMetric()

    mod = types.ModuleType('deepeval')
    mod.__path__ = []
    metrics = types.ModuleType('deepeval.metrics')
    metrics.GEval = quality_metric
    metrics.ToolCorrectnessMetric = tool_metric
    tc = types.ModuleType('deepeval.test_case')
    tc.SingleTurnParams = SimpleNamespace(INPUT='input', ACTUAL_OUTPUT='actual_output')
    monkeypatch.setitem(sys.modules, 'deepeval', mod)
    monkeypatch.setitem(sys.modules, 'deepeval.metrics', metrics)
    monkeypatch.setitem(sys.modules, 'deepeval.test_case', tc)

    result = runner.make_agent_metrics(judge)
    assert set(result) == {'tool_correctness', 'answer_quality'}
    assert seen['tool']['model'] is judge
    assert seen['tool']['should_exact_match'] is True
    assert seen['quality']['model'] is judge


def test_rate_limited_judge_metric_retries_then_succeeds(monkeypatch):
    import placementpilot.deepeval_runner as runner

    class RateLimitError(Exception):
        pass

    class SometimesRateLimited(FakeMetric):
        count = 0

        def measure(self, case):
            self.count += 1
            if self.count == 1:
                raise RateLimitError('API body may contain private material')
            self.score = 0.8

    pauses = []
    monkeypatch.setattr(runner.time, 'sleep', lambda n: pauses.append(n))
    metric = SometimesRateLimited()
    result = runner.measure_metrics({'faithfulness': metric}, FakeTestCase(),
                                    max_rate_retries=2, retry_wait_seconds=7)
    assert result['faithfulness']['score'] == 0.8
    assert metric.count == 2
    assert pauses == [7]


def test_non_rate_value_error_is_not_retried(monkeypatch):
    import placementpilot.deepeval_runner as runner

    count = []

    def bad_answer(question, k, kind):
        count.append(1)
        raise ValueError("Groq couldn't generate an answer. Check your connection, GROQ_MODEL, and API quota, then try again.")

    report = runner.evaluate_cases(
        'rag', [{'id': 'x', 'question': 'Test', 'expected_sources': ['doc']}],
        judge=FakeJudge(), rag_answer_fn=bad_answer,
        make_test_case=(FakeTestCase, FakeToolCall),
        metrics_factory=lambda _: {'faithfulness': FakeMetric(), 'answer_relevancy': FakeMetric()},
        max_rate_retries=3, retry_wait_seconds=1,
    )
    assert len(count) == 1
    assert report['cases'][0]['error'] == 'ValueError'
    assert report['cases'][0]['error_detail'] == 'rag_generation_failed_check_connection_model_or_quota'


def test_wrapped_rag_rate_limit_retries(monkeypatch):
    import placementpilot.deepeval_runner as runner
    calls = []
    pauses = []
    monkeypatch.setattr(runner.time, 'sleep', lambda s: pauses.append(s))

    def eventually_answers(question, k, kind):
        calls.append(1)
        if len(calls) < 3:
            raise ValueError('Groq rate limit reached. Please try later.')
        return {'answer': 'Answer [1]', 'model_called': True,
                'sources': [{'text': 'Answer', 'metadata': {'source_name': 'doc'}}]}

    report = runner.evaluate_cases(
        'rag', [{'id': 'x', 'question': 'Test', 'expected_sources': ['doc']}],
        judge=FakeJudge(), rag_answer_fn=eventually_answers,
        make_test_case=(FakeTestCase, FakeToolCall),
        metrics_factory=lambda _: {'faithfulness': FakeMetric(), 'answer_relevancy': FakeMetric()},
        max_rate_retries=2, retry_wait_seconds=1,
    )
    assert len(calls) == 3
    assert pauses == [1, 2]
    assert report['custom_summary']['failed_cases'] == 0


def test_case_pacing_between_questions(monkeypatch):
    import placementpilot.deepeval_runner as runner
    pauses = []
    monkeypatch.setattr(runner.time, 'sleep', lambda x: pauses.append(x))
    cases = [
        {'id': 'a', 'question': 'A', 'expected_tools': ['search_jobs']},
        {'id': 'b', 'question': 'B', 'expected_tools': ['search_jobs']},
    ]
    runner.evaluate_cases(
        'agent', cases, judge=FakeJudge(),
        agent_fn=lambda **kwargs: {'answer': 'Jobs found', 'tools_used': ['search_jobs']},
        make_test_case=(FakeTestCase, FakeToolCall),
        metrics_factory=lambda _: {'tool_correctness': FakeMetric(), 'answer_quality': FakeMetric()},
        delay_seconds=11,
    )
    assert pauses == [11]
