"""The agent loop, driven by scripted replies. These test the harness, not the model."""
import json
from types import SimpleNamespace as NS

from alibi.agent import MAX_SUBMISSIONS, investigate
from alibi.data import make_case
from alibi.evidence import CaseFile


class Scripted:
    def __init__(self, *turns):
        self.turns, self.seen = list(turns), []
        self.beta = NS(messages=NS(create=self.create))

    def create(self, **kw):
        self.seen.append(json.loads(json.dumps(kw["messages"], default=lambda o: vars(o))))
        turn = self.turns.pop(0)
        if isinstance(turn, str):
            return NS(stop_reason=turn, content=[])
        return NS(stop_reason="tool_use", content=[
            NS(type="tool_use", id=f"t{i}", name=n, input=a) for i, (n, a) in enumerate(turn)])


def verdict(kind, slices, evidence=("Q1",), **kw):
    raw = [{"filters": [{"dimension": d, "value": v} for d, v in s.items()]} for s in slices]
    return ("submit_verdict", {"kind": kind, "slices": raw, "change_id": None, "summary": "Done.",
                               "evidence": list(evidence), **kw})


def test_rejected_claim_is_sent_back_and_corrected():
    case = make_case("fraud_rule", 1)
    client = Scripted([("overview", {}), ("compare_slices", {"dimension": "segment"})],
                      [verdict("rate_drop", [{"segment": "new"}])],
                      [verdict("rate_drop", case.truth["slices"])])
    got = investigate(CaseFile(case.db), client)
    assert got.slices == case.truth["slices"]
    first = client.seen[1][-1]["content"]
    assert [r["tool_use_id"] for r in first] == ["t0", "t1"]  # both results in one message
    rejection = client.seen[2][-1]["content"][0]
    assert rejection["is_error"] and "too broad" in rejection["content"]


def test_gives_up_instead_of_reporting_an_unproven_cause():
    case = make_case("noise", 1)
    wrong = [verdict("rate_drop", [{"issuer": "Issuer A"}])]
    client = Scripted([("overview", {})], *[wrong] * MAX_SUBMISSIONS)
    assert investigate(CaseFile(case.db), client) is None
    assert client.turns == []


def test_bad_tool_input_is_reported_not_raised():
    case = make_case("noise", 1)
    client = Scripted([("run_sql", {"query": "DELETE FROM daily"}), ("overview", {})],
                      [verdict("no_real_change", [])])
    assert investigate(CaseFile(case.db), client).kind == "no_real_change"
    assert client.seen[1][-1]["content"][0]["is_error"]


def test_refusal_or_truncation_yields_no_verdict():
    for reason in ("refusal", "max_tokens", "schema_enforcement_failed"):
        assert investigate(CaseFile(make_case("noise", 1).db), Scripted(reason)) is None


def test_request_matches_the_installed_sdk():
    import inspect

    import pytest
    anthropic = pytest.importorskip("anthropic")
    params = inspect.signature(anthropic.Anthropic(api_key="test").beta.messages.create).parameters
    assert {"fallbacks", "cache_control", "output_config", "betas", "tools", "system"} <= set(params)
