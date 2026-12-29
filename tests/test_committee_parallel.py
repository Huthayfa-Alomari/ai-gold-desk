"""Phase 3 (§4A/§4C): parallel committee execution + intelligent caching.

All fakes are deterministic; parallelism is observed through distinct
thread identities, timeouts through a blocking call, and cache semantics
through invoke counters.
"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from committee import (PROMPT_VERSION, AnalysisCache, CommitteeError,
                       CommitteeExecutor, CommitteeExecutorConfig,
                       run_committee)

ROLES = ["smc_ict", "fibonacci", "trend", "price_action",
         "mean_reversion", "macro", "news", "quant"]


def report(direction="BUY", confidence=70):
    return {"direction": direction, "confidence": confidence,
            "thesis": "t", "evidence": ["e"], "invalidation": "i", "risks": ["r"]}


def debate(direction="BUY"):
    return {"direction": direction, "confidence": 70,
            "strongest_counterargument": "c", "response_to_peers": "r",
            "changed_mind": False, "reason_for_change": ""}


class FakeStructured:
    """LLM client double: routes by requested schema, counts invocations."""

    def __init__(self, delay=0.0, flaky_first=None, blocker_role=None):
        self.delay = delay
        self.rounds = []                    # (schema_name, thread_id)
        self.flaky_first = flaky_first or set()
        self._failed_once = set()
        self.blocker_role = blocker_role

    def with_structured_output(self, schema):
        name = schema.__name__
        client = self

        class _Bound:
            def invoke(self, prompt):
                if client.blocker_role is not None and client.blocker_role in prompt \
                        and name == "AgentReport":
                    time.sleep(5.0)
                    return report()
                key = (name, threading.get_ident())
                if key in client.flaky_first and key not in client._failed_once:
                    client._failed_once.add(key)
                    raise RuntimeError("provider rate limit (simulated)")
                time.sleep(client.delay)
                client.rounds.append(key)
                if name == "AgentReport":
                    return report()
                if name == "DebateReport":
                    return debate()
                if name == "RedTeamReport":
                    return {"should_block": False, "failure_modes": [],
                            "missing_evidence": [], "conclusion": "c"}
                if name == "ChairVerdict":
                    return {"direction": "NONE", "confidence": 50,
                            "entry_reference": 0, "stop_loss": 0, "take_profit": 0,
                            "rationale": "r", "dissent": ""}
                raise AssertionError(f"unexpected schema {name}")

        return _Bound()

    def invocations(self):
        """Analyst fan-out calls only (rounds 1+2), excluding Red Team/CTO."""
        return sum(1 for name, _ in self.rounds
                   if name in ("AgentReport", "DebateReport"))


def macro_ok():
    return {"available": True, "view": "neutral"}


def market_ok():
    return {"H1": {"trend": {"atr14": 10.0}}}


# ── executor unit behaviour ────────────────────────────────────────────

def test_executor_runs_calls_in_parallel_threads():
    executor = CommitteeExecutor(CommitteeExecutorConfig(max_workers=4))
    seen = []
    lock = threading.Lock()

    def work(i):
        with lock:
            seen.append(threading.get_ident())
        time.sleep(0.05)
        return i * 2

    try:
        result = executor.invoke_all([(f"job{i}", lambda i=i: work(i)) for i in range(4)])
        assert result == {"job0": 0, "job1": 2, "job2": 4, "job3": 6}
        assert len(set(seen)) >= 2          # genuinely concurrent execution
    finally:
        executor.close()


def test_executor_timeout_raises_and_lists_straggler():
    executor = CommitteeExecutor(CommitteeExecutorConfig(
        max_workers=2, per_call_timeout_seconds=0.3, max_retries=0))
    try:
        with pytest.raises(CommitteeError, match=r"slow -> timeout after 0.3s"):
            executor.invoke_all([("fast", lambda: 1), ("slow", lambda: time.sleep(5))])
    finally:
        executor.close()


def test_executor_failure_after_retries_raises_with_all_failed_keys():
    executor = CommitteeExecutor(CommitteeExecutorConfig(
        max_workers=2, per_call_timeout_seconds=5, max_retries=1,
        retry_backoff_seconds=0.0))
    calls = 0

    def broken():
        nonlocal calls
        calls += 1
        raise RuntimeError("boom")

    try:
        with pytest.raises(CommitteeError, match="broken -> .*RuntimeError: boom"):
            executor.invoke_all([("broken", broken)])
        assert calls == 2                   # exactly 1 + max_retries attempts
    finally:
        executor.close()


def test_executor_retries_then_succeeds():
    executor = CommitteeExecutor(CommitteeExecutorConfig(
        max_workers=1, per_call_timeout_seconds=5, max_retries=1,
        retry_backoff_seconds=0.0))
    attempts = []

    def flaky():
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("rate limit")
        return "ok"

    try:
        assert executor.invoke_all([("flaky", flaky)]) == {"flaky": "ok"}
        assert len(attempts) == 2
    finally:
        executor.close()


def test_executor_empty_calls_and_deterministic_order():
    executor = CommitteeExecutor()
    try:
        assert executor.invoke_all([]) == {}
        result = executor.invoke_all([("b", lambda: 2), ("a", lambda: 1)])
        assert list(result) == ["b", "a"]   # submission order, not completion
    finally:
        executor.close()


# ── committee integration ──────────────────────────────────────────────

def test_parallel_committee_matches_legacy_shape_and_runs_concurrently():
    llm = FakeStructured(delay=0.03)
    executor = CommitteeExecutor(CommitteeExecutorConfig(max_workers=8))
    try:
        result = run_committee(market_ok(), macro_ok(), llm, llm,
                               executor=executor, model_id="test")
    finally:
        executor.close()
    assert list(result["initial"].keys()) == ROLES       # deterministic order
    assert list(result["debate"].keys()) == ROLES
    assert result["final_decision"]["decision"] in {"BUY", "SELL", "WAIT"}
    assert len({tid for _, tid in llm.rounds}) >= 2      # parallel threads used


def test_incomplete_committee_raises_no_silent_partial_result():
    llm = FakeStructured(blocker_role="SMC/ICT specialist")  # that analyst hangs
    executor = CommitteeExecutor(CommitteeExecutorConfig(
        max_workers=8, per_call_timeout_seconds=0.3, max_retries=0))
    try:
        with pytest.raises(CommitteeError, match="smc_ict"):
            run_committee(market_ok(), macro_ok(), llm, llm, executor=executor)
    finally:
        executor.close()


def test_sequential_legacy_path_unchanged():
    llm = FakeStructured()
    result = run_committee(market_ok(), macro_ok(), llm, llm)
    assert list(result["initial"].keys()) == ROLES
    assert llm.invocations() == 16                       # 8 round1 + 8 round2


# ── analysis cache (§4C) ───────────────────────────────────────────────

def test_cache_reuses_only_when_inputs_identical():
    llm = FakeStructured()
    cache = AnalysisCache()
    executor = CommitteeExecutor(CommitteeExecutorConfig(max_workers=8))
    kwargs = dict(executor=executor, cache=cache, model_id="m1")
    try:
        run_committee(market_ok(), macro_ok(), llm, llm, **kwargs)
        first_count = llm.invocations()
        assert first_count == 16
        run_committee(market_ok(), macro_ok(), llm, llm, **kwargs)
        assert llm.invocations() == first_count          # everything cached
        assert cache.hits >= 16 and cache.misses == 16
        # A new closed candle changes the evidence -> guaranteed miss.
        market2 = {"H1": {"trend": {"atr14": 11.5}}}
        run_committee(market2, macro_ok(), llm, llm, **kwargs)
        assert llm.invocations() > first_count
        # A different model id -> guaranteed miss.
        before = llm.invocations()
        run_committee(market_ok(), macro_ok(), llm, llm,
                      executor=executor, cache=cache, model_id="m2")
        assert llm.invocations() > before
    finally:
        executor.close()


def test_cache_prompt_version_is_part_of_the_key():
    cache = AnalysisCache()
    parts = ("evidence", "model", PROMPT_VERSION)
    cache.store("round1", report(), "smc_ict", *parts)
    assert cache.lookup("round1", "smc_ict", *parts) is not None
    assert cache.lookup("round1", "smc_ict", "evidence", "model", "committee-v2") is None


def test_cache_lru_bound():
    cache = AnalysisCache(max_entries=2)
    cache.store("ns", {"n": 1}, "a")
    cache.store("ns", {"n": 2}, "b")
    cache.store("ns", {"n": 3}, "c")                     # evicts "a"
    assert cache.lookup("ns", "a") is None
    assert cache.lookup("ns", "b")["n"] == 2
    assert cache.lookup("ns", "c")["n"] == 3


def test_cache_is_thread_safe_under_concurrent_store():
    cache = AnalysisCache(max_entries=8)
    errors = []

    def worker(i):
        try:
            for j in range(50):
                cache.store("ns", {"i": i, "j": j}, f"k{i % 4}-{j % 3}")
                cache.lookup("ns", f"k{i % 4}-{j % 3}")
        except Exception as exc:                          # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


# ── committee architectures (§4B) ─────────────────────────────────────

def test_architecture_a_is_the_original_eight():
    llm = FakeStructured()
    result = run_committee(market_ok(), macro_ok(), llm, llm, architecture="A")
    assert list(result["initial"].keys()) == ROLES


def test_architecture_b_runs_four_consolidated_specialists():
    llm = FakeStructured()
    result = run_committee(market_ok(), macro_ok(), llm, llm, architecture="B")
    assert list(result["initial"].keys()) == ["technical", "macro", "news", "quant"]
    assert llm.invocations() == 8               # 4 round1 + 4 debate


def test_architecture_c_conditional_specialists_follow_evidence():
    llm = FakeStructured()
    rich_research = {"structure_h1": {"trend": "bull"}, "fib_m15": {"valid": True},
                     "news": {"next": "NFP"}}
    result = run_committee(market_ok(), macro_ok(), llm, llm,
                           research=rich_research, architecture="C")
    assert set(result["initial"].keys()) == {"technical", "quant", "macro",
                                             "news", "smc_ict", "fibonacci"}
    lean = run_committee(market_ok(), {"available": False}, FakeStructured(),
                         FakeStructured(), research={}, architecture="C")
    assert set(lean["initial"].keys()) == {"technical", "quant"}


def test_unknown_architecture_rejected():
    with pytest.raises(ValueError, match="architecture"):
        run_committee(market_ok(), macro_ok(), FakeStructured(), FakeStructured(),
                      architecture="Z")


def test_all_architectures_preserve_veto_and_contracts():
    """Red Team veto and the typed decision contract hold under every
    architecture — parallelism/consolidation never weakens the decision."""
    for arch in ("A", "B", "C"):
        llm = FakeStructured()
        result = run_committee(market_ok(), macro_ok(), llm, llm,
                               architecture=arch)
        assert "red_team" in result and "final_decision" in result
        assert result["final_decision"]["decision"] in {"BUY", "SELL", "WAIT"}
