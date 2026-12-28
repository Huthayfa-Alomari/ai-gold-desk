from committee import AgentReport, ChairVerdict, DebateReport, RedTeamReport, SCHOOLS, run_committee

class FakeLLM:
    def __init__(self):
        self.calls = []
    def with_structured_output(self, schema):
        outer = self
        class Runner:
            def invoke(self, prompt):
                outer.calls.append((schema.__name__, prompt))
                if schema is AgentReport:
                    return AgentReport(direction="BUY", confidence=65, thesis="Initial", evidence=["closed H1 close"],
                                       invalidation="close below swing", risks=["event risk"])
                if schema is DebateReport:
                    return DebateReport(direction="NONE", confidence=45,
                                        strongest_counterargument="Higher timeframe bias conflicts",
                                        response_to_peers="Need confirmation before entry",
                                        changed_mind=True, reason_for_change="Conflict remains unresolved")
                if schema is RedTeamReport:
                    return RedTeamReport(should_block=True, failure_modes=["conflicting timeframe evidence"],
                                         missing_evidence=["live macro confirmation"], conclusion="Block")
                if schema is ChairVerdict:
                    return ChairVerdict(direction="NONE", confidence=20, rationale="Conflicting evidence")
                raise AssertionError(schema)
        return Runner()

def test_all_specialists_debate_and_red_team():
    quick, deep = FakeLLM(), FakeLLM()
    research = {"gamma_exposure": {"available": True, "regime": "POSITIVE_GAMMA", "execution_eligible": False}}
    result = run_committee({"H1": {"close": 2500}}, {"available": True}, quick, deep, research=research)
    assert set(result["initial"]) == set(SCHOOLS)
    assert set(result["debate"]) == set(SCHOOLS)
    assert len(quick.calls) == 2 * len(SCHOOLS)
    assert [name for name, _ in deep.calls] == ["RedTeamReport", "ChairVerdict"]
    assert result["red_team"]["should_block"] is True
    assert result["verdict"]["direction"] == "NONE"
    assert "PEER VIEWS" in quick.calls[len(SCHOOLS)][1]
    assert "REVISED VIEWS" in deep.calls[0][1]
    assert "FULL RESEARCH EVIDENCE (including optional GEX)" in deep.calls[0][1]
    assert '"gamma_exposure"' in deep.calls[0][1]
