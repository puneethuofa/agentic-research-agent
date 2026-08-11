from src.agent.graph import build_graph


def test_graph_compiles():
    graph = build_graph(auto_approve=True)
    assert graph is not None


def test_graph_has_expected_nodes():
    graph = build_graph(auto_approve=True)
    node_names = set(graph.get_graph().nodes.keys())
    expected = {"planner", "human_approval", "executor", "critic", "report_writer"}
    assert expected.issubset(node_names)


def test_full_run_with_mocked_llm_and_tools():
    """
    End-to-end smoke test: mocks the LLM and the web/rag tools so it runs
    fully offline, but exercises the real graph wiring, including one
    critic-triggered loop back to the executor.
    """
    from unittest.mock import patch

    from src.agent.state import new_state

    plan_response = [{"type": "calculation", "description": "2 + 2"}]
    critique_responses = [
        {
            "sufficient": False,
            "gaps": ["need one more data point"],
            "additional_steps": [{"type": "calculation", "description": "3 + 3"}],
        },
        {"sufficient": True, "gaps": [], "additional_steps": []},
    ]

    call_count = {"critique": 0}

    def fake_call_llm_json(system, user, **kwargs):
        if "planning agent" in system:
            return plan_response
        if "critic agent" in system:
            resp = critique_responses[call_count["critique"]]
            call_count["critique"] += 1
            return resp
        raise AssertionError("unexpected LLM JSON call")

    with patch("src.agent.nodes.llm.call_llm_json", side_effect=fake_call_llm_json), patch(
        "src.agent.nodes.llm.call_llm", return_value="# Report\n\nFindings summarized."
    ):
        graph = build_graph(auto_approve=True)
        state = new_state("What is 2+2 and 3+3?", max_iterations=3)
        final_state = graph.invoke(state)

    assert final_state["status"] == "done"
    assert len(final_state["findings"]) == 2  # original step + critic's added step
    assert final_state["iteration"] == 2
    assert "Report" in final_state["final_report"]
