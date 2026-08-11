"""
Node-level tests with the LLM and tools mocked out, so these run offline
with no API key and no network access -- useful for CI.
"""

from unittest.mock import patch

from src.agent.nodes import critic_node, executor_node, human_approval_node, planner_node
from src.agent.state import new_state


def test_planner_node_builds_plan_from_llm_json():
    fake_plan = [
        {"type": "web_research", "description": "Find competitor pricing"},
        {"type": "rag_research", "description": "Check internal glossary for TAM definition"},
    ]
    with patch("src.agent.nodes.llm.call_llm_json", return_value=fake_plan):
        state = new_state("Compare pricing models")
        update = planner_node(state)

    assert len(update["plan"]) == 2
    assert update["plan"][0]["type"] == "web_research"
    assert update["plan"][0]["done"] is False
    assert update["status"] == "awaiting_approval"


def test_human_approval_node_auto_approve_skips_input():
    state = new_state("q")
    update = human_approval_node(state, auto_approve=True)
    assert update["plan_approved"] is True
    assert update["status"] == "researching"


def test_executor_node_picks_correct_tool_and_advances_plan():
    state = new_state("q")
    state["plan"] = [
        {"id": "abc123", "type": "calculation", "description": "2 + 2", "done": False}
    ]

    update = executor_node(state)

    assert len(update["findings"]) == 1
    assert update["findings"][0]["tool"] == "calculation"
    assert update["findings"][0]["result"] == "4"
    assert update["plan"][0]["done"] is True
    assert update["status"] == "critiquing"  # no more pending steps


def test_executor_node_stays_in_researching_when_steps_remain():
    state = new_state("q")
    state["plan"] = [
        {"id": "s1", "type": "calculation", "description": "1 + 1", "done": False},
        {"id": "s2", "type": "calculation", "description": "2 + 2", "done": False},
    ]

    update = executor_node(state)

    assert update["status"] == "researching"
    assert sum(1 for s in update["plan"] if s["done"]) == 1


def test_critic_node_loops_back_when_insufficient_and_iterations_remain():
    fake_critique = {
        "sufficient": False,
        "gaps": ["missing competitor B pricing"],
        "additional_steps": [{"type": "web_research", "description": "Find competitor B pricing"}],
    }
    with patch("src.agent.nodes.llm.call_llm_json", return_value=fake_critique):
        state = new_state("q", max_iterations=3)
        state["findings"] = []
        update = critic_node(state)

    assert update["status"] == "researching"
    assert len(update["plan"]) == 1  # the new step got appended
    assert update["iteration"] == 1


def test_critic_node_stops_when_sufficient():
    fake_critique = {"sufficient": True, "gaps": [], "additional_steps": []}
    with patch("src.agent.nodes.llm.call_llm_json", return_value=fake_critique):
        state = new_state("q", max_iterations=3)
        update = critic_node(state)

    assert update["status"] == "reporting"


def test_critic_node_stops_when_iterations_exhausted_even_if_insufficient():
    fake_critique = {
        "sufficient": False,
        "gaps": ["still missing data"],
        "additional_steps": [{"type": "web_research", "description": "more digging"}],
    }
    with patch("src.agent.nodes.llm.call_llm_json", return_value=fake_critique):
        state = new_state("q", max_iterations=1)
        state["iteration"] = 0
        update = critic_node(state)

    assert update["status"] == "reporting"  # forced to stop, iteration cap hit
