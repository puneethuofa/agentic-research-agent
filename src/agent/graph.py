"""
LangGraph wiring for the research agent.

Graph shape:

    planner -> human_approval -+-> executor <--> executor (loops on itself
                                |      |           until plan has no
                                |      v           pending steps)
                                |   critic --sufficient?--> report_writer -> END
                                |      |
                                |      +--not sufficient & iterations left--> executor
                                |
                                +--rejected--> END

The two points of real autonomy are:
  - executor <-> executor: keeps pulling steps and picking tools until the
    plan is exhausted, with no human input.
  - critic -> executor: the agent can decide, on its own, that it needs to
    do more work and loop back — this is the "reflection" pattern.
"""

from __future__ import annotations

from functools import partial

from langgraph.graph import END, StateGraph

from src.agent.nodes import (
    critic_node,
    executor_node,
    human_approval_node,
    planner_node,
    report_writer_node,
)
from src.agent.state import AgentState


def _route_after_approval(state: AgentState) -> str:
    return "executor" if state["plan_approved"] else END


def _route_after_executor(state: AgentState) -> str:
    return "executor" if state["status"] == "researching" else "critic"


def _route_after_critic(state: AgentState) -> str:
    return "executor" if state["status"] == "researching" else "report_writer"


def build_graph(auto_approve: bool = False):
    graph = StateGraph(AgentState)

    graph.add_node("planner", planner_node)
    graph.add_node("human_approval", partial(human_approval_node, auto_approve=auto_approve))
    graph.add_node("executor", executor_node)
    graph.add_node("critic", critic_node)
    graph.add_node("report_writer", report_writer_node)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "human_approval")
    graph.add_conditional_edges("human_approval", _route_after_approval, {"executor": "executor", END: END})
    graph.add_conditional_edges("executor", _route_after_executor, {"executor": "executor", "critic": "critic"})
    graph.add_conditional_edges(
        "critic", _route_after_critic, {"executor": "executor", "report_writer": "report_writer"}
    )
    graph.add_edge("report_writer", END)

    return graph.compile()
