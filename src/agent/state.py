"""
Shared state for the research agent graph.

Every node in the LangGraph reads from and writes to this state. This is
what makes the system "agentic" rather than a fixed pipeline: the plan,
findings, and control-flow decisions (loop again? stop? escalate to a
human?) all live here and are inspected by conditional edges at runtime.
"""

from __future__ import annotations

from typing import Literal, Optional, TypedDict

StepType = Literal["web_research", "rag_research", "calculation"]


class PlanStep(TypedDict):
    id: str
    type: StepType
    description: str
    done: bool


class Finding(TypedDict):
    step_id: str
    tool: str
    query: str
    result: str
    source: str


class Critique(TypedDict):
    sufficient: bool
    gaps: list[str]
    additional_steps: list[PlanStep]


class AgentState(TypedDict):
    # Input
    query: str
    max_iterations: int

    # Planning / control flow
    plan: list[PlanStep]
    current_step_index: int
    iteration: int
    plan_approved: bool
    status: str  # "planning" | "awaiting_approval" | "researching" | "critiquing" | "reporting" | "done" | "rejected"

    # Working memory
    findings: list[Finding]
    critique: Optional[Critique]

    # Output
    final_report: Optional[str]


def new_state(query: str, max_iterations: int = 3) -> AgentState:
    return AgentState(
        query=query,
        max_iterations=max_iterations,
        plan=[],
        current_step_index=0,
        iteration=0,
        plan_approved=False,
        status="planning",
        findings=[],
        critique=None,
        final_report=None,
    )
