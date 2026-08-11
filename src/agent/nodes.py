"""
Node functions for the research agent graph.

Each function takes the current AgentState and returns a dict of fields to
merge into it. The autonomy lives in two places:

  1. `executor_node` picks a different tool per step depending on the
     step's declared type (dynamic tool selection).
  2. `critic_node` decides, on its own, whether the plan needs another
     round — and if so, writes new plan steps that get executed without
     further human input (bounded by max_iterations).
"""

from __future__ import annotations

import uuid

from src.agent import llm
from src.agent.state import AgentState, Critique, Finding, PlanStep
from src.agent.tools import TOOL_REGISTRY

PLANNER_SYSTEM = """You are a research planning agent. Given a research question, break it
into 2-5 concrete, independently-executable steps. Each step must have a "type" of exactly
one of: "web_research", "rag_research", "calculation".

- Use "web_research" for questions that need current, external, public information.
- Use "rag_research" for questions that might be answered by the team's internal knowledge
  base (definitions, past findings, internal standards).
- Use "calculation" only for steps that require arithmetic on numbers already known or
  found in prior steps.

Return a JSON array of objects: [{"type": "...", "description": "..."}]"""

CRITIC_SYSTEM = """You are a research critic agent. You are given the original research
question and the findings gathered so far. Decide whether the findings are sufficient to
write a solid, well-sourced report.

Return JSON: {
  "sufficient": true|false,
  "gaps": ["short description of missing info", ...],
  "additional_steps": [{"type": "web_research|rag_research|calculation", "description": "..."}]
}
"additional_steps" must be empty if sufficient is true."""

REPORT_SYSTEM = """You are a research report writer. Given a research question and a list of
findings (each with its source), write a clear, well-organized markdown report. Cite the
source label after each claim in parentheses, e.g. (web_search). Include a short "Open
Questions" section for anything the findings didn't fully resolve. Do not fabricate
information beyond what's in the findings."""


def planner_node(state: AgentState) -> dict:
    raw_plan = llm.call_llm_json(
        PLANNER_SYSTEM,
        f"Research question: {state['query']}",
    )
    plan: list[PlanStep] = [
        PlanStep(id=str(uuid.uuid4())[:8], type=item["type"], description=item["description"], done=False)
        for item in raw_plan
    ]
    return {"plan": plan, "status": "awaiting_approval"}


def human_approval_node(state: AgentState, auto_approve: bool = False) -> dict:
    """
    Human-in-the-loop gate. In interactive CLI use, this prints the plan and
    asks for confirmation before any tool runs or any external call is made.
    `auto_approve=True` is used for tests / non-interactive automation.
    """
    if auto_approve:
        return {"plan_approved": True, "status": "researching"}

    print("\nProposed research plan:")
    for i, step in enumerate(state["plan"], 1):
        print(f"  {i}. [{step['type']}] {step['description']}")

    answer = input("\nApprove this plan and let the agent proceed? [y/N] ").strip().lower()
    approved = answer == "y"
    return {
        "plan_approved": approved,
        "status": "researching" if approved else "rejected",
    }


def executor_node(state: AgentState) -> dict:
    """
    Executes ONE not-yet-done step from the plan, dynamically selecting the
    tool based on the step's type, then advances current_step_index.
    """
    pending = [s for s in state["plan"] if not s["done"]]
    if not pending:
        return {"status": "critiquing"}

    step = pending[0]
    tool_fn = TOOL_REGISTRY[step["type"]]
    result_text, source = tool_fn(step["description"])

    finding = Finding(
        step_id=step["id"],
        tool=step["type"],
        query=step["description"],
        result=result_text,
        source=source,
    )

    updated_plan = [
        {**s, "done": True} if s["id"] == step["id"] else s for s in state["plan"]
    ]

    remaining = [s for s in updated_plan if not s["done"]]
    next_status = "researching" if remaining else "critiquing"

    return {
        "plan": updated_plan,
        "findings": state["findings"] + [finding],
        "status": next_status,
    }


def critic_node(state: AgentState) -> dict:
    findings_text = "\n".join(
        f"- [{f['tool']}] {f['query']} -> {f['result']}" for f in state["findings"]
    )
    critique_raw = llm.call_llm_json(
        CRITIC_SYSTEM,
        f"Research question: {state['query']}\n\nFindings so far:\n{findings_text}",
    )

    additional_steps = [
        PlanStep(id=str(uuid.uuid4())[:8], type=s["type"], description=s["description"], done=False)
        for s in critique_raw.get("additional_steps", [])
    ]
    critique = Critique(
        sufficient=critique_raw["sufficient"],
        gaps=critique_raw.get("gaps", []),
        additional_steps=additional_steps,
    )

    next_iteration = state["iteration"] + 1
    ran_out_of_iterations = next_iteration >= state["max_iterations"]

    if critique["sufficient"] or ran_out_of_iterations:
        return {"critique": critique, "iteration": next_iteration, "status": "reporting"}

    # Autonomous replanning: add the critic's new steps to the plan and loop
    # back to the executor without asking the human again.
    return {
        "critique": critique,
        "iteration": next_iteration,
        "plan": state["plan"] + additional_steps,
        "status": "researching",
    }


def report_writer_node(state: AgentState) -> dict:
    findings_text = "\n".join(
        f"- [{f['tool']}] {f['query']} -> {f['result']}" for f in state["findings"]
    )
    gaps_text = "\n".join(state["critique"]["gaps"]) if state.get("critique") else "None noted."

    report = llm.call_llm(
        REPORT_SYSTEM,
        f"Research question: {state['query']}\n\nFindings:\n{findings_text}\n\n"
        f"Known gaps from the critic:\n{gaps_text}",
        max_tokens=2000,
    )
    return {"final_report": report, "status": "done"}
