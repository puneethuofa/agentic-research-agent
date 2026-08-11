"""
Tools the agent can dynamically choose between at runtime.

Each tool takes a plain string query and returns a plain string result plus
a source label, so the executor node can treat every tool uniformly
regardless of what's happening underneath (a live web call, a local vector
search, or arithmetic).
"""

from __future__ import annotations

import ast
import operator as op


# ---------------------------------------------------------------------------
# Web research
# ---------------------------------------------------------------------------

def web_search(query: str, max_results: int = 5) -> tuple[str, str]:
    """
    Live web search via DuckDuckGo (no API key required).
    Returns (result_text, source_label).
    """
    from duckduckgo_search import DDGS

    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=max_results))

    if not results:
        return f"No web results found for '{query}'.", "web_search"

    lines = []
    for r in results:
        title = r.get("title", "").strip()
        body = r.get("body", "").strip()
        href = r.get("href", "").strip()
        lines.append(f"- {title}: {body} ({href})")

    return "\n".join(lines), "web_search"


# ---------------------------------------------------------------------------
# RAG retrieval (reuses a FAISS index — this is the bridge from the
# candidate's existing RAG experience into a genuinely agentic system:
# RAG becomes one tool the agent chooses to call, not the whole system)
# ---------------------------------------------------------------------------

def rag_retrieve(query: str, k: int = 3) -> tuple[str, str]:
    from src.agent.rag.retriever import retrieve

    docs = retrieve(query, k=k)
    if not docs:
        return (
            "No local knowledge base results. Run `python -m src.agent.rag.ingest` first "
            "to build the index from src/knowledge_base/sample_docs.",
            "rag_retrieve",
        )

    lines = [f"- ({d['source']}): {d['content']}" for d in docs]
    return "\n".join(lines), "rag_retrieve"


# ---------------------------------------------------------------------------
# Calculator — safe AST-based evaluator, no eval()/exec()
# ---------------------------------------------------------------------------

_ALLOWED_OPS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
    ast.USub: op.neg,
    ast.Mod: op.mod,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f"Unsupported expression element: {ast.dump(node)}")


def calculator(expression: str) -> tuple[str, str]:
    """Evaluate a numeric expression safely. Returns (result_text, source_label)."""
    try:
        tree = ast.parse(expression, mode="eval")
        value = _safe_eval(tree.body)
        return str(value), "calculator"
    except Exception as e:
        return f"Could not evaluate '{expression}': {e}", "calculator"


TOOL_REGISTRY = {
    "web_research": web_search,
    "rag_research": rag_retrieve,
    "calculation": calculator,
}
