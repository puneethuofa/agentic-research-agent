from src.agent.tools import TOOL_REGISTRY, calculator


def test_calculator_basic_arithmetic():
    result, source = calculator("2 + 2")
    assert result == "4"
    assert source == "calculator"


def test_calculator_handles_precedence_and_negatives():
    result, _ = calculator("-3 * (4 + 1)")
    assert result == "-15"


def test_calculator_rejects_unsafe_input():
    result, _ = calculator("__import__('os').system('echo hi')")
    assert "Could not evaluate" in result


def test_tool_registry_has_all_step_types():
    assert set(TOOL_REGISTRY.keys()) == {"web_research", "rag_research", "calculation"}
