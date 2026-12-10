"""Helpers for the composing tutorial."""

from pathlib import Path

from orchestrator import problems


def syntax_reference() -> str:
    """The pipeline syntax reference (docs/pipelines.md), for the agent that writes a pipeline."""
    return (Path(__file__).resolve().parents[2] / "pipelines.md").read_text()


def pipeline_problems(output: dict) -> list[str]:
    """Validation problems in the generated pipeline (an empty list means it is valid)."""
    return problems(output["yaml"])
