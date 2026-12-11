"""Orchestrator: declarative pipelines whose steps are carried out by LLM agents.

A pipeline (YAML) fixes *what* happens and in which order — sequence, parallel branches, for-each
maps, loops with stopping conditions — and the type of every result. Agents carry out the individual
steps; their answers are validated against the declared types and checks before the pipeline moves on.

Quick use::

    from orchestrator import load_pipeline, run
    result = run(load_pipeline("pipeline.yaml"), {"topic": "..."})
    print(result.outputs)
"""

from ._lazy import set_autoinstall
from .runtime import RunFailed, RunResult, arun, run
from .spec import Pipeline, PipelineError, load_pipeline_file, load_yaml_text, parse_pipeline
from .validate import problems, validate

load_pipeline = load_pipeline_file

__all__ = [
    "Pipeline",
    "PipelineError",
    "RunFailed",
    "RunResult",
    "arun",
    "load_pipeline",
    "load_yaml_text",
    "parse_pipeline",
    "problems",
    "run",
    "set_autoinstall",
    "validate",
]
__version__ = "2.0.0.dev0"
