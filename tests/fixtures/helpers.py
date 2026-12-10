"""Plain Python functions used by test pipelines (function steps, function checks, custom tools)."""

from pathlib import Path


def square(x: int) -> int:
    return x * x


def total(values: list[int]) -> dict:
    return {"total": sum(values), "count": len(values)}


def fail_on_negative(x: int) -> int:
    if x < 0:
        raise ValueError(f"negative input {x}")
    return x


def write_marker(name: str, workspace: Path) -> str:
    """Writes a file into the run's workspace (function steps receive it when they ask for it)."""
    path = Path(workspace) / f"{name}.txt"
    path.write_text(name)
    return str(path.name)


async def async_double(x: int) -> int:
    return 2 * x


def word_count(text: str) -> int:
    """Count the words in a text."""
    return len(text.split())


def at_least_three_items(output: list, minimum: int = 3) -> list[str]:
    """A check function: returns problems (an empty list means the check passes)."""
    if len(output) < minimum:
        return [f"expected at least {minimum} items, got {len(output)}"]
    return []


COUNTER_FILE = "counter.txt"


def bump(workspace: Path) -> int:
    """Increments a counter stored in the workspace and returns the new value."""
    path = Path(workspace) / COUNTER_FILE
    value = int(path.read_text()) + 1 if path.exists() else 1
    path.write_text(str(value))
    return value


def generated_pipeline(broken: bool = False) -> str:
    """Returns pipeline YAML text, as a model-written pipeline would arrive."""
    value = "$nope" if broken else "'40 + 2'"
    return f"name: gen\nsteps:\n  - id: v\n    value: {value}\noutputs:\n  answer: $v\n"


def pipeline_problems(output: dict) -> list[str]:
    """Check function: validation problems of the pipeline YAML in ``output['yaml']``."""
    from orchestrator import problems

    return problems(output["yaml"])


async def fail_after(delay: float) -> None:
    """Raise after ``delay`` seconds (to fail while a sibling step is still running)."""
    import asyncio

    await asyncio.sleep(delay)
    raise RuntimeError("deliberate failure")


def append_in_place(values: list) -> int:
    """Mutate the argument, then return its length (steps must not see each other's mutations)."""
    values.append("mutated")
    return len(values)


def marker_exists(output: str, workspace: str) -> list[str]:
    """Check function that asks for the workspace: the answer must name a file that exists there."""
    from pathlib import Path

    return [] if (Path(workspace) / output).exists() else [f"{output} does not exist in the workspace"]
