"""Function steps and checks for the pipeline-builder demo."""

import json
from pathlib import Path

from orchestrator import problems

HERE = Path(__file__).parent
REFERENCE = HERE.parent.parent / "docs" / "pipelines.md"


def read_reference() -> str:
    """The orchestrator's pipeline syntax reference (docs/pipelines.md)."""
    return REFERENCE.read_text()


def load_samples() -> dict:
    """Sample reviews and the sentiment each was written to express (ground truth by construction)."""
    data = json.loads((HERE / "inputs" / "reviews.json").read_text())
    return {"reviews": data["reviews"], "labels": data["labels"]}


def pipeline_problems(output: dict) -> list[str]:
    """Check: the validator's problems with the YAML in output['yaml'] (empty when valid)."""
    return problems(output["yaml"])


def assess_trial(trial: dict | None, reviews: list[str], error: str | None = None) -> list[str]:
    """Problems with the trial run's outputs, judged against the interface contract. ``error`` is
    why the trial run failed (``$errors.trial``), if it did."""
    if trial is None:
        return ["the trial run of the pipeline failed at run time "
                f"(it validated, but a step failed): {error}"]
    found = []
    labels, share = trial.get("labels"), trial.get("share_positive")
    if not isinstance(labels, list) or len(labels) != len(reviews):
        found.append(f"output 'labels' must be a list with one label per review ({len(reviews)}); "
                     f"got {labels!r}")
    elif any(label not in ("positive", "negative", "neutral") for label in labels):
        found.append(f"every label must be positive, negative or neutral; got {labels!r}")
    if not isinstance(share, int | float) or isinstance(share, bool):
        found.append(f"output 'share_positive' must be a number; got {share!r}")
    elif isinstance(labels, list) and labels and abs(share - labels.count("positive") / len(labels)) > 1e-9:
        found.append(f"share_positive = {share} does not equal the fraction of 'positive' labels")
    return found


def score_trial(trial: dict, truth: list[str], pipeline_yaml: str, workspace: Path) -> dict:
    """Compare the generated pipeline's labels with the constructed labels; save the pipeline."""
    (Path(workspace) / "generated.yaml").write_text(pipeline_yaml)
    labels = trial["labels"]
    correct = sum(a == b for a, b in zip(labels, truth, strict=True))
    return {
        "label_accuracy": round(correct / len(truth), 3),
        "share_positive_reported": round(trial["share_positive"], 3),
        "share_positive_true": round(truth.count("positive") / len(truth), 3),
        "disagreements": [{"review": i, "true": t, "predicted": p}
                          for i, (t, p) in enumerate(zip(truth, labels, strict=True)) if t != p],
    }
