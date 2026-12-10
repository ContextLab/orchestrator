"""Deterministic steps and checks for the quiz-maker pipeline."""

import re

_CHARS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                        "–": "-", "—": "-", " ": " "})
LETTERS = "ABCD"


def normalise(text: str) -> str:
    """Collapse whitespace and unify curly quotes and dashes; everything else must match exactly."""
    return re.sub(r"\s+", " ", text.translate(_CHARS)).strip()


def _quote_problem(label: str, quote: str, text: str) -> str | None:
    q = normalise(quote)
    if len(q) < 20:
        return f"{label}: the evidence quote is too short ({quote!r}); quote a full sentence"
    if q not in normalise(text):
        return (f"{label}: the quote {quote[:160]!r} does not appear verbatim in the text. Copy it "
                "exactly (no paraphrase, no '...').")
    return None


def evidence_in_text(output: dict, text: str) -> list[str]:
    """Check for the question writers: every evidence quote appears verbatim in the text."""
    found = [_quote_problem(f"question {i}", q["evidence"], text)
             for i, q in enumerate(output["questions"], 1)]
    return [p for p in found if p]


def options_valid(output: dict) -> list[str]:
    problems = []
    for i, q in enumerate(output["questions"], 1):
        opts = [normalise(o).lower() for o in q["options"]]
        if len(opts) != 4 or len(set(opts)) != 4:
            problems.append(f"question {i}: give exactly 4 distinct options")
    return problems


def quote_in_text(output: dict, text: str) -> list[str]:
    """Check for the solver: its supporting quote appears verbatim in the text."""
    problem = _quote_problem("answer", output["quote"], text)
    return [problem] if problem else []


def merge_questions(mc: dict, short: dict) -> list:
    """Number all questions (Q1, Q2, ...) and record their kind."""
    out = []
    for q in mc["questions"]:
        out.append({"id": f"Q{len(out) + 1}", "kind": "multiple_choice", **q})
    for q in short["questions"]:
        out.append({"id": f"Q{len(out) + 1}", "kind": "short_answer", "options": [], **q})
    return out


def _key(q: dict) -> str:
    if q["kind"] == "multiple_choice":
        return f"{q['answer']}. {q['options'][LETTERS.index(q['answer'])]}"
    return q["answer"]


def assemble(questions: list, results: list) -> dict:
    """Keep the questions the solver answered correctly; render the quiz and its answer key."""
    kept, dropped = [], []
    for q, r in zip(questions, results, strict=True):
        (kept if r["correct"] else dropped).append({**q, "solver_answer": r["answer"],
                                                    "judge_reason": r["reason"]})
    quiz = ["# Quiz", ""]
    key = ["# Answer key", ""]
    for n, q in enumerate(kept, 1):
        quiz.append(f"{n}. {q['question']}")
        quiz += [f"   {LETTERS[i]}. {o}" for i, o in enumerate(q["options"])]
        quiz.append("")
        key += [f"{n}. {_key(q)}", f"   Evidence: \"{' '.join(q['evidence'].split())}\"", ""]
    return {
        "kept": [q["id"] for q in kept],
        "dropped": [{"id": q["id"], "question": q["question"], "key": _key(q),
                     "solver_answer": q["solver_answer"], "reason": q["judge_reason"]}
                    for q in dropped],
        "markdown": "\n".join(quiz + [""] + key),
    }
