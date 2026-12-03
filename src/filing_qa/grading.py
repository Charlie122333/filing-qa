"""Grading: an exact rule for numeric answers, an LLM judge for everything else."""
import json
import re

import pandas as pd

from filing_qa.llm import call, text_of

SCALE_WORDS = {"thousand": 1e3, "million": 1e6, "billion": 1e9}
UNIT_SCALES = {"usd": 1.0, "usd thousands": 1e3, "usd millions": 1e6, "usd billions": 1e9}
PERCENT_UNITS = {"percent", "percentage points", "%"}


# ---------- The numeric rule ----------

def parse_gold(gold):
    """The gold answer as (number, is_percent, decimals) if it is a single number, else None.

    Handles "$1577.00", "0.66", "65.4%", "$400,000,000 increase." and "(1,577)".
    Gold answers that are sentences return None and go to the judge.
    """
    s = str(gold).strip().lower().rstrip(".").strip()
    for word in ("increase", "decrease"):
        s = s.removesuffix(word).strip()
    is_percent = s.endswith("%")
    s = s.replace("$", "").replace(",", "").replace("%", "").strip()
    negative = s.startswith("(") and s.endswith(")")
    s = s.strip("()").strip()
    try:
        x = float(s)
    except ValueError:
        return None
    decimals = len(s.split(".")[1]) if "." in s else 0
    return (-x if negative else x), is_percent, decimals


def question_scale(question):
    """The money scale the question asks for: 1e6 for "(in USD millions)", 1 if none is stated."""
    m = re.search(r"\b(thousand|million|billion)s?\b", str(question).lower())
    return SCALE_WORDS[m.group(1)] if m else 1.0


def to_gold_units(value, unit, gold_is_percent, q_scale):
    """Convert a predicted value into the units the gold answer is written in."""
    u = str(unit or "").strip().lower()
    if gold_is_percent:
        return value if u in PERCENT_UNITS else value * 100      # a ratio becomes a percent
    if u in PERCENT_UNITS:
        return value / 100                                       # a percent becomes a ratio
    if u in UNIT_SCALES:
        return value * UNIT_SCALES[u] / q_scale                  # e.g. USD billions into millions
    return value                                                 # ratio, times, count, or no unit


def grade_numeric(value, unit, gold, question, tol):
    """(correct, relative error) for a numeric gold answer, or None if the gold isn't a number.

    Correct if within tol of the gold, or if it rounds to the gold at the gold's own precision
    (a gold of "0.4%" is only stated to one decimal place). Signs aren't compared, because
    FinanceBench states amounts as magnitudes (capex 1577 for a cash outflow).
    """
    parsed = parse_gold(gold)
    if parsed is None or value is None or pd.isna(value):
        return None
    number, is_percent, decimals = parsed
    pred = abs(to_gold_units(float(value), unit, is_percent, question_scale(question)))
    number = abs(number)
    rel = abs(pred - number) / number if number else abs(pred)
    correct = rel <= tol or round(pred, decimals) == round(number, decimals)
    return correct, rel


# ---------- The LLM judge ----------

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "verdict": {"type": "string", "enum": ["correct", "incorrect", "refused"]},
    },
    "required": ["reasoning", "verdict"],
    "additionalProperties": False,
}

JUDGE_PROMPT = """You grade answers to questions about companies' SEC filings by comparing a candidate answer with a reference answer written by a financial analyst.

- "correct": the candidate reaches the same conclusion as the reference, and any key figures match the reference's, allowing for rounding and different units ($1.8 billion and $1,824 million match). Extra detail is fine if nothing contradicts the reference.
- "incorrect": the candidate's conclusion or key figures differ from the reference, or it answers a different question.
- "refused": the candidate declines to answer or says it cannot determine the answer.

Give one or two sentences of reasoning, then the verdict."""


def judge(cfg, question, gold, answer, trace_file=None, trace_info=None):
    """The judge's (verdict, reasoning) for one answer."""
    request = {
        "model": cfg["judge"]["model"],
        "max_tokens": cfg["judge"]["max_tokens"],
        "output_config": {
            "effort": cfg["judge"]["effort"],
            "format": {"type": "json_schema", "schema": JUDGE_SCHEMA},
        },
        "system": JUDGE_PROMPT,
        "messages": [{"role": "user", "content":
                      f"Question: {question}\n\nReference answer: {gold}\n\nCandidate answer: {answer}"}],
    }
    response = call(request, trace_file=trace_file, trace_info=trace_info)
    parsed = json.loads(text_of(response))
    return parsed["verdict"], parsed["reasoning"]


# ---------- Grading one answer ----------

def grade_answer(cfg, q, row, trace_file=None):
    """Grade one answer row: refusal first, then the numeric rule if possible, else the judge."""
    if row["refused"] == True:
        return {"grade": "refused", "method": "refusal", "rel_error": None, "judge_reasoning": None}
    numeric = grade_numeric(row["value"], row["unit"], q.answer, q.question, cfg["grading"]["tolerance"])
    if numeric is not None:
        correct, rel = numeric
        return {"grade": "correct" if correct else "incorrect", "method": "numeric",
                "rel_error": rel, "judge_reasoning": None}
    verdict, reasoning = judge(cfg, q.question, q.answer, row["answer"], trace_file=trace_file,
                               trace_info={"financebench_id": q.financebench_id})
    return {"grade": verdict, "method": "judge", "rel_error": None, "judge_reasoning": reasoning}