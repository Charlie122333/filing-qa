"""Conditions A (closed book) and B (fixed RAG): build the request, call the model, read the answer."""
import json

from filing_qa.llm import call, text_of

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "value": {"anyOf": [{"type": "number"}, {"type": "null"}]},
        "unit": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "pages": {"type": "array", "items": {"type": "integer"}},
        "refused": {"type": "boolean"},
    },
    "required": ["answer", "value", "unit", "pages", "refused"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """You answer questions about a company's SEC filing for a financial analyst.

- If pages from the filing are provided, base your answer on them. Each page starts with a label such as [Page 59]. In "pages", list the label numbers of the pages you used. Use the number in the label, not any page number printed in the page's text.
- If no pages are provided, answer from your own knowledge and leave "pages" empty.
- For a numeric answer, put the number in "value" and its scale in "unit", for example "USD millions", "percent" or "ratio". Give percentages in percent (12.5 for 12.5%). Use a negative number for a decrease or a loss.
- For a non-numeric answer, set "value" and "unit" to null.
- "answer" is your full answer in words, including any figure and a short justification.
- Set "refused" to true only if you cannot determine the answer, and give the reason in "answer"."""


def build_request(cfg, user_content):
    """The request template shared by every condition; only the user message changes."""
    return {
        "model": cfg["llm"]["model"],
        "max_tokens": cfg["llm"]["max_tokens"],
        "output_config": {
            "effort": cfg["llm"]["effort"],
            "format": {"type": "json_schema", "schema": ANSWER_SCHEMA},
        },
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": user_content}],
    }


def format_pages(results):
    """Retrieved pages as labelled text, in the order the search ranked them."""
    return "\n\n".join(f"[Page {r['page']}]\n{r['text']}" for r in results)


def user_message(q, pages_text=None):
    parts = [f"Filing: {q.doc_name}"]
    if pages_text:
        parts.append(f"Pages from the filing, most relevant first:\n\n{pages_text}")
    parts.append(f"Question: {q.question}")
    return "\n\n".join(parts)


def answer_question(cfg, condition, q, split_name, retriever=None):
    """Answer one question under condition A or B. Returns one row for the answers file."""
    retrieved = []
    if condition == "A":
        content = user_message(q)
    elif condition == "B":
        results = retriever.search(q.doc_name, q.question, cfg["retrieval"]["k"])
        retrieved = [r["page"] for r in results]
        content = user_message(q, format_pages(results))
    else:
        raise ValueError(f"unknown condition: {condition}")

    response = call(
        build_request(cfg, content),
        trace_file=f"{condition}_{split_name}.jsonl",
        trace_info={"financebench_id": q.financebench_id, "condition": condition, "step": 1},
    )

    row = {
        "financebench_id": q.financebench_id,
        "condition": condition,
        "doc_name": q.doc_name,
        "question_type": q.question_type,
        "gold": q.answer,
        "retrieved_pages": json.dumps(retrieved),
        "input_tokens": response["usage"]["input_tokens"],
        "output_tokens": response["usage"]["output_tokens"],
        "seconds": response["_seconds"],
        "stop_reason": response["stop_reason"],
        "parse_error": None,
    }
    try:
        parsed = json.loads(text_of(response))
        row.update(
            answer=parsed["answer"], value=parsed["value"], unit=parsed["unit"],
            pages=json.dumps(parsed["pages"]), refused=parsed["refused"],
        )
    except (json.JSONDecodeError, KeyError) as e:
        row.update(answer=text_of(response), value=None, unit=None,
                   pages="[]", refused=None, parse_error=repr(e))
    return row