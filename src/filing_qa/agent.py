"""Conditions A (closed book), B (fixed RAG) and C (agent with search and calculator tools)."""
import json

from filing_qa.llm import TRACE_DIR, call, text_of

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

AGENT_PROMPT = SYSTEM_PROMPT + """

You have two tools:
- search_filing searches this question's filing and returns the most relevant pages, each labelled [Page N]. Search before answering. If the pages don't contain what you need, search again with different wording, such as the line-item names used in financial statements. If you need several figures, search for each one.
- calculate does one arithmetic operation on two numbers. Use it for every calculation; you don't need it when the answer is a figure stated on a page.
When you have what you need, give your final answer."""

TOOLS = [
    {
        "name": "search_filing",
        "description": "Search this question's filing. Returns the most relevant pages, each labelled [Page N].",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "What to look for in the filing."}},
            "required": ["query"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "calculate",
        "description": "Do one arithmetic operation on two numbers and return the result.",
        "input_schema": {
            "type": "object",
            "properties": {
                "operation": {"type": "string", "enum": ["add", "subtract", "multiply", "divide"]},
                "a": {"type": "number"},
                "b": {"type": "number"},
            },
            "required": ["operation", "a", "b"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]

# The fields of each response block to keep when sending it back in the conversation.
BLOCK_FIELDS = {
    "text": ("type", "text"),
    "tool_use": ("type", "id", "name", "input"),
    "thinking": ("type", "thinking", "signature"),
    "redacted_thinking": ("type", "data"),
}


# ---------- Shared pieces ----------

def build_request(cfg, messages, system=SYSTEM_PROMPT, tools=None, tool_choice=None):
    """The request template shared by every condition."""
    request = {
        "model": cfg["llm"]["model"],
        "max_tokens": cfg["llm"]["max_tokens"],
        "output_config": {
            "effort": cfg["llm"]["effort"],
            "format": {"type": "json_schema", "schema": ANSWER_SCHEMA},
        },
        "system": system,
        "messages": messages,
    }
    if tools is not None:
        request["tools"] = tools
    if tool_choice is not None:
        request["tool_choice"] = tool_choice
    return request


def format_pages(results):
    """Retrieved pages as labelled text, in the order the search ranked them."""
    return "\n\n".join(f"[Page {r['page']}]\n{r['text']}" for r in results)


def user_message(q, pages_text=None):
    parts = [f"Filing: {q.doc_name}"]
    if pages_text:
        parts.append(f"Pages from the filing, most relevant first:\n\n{pages_text}")
    parts.append(f"Question: {q.question}")
    return "\n\n".join(parts)


def base_row(q, condition):
    return {
        "financebench_id": q.financebench_id,
        "condition": condition,
        "doc_name": q.doc_name,
        "question_type": q.question_type,
        "gold": q.answer,
    }


def parse_answer(response):
    """The five answer fields from a final response, or the raw text with the error if it won't parse."""
    try:
        parsed = json.loads(text_of(response))
        return {"answer": parsed["answer"], "value": parsed["value"], "unit": parsed["unit"],
                "pages": json.dumps(parsed["pages"]), "refused": parsed["refused"], "parse_error": None}
    except (json.JSONDecodeError, KeyError) as e:
        return {"answer": text_of(response), "value": None, "unit": None,
                "pages": "[]", "refused": None, "parse_error": repr(e)}


# ---------- Conditions A and B ----------

def answer_question(cfg, condition, q, split_name, retriever=None):
    """Answer one question under condition A, B or C. Returns one row for the answers file."""
    if condition == "C":
        return run_agent(cfg, q, split_name, retriever)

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
        build_request(cfg, [{"role": "user", "content": content}]),
        trace_file=f"{condition}_{split_name}.jsonl",
        trace_info={"financebench_id": q.financebench_id, "condition": condition, "step": 1},
    )
    return {
        **base_row(q, condition),
        **parse_answer(response),
        "retrieved_pages": json.dumps(retrieved),
        "input_tokens": response["usage"]["input_tokens"],
        "output_tokens": response["usage"]["output_tokens"],
        "seconds": response["_seconds"],
        "stop_reason": response["stop_reason"],
    }


# ---------- Condition C: the agent ----------

def calculate(operation, a, b):
    """One arithmetic operation on two numbers."""
    if operation == "add":
        return a + b
    if operation == "subtract":
        return a - b
    if operation == "multiply":
        return a * b
    if operation == "divide":
        if b == 0:
            raise ValueError("division by zero")
        return a / b
    raise ValueError(f"unknown operation: {operation}")


def run_tool(block, q, cfg, retriever, searches):
    """Run one tool call. Returns (output text, is_error). Records every search in searches."""
    args = block["input"]
    try:
        if block["name"] == "search_filing":
            results = retriever.search(q.doc_name, args["query"], cfg["agent"]["search_k"])
            searches.append({"query": args["query"], "pages": [r["page"] for r in results]})
            return format_pages(results), False
        if block["name"] == "calculate":
            return str(calculate(args["operation"], args["a"], args["b"])), False
        return f"Unknown tool: {block['name']}", True
    except Exception as e:
        return f"Error: {e}", True


def clean_blocks(content):
    """The model's reply, reduced to the fields the API accepts back."""
    return [{k: b[k] for k in BLOCK_FIELDS[b["type"]]} for b in content if b["type"] in BLOCK_FIELDS]


def log_tool(trace_file, record):
    with open(TRACE_DIR / trace_file, "a") as f:
        f.write(json.dumps(record) + "\n")


def run_agent(cfg, q, split_name, retriever):
    """Condition C: the model searches and calculates in a loop, then answers."""
    trace_file = f"C_{split_name}.jsonl"
    max_steps = cfg["agent"]["max_steps"]
    messages = [{"role": "user", "content": user_message(q)}]
    searches = []                     # one entry per search: query and pages returned
    n_calcs, tokens_in, tokens_out, seconds = 0, 0, 0, 0.0

    for step in range(1, max_steps + 1):
        last = step == max_steps      # the final call must answer, not call a tool
        request = build_request(cfg, messages, system=AGENT_PROMPT, tools=TOOLS,
                                tool_choice={"type": "none"} if last else None)
        response = call(request, trace_file=trace_file,
                        trace_info={"financebench_id": q.financebench_id, "condition": "C", "step": step})
        tokens_in += response["usage"]["input_tokens"]
        tokens_out += response["usage"]["output_tokens"]
        seconds += response["_seconds"]

        if response["stop_reason"] != "tool_use":
            break

        # The model wants tools: add its reply, run each tool call, add the results.
        messages.append({"role": "assistant", "content": clean_blocks(response["content"])})
        results = []
        for block in response["content"]:
            if block["type"] != "tool_use":
                continue
            output, is_error = run_tool(block, q, cfg, retriever, searches)
            n_calcs += block["name"] == "calculate"
            results.append({"type": "tool_result", "tool_use_id": block["id"],
                            "content": output, "is_error": is_error})
            log_tool(trace_file, {"financebench_id": q.financebench_id, "condition": "C", "step": step,
                                  "tool": block["name"], "input": block["input"],
                                  "output": output[:300], "is_error": is_error})
        messages.append({"role": "user", "content": results})

    all_pages = sorted({p for s in searches for p in s["pages"]})
    return {
        **base_row(q, "C"),
        **parse_answer(response),
        "retrieved_pages": json.dumps(all_pages),
        "first_search_pages": json.dumps(searches[0]["pages"] if searches else []),
        "search_queries": json.dumps([s["query"] for s in searches]),
        "n_steps": step,
        "n_searches": len(searches),
        "n_calcs": n_calcs,
        "forced_stop": step == max_steps,
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "seconds": seconds,
        "stop_reason": response["stop_reason"],
    }