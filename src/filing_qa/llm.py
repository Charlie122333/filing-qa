"""One wrapper for every model call: disk cache, token and time logging, one trace line per call."""
import hashlib
import json
import time
from pathlib import Path

import anthropic
from dotenv import load_dotenv

load_dotenv()  # copies ANTHROPIC_API_KEY from .env into the environment

CACHE_DIR = Path("cache")
TRACE_DIR = Path("results/traces")
_client = None


def get_client():
    """Create the API client once and reuse it."""
    global _client
    if _client is None:
        _client = anthropic.Anthropic(max_retries=5)  # retries rate-limit and server errors
    return _client


def cache_key(request):
    """The same request always gives the same key; any change gives a new one."""
    return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()


def text_of(response):
    """The text part of a response, skipping thinking and tool-call blocks."""
    return "".join(b["text"] for b in response["content"] if b["type"] == "text")


def call(request, trace_file=None, trace_info=None):
    """Send one request through the cache. Returns the response as a dict.

    trace_file: name of the JSONL file in results/traces/ to log this call to.
    trace_info: extra fields for the trace line, such as question ID and step.
    """
    CACHE_DIR.mkdir(exist_ok=True)
    path = CACHE_DIR / f"{cache_key(request)}.json"

    if path.exists():
        response = json.loads(path.read_text())
        cached = True
    else:
        start = time.perf_counter()
        response = get_client().messages.create(**request).model_dump(mode="json")
        response["_seconds"] = time.perf_counter() - start  # kept with the response
        path.write_text(json.dumps(response))
        cached = False

    if trace_file is not None:
        TRACE_DIR.mkdir(parents=True, exist_ok=True)
        record = {
            **(trace_info or {}),
            "cached": cached,
            "seconds": round(response["_seconds"], 3),
            "input_tokens": response["usage"]["input_tokens"],
            "output_tokens": response["usage"]["output_tokens"],
            "stop_reason": response["stop_reason"],
            "text": text_of(response)[:300],
        }
        with open(TRACE_DIR / trace_file, "a") as f:
            f.write(json.dumps(record) + "\n")

    return response