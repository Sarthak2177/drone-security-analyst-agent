"""LLM wrapper supporting Groq (REST + tool calling) and Gemini with disk cache and fallback."""

from __future__ import annotations

import hashlib
import inspect
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from src import config

_LAST_CALL_TS: float = 0.0


def _cache_file(prompt: str, cache_name: Optional[str] = None) -> Path:
    """Return the disk cache file path for a prompt or named cache key."""
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if cache_name:
        safe = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in cache_name)
        return config.CACHE_DIR / f"{safe}.json"
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
    return config.CACHE_DIR / f"prompt_{digest}.json"


def read_cache(prompt: str, cache_name: Optional[str] = None) -> Optional[str]:
    """Read a cached LLM text response if present on disk."""
    path = _cache_file(prompt, cache_name=cache_name)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        text = payload.get("response")
        return str(text).strip() if isinstance(text, str) and text.strip() else None
    except Exception:
        return None


def write_cache(
    prompt: str,
    response: str,
    cache_name: Optional[str] = None,
    source: str = "groq",
    model: Optional[str] = None,
) -> None:
    """Persist an LLM response to disk cache."""
    path = _cache_file(prompt, cache_name=cache_name)
    payload = {
        "model": model or config.GROQ_MODEL,
        "source": source,
        "prompt_hash": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16],
        "response": response.strip(),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _respect_rate_limit() -> None:
    """Sleep briefly between live LLM calls to respect free-tier RPM limits."""
    global _LAST_CALL_TS
    now = time.monotonic()
    elapsed = now - _LAST_CALL_TS
    if _LAST_CALL_TS > 0 and elapsed < config.LLM_SLEEP_SEC:
        time.sleep(config.LLM_SLEEP_SEC - elapsed)
    _LAST_CALL_TS = time.monotonic()


def _fn_to_openai_tool(fn: Callable[..., Any]) -> Dict[str, Any]:
    """Convert a typed Python function into an OpenAI/Groq tool schema."""
    sig = inspect.signature(fn)
    properties: Dict[str, Any] = {}
    required: List[str] = []
    for pname, param in sig.parameters.items():
        properties[pname] = {"type": "string", "description": f"Parameter {pname}"}
        if param.default is inspect.Parameter.empty:
            required.append(pname)
    return {
        "type": "function",
        "function": {
            "name": fn.__name__,
            "description": (fn.__doc__ or fn.__name__).strip(),
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


def _post_groq(payload: Dict[str, Any], api_key: str) -> Dict[str, Any]:
    """Send one HTTPS JSON POST to Groq's OpenAI-compatible chat completions API."""
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        config.GROQ_API_URL,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "drone-analyst/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=config.LLM_TIMEOUT_SEC) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _call_groq(
    prompt: str,
    api_key: str,
    tools: Optional[List[Callable[..., Any]]] = None,
) -> Optional[str]:
    """Call Groq chat completions with optional multi-turn tool execution."""
    messages: List[Dict[str, Any]] = [{"role": "user", "content": prompt}]
    tool_map = {fn.__name__: fn for fn in (tools or [])}
    tool_schemas = [_fn_to_openai_tool(fn) for fn in (tools or [])]

    for _round in range(4):
        payload: Dict[str, Any] = {
            "model": config.GROQ_MODEL,
            "messages": messages,
            "temperature": 0.2,
        }
        if tool_schemas:
            payload["tools"] = tool_schemas
            payload["tool_choice"] = "auto"

        _respect_rate_limit()
        data = _post_groq(payload, api_key)
        choices = data.get("choices") or []
        if not choices:
            return None
        msg = choices[0].get("message") or {}
        tool_calls = msg.get("tool_calls") or []

        if not tool_calls:
            text = (msg.get("content") or "").strip()
            return text or None

        messages.append(msg)
        for tc in tool_calls:
            fn_info = tc.get("function") or {}
            fname = fn_info.get("name", "")
            raw_args = fn_info.get("arguments") or "{}"
            fn = tool_map.get(fname)
            if fn is None:
                result_json = json.dumps({"error": f"Unknown tool {fname}"})
            else:
                try:
                    kwargs = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    # Filter None values for optional parameters
                    cleaned = {k: v for k, v in kwargs.items() if v is not None}
                    result = fn(**cleaned)
                    result_json = json.dumps(result, default=str)
                except Exception as exc:
                    result_json = json.dumps({"error": str(exc)})

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.get("id", fname),
                    "content": result_json,
                }
            )

    return None


def _call_gemini(
    prompt: str,
    api_key: str,
    tools: Optional[List[Callable[..., Any]]] = None,
) -> Optional[str]:
    """Call Google Gemini Flash via google-genai SDK."""
    from google import genai
    from google.genai import types

    _respect_rate_limit()
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=config.LLM_TIMEOUT_SEC * 1000),
    )
    gen_config = types.GenerateContentConfig(
        temperature=0.2,
        tools=tools or None,
    )
    resp = client.models.generate_content(
        model=config.GEMINI_MODEL,
        contents=prompt,
        config=gen_config,
    )
    text = (getattr(resp, "text", None) or "").strip()
    return text or None


def generate_text(
    prompt: str,
    cache_name: Optional[str] = None,
    tools: Optional[List[Callable[..., Any]]] = None,
) -> Optional[str]:
    """Call active LLM provider (Groq preferred, then Gemini) with cache, 1 retry, and None fallback."""
    cached = read_cache(prompt, cache_name=cache_name)
    if cached:
        return cached

    provider = config.get_active_llm_provider()
    if not provider:
        return None

    for attempt in range(2):
        try:
            if provider == "groq":
                key = config.get_groq_api_key()
                if not key:
                    return None
                text = _call_groq(prompt, key, tools=tools)
                model_name = config.GROQ_MODEL
            else:
                key = config.get_gemini_api_key()
                if not key:
                    return None
                text = _call_gemini(prompt, key, tools=tools)
                model_name = config.GEMINI_MODEL

            if text:
                write_cache(prompt, text, cache_name=cache_name, source=provider, model=model_name)
                return text
        except Exception:
            if attempt == 0:
                time.sleep(0.5)
            continue

    return None
