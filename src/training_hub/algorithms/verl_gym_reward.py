"""NeMo Gym reward for verl GRPO (``reward_type="gym"``).

Every rollout is scored by POSTing it to a running NeMo Gym resources server's ``/verify``
endpoint. The Gym server owns the scoring logic, including any LLM judge or sandbox it is
configured with; this module only converts verl's decoded response into the OpenAI
Responses-API shape Gym expects.

verl loads this file by path inside its reward workers (``reward.custom_reward_function``),
so it must stay self-contained: standard library plus ``aiohttp`` (a Ray dependency), no
training_hub imports. Server settings arrive as ``reward_kwargs`` (``gym_url``, ...).

Data contract (written by ``_prepare_gym_data``): ``extra_info["gym_row"]`` is the original Gym
JSONL row as a JSON string, e.g.
``{"responses_create_params": {"input": [...], "tools": [...]}, "expected_answer": "B", ...}``.
The ``/verify`` request is that row plus ``response``.
"""

import asyncio
import json
import logging
import re
import threading
import uuid

logger = logging.getLogger(__name__)

# Lines up with Gym v0.7.0's BaseVerifyRequest: the full dataset row + a Responses object.
_THINK_BLOCK = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_TOOL_CALL_BLOCK = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.DOTALL)
_XML_FUNCTION = re.compile(r"<function=([^>\s]+)>(.*?)(?:</function>|$)", re.DOTALL)
_XML_PARAMETER = re.compile(r"<parameter=([^>\s]+)>(.*?)(?:</parameter>|(?=<parameter=)|$)", re.DOTALL)


# ---------------------------------------------------------------------------
# Response conversion
# ---------------------------------------------------------------------------


def split_reasoning(text):
    """Split ``<think>`` reasoning from the visible answer.

    Handles a closed ``<think>...</think>`` block and the Qwen3 case where the chat template
    already opened ``<think>`` in the prompt, so the response only contains ``...</think>``.
    Returns ``(reasoning, answer)``.
    """
    reasoning_parts = [m.strip() for m in _THINK_BLOCK.findall(text)]
    answer = _THINK_BLOCK.sub("", text)
    if "</think>" in answer:
        head, _, answer = answer.rpartition("</think>")
        reasoning_parts.insert(0, head.replace("<think>", "").strip())
    elif "<think>" in answer:
        # Unterminated thinking (truncated rollout): everything after <think> is reasoning.
        answer, _, tail = answer.partition("<think>")
        reasoning_parts.append(tail.strip())
    reasoning = "\n\n".join(p for p in reasoning_parts if p)
    return reasoning, answer.strip()


def _parse_xml_call(body):
    """Qwen3.5 / Qwen3-Coder style: ``<function=name><parameter=p>value</parameter></function>``."""
    m = _XML_FUNCTION.search(body)
    if not m:
        return None
    name, inner = m.group(1).strip(), m.group(2)
    args = {}
    for pname, raw in _XML_PARAMETER.findall(inner):
        value = raw.strip()
        try:
            args[pname.strip()] = json.loads(value)
        except (ValueError, TypeError):
            args[pname.strip()] = value
    return name, args


def _parse_json_call(body):
    """Hermes style: ``{"name": ..., "arguments": {...}}`` (``parameters`` also accepted)."""
    try:
        obj = json.loads(body.strip())
    except (ValueError, TypeError):
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        return None
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except (ValueError, TypeError):
            pass
    return obj["name"], args


def parse_tool_calls(text):
    """Extract tool calls from model text.

    Recognises hermes ``<tool_call>{json}</tool_call>`` blocks, Qwen3.5 XML
    ``<tool_call><function=...>`` blocks, and a reply that is one bare ``{"name", "arguments"}``
    JSON object. Returns ``(calls, remaining_text)`` where calls is a list of
    ``(name, arguments)``; a block that can't be parsed is left in the text (so the verifier
    sees it and scores it as a failed call).
    """
    calls = []
    remaining = text

    def _take(match):
        body = match.group(1)
        parsed = _parse_json_call(body) or _parse_xml_call(body)
        if parsed is None:
            return match.group(0)
        calls.append(parsed)
        return ""

    if "<tool_call>" in text:
        remaining = _TOOL_CALL_BLOCK.sub(_take, text)
    elif "<function=" in text:
        parsed = _parse_xml_call(text)
        if parsed is not None:
            calls.append(parsed)
            remaining = text[: text.index("<function=")]
    else:
        stripped = text.strip()
        if stripped.startswith("```"):
            stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped)
        if stripped.startswith("{"):
            parsed = _parse_json_call(stripped)
            if parsed is not None:
                calls.append(parsed)
                remaining = ""
    return calls, remaining.strip()


def build_output_items(solution_str, parse_tools=False, strip_thinking=True):
    """Convert a decoded verl response into Responses-API output items.

    ``reasoning`` item (if any) -> ``function_call`` items (if ``parse_tools``) -> ``message``.
    """
    items = []
    if strip_thinking:
        reasoning, answer = split_reasoning(solution_str)
    else:
        reasoning, answer = "", solution_str
    if reasoning:
        items.append({
            "id": f"rs_{uuid.uuid4().hex[:16]}",
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": reasoning}],
        })

    calls = []
    if parse_tools:
        calls, answer = parse_tool_calls(answer)
    if answer or not calls:
        items.append({
            "id": f"msg_{uuid.uuid4().hex[:16]}",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": answer, "annotations": []}],
        })
    for name, args in calls:
        items.append({
            "id": f"fc_{uuid.uuid4().hex[:16]}",
            "type": "function_call",
            "call_id": f"call_{uuid.uuid4().hex[:16]}",
            "name": name,
            "arguments": args if isinstance(args, str) else json.dumps(args),
            "status": "completed",
        })
    return items


def build_response(output_items, tools=None):
    """Minimal OpenAI Responses object accepted by Gym's request schema."""
    return {
        "id": f"resp_{uuid.uuid4().hex[:16]}",
        "created_at": 0,
        "model": "policy",
        "object": "response",
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": tools or [],
        "output": output_items,
    }


def responses_tools_to_chat(tools):
    """Responses-API function tools -> chat-completions tool schemas (for chat templates)."""
    out = []
    for t in tools or []:
        if t.get("type", "function") != "function":
            continue
        if "function" in t:  # already chat-completions shaped
            out.append({"type": "function", "function": t["function"]})
            continue
        fn = {"name": t["name"], "description": t.get("description") or ""}
        if t.get("parameters") is not None:
            fn["parameters"] = t["parameters"]
        out.append({"type": "function", "function": fn})
    return out


def build_verify_request(gym_row, solution_str, strip_thinking=True):
    """The ``/verify`` body: the original Gym row plus the policy's response."""
    params = gym_row.get("responses_create_params") or {}
    tools = params.get("tools") or []
    items = build_output_items(solution_str, parse_tools=bool(tools), strip_thinking=strip_thinking)
    return {**gym_row, "response": build_response(items, tools)}


# ---------------------------------------------------------------------------
# HTTP client (one aiohttp session + semaphore per event loop, failure accounting per process)
# ---------------------------------------------------------------------------

_loop_state = {}
_stats = {"calls": 0, "failures": 0}
_stats_lock = threading.Lock()


class GymServerError(RuntimeError):
    """The Gym server rejected a request (4xx) or keeps failing; training should stop."""


def _state_for_loop(max_concurrency):
    loop = asyncio.get_running_loop()
    state = _loop_state.get(id(loop))
    if state is None or state["loop"] is not loop:
        for key in [k for k, s in _loop_state.items() if s["loop"].is_closed()]:
            del _loop_state[key]
        state = {"loop": loop, "sem": asyncio.Semaphore(max_concurrency), "session": None}
        _loop_state[id(loop)] = state
    return state


async def post_json(url, body, timeout, max_concurrency, cookies=None):
    """POST JSON; returns ``(status, text, cookies_set_by_server)``.

    The shared session uses a ``DummyCookieJar``: Gym servers track sessions with cookies, so
    each caller (one episode) passes and keeps its own cookies instead of sharing a jar.
    """
    state = _state_for_loop(max_concurrency)
    async with state["sem"]:
        try:
            import aiohttp
        except ImportError:  # pragma: no cover - aiohttp ships with Ray
            return await asyncio.to_thread(_post_json_sync, url, body, timeout, cookies)
        if state["session"] is None or state["session"].closed:
            state["session"] = aiohttp.ClientSession(
                connector=aiohttp.TCPConnector(limit=max_concurrency),
                cookie_jar=aiohttp.DummyCookieJar(),
            )
        async with state["session"].post(
            url, json=body, cookies=cookies or None, timeout=aiohttp.ClientTimeout(total=timeout)
        ) as resp:
            text = await resp.text()
            new_cookies = {name: morsel.value for name, morsel in resp.cookies.items()}
            return resp.status, text, new_cookies


def _post_json_sync(url, body, timeout, cookies=None):
    import urllib.error
    import urllib.request
    from http.cookies import SimpleCookie

    headers = {"content-type": "application/json"}
    if cookies:
        headers["cookie"] = "; ".join(f"{k}={v}" for k, v in cookies.items())
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)

    def _cookies(resp_headers):
        jar = SimpleCookie()
        for header in resp_headers.get_all("Set-Cookie") or []:
            jar.load(header)
        return {k: m.value for k, m in jar.items()}

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode(), _cookies(resp.headers)
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode(errors="replace"), _cookies(exc.headers)


def _record(failed, max_failure_rate, min_calls):
    with _stats_lock:
        _stats["calls"] += 1
        if failed:
            _stats["failures"] += 1
        calls, failures = _stats["calls"], _stats["failures"]
    if failed and calls >= min_calls and failures / calls > max_failure_rate:
        raise GymServerError(
            f"gym /verify failed for {failures}/{calls} rollouts in this reward worker "
            f"(> {max_failure_rate:.0%}); check the Gym server and its judge/sandbox"
        )


async def compute_score(
    data_source,
    solution_str,
    ground_truth,
    extra_info=None,
    gym_url="http://localhost:8000",
    gym_timeout=300.0,
    gym_max_concurrency=64,
    gym_retries=3,
    gym_strip_thinking=True,
    gym_max_failure_rate=0.2,
    gym_min_calls=32,
    **kwargs,
):
    """Score one rollout with the Gym server's ``/verify``.

    Returns ``{"score": reward, "gym_error": 0.0 | 1.0}``. A timeout / connection error / 5xx
    after ``gym_retries`` attempts scores 0 and counts as a failure; once more than
    ``gym_max_failure_rate`` of at least ``gym_min_calls`` calls in this worker have failed,
    training stops. A 4xx means the request itself is wrong (bad row for this verifier), which
    would repeat for every rollout, so it stops training immediately.
    """
    extra_info = extra_info or {}
    raw_row = extra_info.get("gym_row")
    if raw_row is None:
        raise GymServerError("extra_info has no 'gym_row'; the data was not prepared with reward_type='gym'")
    gym_row = json.loads(raw_row) if isinstance(raw_row, str) else dict(raw_row)

    body = build_verify_request(gym_row, solution_str, strip_thinking=gym_strip_thinking)
    url = gym_url.rstrip("/") + "/verify"

    last_error = None
    for attempt in range(max(1, int(gym_retries))):
        try:
            status, text, _ = await post_json(url, body, float(gym_timeout), int(gym_max_concurrency))
        except Exception as exc:  # connection reset, timeout, DNS, ...
            last_error = repr(exc)
        else:
            if status == 200:
                try:
                    reward = float(json.loads(text)["reward"])
                except (ValueError, KeyError, TypeError) as exc:
                    last_error = f"unparsable /verify reply ({exc!r}): {text[:200]}"
                else:
                    _record(False, gym_max_failure_rate, gym_min_calls)
                    return {"score": reward, "gym_error": 0.0}
            elif 400 <= status < 500:
                raise GymServerError(f"gym /verify rejected the request ({status}): {text[:500]}")
            else:
                last_error = f"HTTP {status}: {text[:200]}"
        if attempt + 1 < gym_retries:
            await asyncio.sleep(min(2 ** attempt, 10))

    logger.warning("gym /verify failed after %d attempts, scoring 0: %s", gym_retries, last_error)
    _record(True, gym_max_failure_rate, gym_min_calls)
    return {"score": 0.0, "gym_error": 1.0}
