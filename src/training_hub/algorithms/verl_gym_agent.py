"""Multi-turn NeMo Gym agent loop for verl (``reward_type="gym"``, ``gym_protocol="session"``).

The loop runs inside verl's agent-loop workers; the NeMo Gym resources server only answers
HTTP requests. One episode:

1. ``POST /seed_session`` with the Gym row; keep the session cookies.
2. The policy generates a turn (verl's vLLM, exact token IDs); tool calls are parsed with
   verl's tool parser (``multi_turn.format``: hermes, qwen3_coder, ...).
3. Each call is ``POST /<tool_name>`` with the cookies; the reply text goes back to the model
   as a tool message (``response_mask=0``, so it is not trained on).
4. Repeat until there is no tool call, ``max_assistant_turns`` or the token budget is hit.
5. ``POST /verify`` with the row plus the whole trajectory as Responses-API items
   (``reasoning`` / ``message`` / ``function_call`` / ``function_call_output``) and the
   cookies, so the verifier can check session state. The reward becomes
   ``AgentLoopOutput.reward_score``, which makes verl skip ``compute_score``.

This mirrors NeMo Gym's ``simple_agent`` for v0.7.0 resources servers.

verl instantiates the class from the agent-loop YAML training_hub writes
(``_target_: verl_gym_agent.GymAgentLoop`` plus the gym_* settings), importing it from the run
directory, which training_hub puts on ``PYTHONPATH`` next to ``verl_gym_reward.py``.
"""

import json
import logging
import os
import uuid
from typing import Any

from verl.experimental.agent_loop.tool_agent_loop import AgentState, ToolAgentLoop
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse

try:  # run directory on PYTHONPATH (how verl's workers import it)
    import verl_gym_reward as gym
except ImportError:  # imported from the training_hub package (tests)
    from . import verl_gym_reward as gym

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class _RowTool:
    """Stand-in for a verl tool: only the schema, which verl's tool parsers read.

    Execution goes to the Gym server (``GymAgentLoop._call_tool``), so there is no
    create/execute/release lifecycle.
    """

    def __init__(self, chat_schema: dict):
        fn = chat_schema["function"]
        self.name = fn["name"]
        self.tool_schema = _parser_schema(fn)


def _parser_schema(fn: dict) -> OpenAIFunctionToolSchema:
    """A verl ``OpenAIFunctionToolSchema`` for the parser.

    verl's schema requires a ``type`` on every parameter, which Gym schemas don't always
    have (``anyOf``, nested objects). The parser only uses the types to coerce values, so
    default missing ones to ``string``. The chat template gets the untouched schema.
    """
    params = fn.get("parameters") or {}
    properties = {}
    for name, prop in (params.get("properties") or {}).items():
        prop = prop if isinstance(prop, dict) else {}
        ptype = prop.get("type")
        if ptype is None and isinstance(prop.get("anyOf"), list):
            ptype = [p.get("type") for p in prop["anyOf"] if isinstance(p, dict) and p.get("type")] or None
        enum = prop.get("enum")
        properties[name] = {
            "type": ptype or "string",
            "description": prop.get("description") if isinstance(prop.get("description"), str) else None,
            "enum": enum if isinstance(enum, list) else None,
        }
    required = params.get("required")
    return OpenAIFunctionToolSchema.model_validate({
        "type": "function",
        "function": {
            "name": fn["name"],
            "description": fn.get("description") or "",
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required if isinstance(required, list) else [],
            },
        },
    })


class GymAgentLoop(ToolAgentLoop):
    """verl ``ToolAgentLoop`` whose tools and reward come from a NeMo Gym resources server."""

    def __init__(
        self,
        *args,
        gym_url: str = "http://localhost:8000",
        gym_timeout: float = 300.0,
        gym_max_concurrency: int = 64,
        gym_strip_thinking: bool = True,
        gym_max_failure_rate: float = 0.2,
        gym_min_calls: int = 32,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.gym_url = gym_url.rstrip("/")
        self.gym_timeout = float(gym_timeout)
        self.gym_max_concurrency = int(gym_max_concurrency)
        self.gym_strip_thinking = bool(gym_strip_thinking)
        self.gym_max_failure_rate = float(gym_max_failure_rate)
        self.gym_min_calls = int(gym_min_calls)

    # -- HTTP ---------------------------------------------------------------

    async def _gym_post(self, path: str, body: Any) -> tuple[int, str]:
        status, text, new_cookies = await gym.post_json(
            f"{self.gym_url}{path}", body, self.gym_timeout, self.gym_max_concurrency,
            cookies=self._cookies,
        )
        self._cookies.update(new_cookies)
        return status, text

    # -- episode ------------------------------------------------------------

    async def run(self, sampling_params: dict[str, Any], **kwargs):
        extra_info = kwargs.get("extra_info") or {}
        raw_row = extra_info.get("gym_row")
        if raw_row is None:
            raise gym.GymServerError("extra_info has no 'gym_row'; data was not prepared with reward_type='gym'")
        self._row = json.loads(raw_row) if isinstance(raw_row, str) else dict(raw_row)
        params = self._row.get("responses_create_params") or {}
        self._response_tools = params.get("tools") or []
        self._chat_tools = gym.responses_tools_to_chat(self._response_tools)
        self._row_tools = {t["function"]["name"]: _RowTool(t) for t in self._chat_tools}

        self._cookies: dict[str, str] = {}
        self._items: list[dict] = []        # Responses-API trajectory sent to /verify
        self._call_ids: dict[int, str] = {}  # id(FunctionCall) -> call_id
        self._outputs: dict[str, str] = {}   # call_id -> tool output (full, untruncated)
        self._episode_error: str | None = None

        try:
            status, text = await self._gym_post("/seed_session", self._row)
            if status != 200:
                self._episode_error = f"/seed_session HTTP {status}: {text[:200]}"
        except Exception as exc:  # unreachable server, timeout
            self._episode_error = f"/seed_session failed: {exc!r}"

        output = await super().run(sampling_params, **kwargs)

        reward, error = await self._verify()
        output.reward_score = reward
        output.extra_fields["reward_extra_info"] = {"score": reward, "gym_error": error}
        return output

    async def _handle_pending_state(self, agent_data, sampling_params):
        # Per-row tools: the chat template sees the row's own schemas; the parser sees
        # verl schema objects built from them.
        agent_data._active_tools = self._row_tools
        agent_data._active_tool_schemas = self._chat_tools
        return await super()._handle_pending_state(agent_data, sampling_params)

    async def _handle_generating_state(self, agent_data, sampling_params, ignore_termination=False):
        n_messages = len(agent_data.messages)
        state = await super()._handle_generating_state(agent_data, sampling_params, ignore_termination)

        text = self.tokenizer.decode(agent_data.response_ids, skip_special_tokens=True)
        if self.gym_strip_thinking:
            reasoning, answer = gym.split_reasoning(text)
        else:
            reasoning, answer = "", text
        executed = (
            agent_data.tool_calls[: self.max_parallel_calls]
            if len(agent_data.messages) > n_messages and state == AgentState.PROCESSING_TOOLS
            else []
        )
        if executed:
            # The parsed calls are listed as function_call items; drop their markup from the text.
            _, answer = gym.parse_tool_calls(answer)

        if reasoning:
            self._items.append({
                "id": f"rs_{uuid.uuid4().hex[:16]}",
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": reasoning}],
            })
        if answer or not executed:
            self._items.append({
                "id": f"msg_{uuid.uuid4().hex[:16]}",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": answer, "annotations": []}],
            })
        for call in executed:
            call_id = f"call_{uuid.uuid4().hex[:16]}"
            self._call_ids[id(call)] = call_id
            self._items.append({
                "id": f"fc_{uuid.uuid4().hex[:16]}",
                "type": "function_call",
                "call_id": call_id,
                "name": call.name,
                "arguments": call.arguments,
                "status": "completed",
            })
        return state

    async def _handle_processing_tools_state(self, agent_data):
        executed = agent_data.tool_calls[: self.max_parallel_calls]
        state = await super()._handle_processing_tools_state(agent_data)
        # Outputs in call order (the calls themselves ran concurrently).
        for call in executed:
            call_id = self._call_ids.get(id(call))
            if call_id is not None and call_id in self._outputs:
                self._items.append({
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": self._outputs[call_id],
                })
        return state

    async def _call_tool(self, tool_call, tools_kwargs, agent_data):
        call_id = self._call_ids.get(id(tool_call), f"call_{uuid.uuid4().hex[:16]}")
        if tool_call.name not in self._row_tools:
            output = json.dumps({"error": f"Unknown function '{tool_call.name}'. "
                                          f"Available tools: {sorted(self._row_tools)}"})
        else:
            try:
                args = json.loads(tool_call.arguments)
            except (json.JSONDecodeError, TypeError) as exc:
                output = json.dumps({"error": f"Invalid tool call arguments: {exc!r}"})
            else:
                try:
                    # Like simple_agent: any HTTP reply (errors included) is the tool output.
                    _, output = await self._gym_post(f"/{tool_call.name}", args)
                except Exception as exc:
                    output = json.dumps({"error": f"Tool call failed: {exc!r}"})
                    self._episode_error = self._episode_error or f"/{tool_call.name} failed: {exc!r}"
        self._outputs[call_id] = output

        text = output
        limit = self.max_tool_response_length
        if limit and len(text) > limit:
            side = self.tool_response_truncate_side
            if side == "left":
                text = "(truncated)..." + text[-limit:]
            elif side == "right":
                text = text[:limit] + "...(truncated)"
            else:
                half = limit // 2
                text = text[:half] + "...(truncated)..." + text[-half:]
        return ToolResponse(text=text), 0.0, {}

    async def _verify(self) -> tuple[float, float]:
        """``(reward, gym_error)``; a lost session or failed /verify scores 0."""
        if self._episode_error is None:
            body = {**self._row, "response": gym.build_response(self._items, self._response_tools)}
            try:
                status, text = await self._gym_post("/verify", body)
            except Exception as exc:
                self._episode_error = f"/verify failed: {exc!r}"
            else:
                if status == 200:
                    try:
                        reward = float(json.loads(text)["reward"])
                    except (ValueError, KeyError, TypeError) as exc:
                        self._episode_error = f"unparsable /verify reply ({exc!r}): {text[:200]}"
                    else:
                        gym._record(False, self.gym_max_failure_rate, self.gym_min_calls)
                        return reward, 0.0
                elif 400 <= status < 500:
                    raise gym.GymServerError(f"gym /verify rejected the request ({status}): {text[:500]}")
                else:
                    self._episode_error = f"/verify HTTP {status}: {text[:200]}"
        logger.warning("gym episode failed, scoring 0: %s", self._episode_error)
        gym._record(True, self.gym_max_failure_rate, self.gym_min_calls)
        return 0.0, 1.0
