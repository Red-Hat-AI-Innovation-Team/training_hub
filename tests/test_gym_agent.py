"""Tests for the multi-turn NeMo Gym agent loop (reward_type="gym", gym_protocol="session").

GymAgentLoop runs inside verl's real ToolAgentLoop machinery (tokenizer, Continuous Token
builder, hermes tool parser); only the inference server and the Gym resources server are
fakes. Needs verl and a cached Qwen3 tokenizer; skipped otherwise.
"""

import asyncio
import http.cookies
import http.server
import json
import threading
import uuid

import pytest

verl_agent = pytest.importorskip("verl.experimental.agent_loop.agent_loop")
from omegaconf import OmegaConf  # noqa: E402
from verl.workers.rollout.replica import TokenOutput  # noqa: E402

from training_hub.algorithms import verl_gym_reward as gym  # noqa: E402
from training_hub.algorithms.verl_gym_agent import GymAgentLoop, _parser_schema  # noqa: E402

TOOLS = [
    {"type": "function", "name": "add_item", "description": "Add an item to the cart.",
     "parameters": {"type": "object", "properties": {"item": {"type": "string"}},
                    "required": ["item"], "additionalProperties": False}, "strict": False},
    {"type": "function", "name": "show_cart", "description": "List the cart.",
     "parameters": {"type": "object", "properties": {}}},
]
ROW = {
    "responses_create_params": {
        "input": [{"role": "user", "content": "Put apples and pears in my cart."}],
        "tools": TOOLS,
    },
    "expected_items": ["apples", "pears"],
}
MESSAGES = [{"role": "user", "content": "Put apples and pears in my cart."}]


@pytest.fixture(scope="module")
def tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    except Exception as exc:  # not cached / offline
        pytest.skip(f"Qwen3 tokenizer unavailable: {exc}")


class FakeGymSession:
    """A stateful Gym resources server: /seed_session, /add_item, /show_cart, /verify."""

    def __init__(self, seed_status=200):
        self.sessions = {}
        self.log = []
        self.seed_status = seed_status
        fake = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"null")
                jar = http.cookies.SimpleCookie(self.headers.get("Cookie", ""))
                sid = jar["sid"].value if "sid" in jar else None
                fake.log.append((self.path, sid, body))
                set_cookie = None
                if self.path == "/seed_session":
                    if fake.seed_status != 200:
                        return self._reply(fake.seed_status, {"detail": "seed failed"})
                    sid = uuid.uuid4().hex
                    fake.sessions[sid] = []
                    set_cookie = f"sid={sid}"
                    reply = {}
                elif sid not in fake.sessions:
                    return self._reply(400, {"detail": "no session"})
                elif self.path == "/add_item":
                    fake.sessions[sid].append(body["item"])
                    reply = {"cart": fake.sessions[sid]}
                elif self.path == "/show_cart":
                    reply = {"cart": fake.sessions[sid]}
                elif self.path == "/verify":
                    reply = {"reward": float(sorted(fake.sessions[sid]) == sorted(body["expected_items"]))}
                else:
                    return self._reply(404, {"detail": "Not Found"})
                self._reply(200, reply, set_cookie)

            def _reply(self, status, payload, set_cookie=None):
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                if set_cookie:
                    self.send_header("Set-Cookie", set_cookie)
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


class ScriptedLLM:
    """Stands in for verl's server_manager: returns the scripted assistant turns in order."""

    def __init__(self, tokenizer, turns):
        self.tokenizer = tokenizer
        self.turns = list(turns)
        self.prompts = []

    async def generate(self, request_id, prompt_ids, sampling_params, **kwargs):
        self.prompts.append(self.tokenizer.decode(prompt_ids))
        text = self.turns.pop(0)
        ids = self.tokenizer.encode(text + "<|im_end|>", add_special_tokens=False)
        return TokenOutput(token_ids=ids, log_probs=[0.0] * len(ids))


def _loop(tokenizer, llm, url, **overrides):
    rollout = {
        "prompt_length": 2048, "response_length": 2048, "full_determinism": False,
        "multi_turn": {
            "max_user_turns": None, "max_assistant_turns": 4, "max_parallel_calls": 4,
            "max_tool_response_length": 4096, "tool_response_truncate_side": "middle",
            "format": "hermes",
        },
    }
    rollout["multi_turn"].update(overrides)
    config = OmegaConf.create({"actor_rollout_ref": {"rollout": rollout}})
    return GymAgentLoop(
        trainer_config=verl_agent.DictConfigWrap(config),
        server_manager=llm,
        tokenizer=tokenizer,
        processor=None,
        dataset_cls=None,
        data_config=verl_agent.DictConfigWrap(OmegaConf.create({})),
        hf_model_type="qwen3",
        tools=None,
        gym_url=url,
    )


def _run(tokenizer, llm, url, row=ROW, **overrides):
    async def episode():
        # verl's AgentLoopBase captures the running event loop in __init__.
        loop = _loop(tokenizer, llm, url, **overrides)
        return await loop.run(
            {"temperature": 1.0}, raw_prompt=list(MESSAGES),
            extra_info={"gym_row": json.dumps(row)}, tools_kwargs={},
        )
    return asyncio.run(episode())


@pytest.fixture
def gym_server():
    servers = []

    def make(**kwargs):
        server = FakeGymSession(**kwargs)
        servers.append(server)
        return server

    gym._stats.update(calls=0, failures=0)
    yield make
    for server in servers:
        server.close()
    gym._stats.update(calls=0, failures=0)


def test_episode_runs_tools_on_gym_and_scores_with_verify(tokenizer, gym_server):
    server = gym_server()
    llm = ScriptedLLM(tokenizer, [
        '<think>add both</think>\n<tool_call>\n{"name": "add_item", "arguments": {"item": "apples"}}\n</tool_call>\n'
        '<tool_call>\n{"name": "add_item", "arguments": {"item": "pears"}}\n</tool_call>',
        "<think>done</think>\nBoth are in your cart.",
    ])
    out = _run(tokenizer, llm, server.url)

    assert out.reward_score == 1.0
    assert out.extra_fields["reward_extra_info"] == {"score": 1.0, "gym_error": 0.0}

    paths = [p for p, _, _ in server.log]
    assert paths == ["/seed_session", "/add_item", "/add_item", "/verify"]
    sids = {sid for p, sid, _ in server.log if p != "/seed_session"}
    assert len(sids) == 1 and None not in sids          # one session, cookie kept

    # The model saw the row's tools through the chat template and the tool results.
    assert "add_item" in llm.prompts[0] and "<tools>" in llm.prompts[0]
    assert '"cart": ["apples", "pears"]' in llm.prompts[1]

    # Tool tokens are masked out of the loss, model tokens are not.
    assert 0 in out.response_mask and 1 in out.response_mask
    assert out.num_turns == 4                            # user + 2 assistant + 1 tool round

    verify = server.log[-1][2]
    assert verify["expected_items"] == ["apples", "pears"]
    items = verify["response"]["output"]
    assert [i["type"] for i in items] == [
        "reasoning", "function_call", "function_call",
        "function_call_output", "function_call_output", "reasoning", "message",
    ]
    calls = [i for i in items if i["type"] == "function_call"]
    outputs = [i for i in items if i["type"] == "function_call_output"]
    assert [c["call_id"] for c in calls] == [o["call_id"] for o in outputs]
    assert json.loads(calls[1]["arguments"]) == {"item": "pears"}
    assert items[-1]["content"][0]["text"] == "Both are in your cart."
    assert verify["response"]["tools"] == TOOLS


def test_wrong_actions_score_zero(tokenizer, gym_server):
    server = gym_server()
    llm = ScriptedLLM(tokenizer, [
        '<tool_call>\n{"name": "add_item", "arguments": {"item": "apples"}}\n</tool_call>',
        "Done.",
    ])
    out = _run(tokenizer, llm, server.url)
    assert out.reward_score == 0.0
    assert out.extra_fields["reward_extra_info"]["gym_error"] == 0.0


def test_unknown_tool_is_reported_to_the_model_not_sent_to_gym(tokenizer, gym_server):
    server = gym_server()
    llm = ScriptedLLM(tokenizer, [
        '<tool_call>\n{"name": "delete_cart", "arguments": {}}\n</tool_call>',
        "Sorry.",
    ])
    _run(tokenizer, llm, server.url)
    assert [p for p, _, _ in server.log] == ["/seed_session", "/verify"]
    assert "Unknown function 'delete_cart'" in llm.prompts[1]


def test_turn_limit_ends_episode(tokenizer, gym_server):
    server = gym_server()
    call = '<tool_call>\n{"name": "show_cart", "arguments": {}}\n</tool_call>'
    llm = ScriptedLLM(tokenizer, [call, call, call])
    out = _run(tokenizer, llm, server.url, max_assistant_turns=2)
    assert len(llm.prompts) == 2
    assert [p for p, _, _ in server.log].count("/show_cart") == 1
    assert out.reward_score == 0.0


def test_failed_seed_scores_zero_and_counts_as_error(tokenizer, gym_server):
    server = gym_server(seed_status=500)
    llm = ScriptedLLM(tokenizer, ["I cannot help."])
    out = _run(tokenizer, llm, server.url)
    assert out.reward_score == 0.0
    assert out.extra_fields["reward_extra_info"]["gym_error"] == 1.0
    assert [p for p, _, _ in server.log] == ["/seed_session"]


def test_parser_schema_tolerates_untyped_gym_parameters():
    schema = _parser_schema({
        "name": "f",
        "parameters": {"type": "object", "properties": {
            "a": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "b": {"description": "no type"},
            "c": {"type": "integer", "enum": [1, 2]},
        }},
    })
    props = schema.function.parameters.properties
    assert props["a"].type == ["string", "null"]
    assert props["b"].type == "string"
    assert props["c"].enum == [1, 2]
    assert schema.function.description == ""
