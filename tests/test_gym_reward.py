"""Tests for reward_type="gym" (NeMo Gym /verify rewards) on the verl backend.

The /verify client is exercised against a local fake HTTP server; verl itself never runs
(the launch is intercepted at Popen, as in test_lora_grpo_verl_cmd.py).
"""

import asyncio
import http.server
import json
import threading

import pandas as pd
import pytest

from training_hub.algorithms import lora_grpo_verl
from training_hub.algorithms import verl_gym_reward as gym
from training_hub.algorithms.lora_grpo_verl import VeRLLoRAGRPOBackend

GYM_PARAMS = ("reward_type", "gym_url", "gym_timeout", "gym_max_concurrency",
              "gym_protocol", "max_turns", "gym_tool_format", "max_tool_response_length")

XLAM_ROW = {
    "responses_create_params": {
        "input": [
            {"role": "developer", "content": "You can call functions."},
            {"role": "user", "content": [{"type": "input_text", "text": "Find beta giveaways."}]},
        ],
        "tools": [{
            "type": "function",
            "name": "live_giveaways_by_type",
            "description": "Retrieve live giveaways.",
            "parameters": {"type": "object", "properties": {"type": {"type": "string"}}},
            "strict": False,
        }],
    },
    "expected_answers": [{"name": "live_giveaways_by_type", "arguments": {"type": "beta"}}],
}
TEXT_ROW = {
    "responses_create_params": {"input": "What is the capital of France?"},
    "expected_answer": "Paris",
    "verifier_metadata": {"nested": [1, {"a": None}]},
}


# ---------------------------------------------------------------------------
# Response conversion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("text,reasoning,answer", [
    ("<think>r</think>\\boxed{1}", "r", "\\boxed{1}"),
    ("prefilled r</think>\nA", "prefilled r", "A"),       # Qwen3 template opened <think>
    ("A <think>truncated", "truncated", "A"),
    ("no thinking", "", "no thinking"),
])
def test_split_reasoning(text, reasoning, answer):
    assert gym.split_reasoning(text) == (reasoning, answer)


@pytest.mark.parametrize("text,calls,rest", [
    ('<tool_call>{"name": "f", "arguments": {"x": 1}}</tool_call>', [("f", {"x": 1})], ""),
    ('a <tool_call>{"name":"f","arguments":"{\\"x\\": 1}"}</tool_call>'
     '<tool_call>{"name":"g","parameters":{}}</tool_call>', [("f", {"x": 1}), ("g", {})], "a"),
    ("<tool_call>\n<function=f>\n<parameter=x>\n1\n</parameter>\n<parameter=s>\nhi there\n"
     "</parameter>\n</function>\n</tool_call>", [("f", {"x": 1, "s": "hi there"})], ""),
    ('{"name": "f", "arguments": {}}', [("f", {})], ""),
    ('```json\n{"name": "f", "arguments": {}}\n```', [("f", {})], ""),
    ("<tool_call>{not json}</tool_call>", [], "<tool_call>{not json}</tool_call>"),
    ("plain text", [], "plain text"),
])
def test_parse_tool_calls(text, calls, rest):
    assert gym.parse_tool_calls(text) == (calls, rest)


def test_verify_request_text_row_has_reasoning_and_message():
    body = gym.build_verify_request(TEXT_ROW, "<think>hmm</think>Paris")
    assert body["expected_answer"] == "Paris"
    assert body["verifier_metadata"] == TEXT_ROW["verifier_metadata"]
    types = [item["type"] for item in body["response"]["output"]]
    assert types == ["reasoning", "message"]
    assert body["response"]["output"][1]["content"][0]["text"] == "Paris"


def test_verify_request_tool_row_emits_function_calls_only():
    text = '<tool_call>{"name": "live_giveaways_by_type", "arguments": {"type": "beta"}}</tool_call>'
    body = gym.build_verify_request(XLAM_ROW, text)
    (call,) = body["response"]["output"]
    assert call["type"] == "function_call"
    assert call["name"] == "live_giveaways_by_type"
    assert json.loads(call["arguments"]) == {"type": "beta"}
    assert body["response"]["tools"] == XLAM_ROW["responses_create_params"]["tools"]


def test_text_rows_do_not_parse_tool_calls():
    body = gym.build_verify_request(TEXT_ROW, '{"name": "f", "arguments": {}}')
    assert [i["type"] for i in body["response"]["output"]] == ["message"]


# ---------------------------------------------------------------------------
# /verify client against a fake Gym server
# ---------------------------------------------------------------------------


class _FakeGym:
    """Answers POST /verify with a scripted list of (status, body); records the requests."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        fake = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                fake.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                status, body = fake.replies.pop(0) if len(fake.replies) > 1 else fake.replies[0]
                payload = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self):
                payload = json.dumps({"paths": {"/verify": {}}}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


@pytest.fixture
def fake_gym():
    servers = []

    def make(*replies):
        server = _FakeGym(replies)
        servers.append(server)
        return server

    gym._stats.update(calls=0, failures=0)
    yield make
    for server in servers:
        server.close()
    gym._stats.update(calls=0, failures=0)


def _score(url, row=TEXT_ROW, text="Paris", **kwargs):
    kwargs.setdefault("gym_retries", 2)
    return asyncio.run(gym.compute_score(
        "gym", text, "", {"gym_row": json.dumps(row)}, gym_url=url, **kwargs,
    ))


def test_compute_score_returns_gym_reward(fake_gym):
    server = fake_gym((200, {"reward": 0.75}))
    assert _score(server.url) == {"score": 0.75, "gym_error": 0.0}
    (request,) = server.requests
    assert request["expected_answer"] == "Paris"
    assert request["responses_create_params"] == TEXT_ROW["responses_create_params"]


def test_compute_score_retries_5xx_then_succeeds(fake_gym):
    server = fake_gym((503, {"detail": "busy"}), (200, {"reward": 1.0}))
    assert _score(server.url)["score"] == 1.0
    assert len(server.requests) == 2


def test_compute_score_scores_zero_after_repeated_5xx(fake_gym):
    server = fake_gym((500, {"detail": "judge down"}))
    assert _score(server.url, gym_min_calls=100) == {"score": 0.0, "gym_error": 1.0}
    assert len(server.requests) == 2


def test_compute_score_stops_on_4xx(fake_gym):
    server = fake_gym((422, {"detail": "expected_answer missing"}))
    with pytest.raises(gym.GymServerError, match="422"):
        _score(server.url)


def test_compute_score_stops_when_failure_rate_too_high(fake_gym):
    server = fake_gym((500, {}))
    for _ in range(3):
        _score(server.url, gym_retries=1, gym_min_calls=4)
    with pytest.raises(gym.GymServerError, match="4/4"):
        _score(server.url, gym_retries=1, gym_min_calls=4)


def test_compute_score_requires_gym_row():
    with pytest.raises(gym.GymServerError, match="gym_row"):
        asyncio.run(gym.compute_score("gym", "x", "", {}, gym_url="http://127.0.0.1:9"))


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


def test_prepare_gym_data(tmp_path):
    data = _write_jsonl(tmp_path / "gym.jsonl", [TEXT_ROW, XLAM_ROW, TEXT_ROW])
    train, val = lora_grpo_verl._prepare_verl_data(
        data_path=data, output_dir=str(tmp_path / "out"), n_train=2, n_val=1,
        reward_type="gym", system_prompt="Be brief.",
    )
    train_df, val_df = pd.read_parquet(train), pd.read_parquet(val)
    assert len(train_df) == 2 and len(val_df) == 1
    assert set(train_df["data_source"]) == {"gym"}

    text_prompt = list(train_df.iloc[0]["prompt"])
    assert [m["role"] for m in text_prompt] == ["system", "user"]
    assert text_prompt[0]["content"] == "Be brief."
    assert json.loads(train_df.iloc[0]["extra_info"]["gym_row"]) == TEXT_ROW

    tool_prompt = list(train_df.iloc[1]["prompt"])
    assert [m["role"] for m in tool_prompt] == ["system", "user"]   # developer -> system
    assert tool_prompt[0]["content"].startswith("You can call functions.")  # row's own system kept
    assert "live_giveaways_by_type" in tool_prompt[0]["content"]
    assert "<tool_call>" in tool_prompt[0]["content"]
    assert tool_prompt[1]["content"] == "Find beta giveaways."


def test_prepare_gym_data_without_val_reuses_train(tmp_path):
    data = _write_jsonl(tmp_path / "gym.jsonl", [TEXT_ROW] * 3)
    _, val = lora_grpo_verl._prepare_verl_data(
        data_path=data, output_dir=str(tmp_path / "out"), n_train=10, n_val=0, reward_type="gym",
    )
    assert len(pd.read_parquet(val)) == 3


@pytest.mark.parametrize("row,match", [
    ({"expected_answer": "x"}, "responses_create_params.input"),
    ({"responses_create_params": {"input": [
        {"type": "function_call", "name": "f", "arguments": "{}", "call_id": "c"}]}}, "multi-turn"),
    ({"responses_create_params": {"input": [
        {"role": "user", "content": [{"type": "input_image", "image_url": "x"}]}]}}, "input_image"),
])
def test_prepare_gym_data_rejects_unsupported_rows(tmp_path, row, match):
    data = _write_jsonl(tmp_path / "gym.jsonl", [row])
    with pytest.raises(ValueError, match=match):
        lora_grpo_verl._prepare_verl_data(
            data_path=data, output_dir=str(tmp_path / "out"), reward_type="gym",
        )


def test_prepare_gym_data_needs_local_jsonl(tmp_path):
    with pytest.raises(ValueError, match="local Gym JSONL"):
        lora_grpo_verl._prepare_verl_data(
            data_path="org/dataset", output_dir=str(tmp_path), reward_type="gym",
        )


# ---------------------------------------------------------------------------
# verl command
# ---------------------------------------------------------------------------


class _CapturedCmd(Exception):
    def __init__(self, cmd):
        super().__init__("verl launch intercepted")
        self.cmd = cmd


def _verl_cmd(tmp_path, monkeypatch, check_server=True, **params):
    data = _write_jsonl(tmp_path / "gym.jsonl", [TEXT_ROW] * 8)
    if check_server:
        monkeypatch.setattr(lora_grpo_verl, "_check_gym_server", lambda url: None)

    def _intercept(cmd, **_):
        raise _CapturedCmd(cmd)

    monkeypatch.setattr(lora_grpo_verl.subprocess, "Popen", _intercept)
    for var in ("WANDB_PROJECT", "MLFLOW_TRACKING_URI"):
        monkeypatch.delenv(var, raising=False)
    params = {
        "ckpt_output_dir": str(tmp_path / "out"),
        "data_path": data,
        "model_path": "Qwen/Qwen3-4B",
        "prompt_batch_size": 4,
        "group_size": 2,
        **params,
    }
    with pytest.raises(_CapturedCmd) as captured:
        VeRLLoRAGRPOBackend().execute_training(params)
    return captured.value.cmd


@pytest.mark.parametrize("lora_r", [16, 0])   # lora_grpo and grpo (full fine-tuning)
def test_gym_reward_overrides(tmp_path, monkeypatch, lora_r):
    cmd = _verl_cmd(
        tmp_path, monkeypatch, lora_r=lora_r, reward_type="gym",
        gym_url="http://gym-host:8000", gym_timeout=120, gym_max_concurrency=16,
    )
    reward_path = tmp_path / "out" / "verl_gym_reward.py"
    assert reward_path.is_file()
    assert f"reward.custom_reward_function.path={reward_path}" in cmd
    assert "reward.custom_reward_function.name=compute_score" in cmd
    assert "+reward.custom_reward_function.reward_kwargs.gym_url='http://gym-host:8000'" in cmd
    assert "+reward.custom_reward_function.reward_kwargs.gym_timeout=120.0" in cmd
    assert "+reward.custom_reward_function.reward_kwargs.gym_max_concurrency=16" in cmd
    assert not any("strip_thinking" in arg for arg in cmd)
    assert any(arg.startswith("data.train_files=") for arg in cmd)


def test_gym_requires_url(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="gym_url"):
        _verl_cmd(tmp_path, monkeypatch, reward_type="gym")


def test_gym_rejects_reward_fn(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="reward_fn"):
        _verl_cmd(tmp_path, monkeypatch, reward_type="gym", gym_url="http://x", reward_fn="r.py")


def test_gym_server_preflight(tmp_path, monkeypatch, fake_gym):
    server = fake_gym((200, {"reward": 1.0}))
    _verl_cmd(tmp_path, monkeypatch, check_server=False, reward_type="gym", gym_url=server.url)
    with pytest.raises(RuntimeError, match="Cannot reach"):
        _verl_cmd(tmp_path, monkeypatch, check_server=False, reward_type="gym",
                  gym_url="http://127.0.0.1:9")


# ---------------------------------------------------------------------------
# Public API / CLI
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("entry", ["lora_grpo", "grpo"])
def test_entry_points_forward_gym_params(monkeypatch, entry):
    import training_hub.algorithms.lora_grpo as lg

    captured = {}
    monkeypatch.setattr(VeRLLoRAGRPOBackend, "execute_training",
                        lambda self, params: captured.update(params))
    getattr(lg, entry)(
        model_path="m", ckpt_output_dir="o", data_path="d.jsonl",
        reward_type="gym", gym_url="http://g", gym_timeout=5.0, gym_max_concurrency=3,
        gym_protocol="session", max_turns=4, gym_tool_format="qwen3_coder", max_tool_response_length=99,
    )
    assert {k: captured[k] for k in GYM_PARAMS} == {
        "reward_type": "gym", "gym_url": "http://g", "gym_timeout": 5.0, "gym_max_concurrency": 3,
        "gym_protocol": "session", "max_turns": 4, "gym_tool_format": "qwen3_coder",
        "max_tool_response_length": 99,
    }
    assert captured["lora_r"] == (0 if entry == "grpo" else 16)


def test_gym_params_declared_everywhere():
    import inspect

    import training_hub.algorithms.lora_grpo as lg

    optional = lg.LoRAGRPOAlgorithm(backend=None).get_optional_params()
    for name in GYM_PARAMS:
        assert name in optional
        assert name in inspect.signature(lg.lora_grpo).parameters
        assert name in inspect.signature(lg.grpo).parameters
        assert name in inspect.signature(lg.LoRAGRPOAlgorithm.train).parameters


def test_cli_exposes_gym_params_for_both_algorithms():
    from training_hub import cli

    cli._define_params()
    defs = cli._ALGO_PARAM_DEFS
    for algo in ("lora-grpo", "grpo"):
        for name in GYM_PARAMS:
            assert "--" + name.replace("_", "-") in defs[algo]


def test_art_backend_rejects_gym():
    from training_hub.algorithms.lora_grpo import ARTLoRAGRPOBackend

    with pytest.raises(ValueError, match="verl backend"):
        ARTLoRAGRPOBackend().execute_training({"reward_type": "gym", "ckpt_output_dir": "x"})


# ---------------------------------------------------------------------------
# Multi-turn wiring (gym_protocol="session") and agent-loop registration
# ---------------------------------------------------------------------------


def test_prepare_session_data_routes_rows_to_gym_agent(tmp_path):
    data = _write_jsonl(tmp_path / "gym.jsonl", [XLAM_ROW, XLAM_ROW])
    train, _ = lora_grpo_verl._prepare_verl_data(
        data_path=data, output_dir=str(tmp_path / "out"), n_train=1, n_val=1,
        reward_type="gym", gym_protocol="session",
    )
    df = pd.read_parquet(train)
    assert list(df["agent_name"]) == ["gym_agent"]
    prompt = list(df.iloc[0]["prompt"])
    # The agent loop passes tools to the chat template, so they are not pasted into the prompt.
    assert prompt[0]["content"] == "You can call functions."
    assert json.loads(df.iloc[0]["extra_info"]["gym_row"]) == XLAM_ROW


def test_single_turn_data_has_no_agent_name(tmp_path):
    data = _write_jsonl(tmp_path / "gym.jsonl", [TEXT_ROW])
    train, _ = lora_grpo_verl._prepare_verl_data(
        data_path=data, output_dir=str(tmp_path / "out"), reward_type="gym",
    )
    assert "agent_name" not in pd.read_parquet(train).columns


@pytest.mark.parametrize("lora_r", [16, 0])
def test_session_protocol_registers_gym_agent(tmp_path, monkeypatch, lora_r):
    cmd = _verl_cmd(
        tmp_path, monkeypatch, lora_r=lora_r, reward_type="gym", gym_url="http://gym:8000",
        gym_protocol="session", max_turns=5, gym_tool_format="qwen3_coder",
        max_tool_response_length=1000, gym_timeout=60,
    )
    out = tmp_path / "out"
    config_path = out / "verl_agent_loops.yaml"
    assert f"actor_rollout_ref.rollout.agent.agent_loop_config_path={config_path}" in cmd
    (entry,) = json.loads(config_path.read_text())
    assert entry == {
        "name": "gym_agent", "_target_": "verl_gym_agent.GymAgentLoop",
        "gym_url": "http://gym:8000", "gym_timeout": 60,
    }
    for module in ("verl_gym_agent.py", "verl_gym_reward.py"):
        assert (out / module).is_file()
    prefix = "actor_rollout_ref.rollout.multi_turn"
    for override in (f"{prefix}.enable=True", f"{prefix}.format=qwen3_coder",
                     f"{prefix}.max_assistant_turns=5", f"{prefix}.max_tool_response_length=1000",
                     f"{prefix}.max_parallel_calls=8"):
        assert override in cmd
    # compute_score stays configured as a fallback; the agent sets reward_score itself.
    assert "reward.custom_reward_function.name=compute_score" in cmd


def test_session_protocol_defaults(tmp_path, monkeypatch):
    cmd = _verl_cmd(tmp_path, monkeypatch, reward_type="gym", gym_url="http://g", gym_protocol="session")
    prefix = "actor_rollout_ref.rollout.multi_turn"
    assert f"{prefix}.format=hermes" in cmd
    assert f"{prefix}.max_assistant_turns=8" in cmd
    assert f"{prefix}.max_tool_response_length=4096" in cmd


def test_single_turn_gym_has_no_agent_loop(tmp_path, monkeypatch):
    cmd = _verl_cmd(tmp_path, monkeypatch, reward_type="gym", gym_url="http://g")
    assert not any("agent_loop_config_path" in arg or "multi_turn" in arg for arg in cmd)


def test_rejects_unknown_gym_protocol(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="gym_protocol"):
        _verl_cmd(tmp_path, monkeypatch, reward_type="gym", gym_url="http://g", gym_protocol="gymnasium_v2")


def test_tool_agent_registered_by_config_not_by_patching_verl(tmp_path, monkeypatch):
    import verl.experimental.agent_loop as agent_loop_pkg

    init_path = agent_loop_pkg.__file__
    before = open(init_path).read()
    config_path = lora_grpo_verl._write_agent_loop(str(tmp_path))
    assert open(init_path).read() == before
    assert json.loads(open(config_path).read()) == [
        {"name": "single_turn_tool_agent", "_target_": "verl_tool_agent.SingleTurnToolAgentLoop"},
    ]
    assert (tmp_path / "verl_tool_agent.py").is_file()
