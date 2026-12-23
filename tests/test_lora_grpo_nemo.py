"""Tests for the NeMo RL + NeMo Gym backend (config, data, command, metrics; NeMo RL never runs)."""

import json
import subprocess
from pathlib import Path

import pytest
import yaml

from training_hub.algorithms import lora_grpo_nemo
from training_hub.algorithms.lora_grpo import grpo, lora_grpo
from training_hub.algorithms.lora_grpo_nemo import (
    GYM_TRAINING_MODEL_CONFIG,
    NEMO_RL_BASE_CONFIG,
    NEMO_RL_ENTRYPOINT,
    NEMO_RL_GYM_DIR,
    NeMoRLGymGRPOBackend,
)

WORKPLACE = "resources_servers/workplace_assistant/configs/workplace_assistant.yaml"

# Trimmed from Gym 0.7.0's workplace_assistant.yaml: the parts the backend reads
WORKPLACE_YAML = """\
workplace_assistant_simple_agent:
  responses_api_agents:
    simple_agent:
      entrypoint: app.py
      datasets:
        - name: train
          type: train
          jsonl_fpath: resources_servers/workplace_assistant/data/train.jsonl
          huggingface_identifier:
            repo_id: nvidia/Nemotron-RL-agent-workplace_assistant
            artifact_fpath: train.jsonl
        - name: validation
          type: validation
          jsonl_fpath: resources_servers/workplace_assistant/data/validation.jsonl
          huggingface_identifier:
            repo_id: nvidia/Nemotron-RL-agent-workplace_assistant
            artifact_fpath: validation.jsonl
        - name: example
          type: example
          jsonl_fpath: resources_servers/workplace_assistant/data/example.jsonl
"""

PRIVATE_YAML = """\
private_agent:
  responses_api_agents:
    simple_agent:
      datasets:
        - name: train
          type: train
          jsonl_fpath: resources_servers/private_env/data/train.jsonl
"""

# Trimmed from Gym 0.7.0's judge environments: the parts the judge wiring reads.
# math_with_judge: the policy judges itself (and only when should_use_judge is on)
MATH_JUDGE_YAML = """\
math_with_judge:
  resources_servers:
    math_with_judge:
      entrypoint: app.py
      judge_model_server:
        type: responses_api_models
        name: policy_model
      should_use_judge: false
"""

# simpleqa: the judge (genrm_model) is defined by none of the env's configs
SIMPLEQA_YAML = """\
simpleqa:
  resources_servers:
    simpleqa:
      entrypoint: app.py
      judge_model_server:
        type: responses_api_models
        name: genrm_model
simpleqa_simple_agent:
  responses_api_agents:
    simple_agent:
      model_server:
        type: responses_api_models
        name: policy_model
"""

# frontierscience_judge: the env defines its own judge server
OWN_JUDGE_YAML = """\
own_judge:
  resources_servers:
    own_judge:
      judge_model_server:
        type: responses_api_models
        name: judge_model
judge_model:
  responses_api_models:
    openai_model:
      openai_base_url: https://integrate.api.nvidia.com/v1
"""

STEP_LOG = """\
========================= Step 1/4 =========================
▶ Generating responses for batch of size 8...

📊 Training Results:
  • Loss: 0.0123
  • Generation KL Error: 0.0010
  • Avg Reward: 0.2500
  • Mean Generation Length: 311.5000

⏱️  Timing:
  • Total step time: 21.37s
  • generation: 12.00s (56.2%)
========================= Step 2/4 =========================
📊 Training Results:
  • Loss: -0.0040
  • Avg Reward: 0.3750
  • Mean Generation Length: 290.0000
  • Total step time: 19.80s
"""


def _make_nemo_rl_root(root: Path, gym_version=(0, 7, 0)) -> Path:
    """A directory shaped like a NeMo RL checkout, as far as the backend looks."""
    (root / NEMO_RL_ENTRYPOINT).parent.mkdir(parents=True)
    (root / NEMO_RL_ENTRYPOINT).write_text("")
    (root / NEMO_RL_BASE_CONFIG).parent.mkdir(parents=True)
    (root / NEMO_RL_BASE_CONFIG).write_text("grpo: {}\n")
    gym = root / NEMO_RL_GYM_DIR
    info = gym / "nemo_gym" / "package_info.py"
    info.parent.mkdir(parents=True)
    major, minor, patch = gym_version
    info.write_text(f'MAJOR = {major}\nMINOR = {minor}\nPATCH = {patch}\nPRE_RELEASE = ""\n')
    for env, text in (("workplace_assistant", WORKPLACE_YAML), ("private_env", PRIVATE_YAML),
                      ("math_with_judge", MATH_JUDGE_YAML), ("simpleqa", SIMPLEQA_YAML),
                      ("own_judge", OWN_JUDGE_YAML)):
        config = gym / "resources_servers" / env / "configs" / f"{env}.yaml"
        config.parent.mkdir(parents=True)
        config.write_text(text)
        _make_server_dir(gym / "resources_servers" / env)
    _make_server_dir(gym / "responses_api_agents" / "simple_agent")
    return root


def _make_server_dir(path: Path) -> Path:
    """A server dir as Gym finds it: an entrypoint and a venv recipe."""
    path.mkdir(parents=True, exist_ok=True)
    (path / "app.py").write_text("")
    (path / "requirements.txt").write_text("")
    return path


# A user's own environment outside the Gym checkout: tools + verifier in app.py
CUSTOM_YAML = """\
my_tools:
  resources_servers:
    my_tools:
      entrypoint: app.py
      domain: agent
my_tools_simple_agent:
  responses_api_agents:
    simple_agent:
      entrypoint: app.py
      max_steps: 6
      resources_server:
        type: resources_servers
        name: my_tools
      model_server:
        type: responses_api_models
        name: policy_model
      datasets:
        - name: train
          type: train
          jsonl_fpath: resources_servers/my_tools/data/train.jsonl
"""


def _make_custom_env(root: Path) -> Path:
    server = _make_server_dir(root / "resources_servers" / "my_tools")
    config = server / "configs" / "my_tools.yaml"
    config.parent.mkdir()
    config.write_text(CUSTOM_YAML)
    return config


def _write_raw_rows(path: Path, n_rows: int) -> Path:
    """Gym rows as a user writes them: request + verifier fields, no agent route."""
    row = {"responses_create_params": {"input": [{"role": "user", "content": "2+3?"}],
                                       "tools": [{"type": "function", "name": "add"}]},
           "expected": "5"}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for _ in range(n_rows)))
    return path


def _write_gym_jsonl(path: Path, n_rows: int) -> Path:
    row = {
        "id": 0,
        "responses_create_params": {"input": [{"role": "user", "content": "hi"}]},
        "environment_name": "workplace_assistant_environment_server",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for _ in range(n_rows)))
    return path


class _FakeProc:
    def __init__(self, stdout: str, returncode: int = 0):
        self.stdout = iter(stdout.splitlines(keepends=True))
        self.returncode = returncode

    def wait(self, timeout=None):
        return self.returncode


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """A fake NeMo RL root, Gym data and a Popen stub that records the launch."""
    root = _make_nemo_rl_root(tmp_path / "RL")
    data_dir = tmp_path / "data"
    _write_gym_jsonl(data_dir / "train.jsonl", 32)
    _write_gym_jsonl(data_dir / "validation.jsonl", 8)
    for var in ("WANDB_PROJECT", "MLFLOW_TRACKING_URI", "MLFLOW_EXPERIMENT_NAME", "MLFLOW_RUN_NAME"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NEMO_RL_ROOT", str(root))
    monkeypatch.setenv("NEMO_RL_PYTHON", "/fake/nemo_rl/bin/python")

    launches = []

    def fake_popen(cmd, **kwargs):
        launches.append({"cmd": cmd, **kwargs})
        return _FakeProc(STEP_LOG)

    monkeypatch.setattr(lora_grpo_nemo.subprocess, "Popen", fake_popen)
    return {"root": root, "gym": root / NEMO_RL_GYM_DIR, "data_dir": data_dir,
            "out": tmp_path / "out", "launches": launches}


def _params(setup, **overrides):
    return {
        "model_path": "Qwen/Qwen3-1.7B",
        "ckpt_output_dir": str(setup["out"]),
        "gym_env": "workplace_assistant",
        "data_path": str(setup["data_dir"]),
        "prompt_batch_size": 4,
        "group_size": 2,
        "num_iterations": 2,
        **overrides,
    }


def _config(setup) -> dict:
    return yaml.safe_load((setup["out"] / "nemo_rl_config.yaml").read_text())


def _run(setup, **overrides) -> dict:
    NeMoRLGymGRPOBackend().execute_training(_params(setup, **overrides))
    return _config(setup)


def _vllm_model(config) -> dict:
    return config["env"]["nemo_gym"]["policy_model"]["responses_api_models"]["vllm_model"]


def _chat_kwargs(config) -> dict:
    return config["policy"]["generation"]["vllm_cfg"]["http_server_serving_chat_kwargs"]


# --- config mapping ---------------------------------------------------------

def test_config_maps_training_hub_params(setup):
    config = _run(setup, lora_r=32, lora_alpha=64, n_gpus=2, learning_rate=3e-6, max_tokens=1024,
                  max_prompt_length=4096, tensor_parallel_size=2, micro_batch_size=2,
                  max_grad_norm=0.5, gpu_memory_utilization=0.4)

    assert config["defaults"] == str(setup["root"] / NEMO_RL_BASE_CONFIG)
    assert config["grpo"]["num_prompts_per_step"] == 4
    assert config["grpo"]["num_generations_per_prompt"] == 2
    assert config["grpo"]["max_num_epochs"] == 2
    assert config["grpo"]["max_num_steps"] == 16  # 32 rows / 4 per step * 2 epochs
    assert config["grpo"]["max_val_samples"] is None
    policy = config["policy"]
    assert policy["model_name"] == "Qwen/Qwen3-1.7B"
    assert policy["train_global_batch_size"] == 8
    assert policy["train_micro_batch_size"] == 2
    assert policy["max_grad_norm"] == 0.5
    assert policy["max_total_sequence_length"] == 4096 + 1024
    assert policy["generation"]["max_new_tokens"] == 1024
    assert policy["generation"]["vllm_cfg"]["tensor_parallel_size"] == 2
    assert policy["generation"]["vllm_cfg"]["gpu_memory_utilization"] == 0.4
    assert policy["optimizer"]["kwargs"]["lr"] == 3e-6
    assert config["cluster"] == {"gpus_per_node": 2, "num_nodes": 1}


def test_max_steps_overrides_epochs(setup):
    assert _run(setup, max_steps=3)["grpo"]["max_num_steps"] == 3


def test_lora_targets_all_linear_except_lm_head_by_default(setup):
    lora = _run(setup, lora_r=8)["policy"]["automodel_cfg"]["lora_cfg"]
    assert lora == {"enabled": True, "dim": 8, "alpha": 8, "match_all_linear": False,
                    "target_modules": [], "exclude_modules": ["lm_head", "*.lm_head"]}

    lora = _run(setup, lora_r=8, target_modules=["q_proj", "v_proj"])["policy"]["automodel_cfg"]["lora_cfg"]
    assert lora["target_modules"] == ["q_proj", "v_proj"]
    assert lora["exclude_modules"] == []
    assert lora["match_all_linear"] is False


def test_checkpointing(setup):
    lora = _run(setup, lora_r=8, saves_per_epoch=4)
    assert lora["checkpointing"]["save_period"] == 2  # 8 steps per epoch / 4
    assert lora["checkpointing"]["keep_top_k"] == 3
    assert lora["policy"]["automodel_cfg"]["checkpoint"]["save_consolidated"] == "false"

    full = _run(setup, lora_r=0)
    assert full["policy"]["automodel_cfg"]["lora_cfg"] == {"enabled": False}
    # Full fine-tuning writes an HF-loadable model at the end
    assert full["policy"]["automodel_cfg"]["checkpoint"]["save_consolidated"] == "final"


def test_dr_grpo_skips_reference_model(setup):
    dr = _run(setup, use_dr_grpo=True)
    assert dr["loss_fn"]["reference_policy_kl_penalty"] == 0
    assert dr["grpo"]["skip_reference_policy_logprobs_calculation"] is True
    assert dr["grpo"]["normalize_rewards"] is False

    std = _run(setup, use_dr_grpo=False)
    assert std["loss_fn"]["reference_policy_kl_penalty"] == 0.01
    assert std["grpo"]["skip_reference_policy_logprobs_calculation"] is False


def test_mlflow_only_logging(setup):
    config = _run(setup, mlflow_tracking_uri="http://mlflow:5000", mlflow_experiment_name="exp",
                  wandb_project="ignored")
    assert config["logger"]["mlflow_enabled"] is True
    assert config["logger"]["mlflow"]["experiment_name"] == "exp"
    assert config["logger"]["wandb_enabled"] is False
    assert setup["launches"][-1]["env"]["MLFLOW_TRACKING_URI"] == "http://mlflow:5000"

    assert _run(setup)["logger"]["mlflow_enabled"] is False


# --- Gym environment and data -----------------------------------------------

def test_gym_env_and_data_sections(setup):
    config = _run(setup)

    assert config["env"]["nemo_gym"]["config_paths"] == [GYM_TRAINING_MODEL_CONFIG, WORKPLACE]
    assert config["env"]["_override_"] is True
    assert config["env"]["should_use_nemo_gym"] is True
    # Gym talks to vLLM's chat endpoint, which asserts a tokenizer
    assert config["policy"]["generation"]["vllm_cfg"]["skip_tokenizer_init"] is False
    assert config["data"]["_override_"] is True
    assert config["data"]["train"]["data_path"] == str(setup["data_dir"] / "train.jsonl")
    assert config["data"]["validation"]["data_path"] == str(setup["data_dir"] / "validation.jsonl")
    assert config["data"]["default"]["dataset_name"] == "NemoGymDataset"
    assert config["checkpointing"]["metric_name"] == "val:accuracy"
    assert config["grpo"]["val_period"] == 10


def test_gym_env_as_config_path(setup):
    config = _run(setup, gym_env=WORKPLACE)
    assert config["env"]["nemo_gym"]["config_paths"][1] == WORKPLACE


def test_no_validation_disables_val(setup):
    config = _run(setup, data_path=str(setup["data_dir"] / "train.jsonl"))

    assert config["data"]["validation"] is None
    assert config["grpo"]["val_period"] == 0
    assert config["grpo"]["val_at_end"] is False
    assert config["checkpointing"]["metric_name"] is None


def test_env_data_prepared_with_gym_collate(setup, monkeypatch):
    downloads, collates = [], []

    def fake_download(repo_id, filename, dest):
        downloads.append((repo_id, filename, dest))
        _write_gym_jsonl(dest, 1)

    def fake_run(cmd, **kwargs):
        collates.append({"cmd": cmd, **kwargs})
        out = Path(cmd[cmd.index("--output-dir") + 1])
        _write_gym_jsonl(out / "train.jsonl", 32)
        _write_gym_jsonl(out / "validation.jsonl", 8)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(lora_grpo_nemo, "_download_hf_artifact", fake_download)
    monkeypatch.setattr(lora_grpo_nemo.subprocess, "run", fake_run)
    # validation.jsonl is already in the Gym checkout; only train.jsonl is fetched
    _write_gym_jsonl(setup["gym"] / "resources_servers/workplace_assistant/data/validation.jsonl", 1)

    params = _params(setup)
    del params["data_path"]
    NeMoRLGymGRPOBackend().execute_training(params)
    config = _config(setup)

    assert downloads == [("nvidia/Nemotron-RL-agent-workplace_assistant", "train.jsonl",
                          setup["gym"] / "resources_servers/workplace_assistant/data/train.jsonl")]
    gym_data = setup["out"] / "gym_data"
    assert collates[0]["cmd"] == [
        "/fake/nemo_rl/bin/gym", "dataset", "collate",
        "--config", str(setup["gym"] / WORKPLACE),
        "--output-dir", str(gym_data), "--mode", "train_preparation",
    ]
    assert collates[0]["cwd"] == setup["gym"]
    assert config["data"]["train"]["data_path"] == str(gym_data / "train.jsonl")
    assert config["data"]["validation"]["data_path"] == str(gym_data / "validation.jsonl")

    # Cached for the next run with the same environment
    NeMoRLGymGRPOBackend().execute_training(params)
    assert len(collates) == 1


def test_env_without_public_data_needs_data_path(setup):
    params = _params(setup, gym_env="private_env")
    del params["data_path"]
    with pytest.raises(ValueError, match="no public source; pass data_path"):
        NeMoRLGymGRPOBackend().execute_training(params)


# --- parsers and thinking ---------------------------------------------------

def test_qwen3_defaults_thinking_on(setup):
    config = _run(setup)
    assert _chat_kwargs(config) == {"enable_auto_tools": True, "tool_parser": "hermes",
                                    "reasoning_parser": "qwen3"}
    assert _vllm_model(config) == {"uses_reasoning_parser": True,
                                   "extra_body": {"chat_template_kwargs": {"enable_thinking": True}}}


def test_thinking_off_drops_reasoning_parser(setup):
    config = _run(setup, enable_thinking=False)
    assert "reasoning_parser" not in _chat_kwargs(config)
    assert _vllm_model(config)["uses_reasoning_parser"] is False
    assert _vllm_model(config)["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False


@pytest.mark.parametrize("model, tool_parser, reasoning_parser", [
    ("Qwen/Qwen3-Coder-30B-A3B-Instruct", "qwen3_coder", None),
    ("Qwen/Qwen3.5-9B", "qwen3_coder", "qwen3"),
    ("Qwen/Qwen2.5-7B-Instruct", "hermes", None),
    ("meta-llama/Llama-3.1-8B-Instruct", "llama3_json", None),
    ("openai/gpt-oss-20b", "openai", "openai_gptoss"),
    ("someorg/unknown-model", "hermes", None),
])
def test_parsers_follow_model_family(setup, model, tool_parser, reasoning_parser):
    kwargs = _chat_kwargs(_run(setup, model_path=model))
    assert kwargs["tool_parser"] == tool_parser
    assert kwargs.get("reasoning_parser") == reasoning_parser


def test_parsers_from_local_checkpoint_model_type(setup, tmp_path):
    ckpt = tmp_path / "my_ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    kwargs = _chat_kwargs(_run(setup, model_path=str(ckpt)))
    assert (kwargs["tool_parser"], kwargs["reasoning_parser"]) == ("hermes", "qwen3")


def test_explicit_parsers_win(setup):
    config = _run(setup, tool_parser="qwen3_xml", reasoning_parser="deepseek_r1")
    assert _chat_kwargs(config)["tool_parser"] == "qwen3_xml"
    assert _chat_kwargs(config)["reasoning_parser"] == "deepseek_r1"

    off = _run(setup, reasoning_parser="")
    assert "reasoning_parser" not in _chat_kwargs(off)
    assert _vllm_model(off)["uses_reasoning_parser"] is False


# --- launch and output ------------------------------------------------------

def test_command_runs_nemo_rl_entrypoint_in_checkout(setup, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/somewhere")
    _run(setup)
    launch = setup["launches"][-1]

    assert launch["cmd"] == ["/fake/nemo_rl/bin/python", str(setup["root"] / NEMO_RL_ENTRYPOINT),
                             "--config", str(setup["out"] / "nemo_rl_config.yaml")]
    assert launch["cwd"] == str(setup["root"])
    assert "PYTHONPATH" not in launch["env"]


def test_uv_run_is_the_default_launcher(setup, monkeypatch):
    monkeypatch.delenv("NEMO_RL_PYTHON")
    monkeypatch.setattr(lora_grpo_nemo.shutil, "which", lambda name: "/usr/bin/uv")
    _run(setup)
    assert setup["launches"][-1]["cmd"][:3] == ["/usr/bin/uv", "run", "python"]


def test_metrics_parsed_from_nemo_rl_output(setup):
    result = NeMoRLGymGRPOBackend().execute_training(_params(setup))

    entries = [json.loads(line) for line in (setup["out"] / "training_metrics.jsonl").read_text().splitlines()]
    assert [e["step"] for e in entries] == [1, 2]
    assert entries[0] == {
        "step": 1, "max_steps": 16, "loss": 0.0123, "mean_reward": 0.25,
        "response_length_mean": 311.5, "wall_time_s": 21.37,
    }
    assert entries[1]["loss"] == -0.004
    assert result["reward_history"] == [0.25, 0.375]
    assert result["backend"] == "nemo-rl"
    assert result["gym_env"] == "workplace_assistant"


def test_lora_adapters_found_in_checkpoints(setup):
    weights = setup["out"] / "checkpoints" / "step_8" / "policy" / "weights"
    weights.mkdir(parents=True)
    (weights / "adapter_config.json").write_text("{}")
    (setup["out"] / "checkpoints" / "tmp_step_9").mkdir()  # unfinished save, ignored

    result = NeMoRLGymGRPOBackend().execute_training(_params(setup))

    assert result["step_checkpoints"] == [str(setup["out"] / "checkpoints" / "step_8")]
    assert result["adapter_checkpoints"] == [str(weights)]


def test_failed_run_raises(setup, monkeypatch):
    monkeypatch.setattr(lora_grpo_nemo.subprocess, "Popen", lambda cmd, **kw: _FakeProc("boom\n", 1))
    with pytest.raises(RuntimeError, match="exit code 1"):
        NeMoRLGymGRPOBackend().execute_training(_params(setup))


def test_wrong_gym_version_rejected(setup, tmp_path, monkeypatch):
    monkeypatch.setenv("NEMO_RL_ROOT", str(_make_nemo_rl_root(tmp_path / "RL_main", gym_version=(0, 8, 0))))
    with pytest.raises(RuntimeError, match="Gym 0.8.0"):
        NeMoRLGymGRPOBackend().execute_training(_params(setup))
    assert not setup["launches"]


@pytest.mark.parametrize("params, error", [
    ({"gym_env": None}, "gym_env is required"),
    ({"gym_env": "no_such_env"}, "Unknown Gym environment"),
    ({"gym_env": "configs/missing.yaml"}, "not found"),
    ({"reward_fn": print}, "reward_fn is not supported"),
    ({"prompt_batch_size": 64}, "larger than the training set"),
    ({"prompt_batch_size": 3, "group_size": 3, "n_gpus": 2}, "divisible by the number of GPUs"),
])
def test_invalid_params_rejected(setup, params, error):
    with pytest.raises((ValueError, RuntimeError, FileNotFoundError), match=error):
        NeMoRLGymGRPOBackend().execute_training(_params(setup, **params))
    assert not setup["launches"]


def test_missing_nemo_rl_root_rejected(setup, monkeypatch):
    monkeypatch.delenv("NEMO_RL_ROOT")
    with pytest.raises(ValueError, match="NEMO_RL_ROOT"):
        NeMoRLGymGRPOBackend().execute_training(_params(setup))


def test_non_gym_data_rejected(setup, tmp_path):
    plain = tmp_path / "plain.jsonl"
    plain.write_text(json.dumps({"question": "q", "ground_truth": "a"}) + "\n")
    with pytest.raises(ValueError, match="not Gym data"):
        NeMoRLGymGRPOBackend().execute_training(_params(setup, data_path=str(plain)))


# --- judge model -------------------------------------------------------------

JUDGE = {"judge_base_url": "http://judge-host:8000/v1", "judge_model_name": "Qwen/Qwen3-8B"}


def _judge_server(config) -> dict:
    return config["env"]["nemo_gym"]["training_hub_judge"]["responses_api_models"]["vllm_model"]


def test_env_without_judge_gets_no_judge_server(setup):
    nemo_gym = _run(setup)["env"]["nemo_gym"]
    assert "training_hub_judge" not in nemo_gym
    assert set(nemo_gym) == {"port_range_low", "port_range_high", "config_paths", "policy_model"}


def test_judge_endpoint_replaces_env_judge(setup):
    config = _run(setup, gym_env="simpleqa", **JUDGE)
    nemo_gym = config["env"]["nemo_gym"]
    assert nemo_gym["simpleqa"] == {"resources_servers": {"simpleqa": {
        "judge_model_server": {"type": "responses_api_models", "name": "training_hub_judge"}}}}
    assert _judge_server(config) == {
        "entrypoint": "app.py",
        "base_url": "http://judge-host:8000/v1",
        "api_key": "${oc.env:TRAINING_HUB_JUDGE_API_KEY,EMPTY}",
        "model": "Qwen/Qwen3-8B",
        "return_token_id_information": False,
        "uses_reasoning_parser": True,
    }
    # The agent's own model_server (the policy) is not a judge reference
    assert "simpleqa_simple_agent" not in nemo_gym


def test_judge_api_key_passed_by_env_not_written(setup):
    _run(setup, gym_env="simpleqa", judge_api_key="sk-secret", **JUDGE)
    assert "sk-secret" not in (setup["out"] / "nemo_rl_config.yaml").read_text()
    assert setup["launches"][-1]["env"]["TRAINING_HUB_JUDGE_API_KEY"] == "sk-secret"


def test_judge_endpoint_replaces_self_judging_policy(setup):
    overrides = {"math_with_judge": {"resources_servers": {"math_with_judge": {"should_use_judge": True}}}}
    config = _run(setup, gym_env="math_with_judge", gym_overrides=overrides, **JUDGE)
    fields = config["env"]["nemo_gym"]["math_with_judge"]["resources_servers"]["math_with_judge"]
    assert fields == {"judge_model_server": {"type": "responses_api_models", "name": "training_hub_judge"},
                      "should_use_judge": True}
    assert _judge_server(config)["model"] == "Qwen/Qwen3-8B"


def test_self_judging_env_needs_no_judge(setup):
    config = _run(setup, gym_env="math_with_judge")
    assert "training_hub_judge" not in config["env"]["nemo_gym"]


def test_env_defining_its_own_judge_needs_no_params(setup):
    config = _run(setup, gym_env="own_judge")
    assert "training_hub_judge" not in config["env"]["nemo_gym"]


def test_missing_judge_fails_before_launch(setup):
    with pytest.raises(ValueError, match=r"needs a judge model \(genrm_model\)"):
        _run(setup, gym_env="simpleqa")
    assert setup["launches"] == []


@pytest.mark.parametrize("params, error", [
    ({"gym_env": "simpleqa", "judge_base_url": "http://judge:8000/v1"}, "needs judge_model_name"),
    ({"gym_env": "simpleqa", "judge_model_name": "Qwen/Qwen3-8B"}, "needs judge_base_url"),
    (dict(JUDGE), "has no judge model reference"),  # workplace_assistant has no judge
    ({"gym_overrides": ["not", "a", "dict"]}, "gym_overrides must be a dict"),
])
def test_invalid_judge_params_rejected(setup, params, error):
    with pytest.raises(ValueError, match=error):
        _run(setup, **params)
    assert setup["launches"] == []


def test_gym_overrides_merged_into_gym_config(setup):
    overrides = {"workplace_assistant_simple_agent": {"responses_api_agents": {"simple_agent": {"max_steps": 10}}},
                 "policy_model": {"responses_api_models": {"vllm_model": {"extra_body": {"top_p": 0.9}}}}}
    nemo_gym = _run(setup, gym_overrides=overrides)["env"]["nemo_gym"]
    assert nemo_gym["workplace_assistant_simple_agent"] == overrides["workplace_assistant_simple_agent"]
    # Deep merge: the backend's own policy_model fields stay
    vllm_model = nemo_gym["policy_model"]["responses_api_models"]["vllm_model"]
    assert vllm_model["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}, "top_p": 0.9}
    assert "uses_reasoning_parser" in vllm_model


# --- public API -------------------------------------------------------------

def test_lora_grpo_and_grpo_route_to_nemo_rl(setup):
    common = {"data_path": str(setup["data_dir"]), "prompt_batch_size": 4, "group_size": 2,
              "num_iterations": 2}

    lora_grpo("Qwen/Qwen3-1.7B", str(setup["out"]), backend="nemo-rl", gym_env="workplace_assistant",
              lora_r=8, enable_thinking=False, tool_parser="qwen3_xml", max_steps=5,
              micro_batch_size=2, saves_per_epoch=2, **common)
    config = _config(setup)
    assert config["policy"]["automodel_cfg"]["lora_cfg"]["dim"] == 8
    assert config["policy"]["max_grad_norm"] == 0.1  # lora_grpo's default
    assert config["policy"]["generation"]["temperature"] == 0.7
    assert _chat_kwargs(config) == {"enable_auto_tools": True, "tool_parser": "qwen3_xml"}
    assert config["grpo"]["max_num_steps"] == 5
    assert config["policy"]["train_micro_batch_size"] == 2
    assert config["checkpointing"]["save_period"] == 4

    grpo("Qwen/Qwen3-1.7B", str(setup["out"]), backend="nemo-rl", gym_env="workplace_assistant",
         max_grad_norm=0.3, val_data_path=str(setup["data_dir"] / "validation.jsonl"), **common)
    config = _config(setup)
    assert config["policy"]["automodel_cfg"]["lora_cfg"] == {"enabled": False}
    assert config["policy"]["max_grad_norm"] == 0.3
    assert _vllm_model(config)["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True

    overrides = {"math_with_judge": {"resources_servers": {"math_with_judge": {"should_use_judge": True}}}}
    for fn in (lora_grpo, grpo):
        fn("Qwen/Qwen3-1.7B", str(setup["out"]), backend="nemo-rl", gym_env="math_with_judge",
           judge_api_key="sk-x", gym_overrides=overrides, **JUDGE, **common)
        config = _config(setup)
        assert _judge_server(config)["base_url"] == JUDGE["judge_base_url"]
        assert config["env"]["nemo_gym"]["math_with_judge"]["resources_servers"]["math_with_judge"][
            "should_use_judge"] is True
        assert setup["launches"][-1]["env"]["TRAINING_HUB_JUDGE_API_KEY"] == "sk-x"

    with pytest.raises(ValueError, match="'verl' and 'nemo-rl'"):
        grpo("Qwen/Qwen3-1.7B", str(setup["out"]), backend="art", **common)
    with pytest.raises(ValueError, match="target_modules"):
        grpo("Qwen/Qwen3-1.7B", str(setup["out"]), backend="nemo-rl", target_modules=["q_proj"], **common)


# --- custom environments (outside the Gym checkout) ---------------------------

def test_custom_env_config_adds_its_root(setup, tmp_path):
    config_file = _make_custom_env(tmp_path / "my_gym")
    data = _write_raw_rows(tmp_path / "rows" / "train.jsonl", 16)
    config = _run(setup, gym_env=str(config_file), data_path=str(data))

    # Absolute config path for Gym, and the env's root for its server lookup
    assert config["env"]["nemo_gym"]["config_paths"][1] == str(config_file.resolve())
    env = setup["launches"][0]["env"]
    assert env["NEMO_GYM_EXTRA_ROOTS"].split(":")[0] == str((tmp_path / "my_gym").resolve())


def test_custom_env_by_directory(setup, tmp_path):
    config_file = _make_custom_env(tmp_path / "my_gym")
    data = _write_raw_rows(tmp_path / "rows" / "train.jsonl", 16)
    config = _run(setup, gym_env=str(tmp_path / "my_gym/resources_servers/my_tools"), data_path=str(data))
    assert config["env"]["nemo_gym"]["config_paths"][1] == str(config_file.resolve())
    assert setup["launches"][0]["env"]["NEMO_GYM_EXTRA_ROOTS"].split(":")[0] == str((tmp_path / "my_gym").resolve())


def test_custom_env_dir_without_config_rejected(setup, tmp_path):
    env_dir = _make_server_dir(tmp_path / "my_gym/resources_servers/no_config")
    with pytest.raises(FileNotFoundError, match="no_config.yaml not found"):
        NeMoRLGymGRPOBackend().execute_training(_params(setup, gym_env=str(env_dir)))


def test_unknown_env_name_rejected(setup):
    with pytest.raises(ValueError, match="Unknown Gym environment 'nope'"):
        NeMoRLGymGRPOBackend().execute_training(_params(setup, gym_env="nope"))


def test_inherited_extra_roots_kept(setup, tmp_path, monkeypatch):
    monkeypatch.setenv("NEMO_GYM_EXTRA_ROOTS", "/other/root")
    config_file = _make_custom_env(tmp_path / "my_gym")
    _run(setup, gym_env=str(config_file),
         data_path=str(_write_raw_rows(tmp_path / "rows" / "train.jsonl", 16)))
    assert setup["launches"][0]["env"]["NEMO_GYM_EXTRA_ROOTS"] == f"{(tmp_path / 'my_gym').resolve()}:/other/root"


def test_builtin_env_sets_no_extra_roots(setup, monkeypatch):
    monkeypatch.delenv("NEMO_GYM_EXTRA_ROOTS", raising=False)
    _run(setup)
    assert "NEMO_GYM_EXTRA_ROOTS" not in setup["launches"][0]["env"]


def test_unrouted_rows_routed_to_env_agent(setup, tmp_path):
    config_file = _make_custom_env(tmp_path / "my_gym")
    raw = _write_raw_rows(tmp_path / "rows" / "train.jsonl", 16)
    config = _run(setup, gym_env=str(config_file), data_path=str(raw))

    routed = Path(config["data"]["train"]["data_path"])
    assert routed == setup["out"] / "gym_data" / "train.routed.jsonl"
    rows = [json.loads(line) for line in routed.read_text().splitlines()]
    assert len(rows) == 16
    assert all(r["task_source"] == "my_tools_simple_agent" and r["expected"] == "5" for r in rows)
    # The user's file is left alone
    assert "task_source" not in raw.read_text()


def test_routed_rows_used_as_is(setup):
    config = _run(setup)
    assert config["data"]["train"]["data_path"] == str(setup["data_dir"] / "train.jsonl")


def test_unrouted_rows_need_a_single_agent(setup, tmp_path):
    config_file = _make_custom_env(tmp_path / "my_gym")
    config_file.write_text(CUSTOM_YAML + CUSTOM_YAML.replace("my_tools_simple_agent", "second_agent")
                           .replace("my_tools:\n  resources_servers", "other:\n  resources_servers"))
    raw = _write_raw_rows(tmp_path / "rows" / "train.jsonl", 16)
    with pytest.raises(ValueError, match="defines 2 agents"):
        NeMoRLGymGRPOBackend().execute_training(_params(setup, gym_env=str(config_file), data_path=str(raw)))


def test_missing_server_dir_fails_before_launch(setup, tmp_path):
    config_file = _make_custom_env(tmp_path / "my_gym")
    (config_file.parents[1] / "requirements.txt").unlink()
    with pytest.raises(FileNotFoundError, match="resources_servers/my_tools"):
        NeMoRLGymGRPOBackend().execute_training(_params(
            setup, gym_env=str(config_file),
            data_path=str(_write_raw_rows(tmp_path / "rows" / "train.jsonl", 16))))
    assert setup["launches"] == []


def test_missing_entrypoint_fails_before_launch(setup, tmp_path):
    config_file = _make_custom_env(tmp_path / "my_gym")
    (config_file.parents[1] / "app.py").unlink()
    with pytest.raises(FileNotFoundError, match="app.py does not exist"):
        NeMoRLGymGRPOBackend().execute_training(_params(
            setup, gym_env=str(config_file),
            data_path=str(_write_raw_rows(tmp_path / "rows" / "train.jsonl", 16))))


def test_custom_env_data_collated_in_its_root(setup, tmp_path, monkeypatch):
    collates = []

    def fake_run(cmd, **kwargs):
        collates.append({"cmd": cmd, **kwargs})
        out = Path(cmd[cmd.index("--output-dir") + 1])
        _write_gym_jsonl(out / "train.jsonl", 32)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(lora_grpo_nemo.subprocess, "run", fake_run)
    root = tmp_path / "my_gym"
    config_file = _make_custom_env(root)
    _write_raw_rows(root / "resources_servers/my_tools/data/train.jsonl", 32)
    params = _params(setup, gym_env=str(config_file))
    del params["data_path"]
    NeMoRLGymGRPOBackend().execute_training(params)

    assert collates[0]["cwd"] == root.resolve()
    assert collates[0]["env"]["NEMO_GYM_EXTRA_ROOTS"].split(":")[0] == str(root.resolve())


def test_agent_max_steps_overrides_simple_agent(setup, tmp_path):
    config_file = _make_custom_env(tmp_path / "my_gym")
    config = _run(setup, gym_env=str(config_file), gym_agent_max_steps=12,
                  data_path=str(_write_raw_rows(tmp_path / "rows" / "train.jsonl", 16)))
    agent = config["env"]["nemo_gym"]["my_tools_simple_agent"]["responses_api_agents"]["simple_agent"]
    assert agent == {"max_steps": 12}


def test_agent_max_steps_needs_an_agent(setup):
    with pytest.raises(ValueError, match="no simple_agent"):
        NeMoRLGymGRPOBackend().execute_training(_params(setup, gym_env="math_with_judge",
                                                        gym_agent_max_steps=4))


def test_custom_env_relative_to_cwd(setup, tmp_path, monkeypatch):
    config_file = _make_custom_env(tmp_path / "my_gym")
    monkeypatch.chdir(tmp_path)
    config = _run(setup, gym_env="my_gym/resources_servers/my_tools",
                  data_path=str(_write_raw_rows(tmp_path / "rows" / "train.jsonl", 16)))
    assert config["env"]["nemo_gym"]["config_paths"][1] == str(config_file.resolve())


def test_builtin_name_wins_over_same_named_cwd_dir(setup, tmp_path, monkeypatch):
    # e.g. running from a folder that holds a workplace_assistant/ output or data dir
    (tmp_path / "cwd" / "workplace_assistant").mkdir(parents=True)
    monkeypatch.chdir(tmp_path / "cwd")
    config = _run(setup, gym_env="workplace_assistant")
    assert config["env"]["nemo_gym"]["config_paths"][1] == WORKPLACE
