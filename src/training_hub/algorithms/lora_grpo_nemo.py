"""NeMo RL backend for (LoRA) GRPO training on NeMo Gym environments.

NeMo Gym (https://github.com/NVIDIA-NeMo/Gym) provides the environments: the task
data, the agent harness and the verifier that scores each rollout. It does not
train. This backend runs the training with NeMo RL (https://github.com/NVIDIA-NeMo/RL),
the framework NVIDIA ships the reference Gym integration with.

NeMo RL needs Python >= 3.13.14 and its own pinned stack (vLLM, Automodel,
Megatron-Bridge, nemo-gym), so it cannot be imported into training_hub's Python.
The backend therefore works like the verl one: it writes a NeMo RL YAML config,
launches NeMo RL's own ``examples/nemo_gym/run_grpo_nemo_gym.py`` as a subprocess
inside a NeMo RL checkout, streams its output and parses per-step metrics into
``training_metrics.jsonl``. Gym and NeMo RL are used as they ship; nothing in
them is patched or reimplemented.

The generated config inherits NeMo RL's ``examples/configs/grpo_math_1B.yaml``
(Automodel / FSDP2 policy, LoRA support, colocated vLLM) and replaces its
``data``, ``env`` and ``logger`` sections with the Gym setup used by NeMo RL's
Gym recipes (``examples/nemo_gym/*.yaml``).

Versions: NeMo Gym 0.7.0, through NeMo RL v0.8.0 (whose 3rdparty/Gym-workspace/Gym
submodule is pinned to Gym v0.7.0). The backend checks the checkout's Gym version.

Setup (once; NeMo RL is source-only, the "nemo-rl" package on PyPI is a placeholder):
    examples/scripts/setup_nemo_rl.sh /path/to/nemo-rl   # clone v0.8.0 + venvs
    export NEMO_RL_ROOT=/path/to/nemo-rl

Usage (the environment name is all that is required; its public data is
downloaded and collated with Gym's own ``gym dataset collate``):
    from training_hub import lora_grpo

    result = lora_grpo(
        model_path="Qwen/Qwen3-1.7B",
        gym_env="workplace_assistant",
        ckpt_output_dir="./grpo_gym_output",
        backend="nemo-rl",
        n_gpus=4,
    )

Multi-node (``nnodes`` > 1) needs a Ray cluster spanning the nodes before training
starts (e.g. NeMo RL's ``ray.sub`` on Slurm); run training_hub on the Ray head node.
"""

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from . import Backend, AlgorithmRegistry

logger = logging.getLogger(__name__)

# Entry point and base config, relative to the NeMo RL checkout
NEMO_RL_ENTRYPOINT = "examples/nemo_gym/run_grpo_nemo_gym.py"
NEMO_RL_BASE_CONFIG = "examples/configs/grpo_math_1B.yaml"

# Gym's model server for training; NeMo RL requires it as the first config path
GYM_TRAINING_MODEL_CONFIG = "responses_api_models/vllm_model/configs/vllm_model_for_training.yaml"

# NeMo Gym version this backend targets, and where NeMo RL keeps its Gym checkout
GYM_VERSION = (0, 7)
NEMO_RL_GYM_DIR = "3rdparty/Gym-workspace/Gym"

# Gym looks up server directories (<root>/<server type>/<name>/) under the roots in this
# variable before the Gym checkout; a custom environment's root is put here so Gym runs
# it unmodified.
GYM_EXTRA_ROOTS_ENV = "NEMO_GYM_EXTRA_ROOTS"
GYM_SERVER_TYPES = ("resources_servers", "responses_api_agents", "responses_api_models", "environment_servers")
# Row fields Gym routes a data row to its agent by (any one is enough)
GYM_ROUTING_KEYS = ("agent_ref", "task_source", "environment_name")

# Fixed choices (not exposed): checkpoints kept, validation cadence
KEEP_TOP_K = 3
VAL_PERIOD = 10

# vLLM tool-call / reasoning parsers per model family, matched in order against
# the lower-cased model path (first match wins). Names are vLLM's registered
# parser names (vLLM 0.29, as pinned by NeMo RL v0.8.0).
_MODEL_PARSERS = [
    ("qwen3-coder", "qwen3_coder", None),
    ("qwen3.5", "qwen3_coder", "qwen3"),
    ("qwen3", "hermes", "qwen3"),
    ("qwen2.5", "hermes", None),
    ("llama-4", "llama4_pythonic", None),
    ("llama-3", "llama3_json", None),
    ("magistral", "mistral", "mistral"),
    ("ministral", "mistral", None),
    ("mistral", "mistral", None),
    ("gpt-oss", "openai", "openai_gptoss"),
]
# The same, keyed by config.json model_type (for local checkpoints with no family in the path)
_MODEL_TYPE_PARSERS = {
    "qwen3": ("hermes", "qwen3"),
    "qwen3_moe": ("hermes", "qwen3"),
    "qwen3_5": ("qwen3_coder", "qwen3"),
    "qwen3_5_moe": ("qwen3_coder", "qwen3"),
    "qwen2": ("hermes", None),
    "mistral": ("mistral", None),
    "gpt_oss": ("openai", "openai_gptoss"),
}
DEFAULT_TOOL_PARSER = "hermes"

# LoRA on every linear layer except the output head
LORA_EXCLUDE_MODULES = ["lm_head", "*.lm_head"]

# Judge model server the backend adds to the Gym config when judge_base_url is set;
# the environment's judge references are pointed at it. Its API key is read from
# JUDGE_API_KEY_ENV in the training process, so the key is never written to disk.
JUDGE_SERVER_NAME = "training_hub_judge"
JUDGE_API_KEY_ENV = "TRAINING_HUB_JUDGE_API_KEY"
# Name of the model being trained in Gym configs; references to it are self-judging
POLICY_SERVER_NAME = "policy_model"

# Lines NeMo RL's grpo_train prints for every step (nemo_rl/algorithms/grpo.py)
_STEP_RE = re.compile(r"=+ Step (\d+)/(\d+) =+")
_LOSS_RE = re.compile(r"•\s*Loss:\s*(-?[\d.eE+-]+|nan)")
_REWARD_RE = re.compile(r"•\s*Avg Reward:\s*(-?[\d.eE+-]+|nan)")
_GEN_LEN_RE = re.compile(r"•\s*Mean Generation Length:\s*(-?[\d.eE+-]+|nan)")
_STEP_TIME_RE = re.compile(r"•\s*Total step time:\s*(-?[\d.eE+-]+)s")


# ---------------------------------------------------------------------------
# NeMo RL checkout and Gym environment
# ---------------------------------------------------------------------------

def _nemo_rl_root() -> str:
    """The NeMo RL checkout from $NEMO_RL_ROOT, after checking it and its Gym version."""
    root = os.environ.get("NEMO_RL_ROOT")
    if not root:
        raise ValueError(
            "Set NEMO_RL_ROOT to a NeMo RL v0.8.0 checkout; create one with "
            "examples/scripts/setup_nemo_rl.sh (NeMo RL is not installable from PyPI)."
        )
    root = os.path.abspath(os.path.expanduser(root))
    if not os.path.isfile(os.path.join(root, NEMO_RL_ENTRYPOINT)):
        raise FileNotFoundError(f"NEMO_RL_ROOT={root} is not a NeMo RL checkout: no {NEMO_RL_ENTRYPOINT}")
    _check_gym_version(root)
    return root


def _gym_version(nemo_rl_root: str) -> Optional[tuple[int, int, int]]:
    """The (major, minor, patch) of the Gym checkout NeMo RL uses, or None if unreadable."""
    info = Path(nemo_rl_root) / NEMO_RL_GYM_DIR / "nemo_gym" / "package_info.py"
    if not info.is_file():
        return None
    fields = dict(re.findall(r"^(MAJOR|MINOR|PATCH)\s*=\s*(\d+)", info.read_text(), flags=re.M))
    if len(fields) != 3:
        return None
    return int(fields["MAJOR"]), int(fields["MINOR"]), int(fields["PATCH"])


def _check_gym_version(nemo_rl_root: str) -> None:
    """Fail unless NeMo RL's Gym checkout is the Gym version this backend targets."""
    version = _gym_version(nemo_rl_root)
    wanted = ".".join(map(str, GYM_VERSION))
    if version is None:
        raise RuntimeError(
            f"Cannot read the NeMo Gym version from {nemo_rl_root}/{NEMO_RL_GYM_DIR}; is the "
            "submodule checked out (git submodule update --init --recursive)?"
        )
    if version[:2] != GYM_VERSION:
        raise RuntimeError(
            f"NeMo RL at {nemo_rl_root} uses NeMo Gym {'.'.join(map(str, version))}, but the nemo-rl "
            f"backend targets Gym {wanted}.x. Use NeMo RL v0.8.0 (Gym submodule at v0.7.0)."
        )


def _config_root(config: Path) -> Optional[Path]:
    """The Gym root of a server config: <root> for <root>/<server type>/<name>/configs/<x>.yaml."""
    parts = config.resolve().parts
    if len(parts) >= 5 and parts[-2] == "configs" and parts[-4] in GYM_SERVER_TYPES:
        return Path(*parts[:-4])
    return None


def _resolve_gym_env(gym_dir: Path, gym_env: str) -> tuple[Path, Path]:
    """(config YAML, Gym root) of gym_env.

    An environment is a directory ``<root>/resources_servers/<name>/`` holding app.py,
    requirements.txt, configs/<name>.yaml and (optionally) data/. gym_env is one of:
      - a name of an environment in the Gym checkout, e.g. "workplace_assistant";
      - the path of an environment directory (a custom one: your tools and verifier);
      - the path of a config YAML, for an environment with several configs (relative
        paths: the cwd, then the Gym checkout).
    The root is the Gym checkout for built-in environments, else the custom one's <root>.
    """
    if not gym_env:
        raise ValueError(
            "gym_env is required for the nemo-rl backend: a NeMo Gym environment name "
            "(e.g. 'workplace_assistant') or the path of an environment directory."
        )
    path = Path(gym_env).expanduser()
    if path.suffix in (".yaml", ".yml"):
        # Relative to the cwd, else to the Gym checkout (a built-in env's other configs)
        config = path if path.is_absolute() or path.is_file() else gym_dir / path
    elif len(path.parts) == 1 and (gym_dir / "resources_servers" / gym_env).is_dir():
        # A bare name is a built-in environment, even if the cwd has a directory of that name
        config = gym_dir / "resources_servers" / gym_env / "configs" / f"{gym_env}.yaml"
    elif path.is_dir():
        config = path / "configs" / f"{path.resolve().name}.yaml"
    elif len(path.parts) == 1:
        available = sorted(p.parent.parent.name
                           for p in (gym_dir / "resources_servers").glob("*/configs/*.yaml"))
        raise ValueError(
            f"Unknown Gym environment {gym_env!r}. Built-in: {sorted(set(available))}. "
            "For a custom environment pass its directory path."
        )
    else:
        raise FileNotFoundError(f"Gym environment directory {gym_env} not found")
    if not config.is_file():
        choices = sorted(str(p) for p in config.parent.glob("*.yaml")) if config.parent.is_dir() else []
        raise FileNotFoundError(
            f"Gym config {config} not found" + (f"; pass one of these as gym_env: {choices}" if choices else "")
        )
    config = config.resolve()
    return config, _config_root(config) or gym_dir.resolve()


def _gym_blocks(config: Path) -> list[tuple[str, str, str, dict]]:
    """(instance, server type, server name, fields) for every server block in a Gym config."""
    blocks = []
    for instance, block in (yaml.safe_load(config.read_text()) or {}).items():
        if not isinstance(block, dict):
            continue
        for server_type in GYM_SERVER_TYPES:
            for name, fields in (block.get(server_type) or {}).items():
                if isinstance(fields, dict):
                    blocks.append((instance, server_type, name, fields))
    return blocks


def _check_env_servers(roots: list[Path], env_config: Path) -> None:
    """Fail unless every server the environment starts has a server directory Gym can find.

    Gym starts ``<root>/<server type>/<name>/<entrypoint>`` from the first root whose
    directory has a requirements.txt or pyproject.toml (its venv recipe); without this
    check a missing one only fails once NeMo RL is starting Gym on the GPUs.
    """
    missing = []
    for instance, server_type, name, fields in _gym_blocks(env_config):
        if "entrypoint" not in fields:
            continue
        dirs = [root / server_type / name for root in roots]
        found = next((d for d in dirs
                      if (d / "requirements.txt").is_file() or (d / "pyproject.toml").is_file()), None)
        if found is None:
            missing.append(f"{instance}: {server_type}/{name} (looked in {[str(d) for d in dirs]})")
        elif not (found / fields["entrypoint"]).is_file():
            missing.append(f"{instance}: {found / fields['entrypoint']} does not exist")
    if missing:
        raise FileNotFoundError(
            f"Gym environment {env_config} starts servers Gym cannot find (a server dir needs its "
            "entrypoint and a requirements.txt or pyproject.toml):\n  " + "\n  ".join(missing)
        )


def _env_agents(env_config: Path) -> list[str]:
    """The agent instances (responses_api_agents) an environment config defines."""
    return sorted({instance for instance, server_type, _, _ in _gym_blocks(env_config)
                   if server_type == "responses_api_agents"})


def _agent_max_steps_overlay(env_config: Path, max_steps: Optional[int]) -> dict:
    """Gym config entries setting the tool-loop limit (max_steps) of the environment's agents."""
    if max_steps is None:
        return {}
    if max_steps < 1:
        raise ValueError(f"gym_agent_max_steps must be >= 1, got {max_steps}")
    overlay: dict[str, Any] = {}
    for instance, server_type, name, fields in _gym_blocks(env_config):
        # simple_agent's max_steps: model calls per episode (each may call tools)
        if server_type == "responses_api_agents" and (name == "simple_agent" or "max_steps" in fields):
            overlay.setdefault(instance, {}).setdefault(server_type, {})[name] = {"max_steps": max_steps}
    if not overlay:
        raise ValueError(
            f"gym_agent_max_steps is set, but Gym environment {env_config.name} has no simple_agent "
            "(or agent with max_steps) to apply it to; use gym_overrides for its agent's own limit."
        )
    return overlay


def _judge_refs(config: Path) -> list[dict[str, str]]:
    """The judge model references of the resources servers in a Gym config.

    A judge reference is a resources server field ``<x>_model_server: {type:
    responses_api_models, name: ...}``, usually ``judge_model_server``. Its target is
    POLICY_SERVER_NAME when the model being trained judges itself. Each is returned as
    {instance, server, key, target}.
    """
    refs = []
    for instance, block in (yaml.safe_load(config.read_text()) or {}).items():
        servers = block.get("resources_servers") if isinstance(block, dict) else None
        for server, fields in (servers or {}).items():
            for key, value in (fields or {}).items():
                if (key.endswith("_model_server") and isinstance(value, dict)
                        and value.get("type") == "responses_api_models"
                        and value.get("name")):
                    refs.append({"instance": instance, "server": server, "key": key, "target": value["name"]})
    return refs


def _defined_model_servers(config: Path) -> set[str]:
    """Names of the model servers a Gym config defines itself."""
    data = yaml.safe_load(config.read_text()) or {}
    return {name for name, block in data.items() if isinstance(block, dict) and "responses_api_models" in block}


def _judge_overlay(params: Dict[str, Any], env_config: Path) -> dict:
    """The Gym config entries that give gym_env its judge model (empty if it needs none).

    With judge_base_url set, every judge reference of the environment, including a
    self-judging one (the policy as judge), is pointed at a model server for that
    OpenAI-compatible endpoint: a vLLM server, the NVIDIA API, OpenAI, ... The server is
    Gym's ``vllm_model``, which sends Gym's Responses API calls to the endpoint as
    ``/v1/chat/completions`` (Gym's ``openai_model`` would need ``/v1/responses``, which
    many endpoints lack). Without it, an environment whose judge is neither the policy nor
    defined in its own config fails here instead of when Gym starts.
    """
    refs = _judge_refs(env_config)
    base_url = params.get("judge_base_url")
    if not base_url:
        if params.get("judge_model_name"):
            raise ValueError("judge_model_name needs judge_base_url (the judge's OpenAI-compatible endpoint)")
        missing = sorted({r["target"] for r in refs} - _defined_model_servers(env_config) - {POLICY_SERVER_NAME})
        if missing:
            raise ValueError(
                f"Gym environment {env_config.name} needs a judge model ({', '.join(missing)}), which its "
                "config does not define. Pass judge_base_url and judge_model_name (an OpenAI-compatible "
                "endpoint serving the judge, e.g. `vllm serve <model>` on spare GPUs)."
            )
        return {}
    if not refs:
        raise ValueError(
            f"judge_base_url is set, but Gym environment {env_config.name} has no judge model reference "
            "(no resources server `*_model_server` field)."
        )
    if not params.get("judge_model_name"):
        raise ValueError("judge_base_url needs judge_model_name (the model name the endpoint serves)")

    overlay: dict[str, Any] = {}
    for ref in refs:
        server_fields = (overlay.setdefault(ref["instance"], {})
                         .setdefault("resources_servers", {}).setdefault(ref["server"], {}))
        server_fields[ref["key"]] = {"type": "responses_api_models", "name": JUDGE_SERVER_NAME}
    overlay[JUDGE_SERVER_NAME] = {
        "responses_api_models": {
            "vllm_model": {
                "entrypoint": "app.py",
                "base_url": base_url,
                "api_key": f"${{oc.env:{JUDGE_API_KEY_ENV},EMPTY}}",
                "model": params["judge_model_name"],
                "return_token_id_information": False,
                # Reasoning a judge returns separately stays out of its answer text
                "uses_reasoning_parser": True,
            },
        },
    }
    return overlay


def _deep_merge(base: dict, extra: dict) -> dict:
    """base updated with extra, merging nested dicts (extra wins)."""
    merged = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _gym_config_path_arg(gym_dir: Path, config: Path) -> str:
    """config as Gym expects it in config_paths: relative to the Gym checkout when inside it,
    else absolute (a custom environment)."""
    try:
        return str(config.resolve().relative_to(gym_dir.resolve()))
    except ValueError:
        return str(config.resolve())


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _env_datasets(config: Path) -> list[dict]:
    """The ``datasets`` entries declared anywhere in a Gym config file."""
    found: list[dict] = []

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "datasets" and isinstance(value, list):
                    found.extend(d for d in value if isinstance(d, dict))
                else:
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(yaml.safe_load(config.read_text()))
    return found


def _download_hf_artifact(repo_id: str, filename: str, dest: Path) -> None:
    """Download one file of a HuggingFace dataset repo to dest.

    Uses huggingface_hub directly (with HF_TOKEN if set, anonymous otherwise):
    Gym 0.7.0's ``collate --download`` requires a token even for public data.
    """
    from huggingface_hub import hf_hub_download

    logger.info("Downloading %s/%s -> %s", repo_id, filename, dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        local = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset", local_dir=tmp)
        shutil.copyfile(local, dest)


def _gym_cli(nemo_rl_root: str) -> list[str]:
    """The command that runs Gym's ``gym`` CLI in NeMo RL's environment."""
    python = os.environ.get("NEMO_RL_PYTHON")
    if python:
        return [str(Path(python).parent / "gym")]
    return [_uv(), "run", "--locked", "--extra", "nemo_gym", "--directory", nemo_rl_root, "gym"]


def _prepare_gym_data(nemo_rl_root: str, roots: list[Path], env_root: Path, env_config: Path,
                      out_dir: Path, env: dict[str, str]) -> Path:
    """Collate gym_env's own train/validation data into out_dir with Gym's ``gym dataset collate``.

    Dataset paths (jsonl_fpath) are looked up in roots (the environment's root, then the
    Gym checkout), like Gym does. A missing file is fetched from HuggingFace first (into
    env_root) when the config names a public source. The collate runs in env_root, with
    env (which carries NEMO_GYM_EXTRA_ROOTS). The result is cached in out_dir
    (re-collated when the environment changes).
    """
    marker = out_dir / ".gym_env"
    if (out_dir / "train.jsonl").is_file() and marker.is_file() and marker.read_text() == str(env_config):
        logger.info("Reusing Gym data collated in %s", out_dir)
        return out_dir

    datasets = [d for d in _env_datasets(env_config) if d.get("type") in ("train", "validation")]
    if not any(d["type"] == "train" for d in datasets):
        raise ValueError(
            f"Gym config {env_config} declares no train dataset; pass data_path (Gym JSONL) instead."
        )
    for dataset in datasets:
        jsonl = Path(dataset["jsonl_fpath"])
        candidates = [jsonl] if jsonl.is_absolute() else [root / jsonl for root in roots]
        if any(c.is_file() for c in candidates):
            continue
        local = jsonl if jsonl.is_absolute() else env_root / jsonl
        source = dataset.get("huggingface_identifier")
        if not source:
            raise ValueError(
                f"The {dataset['type']} data of {env_config.name} ({dataset['jsonl_fpath']}) is not in "
                "the Gym checkout and has no public source; pass data_path (Gym JSONL) instead."
            )
        _download_hf_artifact(source["repo_id"], source["artifact_fpath"], local)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    cmd = [*_gym_cli(nemo_rl_root), "dataset", "collate", "--config", str(env_config),
           "--output-dir", str(out_dir), "--mode", "train_preparation"]
    logger.info("Collating Gym data: %s", " ".join(cmd))
    result = subprocess.run(cmd, cwd=env_root, env=env, capture_output=True, text=True)
    if result.returncode != 0 or not (out_dir / "train.jsonl").is_file():
        raise RuntimeError(
            f"`gym dataset collate` failed (exit code {result.returncode}):\n"
            f"{(result.stdout + result.stderr)[-3000:]}"
        )
    marker.write_text(str(env_config))
    return out_dir


def _resolve_gym_data(data_path: str, val_data_path: Optional[str]) -> tuple[str, Optional[str]]:
    """The absolute train and validation JSONL paths.

    data_path is a Gym JSONL file, or a directory holding train.jsonl (and
    optionally validation.jsonl, used when val_data_path is not given).
    """
    path = Path(data_path).expanduser()
    if path.is_dir():
        train = path / "train.jsonl"
        if not train.is_file():
            raise FileNotFoundError(f"data_path directory {path} has no train.jsonl")
        if val_data_path is None and (path / "validation.jsonl").is_file():
            val_data_path = str(path / "validation.jsonl")
        path = train
    if not path.is_file():
        raise FileNotFoundError(
            f"data_path {data_path} not found. The nemo-rl backend trains on Gym JSONL "
            "(see `gym dataset collate`), not a HuggingFace dataset ID; omit data_path to "
            "use gym_env's own data."
        )
    val = None
    if val_data_path is not None:
        val_path = Path(val_data_path).expanduser()
        if not val_path.is_file():
            raise FileNotFoundError(f"val_data_path {val_data_path} not found")
        val = str(val_path.resolve())
    return str(path.resolve()), val


def _check_gym_rows(path: str) -> tuple[int, int]:
    """(rows, rows with no agent route) of a Gym JSONL file, after checking every row is Gym data."""
    n_rows = n_unrouted = 0
    with open(path) as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if "responses_create_params" not in row:
                raise ValueError(
                    f"{path} is not Gym data: row {line_no} has no 'responses_create_params' (the "
                    "request sent to the agent: input messages and tools). Prepare it with "
                    "`gym dataset collate`, or omit data_path to use gym_env's own data."
                )
            n_rows += 1
            n_unrouted += not any(row.get(k) for k in GYM_ROUTING_KEYS)
    if n_rows == 0:
        raise ValueError(f"{path} is empty")
    return n_rows, n_unrouted


def _route_rows(path: str, env_config: Path, out_dir: Path) -> str:
    """A copy of path in out_dir whose unrouted rows name the environment's agent (task_source).

    Gym sends each row to the agent named by its agent_ref / task_source / environment_name.
    Rows without one are routed to the environment's agent when it has exactly one.
    """
    agents = _env_agents(env_config)
    if len(agents) != 1:
        raise ValueError(
            f"Rows of {path} name no agent (task_source / agent_ref) and Gym environment "
            f"{env_config.name} defines {len(agents)} agents {agents}; add \"task_source\": "
            "\"<agent>\" to each row."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    routed = out_dir / f"{Path(path).stem}.routed.jsonl"
    with open(path) as src, open(routed, "w") as dst:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            if not any(row.get(k) for k in GYM_ROUTING_KEYS):
                row["task_source"] = agents[0]
            dst.write(json.dumps(row) + "\n")
    logger.info("Routed rows of %s to Gym agent %s -> %s", path, agents[0], routed)
    return str(routed)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def _model_family_parsers(model_path: str) -> Optional[tuple[str, Optional[str]]]:
    """(tool_parser, reasoning_parser) for the model family, or None if unknown."""
    name = model_path.lower()
    for key, tool_parser, reasoning_parser in _MODEL_PARSERS:
        if key in name:
            return tool_parser, reasoning_parser
    config = Path(model_path).expanduser() / "config.json"
    if config.is_file():
        try:
            model_type = json.loads(config.read_text()).get("model_type")
        except (OSError, ValueError):
            model_type = None
        if model_type in _MODEL_TYPE_PARSERS:
            return _MODEL_TYPE_PARSERS[model_type]
    return None


def _resolve_parsers(params: Dict[str, Any]) -> tuple[str, Optional[str], bool]:
    """(tool_parser, reasoning_parser, enable_thinking), filling unset ones from the model family."""
    family = _model_family_parsers(params["model_path"])
    enable_thinking = params.get("enable_thinking")
    enable_thinking = True if enable_thinking is None else bool(enable_thinking)

    tool_parser = params.get("tool_parser")
    if not tool_parser:
        if family is None:
            logger.warning(
                "No known vLLM tool parser for %s; using %r. Set tool_parser if tool calls are not parsed.",
                params["model_path"], DEFAULT_TOOL_PARSER,
            )
            tool_parser = DEFAULT_TOOL_PARSER
        else:
            tool_parser = family[0]

    # reasoning_parser="" turns the parser off explicitly; None means "pick for the model"
    reasoning_parser = params.get("reasoning_parser")
    if reasoning_parser is None:
        reasoning_parser = family[1] if (enable_thinking and family) else None
        if enable_thinking and not reasoning_parser:
            logger.warning(
                "enable_thinking is on but no reasoning parser is known for %s; thinking text stays "
                "in the response. Set reasoning_parser, or enable_thinking=False.", params["model_path"],
            )
    return tool_parser, reasoning_parser or None, enable_thinking


def _build_nemo_rl_config(params: Dict[str, Any], *, base_config: str, gym_config: str,
                          train_path: str, val_path: Optional[str], n_train_rows: int,
                          nemo_gym_extra: Optional[dict] = None) -> dict:
    """The NeMo RL config overlay for a training_hub run (merged onto base_config by NeMo RL).

    nemo_gym_extra (e.g. the judge model server) and then params["gym_overrides"] are
    merged into env.nemo_gym, the config NeMo RL hands to Gym.
    """
    ckpt_output_dir = os.path.abspath(params["ckpt_output_dir"])
    group_size = params.get("group_size", 8)
    prompt_batch_size = params.get("prompt_batch_size", 100)
    num_iterations = params.get("num_iterations", 15)
    max_tokens = params.get("max_tokens", 512)
    max_prompt_length = params.get("max_prompt_length", 16384)
    lora_r = params.get("lora_r", 16)
    use_dr_grpo = params.get("use_dr_grpo", True)
    n_gpus = params.get("n_gpus", 1)
    nnodes = params.get("nnodes", 1)
    tool_parser, reasoning_parser, enable_thinking = _resolve_parsers(params)

    steps_per_epoch = max(1, n_train_rows // prompt_batch_size)
    saves_per_epoch = params.get("saves_per_epoch", 1)
    save_period = max(1, steps_per_epoch // saves_per_epoch)
    max_steps = params.get("max_steps") or steps_per_epoch * num_iterations

    has_val = val_path is not None

    # LoRA (Automodel). lora_r=0 is full fine-tuning, as in the verl backend.
    # Default targets: every linear layer except lm_head (Automodel's
    # match_all_linear would include lm_head).
    lora_cfg: dict[str, Any] = {"enabled": bool(lora_r)}
    if lora_r:
        lora_cfg.update({"dim": lora_r, "alpha": params.get("lora_alpha", 8), "match_all_linear": False})
        target_modules = params.get("target_modules")
        if target_modules:
            lora_cfg.update({"target_modules": list(target_modules), "exclude_modules": []})
        else:
            lora_cfg.update({"target_modules": [], "exclude_modules": list(LORA_EXCLUDE_MODULES)})

    serving_chat_kwargs: dict[str, Any] = {"enable_auto_tools": True, "tool_parser": tool_parser}
    if reasoning_parser:
        serving_chat_kwargs["reasoning_parser"] = reasoning_parser

    mlflow_tracking_uri = params.get("mlflow_tracking_uri") or os.environ.get("MLFLOW_TRACKING_URI")

    config = {
        "defaults": base_config,
        "grpo": {
            "num_prompts_per_step": prompt_batch_size,
            "num_generations_per_prompt": group_size,
            "max_num_epochs": num_iterations,
            "max_num_steps": max_steps,
            # Dr. GRPO: no std normalization of advantages, no reference model
            "normalize_rewards": not use_dr_grpo,
            "use_leave_one_out_baseline": True,
            "skip_reference_policy_logprobs_calculation": use_dr_grpo,
            "val_period": VAL_PERIOD if has_val else 0,
            "val_at_start": False,
            "val_at_end": has_val,
            # run_grpo_nemo_gym.py sets both to the validation set size and rejects other values
            "max_val_samples": None,
            "val_batch_size": None,
        },
        "loss_fn": {"reference_policy_kl_penalty": 0 if use_dr_grpo else 0.01},
        "checkpointing": {
            "enabled": True,
            "checkpoint_dir": os.path.join(ckpt_output_dir, "checkpoints"),
            # Best by validation accuracy when there is validation data, else the latest
            "metric_name": "val:accuracy" if has_val else None,
            "higher_is_better": True,
            "keep_top_k": KEEP_TOP_K,
            "save_period": save_period,
        },
        "policy": {
            "model_name": params["model_path"],
            "train_global_batch_size": prompt_batch_size * group_size,
            "train_micro_batch_size": params.get("micro_batch_size", 1),
            "max_total_sequence_length": max_prompt_length + max_tokens,
            "max_grad_norm": params.get("max_grad_norm", 1.0),
            "optimizer": {"kwargs": {"lr": params.get("learning_rate", 1e-5)}},
            # Constant LR, as the verl backend (the base config warms up over 50 steps)
            "scheduler": [
                {"name": "torch.optim.lr_scheduler.ConstantLR",
                 "kwargs": {"factor": 1.0, "total_iters": 10000000000}},
                {"milestones": []},
            ],
            "automodel_cfg": {
                "lora_cfg": lora_cfg,
                # Off by default (as the base config); with long multi-turn trajectories
                # packed into max_total_sequence_length-token micro batches the stored
                # activations dominate the policy update's peak memory.
                "activation_checkpointing": bool(params.get("activation_checkpointing", False)),
                # Full fine-tuning: also write a consolidated HF model at the end
                # (step checkpoints stay FSDP-sharded). LoRA adapters are always PEFT.
                "checkpoint": {"save_consolidated": "false" if lora_r else "final"},
            },
            "generation": {
                "max_new_tokens": max_tokens,
                "temperature": params.get("temperature", 1.0),
                "vllm_cfg": {
                    "tensor_parallel_size": params.get("tensor_parallel_size", 1),
                    "gpu_memory_utilization": params.get("gpu_memory_utilization", 0.6),
                    "enforce_eager": params.get("enforce_eager", False),
                    # Gym calls vLLM's OpenAI chat endpoint, which needs the tokenizer
                    # (the math base config skips it; NeMo RL's Gym recipes set false)
                    "skip_tokenizer_init": False,
                    "http_server_serving_chat_kwargs": serving_chat_kwargs,
                },
                # As NeMo RL's Gym recipes: vLLM's CUDA kernels instead of torch.compile
                # Triton ones, for logprob accuracy (NVIDIA-NeMo/RL#998)
                "vllm_kwargs": {"compilation_config": {"backend": "eager"}},
            },
        },
        "data": {
            "_override_": True,
            # Gym owns the whole trajectory; NeMo RL does not truncate prompts
            "max_input_seq_length": None,
            "shuffle": True,
            "num_workers": 0,
            "use_multiple_dataloader": False,
            "train": {"data_path": train_path},
            "validation": {"data_path": val_path} if has_val else None,
            "default": {
                "dataset_name": "NemoGymDataset",
                "env_name": "nemo_gym",
                "prompt_file": None,
                "system_prompt_file": None,
                "processor": "nemo_gym_data_processor",
            },
        },
        "env": {
            "_override_": True,
            "should_use_nemo_gym": True,
            "should_log_nemo_gym_responses": False,
            "should_mask_flagged_samples": True,
            "nemo_gym": {
                "port_range_low": 5000,
                "port_range_high": 5999,
                # The training model server goes first, as NeMo RL requires
                "config_paths": [GYM_TRAINING_MODEL_CONFIG, gym_config],
                "policy_model": {
                    "responses_api_models": {
                        "vllm_model": {
                            "uses_reasoning_parser": bool(reasoning_parser),
                            "extra_body": {"chat_template_kwargs": {"enable_thinking": enable_thinking}},
                        },
                    },
                },
            },
        },
        "logger": {
            "_override_": True,
            "log_dir": os.path.join(ckpt_output_dir, "logs"),
            "num_val_samples_to_print": 0,
            "wandb_enabled": False,
            "tensorboard_enabled": False,
            "mlflow_enabled": bool(mlflow_tracking_uri),
            "swanlab_enabled": False,
            "monitor_gpus": False,
            "wandb": {},
            "tensorboard": {},
            "mlflow": {
                "experiment_name": (params.get("mlflow_experiment_name")
                                    or os.environ.get("MLFLOW_EXPERIMENT_NAME")
                                    or "training-hub-grpo"),
                "run_name": (params.get("mlflow_run_name") or os.environ.get("MLFLOW_RUN_NAME")
                             or "grpo_nemo_gym"),
                "tracking_uri": mlflow_tracking_uri,
            },
            "gpu_monitoring": {"collection_interval": 10, "flush_interval": 10},
        },
        "cluster": {"gpus_per_node": n_gpus, "num_nodes": nnodes},
    }
    nemo_gym = config["env"]["nemo_gym"]
    for extra in (nemo_gym_extra, params.get("gym_overrides")):
        if extra:
            nemo_gym = _deep_merge(nemo_gym, extra)
    config["env"]["nemo_gym"] = nemo_gym
    return config


# ---------------------------------------------------------------------------
# Launch and output
# ---------------------------------------------------------------------------

def _uv() -> str:
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError(
            "The nemo-rl backend runs NeMo RL with `uv run` from its checkout, but uv is not on "
            "PATH. Install uv, or set NEMO_RL_PYTHON to the python of a ready NeMo RL environment."
        )
    return uv


def _clean_env() -> dict[str, str]:
    """os.environ without training_hub's own venv, which must not leak into NeMo RL's."""
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.pop("VIRTUAL_ENV", None)
    env.pop("PYTHONPATH", None)
    return env


def _nemo_rl_command(nemo_rl_root: str, config_path: str) -> list[str]:
    """The command that runs NeMo RL's Gym GRPO entry point with the generated config."""
    python = os.environ.get("NEMO_RL_PYTHON")
    launcher = [python] if python else [_uv(), "run", "python"]
    return [*launcher, os.path.join(nemo_rl_root, NEMO_RL_ENTRYPOINT), "--config", config_path]


def _parse_float(match) -> Optional[float]:
    if match is None:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


class _StepMetricsParser:
    """Turns NeMo RL's per-step console summary into training_metrics.jsonl entries."""

    def __init__(self, metrics_path: str, max_steps: int):
        self.metrics_path = metrics_path
        self.max_steps = max_steps
        self.reward_history: list[float] = []
        self._step: Optional[int] = None
        self._current: dict[str, Any] = {}

    def feed(self, line: str) -> None:
        step_match = _STEP_RE.search(line)
        if step_match:
            self._step = int(step_match.group(1))
            self._current = {}
            return
        if self._step is None:
            return
        for key, pattern in (("loss", _LOSS_RE), ("mean_reward", _REWARD_RE),
                             ("response_length_mean", _GEN_LEN_RE)):
            value = _parse_float(pattern.search(line))
            if value is not None:
                self._current[key] = value
        step_time = _parse_float(_STEP_TIME_RE.search(line))
        if step_time is not None:
            # "Total step time" is the last of the step's summary lines we parse
            entry = {
                "step": self._step,
                "max_steps": self.max_steps,
                **self._current,
                "wall_time_s": step_time,
            }
            self.reward_history.append(entry.get("mean_reward", 0.0))
            with open(self.metrics_path, "a") as mf:
                mf.write(json.dumps(entry) + "\n")
            self._step = None
            self._current = {}


def _find_checkpoints(checkpoint_dir: str) -> tuple[list[str], list[str]]:
    """Saved step_* checkpoint dirs, and the LoRA adapter dirs among their policy weights."""
    root = Path(checkpoint_dir)
    if not root.is_dir():
        return [], []
    steps = sorted(
        (p for p in root.glob("step_*") if p.is_dir() and p.name.split("_")[-1].isdigit()),
        key=lambda p: int(p.name.split("_")[-1]),
    )
    adapters = [
        str(cfg.parent)
        for step in steps
        for cfg in sorted((step / "policy" / "weights").rglob("adapter_config.json"))
    ]
    return [str(p) for p in steps], adapters


class NeMoRLGymGRPOBackend(Backend):
    """NeMo RL backend: GRPO (LoRA or full) on NeMo Gym 0.7.0 environments.

    Needs $NEMO_RL_ROOT (a NeMo RL v0.8.0 checkout). $NEMO_RL_PYTHON optionally
    points at a ready NeMo RL python instead of ``uv run``.

    Parameters read (pass to lora_grpo / grpo with backend="nemo-rl"):
        gym_env (required): the Gym environment. Rollouts and rewards come from it. A
            built-in environment name (e.g. "workplace_assistant"), or the path of an
            environment directory <root>/resources_servers/<name>/ (app.py with the tools
            and verifier, requirements.txt, configs/<name>.yaml, optional data/), or of
            one of its config YAMLs.
        gym_agent_max_steps: Max model calls per episode of the environment's simple_agent
            (its tool-calling loop; default: the environment's own setting).
        data_path / val_data_path: Gym JSONL (file, or a dir with train.jsonl and
            validation.jsonl). Default: the environment's own data, downloaded and
            collated with ``gym dataset collate`` into ckpt_output_dir/gym_data. Rows
            naming no agent (agent_ref / task_source / environment_name) are routed to
            the environment's agent when it has exactly one.
        tool_parser: vLLM tool-call parser (default: picked from the model family,
            e.g. "hermes" for Qwen3; "hermes" with a warning for unknown models).
        enable_thinking: Sent as chat_template_kwargs.enable_thinking (default: True).
        reasoning_parser: vLLM reasoning parser (default: picked from the model family
            when enable_thinking, e.g. "qwen3"; "" turns it off).
        target_modules: LoRA target modules (default: all linear layers except lm_head).
        judge_base_url / judge_model_name / judge_api_key: an OpenAI-compatible endpoint
            serving the judge model, for environments whose reward needs a judge (e.g.
            simpleqa, or math_with_judge with should_use_judge). Every judge reference of
            the environment is pointed at it. The key (default: none) is passed to Gym
            through the environment, never written to the config file.
        gym_overrides: Dict deep-merged into the Gym config (NeMo RL's env.nemo_gym), to
            set Gym fields not exposed here, e.g. {"math_with_judge": {"resources_servers":
            {"math_with_judge": {"should_use_judge": True}}}}.
        activation_checkpointing: Recompute activations in the policy update's backward
            pass (default: False); lowers peak GPU memory a lot with long sequences.
        GRPO and LoRA hyperparameters, max_steps, n_gpus, nnodes, tensor_parallel_size,
        gpu_memory_utilization, micro_batch_size, saves_per_epoch, mlflow_*.

    Fixed (not exposed): last KEEP_TOP_K checkpoints kept (best by validation
    accuracy when validating), validation every VAL_PERIOD steps, full fine-tuning
    writes a consolidated HF model at the final step.
    """

    def execute_training(self, algorithm_params: Dict[str, Any]) -> Any:
        """Execute GRPO training with NeMo RL on a NeMo Gym environment."""
        params = dict(algorithm_params)
        for unsupported in ("rollout_fn", "tasks", "reward_fn"):
            if params.get(unsupported) is not None:
                raise ValueError(
                    f"{unsupported} is not supported by the nemo-rl backend: rollouts and rewards "
                    "come from the Gym environment (gym_env)."
                )
        for ignored in ("wandb_project", "wandb_entity", "wandb_run_name", "iteration_callback"):
            if params.get(ignored) is not None:
                logger.warning("%s is not supported by the nemo-rl backend and is ignored", ignored)

        nemo_rl_root = _nemo_rl_root()
        gym_dir = (Path(nemo_rl_root) / NEMO_RL_GYM_DIR).resolve()
        env_config, env_root = _resolve_gym_env(gym_dir, params.get("gym_env"))
        # A custom environment's root goes before the Gym checkout (built-in agents live there)
        custom_root = env_root if env_root != gym_dir else None
        roots = [custom_root, gym_dir] if custom_root else [gym_dir]
        _check_env_servers(roots, env_config)
        gym_overrides = params.get("gym_overrides")
        if gym_overrides is not None and not isinstance(gym_overrides, dict):
            raise ValueError(f"gym_overrides must be a dict, not {type(gym_overrides).__name__}")
        # Before any data download, so a missing judge fails fast
        gym_extra = _deep_merge(_judge_overlay(params, env_config),
                                _agent_max_steps_overlay(env_config, params.get("gym_agent_max_steps")))
        env = _clean_env()
        if custom_root:
            inherited = env.get(GYM_EXTRA_ROOTS_ENV)
            env[GYM_EXTRA_ROOTS_ENV] = os.pathsep.join([str(custom_root), *([inherited] if inherited else [])])
        base_config = os.path.join(nemo_rl_root, NEMO_RL_BASE_CONFIG)
        if not os.path.isfile(base_config):
            raise FileNotFoundError(f"NeMo RL base config {base_config} not found")

        ckpt_output_dir = os.path.abspath(params["ckpt_output_dir"])
        os.makedirs(ckpt_output_dir, exist_ok=True)
        params["ckpt_output_dir"] = ckpt_output_dir

        data_path = params.get("data_path")
        if data_path is None:
            data_path = str(_prepare_gym_data(nemo_rl_root, roots, env_root, env_config,
                                              Path(ckpt_output_dir) / "gym_data", env))
        train_path, val_path = _resolve_gym_data(data_path, params.get("val_data_path"))
        n_train_rows, n_unrouted = _check_gym_rows(train_path)
        if n_unrouted:
            train_path = _route_rows(train_path, env_config, Path(ckpt_output_dir) / "gym_data")
        if val_path is not None and _check_gym_rows(val_path)[1]:
            val_path = _route_rows(val_path, env_config, Path(ckpt_output_dir) / "gym_data")

        prompt_batch_size = params.get("prompt_batch_size", 100)
        if prompt_batch_size > n_train_rows:
            raise ValueError(
                f"prompt_batch_size ({prompt_batch_size}) is larger than the training set "
                f"({n_train_rows} rows in {train_path})"
            )
        n_gpus, nnodes = params.get("n_gpus", 1), params.get("nnodes", 1)
        world_size = n_gpus * nnodes
        global_batch = prompt_batch_size * params.get("group_size", 8)
        if global_batch % world_size != 0:
            raise ValueError(
                f"prompt_batch_size * group_size ({global_batch}) must be divisible by the "
                f"number of GPUs ({world_size} = n_gpus * nnodes)"
            )

        config = _build_nemo_rl_config(
            params, base_config=base_config, gym_config=_gym_config_path_arg(gym_dir, env_config),
            train_path=train_path, val_path=val_path, n_train_rows=n_train_rows,
            nemo_gym_extra=gym_extra,
        )
        config_path = os.path.join(ckpt_output_dir, "nemo_rl_config.yaml")
        with open(config_path, "w") as f:
            yaml.safe_dump(config, f, sort_keys=False)
        max_steps = config["grpo"]["max_num_steps"]
        vllm_cfg = config["policy"]["generation"]["vllm_cfg"]
        enable_thinking = config["env"]["nemo_gym"]["policy_model"]["responses_api_models"][
            "vllm_model"]["extra_body"]["chat_template_kwargs"]["enable_thinking"]
        if enable_thinking and params.get("max_tokens", 512) < 2048:
            logger.warning(
                "enable_thinking=True with max_tokens=%d: thinking models often need more tokens "
                "per turn; truncated turns usually score 0.", params.get("max_tokens", 512),
            )

        cmd = _nemo_rl_command(nemo_rl_root, config_path)
        logger.info(
            "Starting NeMo RL GRPO on Gym: model=%s, env=%s, n_gpus=%d, nnodes=%d, lora_r=%s, "
            "steps=%d, tool_parser=%s, reasoning_parser=%s, enable_thinking=%s, config=%s",
            params["model_path"], config["env"]["nemo_gym"]["config_paths"][1], n_gpus, nnodes,
            params.get("lora_r", 16), max_steps, vllm_cfg["http_server_serving_chat_kwargs"]["tool_parser"],
            vllm_cfg["http_server_serving_chat_kwargs"].get("reasoning_parser"), enable_thinking, config_path,
        )
        if params.get("judge_base_url"):
            logger.info("Judge model: %s at %s (for %s)", params["judge_model_name"], params["judge_base_url"],
                        ", ".join(sorted({r["target"] for r in _judge_refs(env_config)})))

        if custom_root:
            logger.info("Custom Gym environment root (%s): %s", GYM_EXTRA_ROOTS_ENV, custom_root)
        if params.get("mlflow_tracking_uri"):
            env["MLFLOW_TRACKING_URI"] = params["mlflow_tracking_uri"]
        if params.get("judge_api_key"):
            env[JUDGE_API_KEY_ENV] = params["judge_api_key"]

        log_path = os.path.join(ckpt_output_dir, "nemo_rl_training.log")
        metrics_path = os.path.join(ckpt_output_dir, "training_metrics.jsonl")
        if os.path.exists(metrics_path):
            os.remove(metrics_path)
        parser = _StepMetricsParser(metrics_path, max_steps)

        start = time.time()
        with open(log_path, "w") as log_file:
            proc = subprocess.Popen(
                cmd, cwd=nemo_rl_root, env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1,
            )
            try:
                for line in proc.stdout:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    log_file.write(line)
                    log_file.flush()
                    parser.feed(line)
                proc.wait()
            except BaseException:
                proc.terminate()
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise
        if proc.returncode != 0:
            raise RuntimeError(
                f"NeMo RL training failed with exit code {proc.returncode}; see {log_path}"
            )

        checkpoint_dir = config["checkpointing"]["checkpoint_dir"]
        step_checkpoints, adapter_checkpoints = _find_checkpoints(checkpoint_dir)
        lora_r = params.get("lora_r", 16)
        if lora_r and step_checkpoints and not adapter_checkpoints:
            logger.warning(
                "No LoRA adapter (adapter_config.json) found under %s/step_*/policy/weights", checkpoint_dir,
            )

        return {
            "status": "success",
            "checkpoint_path": checkpoint_dir,
            "step_checkpoints": step_checkpoints,
            "adapter_checkpoints": adapter_checkpoints,
            "reward_history": parser.reward_history,
            "total_time_seconds": time.time() - start,
            "backend": "nemo-rl",
            "model_path": params["model_path"],
            "gym_env": params.get("gym_env"),
            "n_gpus": n_gpus,
            "nnodes": nnodes,
            "lora_r": lora_r,
            "num_iterations": params.get("num_iterations", 15),
            "nemo_rl_config": config_path,
        }


# Register the NeMo RL backend (algorithms are registered by lora_grpo.py)
try:
    AlgorithmRegistry.register_backend("lora_grpo", "nemo-rl", NeMoRLGymGRPOBackend)
    AlgorithmRegistry.register_backend("grpo", "nemo-rl", NeMoRLGymGRPOBackend)
except ValueError:
    pass
