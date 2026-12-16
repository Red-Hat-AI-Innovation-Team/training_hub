"""verl backend for LoRA + GRPO training.

Provides multi-GPU distributed GRPO training using the verl framework
(Volcano Engine Reinforcement Learning for LLMs). Uses FSDP for distributed
LoRA training and vLLM for parallel rollout generation.

This backend supports scaling to large models (70B+) across multiple GPUs,
unlike the ART backend which is limited to single-GPU time-sharing.

Usage:
    from training_hub import lora_grpo

    # Single-turn tool-call training on 8 GPUs
    result = lora_grpo(
        model_path="Qwen/Qwen3-4B",
        data_path="Agent-Ark/Toucan-1.5M",
        ckpt_output_dir="./grpo_output",
        backend="verl",
        num_iterations=15,
        group_size=8,
        n_gpus=8,
    )
"""

import inspect
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd
import torch
from torch.distributed.tensor import DTensor

from . import Backend, AlgorithmRegistry
from .verl_gym_reward import responses_tools_to_chat
from .lora_grpo import _load_local_dataset, _load_tool_call_dataset

logger = logging.getLogger(__name__)


def _prepare_verl_data(
    data_path: str,
    output_dir: str,
    n_train: int = 5000,
    n_val: int = 500,
    data_config: str = "Qwen3",
    reward_type: str = "tool_call",
    system_prompt: Optional[str] = None,
    data_source: Optional[str] = None,
    gym_protocol: str = "single_turn",
) -> tuple[str, str]:
    """Convert training data to verl's expected Parquet format.

    verl expects a Parquet file with at minimum a 'prompt' column containing
    chat messages (list of dicts with role/content). Additional columns like
    'ground_truth' are passed through to the reward function.

    Supports two reward types:
    - "tool_call": Tool-call verification (decomposed multi-turn traces)
    - "math": Math answer verification via verl's built-in verifiers
      (data should have 'problem' and 'answer' fields)

    Returns:
        (train_parquet_path, val_parquet_path)
    """
    os.makedirs(output_dir, exist_ok=True)
    train_path = os.path.join(output_dir, "train.parquet")
    val_path = os.path.join(output_dir, "val.parquet")

    if reward_type == "math":
        return _prepare_math_data(
            data_path, train_path, val_path,
            n_train=n_train, n_val=n_val,
            system_prompt=system_prompt, data_source=data_source,
        )

    if reward_type == "gym":
        return _prepare_gym_data(
            data_path, train_path, val_path,
            n_train=n_train, n_val=n_val,
            system_prompt=system_prompt, data_source=data_source or "gym",
            gym_protocol=gym_protocol,
        )

    if reward_type == "custom":
        return _prepare_generic_data(
            data_path, train_path, val_path,
            n_train=n_train, n_val=n_val,
            system_prompt=system_prompt, data_source=data_source or "custom",
        )

    # Tool-call data loading + decomposition

    if data_path.endswith((".json", ".jsonl")):
        train_data, val_data = _load_local_dataset(data_path, n_train, n_val)
    else:
        train_data, val_data = _load_tool_call_dataset(
            data_path, n_train=n_train, n_val=n_val, data_config=data_config,
        )

    def samples_to_parquet(samples, path):
        rows = []
        for s in samples:
            # Build the prompt messages (everything the model sees before generating)
            prompt = [{"role": "system", "content": s.get("system_prompt", "")}]
            prompt.append({"role": "user", "content": s["question"]})
            # Add GT context for multi-turn samples
            for ctx_msg in s.get("context_messages", []):
                msg = dict(ctx_msg)
                # Ensure tool_calls arguments are dicts, not JSON strings
                # (required by Qwen3.5 chat template which calls .items() on them)
                if "tool_calls" in msg and msg["tool_calls"]:
                    fixed_calls = []
                    for tc in msg["tool_calls"]:
                        tc = dict(tc)
                        if "function" in tc:
                            fn = dict(tc["function"])
                            if isinstance(fn.get("arguments"), str):
                                try:
                                    parsed = json.loads(fn["arguments"])
                                    fn["arguments"] = parsed if isinstance(parsed, dict) else {}
                                except (json.JSONDecodeError, TypeError):
                                    fn["arguments"] = {}
                            tc["function"] = fn
                        fixed_calls.append(tc)
                    msg["tool_calls"] = fixed_calls
                prompt.append(msg)

            tools = s.get("tools", [])

            # Embed tools in the system prompt so the model sees tool definitions
            # during generation. This is simpler than configuring verl's tool agent
            # loop and works with the default SingleTurnAgentLoop.
            if tools:
                tools_text = json.dumps(tools, indent=2)
                tools_instruction = (
                    "\n\nYou have access to the following tools. To call a tool, "
                    "respond with a JSON object in this format: "
                    '{"name": "tool_name", "arguments": {"arg1": "value1"}}\n\n'
                    f"Tools:\n{tools_text}"
                )
                if prompt and prompt[0]["role"] == "system":
                    prompt[0] = {
                        "role": "system",
                        "content": prompt[0]["content"] + tools_instruction,
                    }
                else:
                    prompt.insert(0, {"role": "system", "content": tools_instruction})

            row = {
                "prompt": prompt,
                "reward_model": {
                    "ground_truth": json.dumps({
                        "tool_name": s["target_tool_name"],
                        "tool_args": s["target_arguments"],
                    }),
                },
                "extra_info": {
                    "index": len(rows),
                },
                "data_source": "tool_call",
            }
            rows.append(row)

        df = pd.DataFrame(rows)
        df.to_parquet(path, index=False)
        logger.info("Saved %d samples to %s", len(rows), path)
        return path

    samples_to_parquet(train_data, train_path)
    if val_data:
        samples_to_parquet(val_data, val_path)
    else:
        # verl requires a val file, create a small one from train
        samples_to_parquet(train_data[:min(50, len(train_data))], val_path)

    return train_path, val_path


def _prepare_generic_data(
    data_path: str,
    train_path: str,
    val_path: str,
    n_train: int = 5000,
    n_val: int = 500,
    system_prompt: Optional[str] = None,
    data_source: str = "custom",
) -> tuple[str, str]:
    """Prepare generic data for verl GRPO with custom reward functions.

    Expects JSONL with 'question' and 'ground_truth' fields.
    Optionally, samples can include 'messages' (list of chat messages)
    instead of 'question'.

    The ground_truth is passed to the reward function via
    reward_model.ground_truth in the parquet schema.
    """
    with open(data_path) as f:
        raw = [json.loads(line) for line in f if line.strip()]

    samples = raw[:n_train]
    val_samples = raw[n_train:n_train + n_val] if n_val > 0 else []

    default_sys = system_prompt or ""

    def build_rows(data):
        rows = []
        for i, s in enumerate(data):
            # Build prompt from 'messages' or 'question'
            if "messages" in s:
                prompt = s["messages"]
            elif "question" in s:
                prompt = []
                if default_sys:
                    prompt.append({"role": "system", "content": default_sys})
                prompt.append({"role": "user", "content": s["question"]})
            else:
                logger.warning("Sample %d has no 'question' or 'messages', skipping", i)
                continue

            gt = s.get("ground_truth", s.get("answer", ""))

            rows.append({
                "data_source": data_source,
                "prompt": prompt,
                "reward_model": {"style": "rule", "ground_truth": str(gt)},
                "extra_info": {"index": i},
            })
        return rows

    train_rows = build_rows(samples)
    pd.DataFrame(train_rows).to_parquet(train_path, index=False)

    if val_samples:
        val_rows = build_rows(val_samples)
        pd.DataFrame(val_rows).to_parquet(val_path, index=False)
    else:
        pd.DataFrame(train_rows[:min(5, len(train_rows))]).to_parquet(val_path, index=False)

    logger.info("Prepared generic data: %d train, %d val", len(train_rows),
                len(val_samples) if val_samples else min(5, len(train_rows)))
    return train_path, val_path


GYM_PROTOCOLS = ("single_turn", "session")
GYM_AGENT_NAME = "gym_agent"
TOOL_AGENT_NAME = "single_turn_tool_agent"

_GYM_TOOLS_INSTRUCTION = (
    "\n\nYou have access to the following tools. To call a tool, respond with one "
    "<tool_call></tool_call> block per call, each containing a JSON object: "
    '<tool_call>{{"name": "tool_name", "arguments": {{"arg1": "value1"}}}}</tool_call>'
    "\n\nTools:\n{tools}"
)


def _gym_content_to_text(content: Any, row_index: int) -> str:
    """Flatten Responses-API message content (str or list of parts) to text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    texts = []
    for part in content:
        if isinstance(part, str):
            texts.append(part)
        elif isinstance(part, dict) and part.get("type") in ("input_text", "output_text", "text"):
            texts.append(part.get("text", ""))
        else:
            kind = part.get("type") if isinstance(part, dict) else type(part).__name__
            raise ValueError(
                f"Gym row {row_index}: content part of type {kind!r} is not supported "
                "(text-only training; image/audio inputs need a multimodal policy)"
            )
    return "".join(texts)


def _gym_row_to_prompt(
    row: dict, row_index: int, system_prompt: Optional[str], embed_tools: bool = True,
) -> list[dict]:
    """Build the chat prompt the policy sees from a NeMo Gym row.

    ``responses_create_params.input`` (a string or a list of message items) becomes the
    messages; ``developer`` maps to ``system``. With ``embed_tools`` (single-turn), tool
    schemas from ``responses_create_params.tools`` are described in the system prompt, since
    verl's single-turn agent loop does not pass tools to the chat template. The multi-turn
    gym agent passes them to the chat template itself, so it uses ``embed_tools=False``.
    """
    params = row.get("responses_create_params")
    if not isinstance(params, dict) or "input" not in params:
        raise ValueError(f"Gym row {row_index}: missing responses_create_params.input")

    raw_input = params["input"]
    if isinstance(raw_input, str):
        raw_input = [{"role": "user", "content": raw_input}]

    messages = []
    for item in raw_input:
        item_type = item.get("type", "message")
        if item_type != "message":
            raise ValueError(
                f"Gym row {row_index}: input item of type {item_type!r} is not supported "
                "for single-turn gym rewards (recorded tool calls / outputs need the "
                "multi-turn gym agent)"
            )
        role = item.get("role", "user")
        if role == "developer":
            role = "system"
        messages.append({"role": role, "content": _gym_content_to_text(item.get("content"), row_index)})

    # Add the caller's default system prompt only if the row has none.
    if system_prompt and not any(m["role"] == "system" for m in messages):
        messages.insert(0, {"role": "system", "content": system_prompt})

    tools = responses_tools_to_chat(params.get("tools") or []) if embed_tools else []
    if tools:
        instruction = _GYM_TOOLS_INSTRUCTION.format(
            tools=json.dumps([t["function"] for t in tools], indent=2)
        )
        if messages and messages[0]["role"] == "system":
            messages[0] = {"role": "system", "content": messages[0]["content"] + instruction}
        else:
            messages.insert(0, {"role": "system", "content": instruction.lstrip()})
    return messages


def _prepare_gym_data(
    data_path: str,
    train_path: str,
    val_path: str,
    n_train: int = 5000,
    n_val: int = 500,
    system_prompt: Optional[str] = None,
    data_source: str = "gym",
    gym_protocol: str = "single_turn",
) -> tuple[str, str]:
    """Prepare NeMo Gym JSONL rows for verl GRPO scored by a Gym server's ``/verify``.

    Each row is a Gym dataset row: ``responses_create_params`` (``input`` and optional
    ``tools``) plus whatever fields the verifier reads (``expected_answer``,
    ``verifier_metadata``, ...). The prompt is built from ``responses_create_params``; the
    full row is kept as a JSON string in ``extra_info["gym_row"]`` (a string, because rows
    of one verifier can have heterogeneous nested fields that Parquet can't type) and sent
    back unchanged with the response.

    With ``gym_protocol="session"`` each row also gets ``agent_name="gym_agent"`` so verl runs
    the multi-turn gym agent loop for it.
    """
    if not data_path.endswith((".json", ".jsonl")):
        raise ValueError(f"reward_type='gym' needs a local Gym JSONL file, got {data_path!r}")
    multi_turn = gym_protocol != "single_turn"
    with open(data_path) as f:
        if data_path.endswith(".json"):
            raw = json.load(f)
        else:
            raw = [json.loads(line) for line in f if line.strip()]

    def build_rows(data, offset):
        rows = []
        for i, row in enumerate(data, start=offset):
            record = {
                "data_source": data_source,
                "prompt": _gym_row_to_prompt(row, i, system_prompt, embed_tools=not multi_turn),
                "reward_model": {"style": "rule", "ground_truth": ""},
                "extra_info": {"index": i, "gym_row": json.dumps(row)},
            }
            if multi_turn:
                record["agent_name"] = GYM_AGENT_NAME
            rows.append(record)
        return rows

    train_rows = build_rows(raw[:n_train], 0)
    if not train_rows:
        raise ValueError(f"No Gym rows found in {data_path}")
    val_rows = build_rows(raw[n_train:n_train + n_val], n_train) if n_val > 0 else []
    if not val_rows:
        # verl requires a val file; reuse a few train rows.
        val_rows = train_rows[:min(50, len(train_rows))]

    pd.DataFrame(train_rows).to_parquet(train_path, index=False)
    pd.DataFrame(val_rows).to_parquet(val_path, index=False)
    logger.info("Prepared gym data: %d train, %d val (%s)", len(train_rows), len(val_rows), data_path)
    return train_path, val_path


def _write_gym_reward_function(output_dir: str) -> str:
    """Copy the NeMo Gym ``/verify`` reward module next to the run for verl to load."""
    src = os.path.join(os.path.dirname(__file__), "verl_gym_reward.py")
    dst = os.path.join(output_dir, "verl_gym_reward.py")
    shutil.copy2(src, dst)
    return dst


def _write_agent_loop_config(output_dir: str, entries: list[dict]) -> str:
    """Write verl's agent-loop registry file (``rollout.agent.agent_loop_config_path``).

    Each entry is ``{"name": <agent_name>, "_target_": <module.Class>, **init_kwargs}``; verl
    instantiates the class with hydra for every row whose ``agent_name`` matches. The
    modules live in ``output_dir``, which the verl subprocess has on ``PYTHONPATH``. (JSON is
    valid YAML, so OmegaConf.load reads it.)
    """
    path = os.path.join(output_dir, "verl_agent_loops.yaml")
    with open(path, "w") as f:
        json.dump(entries, f, indent=2)
    return path


def _write_gym_agent_loop(output_dir: str, algorithm_params: Dict[str, Any]) -> str:
    """Copy the multi-turn gym agent next to the run and register it as ``gym_agent``."""
    for module in ("verl_gym_agent.py", "verl_gym_reward.py"):
        shutil.copy2(os.path.join(os.path.dirname(__file__), module), os.path.join(output_dir, module))
    entry = {
        "name": GYM_AGENT_NAME,
        "_target_": "verl_gym_agent.GymAgentLoop",
        "gym_url": algorithm_params["gym_url"],
    }
    for key in ("gym_timeout", "gym_max_concurrency", "gym_strip_thinking", "gym_max_failure_rate"):
        if algorithm_params.get(key) is not None:
            entry[key] = algorithm_params[key]
    return _write_agent_loop_config(output_dir, [entry])


def _gym_multi_turn_overrides(agent_loop_config: str, algorithm_params: Dict[str, Any]) -> list[str]:
    """verl multi-turn settings for the gym agent loop."""
    prefix = "actor_rollout_ref.rollout.multi_turn"
    return [
        f"actor_rollout_ref.rollout.agent.agent_loop_config_path={agent_loop_config}",
        f"{prefix}.enable=True",
        f"{prefix}.format={algorithm_params.get('gym_tool_format') or 'hermes'}",
        f"{prefix}.max_assistant_turns={int(algorithm_params.get('max_turns') or 8)}",
        f"{prefix}.max_parallel_calls={int(algorithm_params.get('max_parallel_calls') or 8)}",
        f"{prefix}.max_tool_response_length={int(algorithm_params.get('max_tool_response_length') or 4096)}",
    ]


def _check_gym_server(gym_url: str, timeout: float = 10.0) -> None:
    """Fail fast if the Gym server is unreachable or has no ``/verify`` endpoint."""
    import urllib.error
    import urllib.request

    url = gym_url.rstrip("/") + "/openapi.json"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            spec = json.load(resp)
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise RuntimeError(
            f"Cannot reach the NeMo Gym server at {gym_url} ({e}). Start the resources server "
            "for your verifier first and pass its base URL as gym_url."
        ) from e
    if "/verify" not in spec.get("paths", {}):
        raise RuntimeError(f"{gym_url} is reachable but has no /verify endpoint; is it a Gym resources server?")


def _gym_reward_overrides(reward_path: str, algorithm_params: Dict[str, Any]) -> list[str]:
    """Hydra overrides that load verl_gym_reward.compute_score with the Gym server settings.

    ``reward_kwargs`` is not in verl's generated reward YAML, hence the ``+`` prefix; string
    values are quoted so URLs (``:``/``/``) survive Hydra's override grammar.
    """
    prefix = "+reward.custom_reward_function.reward_kwargs"
    overrides = [
        f"reward.custom_reward_function.path={reward_path}",
        "reward.custom_reward_function.name=compute_score",
        f"{prefix}.gym_url='{algorithm_params['gym_url']}'",
    ]
    optional = {
        "gym_timeout": float,
        "gym_max_concurrency": int,
        "gym_strip_thinking": bool,
        "gym_max_failure_rate": float,
    }
    for key, cast in optional.items():
        value = algorithm_params.get(key)
        if value is not None:
            overrides.append(f"{prefix}.{key}={cast(value)}")
    return overrides


def _prepare_math_data(
    data_path: str,
    train_path: str,
    val_path: str,
    n_train: int = 5000,
    n_val: int = 500,
    system_prompt: Optional[str] = None,
    data_source: Optional[str] = None,
) -> tuple[str, str]:
    """Prepare math problem data for verl GRPO training.

    Expects JSONL with 'problem' and 'answer' fields. Uses verl's built-in
    math reward verifiers (routes via data_source field).

    Returns:
        (train_parquet_path, val_parquet_path)
    """
    if system_prompt is None:
        system_prompt = (
            "Please reason step by step, and put your final answer "
            "within \\boxed{}."
        )

    with open(data_path) as f:
        raw = [json.loads(line) for line in f if line.strip()]

    # Auto-detect data_source from filename if not specified
    if data_source is None:
        basename = os.path.basename(data_path).lower()
        if "aime" in basename:
            # Extract year if present
            year_match = re.search(r'(\d{4})', basename)
            data_source = f"aime{year_match.group(1)}" if year_match else "aime"
        elif "gsm8k" in basename:
            data_source = "openai/gsm8k"
        elif "math" in basename:
            data_source = "lighteval/MATH"
        else:
            data_source = "math"

    rows = []
    for i, p in enumerate(raw):
        # Support both 'problem' and 'question' field names
        problem_text = p.get("problem") or p.get("question", "")
        answer = str(p.get("answer", ""))

        row = {
            "prompt": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": problem_text},
            ],
            "reward_model": {
                "ground_truth": answer,
            },
            "extra_info": {
                "index": i,
            },
            "data_source": data_source,
        }
        rows.append(row)

    train_rows = rows[:n_train]
    val_rows = rows[n_train:n_train + n_val] if n_val > 0 else rows[:min(50, len(rows))]

    pd.DataFrame(train_rows).to_parquet(train_path, index=False)
    pd.DataFrame(val_rows).to_parquet(val_path, index=False)
    logger.info("Saved %d math problems to %s (data_source=%s)", len(train_rows), train_path, data_source)

    return train_path, val_path


def _write_math_reward_function(output_dir: str) -> str:
    """Write a math answer verification reward function for verl.

    Uses math_verify for robust semantic comparison (handles LaTeX
    equivalence like \\frac{1}{2} == 0.5). Falls back to string
    matching if math_verify is not installed.

    Returns:
        Path to the reward function file.
    """
    reward_code = '''
"""Math answer verification reward function for verl GRPO training.

Extracts answers from \\boxed{} or <answer> tags and compares to ground truth
using math_verify for semantic equivalence. Returns 1.0 for correct, 0.0 for wrong.

Requires: pip install math-verify
"""
import re
import logging

logging.getLogger("math_verify").setLevel(logging.ERROR)


def math_compute_score(data_source, solution_str, ground_truth, **kwargs):
    """Compute reward for math answer verification.

    Extracts the last \\boxed{} from the response, then uses math_verify
    for semantic comparison with ground truth. Falls back to normalized
    string matching if math_verify fails.

    Args:
        data_source: Dataset identifier (e.g., "aime2024", "math")
        solution_str: The model's generated solution text
        ground_truth: The correct answer as a string

    Returns:
        float: 1.0 if correct, 0.0 if wrong
    """
    if isinstance(ground_truth, dict):
        ground_truth = ground_truth.get("ground_truth", ground_truth)
    ground_truth = str(ground_truth).strip()

    try:
        predicted = _extract_answer(solution_str)
        if predicted is None:
            return 0.0
        return 1.0 if _verify(predicted, ground_truth) else 0.0
    except Exception:
        return 0.0


def _extract_answer(text):
    """Extract answer from model output.

    Priority:
    1. Last \\boxed{...}
    2. <answer>...</answer> or <answer>... (stop consumed closing tag)
    3. Full text (let math_verify handle extraction)
    """
    if not text:
        return None

    # Try last \\boxed{...}
    boxed = _last_boxed(text)
    if boxed is not None:
        return _remove_boxed(boxed)

    # Try <answer>...</answer>
    m = re.search(r"<answer>\\s*(.+?)\\s*</answer>", text, re.DOTALL)
    if m:
        ans = m.group(1).strip()
        # Remove boxed wrapper if present inside
        inner_boxed = _last_boxed(ans)
        if inner_boxed:
            return _remove_boxed(inner_boxed)
        return ans

    # Try <answer>... at end (stop sequence consumed </answer>)
    m = re.search(r"<answer>\\s*(.+?)\\s*$", text, re.DOTALL)
    if m:
        ans = m.group(1).strip()
        inner_boxed = _last_boxed(ans)
        if inner_boxed:
            return _remove_boxed(inner_boxed)
        return ans

    # Fall back to full text (math_verify can often extract from it)
    return text.strip()


def _last_boxed(string):
    """Find the last \\boxed{...} expression using brace counting."""
    idx = string.rfind("\\\\boxed{")
    if idx < 0:
        idx = string.rfind("\\\\fbox{")
        if idx < 0:
            return None

    i = idx
    depth = 0
    while i < len(string):
        if string[i] == "{":
            depth += 1
        elif string[i] == "}":
            depth -= 1
            if depth == 0:
                return string[idx:i + 1]
        i += 1
    return None


def _remove_boxed(s):
    """Remove \\boxed{} or \\fbox{} wrapper."""
    for prefix in ["\\\\boxed{", "\\\\fbox{"]:
        if s.startswith(prefix) and s.endswith("}"):
            return s[len(prefix):-1]
    if "\\\\boxed " in s:
        return s.split("\\\\boxed ")[-1].split("$")[0]
    return s


def _normalize_latex(text):
    """Normalize LaTeX variants for comparison."""
    text = re.sub(r"\\\\[dt]frac", r"\\\\frac", text)
    text = re.sub(r"\\\\frac\\s*([^{\\s])\\s*([^{\\s])", r"\\\\frac{\\1}{\\2}", text)
    return text


def _verify(predicted, ground_truth):
    """Verify answer using math_verify, with string fallback."""
    predicted = predicted.strip()
    ground_truth = ground_truth.strip()

    # Quick exact match
    if predicted == ground_truth:
        return True

    # Normalize and try again
    pred_norm = _normalize_latex(predicted)
    truth_norm = _normalize_latex(ground_truth)
    if pred_norm == truth_norm:
        return True

    # Use math_verify for semantic comparison
    try:
        import math_verify
        pred_parsed = math_verify.parse(pred_norm, parsing_timeout=5)
        truth_parsed = math_verify.parse(truth_norm, parsing_timeout=5)
        if not pred_parsed or not truth_parsed:
            return False
        return math_verify.verify(truth_parsed, pred_parsed)
    except ImportError:
        # Fallback: simple numeric comparison
        try:
            return abs(float(predicted) - float(ground_truth)) < 1e-6
        except (ValueError, TypeError):
            return False
    except Exception:
        return False
'''
    reward_path = os.path.join(output_dir, "verl_math_reward.py")
    with open(reward_path, "w") as f:
        f.write(reward_code)
    return reward_path


def _write_custom_reward_function(reward_fn, output_dir: str) -> str:
    """Write a user-provided reward function to a file for verl to load.

    The function is serialized via inspect.getsource. It must be a standalone
    function (no closures over local variables) with the verl reward signature:
        compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs) -> float

    If the function has a different name, a wrapper is generated that calls it
    as `compute_score`.

    Returns:
        Path to the reward function file.
    """
    # If reward_fn is a string, treat it as a path to a reward file
    if isinstance(reward_fn, str):
        if os.path.isfile(reward_fn):
            logger.info("Using reward function file directly: %s", reward_fn)
            return reward_fn
        raise FileNotFoundError(f"Reward function file not found: {reward_fn}")

    source = inspect.getsource(reward_fn)
    source = textwrap.dedent(source)
    fn_name = reward_fn.__name__

    # If the function isn't named compute_score, add an alias
    alias = ""
    if fn_name != "compute_score":
        alias = f"\ncompute_score = {fn_name}\n"

    reward_path = os.path.join(output_dir, "verl_custom_reward.py")
    with open(reward_path, "w") as f:
        f.write(source + alias)

    logger.info("Wrote custom reward function to %s (fn=%s)", reward_path, fn_name)
    return reward_path


def _write_reward_function(output_dir: str) -> str:
    """Write the tool-call reward function for verl to load.

    verl loads custom reward functions from a file path + function name.
    This writes a standalone reward module that verl can import.

    Returns:
        Path to the reward function file.
    """
    reward_code = '''
"""Tool-call reward function for verl GRPO training."""
import json


def tool_call_compute_score(data_source, solution_str, ground_truth, **kwargs):
    """Compute reward for tool-call verification.

    Called by verl's reward manager for each generated response.

    Args:
        data_source: Dataset identifier (unused, always "tool_call")
        solution_str: The model's generated response text
        ground_truth: JSON string with {"tool_name": ..., "tool_args": ...}

    Returns:
        float: 1.0 (correct name + args), 0.5 (correct name), 0.0 (wrong/missing)
    """
    gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    expected_name = gt["tool_name"]
    expected_args = gt.get("tool_args", {})

    # Extract tool call from the model's response
    # verl passes the raw generated text — we need to parse tool calls from it
    predicted_name, predicted_args = _extract_tool_call_from_text(solution_str)

    if predicted_name is None or not isinstance(predicted_name, str):
        return 0.0

    if not _names_match(predicted_name, expected_name):
        return 0.0

    if _args_match(predicted_args, expected_args):
        return 1.0

    return 0.5


def _extract_tool_call_from_text(text):
    """Extract tool call from model-generated text.

    Handles Qwen3 format: <tool_call>{"name": "...", "arguments": {...}}</tool_call>
    Also handles thinking blocks and various JSON formats.
    """
    if not text:
        return None, {}

    import re

    # Strip thinking blocks first
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()

    # Try <tool_call> tags (Qwen3 format) - use greedy match for nested braces
    tc_match = re.search(r'<tool_call>\\s*(.+?)\\s*</tool_call>', text, re.DOTALL)
    if tc_match:
        try:
            obj = json.loads(tc_match.group(1))
            if isinstance(obj, dict):
                return obj.get("name"), obj.get("arguments", {})
        except json.JSONDecodeError:
            pass

    # Try to find any JSON object with name+arguments
    # Find all { } balanced blocks
    for match in re.finditer(r'\\{', text):
        start = match.start()
        depth = 0
        for i in range(start, len(text)):
            if text[i] == '{':
                depth += 1
            elif text[i] == '}':
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start:i+1])
                        if isinstance(obj, dict) and "name" in obj:
                            return obj["name"], obj.get("arguments", {})
                    except json.JSONDecodeError:
                        pass
                    break

    return None, {}


def _names_match(predicted, expected):
    if predicted == expected:
        return True
    if predicted.endswith(expected) or expected.endswith(predicted):
        return True
    p = predicted.lower().replace("-", "_").replace(".", "_")
    e = expected.lower().replace("-", "_").replace(".", "_")
    return p == e or p.endswith(e) or e.endswith(p)


def _args_match(predicted, expected):
    if isinstance(predicted, str):
        try:
            predicted = json.loads(predicted)
        except json.JSONDecodeError:
            return False
    if isinstance(expected, str):
        try:
            expected = json.loads(expected)
        except json.JSONDecodeError:
            return False
    if not predicted and not expected:
        return True
    if not predicted or not expected:
        return False
    try:
        return json.dumps(_normalize(predicted), sort_keys=True) == json.dumps(_normalize(expected), sort_keys=True)
    except (TypeError, ValueError):
        return False


def _normalize(args):
    normalized = {}
    for k, v in args.items():
        if isinstance(v, str):
            try:
                v = int(v)
            except ValueError:
                try:
                    v = float(v)
                except ValueError:
                    v = v.strip()
        normalized[k] = v
    return normalized
'''
    reward_path = os.path.join(output_dir, "verl_reward.py")
    with open(reward_path, "w") as f:
        f.write(reward_code)
    return reward_path


def _write_agent_loop(output_dir: str) -> str:
    """Register the single-turn tool-calling agent loop for verl.

    verl's default SingleTurnAgentLoop doesn't pass tools to the chat template.
    This custom agent loop passes tools from the dataset's tools_kwargs field,
    enabling models like Qwen3 to generate structured tool calls. It is registered
    through verl's agent-loop config file (no patching of the installed verl package);
    rows opt in with ``agent_name="single_turn_tool_agent"``.

    Returns:
        Path to the agent-loop config file in output_dir.
    """
    src = os.path.join(os.path.dirname(__file__), "verl_tool_agent.py")
    shutil.copy2(src, os.path.join(output_dir, "verl_tool_agent.py"))
    return _write_agent_loop_config(
        output_dir, [{"name": TOOL_AGENT_NAME, "_target_": "verl_tool_agent.SingleTurnToolAgentLoop"}],
    )


def _load_lora_state_dict(merger, actor_dir: str) -> dict:
    """Merge only the LoRA entries of verl's FSDP shards into full (unsharded) bf16 tensors.

    verl's own ``_load_and_merge_state_dicts`` loads and merges every entry of every shard, so a
    checkpoint with base weights (saved without ``save_lora_only``) would need the whole model in
    CPU RAM. Here each shard is memory-mapped and only its ``lora_`` entries are copied out, so
    host memory stays at roughly the size of the adapter.
    """
    def load_shard(rank: int) -> dict:
        path = os.path.join(actor_dir, f"model_world_size_{world_size}_rank_{rank}.pt")
        return torch.load(path, map_location="cpu", weights_only=False, mmap=True)

    world_size = merger._get_world_size()
    rank_zero = load_shard(0)
    mesh, mesh_dim_names = merger._extract_device_mesh_info(rank_zero, world_size)
    total_shards, mesh_shape = merger._calculate_shard_configuration(mesh, mesh_dim_names)
    if len(mesh_shape) != 1:
        raise NotImplementedError("FSDP + TP checkpoints are not supported")

    shards: dict[str, list] = {}
    placements: dict[str, tuple] = {}
    for rank in range(total_shards):
        state_dict = rank_zero if rank == 0 else load_shard(rank)
        for key, tensor in state_dict.items():
            if "lora_" not in key:
                continue
            if isinstance(tensor, DTensor):
                key_placements = tuple(tensor.placements)
                if mesh_dim_names[0] in ("dp", "ddp"):
                    key_placements = key_placements[1:]  # replicated across the dp dimension
                placements.setdefault(key, key_placements)
                tensor = tensor._local_tensor
            # copy=True so nothing keeps the memory-mapped shard file alive
            shards.setdefault(key, []).append(tensor.to(torch.bfloat16, copy=True))
        del state_dict
    del rank_zero

    merged = {}
    for key, parts in shards.items():
        if key in placements:
            (placement,) = placements[key]
            merged[key] = merger._merge_by_placement(parts, placement)
        else:
            # Plain tensors are replicated in full on every rank: keep one copy
            merged[key] = parts[0]
    return merged


def _export_verl_lora_adapter(actor_dir: str) -> str | None:
    """Write ``actor_dir/lora_adapter/`` (PEFT format) from verl's FSDP model shards.

    verl's trainer checkpoints only hold FSDP shards plus ``lora_train_meta.json``; the PEFT
    adapter is produced by its model merger. This merges just the LoRA entries of the shards
    (see _load_lora_state_dict) and runs the merger's ``save_lora_adapter`` step, skipping its
    full merged-model export (multi-GB, and impossible from ``save_lora_only`` shards, which
    have no base weights).

    The adapter is written to a temporary directory and renamed to ``actor_dir/lora_adapter/``
    only once both of its files are complete, so an interrupted export (killed pod, full disk)
    never leaves a ``lora_adapter/`` without weights that a later run would mistake for a
    finished one. A partial ``lora_adapter/`` from before is replaced.

    Returns:
        The adapter directory, or None if the shards contain no LoRA weights.
    """
    from verl.model_merger.base_model_merger import ModelMergerConfig
    from verl.model_merger.fsdp_model_merger import FSDPModelMerger

    lora_dir = os.path.join(actor_dir, "lora_adapter")
    tmp_dir = tempfile.mkdtemp(prefix=".lora_export_", dir=actor_dir)
    try:
        merger = FSDPModelMerger(ModelMergerConfig(
            operation="merge",
            backend="fsdp",
            local_dir=actor_dir,
            target_dir=tmp_dir,
            hf_model_config_path=os.path.join(actor_dir, "huggingface"),
        ))
        tmp_lora_dir = merger.save_lora_adapter(_load_lora_state_dict(merger, actor_dir))
        if tmp_lora_dir is None:
            return None
        if os.path.isdir(lora_dir):
            shutil.rmtree(lora_dir)  # partial export from an earlier, interrupted run
        os.replace(tmp_lora_dir, lora_dir)
        return lora_dir
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# Files written by save_lora_adapter: copying the huggingface/ files must never overwrite them
_ADAPTER_FILES = frozenset({"adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"})


def _normalize_verl_checkpoints(checkpoint_dir: str) -> list[str]:
    """Build self-contained ``lora_adapter`` dirs from verl checkpoints for direct vLLM use.

    verl (0.9.x) saves each checkpoint as FSDP shards plus config/tokenizer files:
        global_step_N/actor/{model_world_size_W_rank_R.pt, fsdp_config.json, lora_train_meta.json}
        global_step_N/actor/huggingface/{tokenizer files, config.json}

    For each LoRA checkpoint this exports the adapter to actor/lora_adapter/ (unless it already
    holds the adapter weights) and copies the huggingface files into it, so that directory is directly loadable by
    vLLM as a LoRA adapter path. The FSDP checkpoint is preserved for resume.

    An earlier checkpoint that can't be exported (e.g. a missing shard) is skipped with a
    warning. The latest checkpoint is the run's final model, so if it can't be exported (or is
    missing its LoRA files while earlier checkpoints have them) this raises instead.

    Returns:
        List of paths to the usable lora_adapter checkpoint directories, in step order.
    """
    if not os.path.exists(checkpoint_dir):
        return []

    # Numeric order: a plain sort puts global_step_10 before global_step_9
    steps = sorted(
        (int(entry.removeprefix("global_step_")), entry)
        for entry in os.listdir(checkpoint_dir)
        if entry.startswith("global_step_") and entry.removeprefix("global_step_").isdigit()
    )

    def is_lora(entry: str) -> bool:
        actor_dir = os.path.join(checkpoint_dir, entry, "actor")
        return (os.path.isdir(os.path.join(actor_dir, "lora_adapter"))
                or os.path.exists(os.path.join(actor_dir, "lora_train_meta.json")))

    if not any(is_lora(entry) for _, entry in steps):
        return []  # full fine-tuning (or no checkpoints)
    latest = steps[-1][1]

    adapter_paths = []
    for _, entry in steps:
        actor_dir = os.path.join(checkpoint_dir, entry, "actor")
        lora_dir = os.path.join(actor_dir, "lora_adapter")
        hf_dir = os.path.join(actor_dir, "huggingface")

        try:
            # Check the weights file, not the directory: a lora_adapter/ with only
            # adapter_config.json is a partial export and has to be redone.
            if not any(os.path.exists(os.path.join(lora_dir, name))
                       for name in ("adapter_model.safetensors", "adapter_model.bin")):
                if not os.path.exists(os.path.join(actor_dir, "lora_train_meta.json")):
                    raise RuntimeError("no lora_train_meta.json (incomplete checkpoint?)")
                if _export_verl_lora_adapter(actor_dir) is None:
                    raise RuntimeError("the FSDP shards contain no LoRA weights")
                logger.info("Exported LoRA adapter from FSDP shards: %s/actor/lora_adapter/", entry)

            # Copy the tokenizer/config files into lora_dir, including folders such as
            # additional_chat_templates/ (tokenizers with several chat templates). They are
            # small, so they are copied again on every run: that also repairs a copy
            # interrupted on an earlier run. The adapter's own files are never overwritten.
            if os.path.isdir(hf_dir):
                for name in os.listdir(hf_dir):
                    if name in _ADAPTER_FILES:
                        continue
                    src, dst = os.path.join(hf_dir, name), os.path.join(lora_dir, name)
                    if os.path.isdir(src):
                        shutil.copytree(src, dst, dirs_exist_ok=True)
                    else:
                        shutil.copy2(src, dst)
        except Exception as e:
            if entry == latest:
                raise RuntimeError(
                    f"Could not build the LoRA adapter from the latest checkpoint {actor_dir}: {e}"
                ) from e
            logger.warning("Skipping checkpoint %s: could not build its LoRA adapter: %s", entry, e)
            continue

        adapter_paths.append(lora_dir)
        logger.info("Normalized checkpoint: %s/actor/lora_adapter/", entry)

    return adapter_paths


class VeRLLoRAGRPOBackend(Backend):
    """verl backend for distributed multi-GPU LoRA + GRPO training.

    Uses verl's FSDP for distributed LoRA training and vLLM for parallel
    rollout generation. Supports scaling to 70B+ models across multiple GPUs.
    """

    def execute_training(self, algorithm_params: Dict[str, Any]) -> Any:
        """Execute LoRA GRPO training using verl."""
        ckpt_output_dir = algorithm_params["ckpt_output_dir"]
        os.makedirs(ckpt_output_dir, exist_ok=True)

        # Prepare data in verl's Parquet format
        data_path = algorithm_params.get("data_path")
        if data_path is None:
            raise ValueError("data_path is required for verl backend")

        reward_fn = algorithm_params.get("reward_fn")
        reward_type = algorithm_params.get("reward_type", "tool_call")
        if reward_fn is not None and reward_type == "tool_call":
            reward_type = "custom"
        if reward_type == "gym":
            if reward_fn is not None:
                raise ValueError("reward_type='gym' scores with the Gym server; do not also pass reward_fn")
            gym_url = algorithm_params.get("gym_url")
            if not gym_url:
                raise ValueError("reward_type='gym' needs gym_url, the base URL of a running NeMo Gym resources server")
            gym_protocol = algorithm_params.get("gym_protocol") or "single_turn"
            if gym_protocol not in GYM_PROTOCOLS:
                raise ValueError(f"gym_protocol must be one of {GYM_PROTOCOLS}, got {gym_protocol!r}")
            _check_gym_server(gym_url)
        else:
            gym_protocol = "single_turn"

        data_dir = os.path.join(ckpt_output_dir, "verl_data")
        train_path, val_path = _prepare_verl_data(
            data_path=data_path,
            output_dir=data_dir,
            n_train=algorithm_params.get("n_train", 5000),
            n_val=algorithm_params.get("n_val", 500),
            data_config=algorithm_params.get("data_config", "Qwen3"),
            reward_type=reward_type,
            system_prompt=algorithm_params.get("system_prompt"),
            data_source=algorithm_params.get("data_source"),
            gym_protocol=gym_protocol,
        )

        # Write reward function (and agent loop for tool_call mode)
        reward_fn = algorithm_params.get("reward_fn")
        agent_loop_config = None
        if reward_fn is not None:
            reward_path = _write_custom_reward_function(reward_fn, ckpt_output_dir)
        elif reward_type == "tool_call":
            reward_path = _write_reward_function(ckpt_output_dir)
            agent_loop_config = _write_agent_loop(ckpt_output_dir)
        elif reward_type == "math":
            reward_path = _write_math_reward_function(ckpt_output_dir)
        elif reward_type == "gym":
            reward_path = _write_gym_reward_function(ckpt_output_dir)
            if gym_protocol != "single_turn":
                agent_loop_config = _write_gym_agent_loop(ckpt_output_dir, algorithm_params)
        else:
            reward_path = None

        # Extract parameters
        model_path = algorithm_params["model_path"]
        num_iterations = algorithm_params.get("num_iterations", 15)
        group_size = algorithm_params.get("group_size", 8)
        prompt_batch_size = algorithm_params.get("prompt_batch_size", 100)
        learning_rate = algorithm_params.get("learning_rate", 1e-5)
        lora_r = algorithm_params.get("lora_r", 16)
        lora_alpha = algorithm_params.get("lora_alpha", 8)
        max_tokens = algorithm_params.get("max_tokens", 512)
        max_prompt_length = algorithm_params.get("max_prompt_length", 16384)
        temperature = algorithm_params.get("temperature", 0.7)
        gpu_memory_utilization = algorithm_params.get("gpu_memory_utilization", 0.35)
        n_gpus = algorithm_params.get("n_gpus", 1)
        nnodes = algorithm_params.get("nnodes", 1)
        tp_size = algorithm_params.get("tensor_parallel_size", 1)

        # Validate batch divisibility — verl requires total rollouts
        # (prompt_batch_size * group_size) to be evenly divisible by
        # the number of agent loop workers (n_gpus * 4 by default).
        total_rollouts = prompt_batch_size * group_size
        n_workers = n_gpus * 4  # verl default: 4 agent loop workers per GPU
        if total_rollouts % n_workers != 0:
            # Find next valid prompt_batch_size (must produce total divisible by n_workers)
            suggested = prompt_batch_size + 1
            while (suggested * group_size) % n_workers != 0:
                suggested += 1
            raise ValueError(
                f"prompt_batch_size ({prompt_batch_size}) * group_size ({group_size}) "
                f"= {total_rollouts} must be divisible by the number of agent workers "
                f"({n_workers} = n_gpus * 4). Try prompt_batch_size={suggested}."
            )
        use_dr_grpo = algorithm_params.get("use_dr_grpo", True)

        # train_batch_size = number of prompts per batch. verl's rollout.n
        # (set from group_size) controls how many rollouts per prompt, so
        # batch size should NOT be multiplied by group_size.
        train_batch_size = prompt_batch_size

        # ppo_mini_batch_size must be divisible by n_gpus (world_size)
        ppo_mini_batch_size = min(train_batch_size, 256)
        if ppo_mini_batch_size % n_gpus != 0:
            ppo_mini_batch_size = max(n_gpus, (ppo_mini_batch_size // n_gpus) * n_gpus)

        # Calculate steps per epoch for checkpoint frequency.
        # Default: save once per epoch. Can be overridden via saves_per_epoch.
        train_dataset_size = len(pd.read_parquet(train_path))
        steps_per_epoch = max(1, (train_dataset_size + train_batch_size - 1) // train_batch_size)
        saves_per_epoch = algorithm_params.get("saves_per_epoch", 1)
        save_freq = max(1, steps_per_epoch // saves_per_epoch)

        # Build verl command
        cmd = [
            sys.executable, "-m", "verl.trainer.main_ppo",
            # Algorithm
            "algorithm.adv_estimator=grpo",
            "algorithm.use_kl_in_reward=False",
        ]

        # Dr. GRPO: no reference model, token-level normalization
        if use_dr_grpo:
            cmd.append("algorithm.norm_adv_by_std_in_grpo=False")
            logger.info("Using Dr. GRPO: no ref model, token-level loss normalization")

        cmd.extend([
            # Data
            f"data.train_files={train_path}",
            f"data.val_files={val_path}",
            f"data.train_batch_size={train_batch_size}",
            f"data.max_prompt_length={max_prompt_length}",
            f"data.max_response_length={max_tokens}",
            "data.filter_overlong_prompts=True",
            "data.truncation=error",
            # Model
            f"actor_rollout_ref.model.path={model_path}",
        ])
        # LoRA (skip for full fine-tuning when lora_r=0 or None)
        if lora_r:
            cmd.extend([
                f"actor_rollout_ref.model.lora_rank={lora_r}",
                f"actor_rollout_ref.model.lora_alpha={lora_alpha}",
                # Checkpoint only the LoRA params, not the full base model (~100 MiB vs
                # ~8 GiB per save for a 4B model); verl auto-detects LoRA-only checkpoints
                # on resume. `+` because save_lora_only is in verl's CheckpointConfig
                # dataclass but not its generated trainer YAML, so a plain override fails.
                "+actor_rollout_ref.actor.checkpoint.save_lora_only=True",
            ])
        cmd.extend([
            "actor_rollout_ref.model.enable_gradient_checkpointing=True",
            "actor_rollout_ref.model.use_remove_padding=True",
            "actor_rollout_ref.model.use_fused_kernels=True",
            # Actor (training)
            f"actor_rollout_ref.actor.optim.lr={learning_rate}",
            f"actor_rollout_ref.actor.ppo_mini_batch_size={ppo_mini_batch_size}",
            "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
            "actor_rollout_ref.actor.entropy_coeff=0",
            f"actor_rollout_ref.actor.fsdp_config.param_offload={algorithm_params.get('param_offload', False)}",
            f"actor_rollout_ref.actor.fsdp_config.optimizer_offload={algorithm_params.get('optimizer_offload', False)}",
        ])

        # Actor KL and loss settings depend on Dr. GRPO vs standard
        if use_dr_grpo:
            cmd.extend([
                "actor_rollout_ref.actor.use_kl_loss=False",
                "actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum-norm",
            ])
        else:
            cmd.extend([
                "actor_rollout_ref.actor.use_kl_loss=True",
                "actor_rollout_ref.actor.kl_loss_coef=0.01",
                "actor_rollout_ref.actor.kl_loss_type=low_var_kl",
            ])

        cmd.extend([
            # Rollout (vLLM)
            "actor_rollout_ref.rollout.name=vllm",
            f"actor_rollout_ref.rollout.tensor_model_parallel_size={tp_size}",
            f"actor_rollout_ref.rollout.n={group_size}",
            f"actor_rollout_ref.rollout.gpu_memory_utilization={gpu_memory_utilization}",
            f"actor_rollout_ref.rollout.max_model_len={max_prompt_length + max_tokens}",
            f"actor_rollout_ref.rollout.load_format={algorithm_params.get('load_format', 'dummy')}",
            "actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=3072",
            f"actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu={max(1, min(train_batch_size // max(n_gpus, 1), 2))}",
        ])
        if algorithm_params.get("layered_summon", False):
            cmd.append("actor_rollout_ref.rollout.layered_summon=True")
        # language_model_only for multimodal architectures used as text-only (e.g. Qwen3.5)
        if algorithm_params.get("language_model_only", False):
            cmd.append("+actor_rollout_ref.rollout.engine_kwargs.vllm.language_model_only=True")
        cmd.extend([
            # Reference model (only used when not Dr. GRPO)
            "actor_rollout_ref.ref.fsdp_config.param_offload=True",
            f"actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu={max(1, min(train_batch_size // max(n_gpus, 1), 2))}",
            # Trainer
            "trainer.critic_warmup=0",
            f"trainer.n_gpus_per_node={n_gpus}",
            f"trainer.nnodes={nnodes}",
            f"trainer.total_epochs={num_iterations}",
            f"trainer.save_freq={save_freq}",
            "trainer.test_freq=-1",
            "trainer.val_before_train=False",
            "trainer.project_name=training-hub-grpo",
            "trainer.experiment_name=lora_grpo",
            f"trainer.default_local_dir={ckpt_output_dir}/checkpoints",
            "trainer.resume_mode=auto",
        ])

        # Reward configuration
        if reward_fn is not None:
            cmd.extend([
                f"reward.custom_reward_function.path={reward_path}",
                "reward.custom_reward_function.name=compute_score",
            ])
        elif reward_type == "tool_call":
            cmd.extend([
                f"reward.custom_reward_function.path={reward_path}",
                "reward.custom_reward_function.name=tool_call_compute_score",
            ])
        elif reward_type == "math":
            cmd.extend([
                f"reward.custom_reward_function.path={reward_path}",
                "reward.custom_reward_function.name=math_compute_score",
            ])
        elif reward_type == "gym":
            # Single-turn: compute_score posts to /verify. Multi-turn: the gym agent loop sets
            # reward_score itself and verl skips compute_score (kept configured as a fallback).
            cmd.extend(_gym_reward_overrides(reward_path, algorithm_params))
            if gym_protocol != "single_turn":
                cmd.extend(_gym_multi_turn_overrides(agent_loop_config, algorithm_params))
        if agent_loop_config is not None and reward_type == "tool_call":
            cmd.append(f"actor_rollout_ref.rollout.agent.agent_loop_config_path={agent_loop_config}")

        # Experiment tracking (with env var fallbacks, matching other algorithms)
        loggers = ["console"]
        wandb_project = algorithm_params.get("wandb_project") or os.environ.get("WANDB_PROJECT")
        mlflow_tracking_uri = algorithm_params.get("mlflow_tracking_uri") or os.environ.get("MLFLOW_TRACKING_URI")

        if wandb_project:
            loggers.append("wandb")
            cmd.append(f"trainer.project_name={wandb_project}")
        if mlflow_tracking_uri:
            loggers.append("mlflow")
            mlflow_experiment_name = (
                algorithm_params.get("mlflow_experiment_name")
                or os.environ.get("MLFLOW_EXPERIMENT_NAME")
            )
            if mlflow_experiment_name and not wandb_project:
                # verl maps project_name → MLflow experiment
                cmd.append(f"trainer.project_name={mlflow_experiment_name}")
            elif mlflow_experiment_name and wandb_project:
                logger.warning(
                    "Both wandb_project and mlflow_experiment_name set. "
                    "verl uses trainer.project_name for both — using wandb_project=%s. "
                    "MLflow experiment will also be named '%s'.",
                    wandb_project, wandb_project,
                )

        wandb_run_name = algorithm_params.get("wandb_run_name") or os.environ.get("WANDB_RUN_NAME")
        mlflow_run_name = algorithm_params.get("mlflow_run_name") or os.environ.get("MLFLOW_RUN_NAME")
        if wandb_run_name or mlflow_run_name:
            experiment_name = wandb_run_name or mlflow_run_name
            cmd.append(f"trainer.experiment_name={experiment_name}")

        cmd.append(f'trainer.logger={json.dumps(loggers)}')

        logger.info(
            "Starting verl GRPO training: model=%s, n_gpus=%d, "
            "lora_r=%d, lr=%s, epochs=%d, batch=%d, group=%d",
            model_path, n_gpus, lora_r, learning_rate,
            num_iterations, train_batch_size, group_size,
        )

        # Run verl as a subprocess
        env = os.environ.copy()
        env["TOKENIZERS_PARALLELISM"] = "true"
        env["NCCL_DEBUG"] = "WARN"
        env["VLLM_LOGGING_LEVEL"] = "WARN"
        env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "true"

        # Pass tracking env vars to subprocess
        wandb_entity = algorithm_params.get("wandb_entity") or os.environ.get("WANDB_ENTITY")
        if wandb_entity:
            env["WANDB_ENTITY"] = wandb_entity
        if mlflow_tracking_uri:
            env["MLFLOW_TRACKING_URI"] = mlflow_tracking_uri
        # Add output dir to PYTHONPATH so verl can import the custom agent loop
        env["PYTHONPATH"] = ckpt_output_dir + ":" + env.get("PYTHONPATH", "")

        # Stream output to stdout, log file, and parse metrics live
        log_path = os.path.join(ckpt_output_dir, "verl_training.log")
        metrics_path = os.path.join(ckpt_output_dir, "training_metrics.jsonl")
        reward_history = []
        step_pattern = re.compile(r'step:(\d+)\s*-\s*(.*)')

        with open(log_path, "w") as log_file:
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            for line in proc.stdout:
                # Stream to stdout live
                sys.stdout.write(line)
                sys.stdout.flush()
                # Save to log file
                log_file.write(line)
                log_file.flush()

                # Parse step metrics and write training_metrics.jsonl live
                match = step_pattern.search(line)
                if match:
                    step = int(match.group(1))
                    metrics_str = match.group(2)
                    raw = {}
                    for kv in metrics_str.split(" - "):
                        kv = kv.strip()
                        if ":" not in kv:
                            continue
                        key, val = kv.split(":", 1)
                        try:
                            raw[key.strip()] = float(val.strip())
                        except ValueError:
                            pass

                    entry = {
                        "step": step,
                        "epoch": raw.get("training/epoch", 0),
                        "mean_reward": raw.get("critic/score/mean", 0),
                        "loss": raw.get("actor/pg_loss"),
                        "grad_norm": raw.get("actor/grad_norm"),
                        "learning_rate": raw.get("actor/lr"),
                        "entropy": raw.get("actor/entropy"),
                        "response_length_mean": raw.get("response_length/mean"),
                        "prompt_length_mean": raw.get("prompt_length/mean"),
                        "wall_time_s": raw.get("timing_s/step"),
                    }
                    entry = {k: v for k, v in entry.items() if v is not None}
                    reward_history.append(entry.get("mean_reward", 0))

                    with open(metrics_path, "a") as mf:
                        mf.write(json.dumps(entry) + "\n")
                        mf.flush()

            proc.wait()

        if proc.returncode != 0:
            raise RuntimeError(
                f"verl training failed with exit code {proc.returncode}"
            )

        # Re-parse log file to fill in any gaps in training_metrics.jsonl
        # (covers steps that were missed due to stdout buffering)
        logged_steps = set()
        if os.path.exists(metrics_path):
            with open(metrics_path) as mf:
                for line in mf:
                    if line.strip():
                        logged_steps.add(json.loads(line).get("step"))

        with open(log_path) as lf:
            for line in lf:
                match = step_pattern.search(line)
                if match and int(match.group(1)) not in logged_steps:
                    step = int(match.group(1))
                    raw = {}
                    for kv in match.group(2).split(" - "):
                        kv = kv.strip()
                        if ":" not in kv:
                            continue
                        key, val = kv.split(":", 1)
                        try:
                            raw[key.strip()] = float(val.strip())
                        except ValueError:
                            pass
                    entry = {
                        "step": step,
                        "epoch": raw.get("training/epoch", 0),
                        "mean_reward": raw.get("critic/score/mean", 0),
                        "loss": raw.get("actor/pg_loss"),
                        "grad_norm": raw.get("actor/grad_norm"),
                        "learning_rate": raw.get("actor/lr"),
                        "entropy": raw.get("actor/entropy"),
                        "response_length_mean": raw.get("response_length/mean"),
                        "prompt_length_mean": raw.get("prompt_length/mean"),
                        "wall_time_s": raw.get("timing_s/step"),
                    }
                    entry = {k: v for k, v in entry.items() if v is not None}
                    reward_history.append(entry.get("mean_reward", 0))
                    with open(metrics_path, "a") as mf:
                        mf.write(json.dumps(entry) + "\n")

        # Post-training: normalize checkpoints into flat adapter dirs
        # (matching ART's format for uniform vLLM loading)
        checkpoint_dir = os.path.join(ckpt_output_dir, "checkpoints")
        adapter_checkpoints = _normalize_verl_checkpoints(checkpoint_dir)
        if lora_r and not adapter_checkpoints:
            raise RuntimeError(
                f"verl training finished but no LoRA adapter could be exported from {checkpoint_dir}; "
                "check that checkpoints were saved (trainer.save_freq) and contain LoRA weights."
            )

        return {
            "status": "success",
            "checkpoint_path": checkpoint_dir,
            "adapter_checkpoints": adapter_checkpoints,
            "reward_history": reward_history,
            "backend": "verl",
            "model_path": model_path,
            "n_gpus": n_gpus,
            "lora_r": lora_r,
            "num_iterations": num_iterations,
        }


# Register the verl backend for the lora_grpo algorithm
# (algorithms are already registered by lora_grpo.py, we just add verl backends)
try:
    AlgorithmRegistry.register_backend("lora_grpo", "verl", VeRLLoRAGRPOBackend)
    AlgorithmRegistry.register_backend("grpo", "verl", VeRLLoRAGRPOBackend)
except ValueError:
    pass  # Algorithm not registered yet (import order), will be registered on first use
