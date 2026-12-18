# LoRA + GRPO (Adapter-Based RLVR)

> **Conceptual Overview** - For complete API reference, see [`lora_grpo()` Function Reference](/api/functions/lora_grpo)

## What is LoRA + GRPO?

LoRA + GRPO trains LoRA adapters on tool-calling agents using Group Relative Policy Optimization (GRPO) with reinforcement learning from verifiable rewards (RLVR). Instead of supervised fine-tuning on demonstrations, the model learns by generating tool calls and receiving reward signals based on correctness.

Training Hub provides two backends for this algorithm:
- **ART** (`backend="art"`) — Single-GPU training using [OpenPipe ART](https://github.com/OpenPipe/ART) with co-located vLLM + [Unsloth](https://github.com/unslothai/unsloth) GRPO
- **verl** (`backend="verl"`) — Multi-GPU distributed training using [verl](https://github.com/volcengine/verl) with FSDP + vLLM via Ray

Both backends support single-turn and multi-turn tool-call data. Multi-turn traces are automatically decomposed into per-turn training samples, where each sample contains the ground-truth conversation prefix and the expected tool call at that turn.

## When to Use LoRA + GRPO

**Use when you want to:**
- Improve a model's tool-calling accuracy without expensive API-based training
- Train on ground-truth tool-call or verifiable traces from stronger models (distillation)
- Scale RL training to larger models across multiple GPUs
- Fine-tune agents for specific tool-calling domains (retail, support, etc.)

**Works best when:**
- You have ground-truth tool-call or verifiable traces
- The task involves structured tool/function calling with verifiable outputs
- You want to train LoRA adapters (not full fine-tuning) for efficiency or agentic design
- You need fast iteration ($0 API cost, no user simulator required)

> **Note:** For supervised fine-tuning without RL, see [LoRA + SFT](/algorithms/lora).

## Quick Start

```python
from training_hub import lora_grpo

result = lora_grpo(
    model_path="Qwen/Qwen3-4B",
    data_path="./tool_call_traces.jsonl",
    ckpt_output_dir="./grpo_output",
    num_iterations=15,
    group_size=8,
    lora_r=32,
    lora_alpha=64,
)
```

### Data Format

Two data formats are supported: **multi-turn traces** (recommended) and **pre-processed single-turn samples**.

#### Multi-Turn Traces (Recommended)

A JSONL file where each line is a full tool-calling conversation. Multi-turn traces are automatically decomposed into per-turn training samples (see [Per-Turn Decomposition](#per-turn-decomposition) below).

```json
{
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Check weather alerts for California"},
    {"role": "assistant", "content": null, "tool_calls": [
      {"id": "call_abc123", "type": "function", "function": {"name": "get_alerts", "arguments": "{\"state\": \"CA\"}"}}
    ]},
    {"role": "tool", "tool_call_id": "call_abc123", "name": "get_alerts", "content": "{\"alerts\": [...]}"},
    {"role": "assistant", "content": "Here are the current weather alerts..."}
  ],
  "question": "Check weather alerts for California"
}
```

Tool definitions can be provided either as a top-level `tools` field or embedded in the system message (e.g., using Qwen's `<|im_system|>tool_declare<|im_middle|>...<|im_end|>` format — both are auto-detected).

Messages must use the **modern `tool_calls`/`tool` format** (not the deprecated `function_call`/`function` format). The `messages` field can be either a JSON array or a JSON-encoded string.

#### Pre-Processed Single-Turn Samples

Alternatively, provide pre-processed samples where each line is one training example:

```json
{
  "question": "Check weather alerts for California",
  "tools": [{"type": "function", "function": {"name": "get_alerts", "parameters": {...}}}],
  "target_tool_name": "get_alerts",
  "target_arguments": {"state": "CA"},
  "system_prompt": "You are a helpful assistant."
}
```

#### HuggingFace Datasets

HuggingFace datasets like `Agent-Ark/Toucan-1.5M` are also supported. Specify the dataset ID as `data_path` and the config as `data_config` (default: `"Qwen3"`).

## Backends

### ART Backend (Single GPU)

Best for fast iteration with small models (4B-8B) on a single GPU.

```python
result = lora_grpo(
    model_path="Qwen/Qwen3-4B",
    data_path="./traces.jsonl",
    ckpt_output_dir="./output",
    backend="art",
    num_iterations=15,
    prompt_batch_size=100,
    group_size=8,
    lora_r=32,
    lora_alpha=64,
    learning_rate=1e-5,
)
```

ART uses co-located vLLM + Unsloth GRPO on the same GPU with time-sharing: vLLM generates rollouts, then sleeps while Unsloth trains the LoRA adapter using its optimized GRPO implementation, then wakes for the next rollout.

#### Running in images without uv (FIPS)

By default, ART installs its managed vLLM runtime on demand with **uv**. Training
images ship without uv (its TLS stack, rustls/aws-lc-rs, is not FIPS-validated —
RHAI-19880), so in those images the runtime must be **pre-provisioned** and ART
pointed at it:

```python
result = lora_grpo(
    ...,
    backend="art",
    art_vllm_runtime_bin="/opt/art-vllm-runtime/.venv/bin/art-vllm-runtime-server",
)
```

`art_vllm_runtime_bin` is exported as `ART_VLLM_RUNTIME_BIN` in the training
process (setting the env var yourself works too). ART spawns that binary as the
inference server instead of installing the managed runtime, so uv is never
invoked.

Pre-provision the runtime once at **image build time** with plain `pip`:

1. ART bundles everything needed in `art/_vllm_runtime/`: a wheel
   (`art_vllm_runtime-*.whl`), a `pyproject.toml`, and a `uv.lock` describing the
   exact environment ART validated (a pinned vLLM wheel from
   `wheels.vllm.ai`, matching torch, transformers, flashinfer, and friends).
2. That lock uses uv `override-dependencies`, which pip's resolver cannot
   reproduce — but the pins are exact, so install them with `--no-deps`:

```bash
# venv in the layout ART expects: <root>/.venv/bin/art-vllm-runtime-server
python3.12 -m venv /opt/art-vllm-runtime/.venv
pip=/opt/art-vllm-runtime/.venv/bin/pip
# name==version (and name @ <url>) lines exported from art/_vllm_runtime/uv.lock
$pip install --no-deps -r art-vllm-runtime-pins.txt
$pip install --no-deps /path/to/site-packages/art/_vllm_runtime/art_vllm_runtime-*.whl
```

Alternatively, set `ART_VLLM_RUNTIME_PROJECT_ROOT=<root>` to a directory
containing that venv (both routes also work for merged-rollout-weights mode,
which discovers NCCL from the runtime env).

The `<root>/.venv/bin/art-vllm-runtime-server` layout matters: ART uses it to
locate the runtime venv, and the runtime carries **its own pinned vLLM** —
do not point `art_vllm_runtime_bin` at the vLLM installed in the training
environment. The runtime's patches target the vLLM version pinned in its lock;
other vLLM versions (e.g. a newer channel build) are not supported by the
bundled runtime and will fail at import.

If none of `art_vllm_runtime_bin`/`ART_VLLM_RUNTIME_BIN`,
`ART_VLLM_RUNTIME_PROJECT_ROOT`, or a previously installed managed runtime is
available **and** uv is not on `PATH`, `lora_grpo(..., backend="art")` fails
fast with an actionable message before the training subprocess starts.

### verl Backend (Multi GPU)

Best for scaling to larger models and production training across multiple GPUs.

```python
result = lora_grpo(
    model_path="Qwen/Qwen3-4B",
    data_path="./traces.jsonl",
    ckpt_output_dir="./output",
    backend="verl",
    n_gpus=4,
    num_iterations=3,
    group_size=4,
    lora_r=32,
    lora_alpha=64,
    learning_rate=1e-5,
)
```

verl uses FSDP for distributed LoRA training and vLLM for rollout generation, orchestrated by Ray. The model is sharded across GPUs during training and weights are synced to vLLM between iterations.

## Key Concepts

### GRPO (Group Relative Policy Optimization)

GRPO generates multiple rollouts (controlled by `group_size`) for each training sample and computes advantages relative to the group. This eliminates the need for a separate critic/value model (unlike PPO), reducing memory requirements.

### Per-Turn Decomposition

Multi-turn tool-call traces are decomposed into independent per-turn samples. A conversation with 5 tool calls becomes 5 training samples:

1. `[system, user] → tool_call_1` (no prior context)
2. `[system, user, gt_assistant_1, gt_tool_result_1] → tool_call_2`
3. `[system, user, gt_assistant_1, gt_tool_result_1, gt_assistant_2, gt_tool_result_2] → tool_call_3`
4. ...and so on

Each sample is scored independently using `tool_call_reward` (1.0 = correct name + args, 0.5 = correct name, 0.0 = wrong).

### Custom Reward Functions

You can provide your own reward function:

```python
def my_reward(response, expected_name, expected_args):
    # Your scoring logic
    return 1.0  # or 0.5, 0.0, etc.

result = lora_grpo(
    ...,
    reward_fn=my_reward,
)
```

For fully custom rollout logic (e.g., live environment interaction), provide a `rollout_fn`:

```python
async def my_rollout(model, task):
    client = model.openai_client()
    # ... your agentic loop ...
    trajectory = art.Trajectory(messages_and_choices=[...])
    trajectory.reward = compute_reward(...)
    return trajectory

result = lora_grpo(
    ...,
    rollout_fn=my_rollout,
    tasks=my_task_list,
)
```

> **Note:** Custom `rollout_fn` must be a top-level function (not a lambda or closure) due to subprocess pickling.

## Performance Tips

1. **Start with a small test** — Use `num_iterations=2, prompt_batch_size=10` to verify the pipeline works before long runs
2. **Match LoRA rank to model size** — r=16-32 for 4B models, r=64-128 for larger or MoE models
3. **Lower learning rate for stability** — 5e-6 to 1e-5 works well; higher rates cause oscillation
4. **Strip thinking blocks** — For Qwen3 models, ensure `<think>` blocks are stripped from conversation history during evaluation
5. **Watch for overfitting** — With small datasets (<2000 samples), training reward can climb while eval performance degrades. Use early stopping or fewer epochs.

## Installation

```bash
pip install training-hub[grpo]
```

This installs the GRPO backends (ART + verl) along with vLLM and training dependencies.

### With CUDA extras

If you also need CUDA-optimized kernels (for SFT or other algorithms), install extras
sequentially to avoid dependency solver conflicts:

```bash
# Install grpo first, then cuda
pip install training-hub[grpo]
pip install training-hub[cuda]
```

> **Note:** Installing `training-hub[grpo,cuda]` in a single command may fail due to
> transitive dependency conflicts between packages. Sequential installation allows the
> solver to pick compatible versions.

### Dependency notes

The `[grpo]` extras may pull in different dependency versions than other extras due to
verl and vLLM constraints. Key things to be aware of:

- **torch/vllm**: Versions are constrained by verl compatibility. Check verl's release notes for supported ranges.
- **flash-attn**: Must be installed after torch. If it breaks after a torch upgrade, reinstall with `pip install flash-attn --no-build-isolation`.
- **transformers**: Capped below a major version for trl/unsloth compatibility.

## Next Steps

**Learn more about LoRA + GRPO:**
- [`lora_grpo()` Function Reference](/api/functions/lora_grpo)
- [`LoRAGRPOAlgorithm` Class Reference](/api/classes/LoRAGRPOAlgorithm)
- [ART Backend](/api/backends/art-grpo)
- [verl Backend](/api/backends/verl)

**Related topics:**
- [Experiment Tracking & Logging](/guides/logging) — W&B and MLflow integration
- [LoRA + SFT](/algorithms/lora) — Supervised fine-tuning with LoRA (non-RL)
- [Data Preparation](/guides/data-preparation)
- [Extending the Framework](/guides/extending-framework)

**Working examples:**
- [Examples Directory](/examples/)
- [LoRA GRPO Example Script](https://github.com/Red-Hat-AI-Innovation-Team/training_hub/blob/main/examples/scripts/lora_grpo_example.py)
