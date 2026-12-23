# NeMo RL Backend (GRPO on NeMo Gym)

> LoRA or full-parameter GRPO on [NeMo Gym](https://github.com/NVIDIA-NeMo/Gym) environments, trained by [NeMo RL](https://github.com/NVIDIA-NeMo/RL).

## Overview

**Class:** `NeMoRLGymGRPOBackend`

**Algorithm Support:** LoRA + GRPO (`lora_grpo`), GRPO (`grpo`)

**Package:** none in training_hub's Python. NeMo RL runs from its own source checkout (`$NEMO_RL_ROOT`).

**Versions:** NeMo RL v0.8.0, NeMo Gym 0.7.0 (pinned as a submodule of NeMo RL v0.8.0)

NeMo Gym provides the environments: the task data, the agent loop that lets the model call tools, and the verifier that scores each rollout. It does not train. NeMo RL trains (Automodel / FSDP2 policy with colocated vLLM generation) and starts the Gym servers itself.

NeMo RL needs Python >= 3.13.14 and its own pinned stack, so training_hub does not import it. The backend writes a NeMo RL config, runs NeMo RL's unmodified `examples/nemo_gym/run_grpo_nemo_gym.py` as a subprocess inside the checkout, streams its output and writes per-step metrics to `training_metrics.jsonl`.

## Setup

NeMo RL is distributed as source only: the `nemo-rl` package on PyPI is an empty placeholder. Set it up once with the script in this repo:

```bash
examples/scripts/setup_nemo_rl.sh /path/to/nemo-rl
export NEMO_RL_ROOT=/path/to/nemo-rl
```

The script clones NeMo RL v0.8.0 with its submodules, checks that the Gym submodule is 0.7.x, creates NeMo RL's uv venv (`uv sync --locked --extra nemo_gym`) and builds the Ray worker venvs the backend uses (vLLM generation, Automodel policy, NeMo Gym). It needs `git`, `uv` and a CUDA toolkit, and is safe to rerun.

Some worker dependencies (`deep_ep`, `transformer-engine`) compile from source. If the worker build fails on missing headers (rdma-core, NCCL, cuDNN), put them on `CPATH` / `LIBRARY_PATH` and rerun the script.

Optional: set `NEMO_RL_PYTHON` to the python of a ready NeMo RL environment to launch with it instead of `uv run`.

## Usage

The environment name is all that is required: its public data is downloaded and collated with Gym's own `gym dataset collate`.

```python
from training_hub import lora_grpo

result = lora_grpo(
    model_path="Qwen/Qwen3-1.7B",
    gym_env="workplace_assistant",
    ckpt_output_dir="./grpo_gym_output",
    backend="nemo-rl",
    n_gpus=4,
    prompt_batch_size=32,
    group_size=8,
    temperature=1.0,
)
```

Full fine-tuning uses `grpo(..., backend="nemo-rl")` (or `lora_r=0`).

### Environments that need a judge model

Some environments score rollouts with an LLM judge. Serve the judge behind any OpenAI-compatible endpoint (e.g. `vllm serve` on spare GPUs) and pass it:

```python
result = lora_grpo(
    ...,
    gym_env="math_with_judge",
    judge_base_url="http://judge-host:8000/v1",
    judge_model_name="Qwen/Qwen3-8B",
    gym_overrides={"math_with_judge": {"resources_servers": {"math_with_judge": {"should_use_judge": True}}}},
)
```

`judge_api_key` is passed to Gym through the process environment and never written to the config file.

## Parameters

| Parameter | Description |
|---|---|
| `gym_env` | Gym environment name (e.g. `"workplace_assistant"`) or a Gym config YAML path. Required. |
| `data_path` / `val_data_path` | Gym JSONL (a file, or a directory with `train.jsonl` and `validation.jsonl`). Default: the environment's own data. |
| `tool_parser` / `reasoning_parser` | vLLM parsers. Default: picked from the model family (e.g. `hermes` / `qwen3` for Qwen3). |
| `enable_thinking` | Sent as `chat_template_kwargs.enable_thinking`. Default: `True`. |
| `judge_base_url` / `judge_model_name` / `judge_api_key` | Judge model endpoint for environments that need one. |
| `gym_overrides` | Dict deep-merged into the Gym config, for Gym fields not exposed as parameters. |
| `max_steps`, `saves_per_epoch`, `micro_batch_size` | Training length, checkpoint frequency, micro batch size. |
| `activation_checkpointing` | Recompute activations in the policy update's backward pass. Default: `False`. Turn it on when the policy update runs out of memory with long sequences (each micro batch packs up to `max_prompt_length + max_tokens` tokens). |
| GRPO / LoRA / vLLM / cluster | `learning_rate`, `prompt_batch_size`, `group_size`, `num_iterations`, `max_tokens`, `max_prompt_length`, `temperature`, `lora_r`, `lora_alpha`, `target_modules`, `gpu_memory_utilization`, `tensor_parallel_size`, `n_gpus`, `nnodes`, `mlflow_*`. |

Not supported (rollouts and rewards come from the Gym environment): `rollout_fn`, `tasks`, `reward_fn`. Ignored with a warning: `wandb_*`, `iteration_callback`.

## Outputs

In `ckpt_output_dir`:

- `nemo_rl_config.yaml`: the generated NeMo RL config
- `nemo_rl_training.log`: NeMo RL's full output
- `training_metrics.jsonl`: per-step loss, mean reward, generation length, step time and `max_steps`
- `checkpoints/step_N/`: NeMo RL checkpoints. With LoRA, `policy/weights/` holds a PEFT adapter (listed in the result's `adapter_checkpoints`). Full fine-tuning also writes a consolidated HF model at the final step.
- `gym_data/`: the collated environment data (when `data_path` is not given)

## Multi-node

`nnodes > 1` needs a Ray cluster spanning the nodes before training starts (e.g. NeMo RL's `ray.sub` on Slurm); run training_hub on the Ray head node.

## See Also

- [LoRA + GRPO](/algorithms/lora_grpo)
- [verl Backend](/api/backends/verl)
- [NeMo Gym](https://github.com/NVIDIA-NeMo/Gym) and [NeMo RL](https://github.com/NVIDIA-NeMo/RL)
