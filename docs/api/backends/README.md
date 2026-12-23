# Backends Overview

Training Hub uses a pluggable backend architecture that separates algorithm logic from framework-specific implementation details. This allows you to choose the best training framework for your needs while maintaining a consistent API.

## What are Backends?

A **backend** is the underlying training framework that executes the actual model training. Each backend implementation:

- Handles framework-specific code (e.g., PyTorch training loops, distributed setup)
- Manages hardware utilization (GPU, multi-GPU, multi-node)
- Provides optimizations specific to that framework
- Implements the training logic for specific algorithms

## Available Backends

### InstructLab Training

**Class:** [`InstructLabTrainingSFTBackend`](/api/backends/instructlab-training)

**Algorithm Support:** SFT (Supervised Fine-Tuning)

**Package:** `instructlab-training`

**Use Case:** Production-grade supervised fine-tuning with robust distributed training support 

Features:
- Battle-tested distributed training
- Optimized for instruction-tuned models
- Full multi-node support via `torchrun`
- Comprehensive checkpointing and resumption

**Learn more:** [InstructLab Training Backend Documentation](/api/backends/instructlab-training)

### RHAI Innovation Mini-Trainer

**Class:** [`MiniTrainerOSFTBackend`](/api/backends/mini-trainer)

**Algorithm Support:** OSFT (Orthogonal Subspace Fine-Tuning)

**Package:** `rhai-innovation-mini-trainer`

**Use Case:** High-performance distributed training implementation of the OSFT algorithm.

Features:
- Specialized for OSFT algorithm
- Efficient orthogonal subspace computations
- Supports Liger kernels for performance
- Multi-GPU and multi-node capable

**Learn more:** [Mini-Trainer Backend Documentation](/api/backends/mini-trainer)

### Unsloth

**Class:** [`UnslothLoRABackend`](/api/backends/unsloth)

**Algorithm Support:** LoRA (Low-Rank Adaptation)

**Package:** `unsloth`

**Use Case:** Optimized parameter-efficient fine-tuning with LoRA

Features:
- 2x faster training compared to standard LoRA implementations
- 70% less VRAM usage
- QLoRA support with 4-bit quantization
- Single-GPU and multi-GPU support (data-parallel via torchrun, or model splitting via `enable_model_splitting`)
- Optimized for memory efficiency

**Learn more:** [Unsloth Backend Documentation](/api/backends/unsloth)

### ART (OpenPipe)

**Class:** [`ARTLoRAGRPOBackend`](/api/backends/art-grpo)

**Algorithm Support:** LoRA + GRPO

**Package:** `openpipe-art`

**Use Case:** Single-GPU LoRA + GRPO training for tool-calling agents

Features:
- Co-located vLLM inference + Unsloth LoRA training on a single GPU
- Structured tool-call generation via OpenAI-compatible API
- Built-in tool-call reward verification
- Fast iteration for small models (4B-8B)

**Learn more:** [ART Backend Documentation](/api/backends/art-grpo)

### verl (Volcano Engine RL)

**Class:** [`VeRLLoRAGRPOBackend`](/api/backends/verl)

**Algorithm Support:** LoRA + GRPO

**Package:** `verl`

**Use Case:** Multi-GPU distributed LoRA + GRPO training, scales to 70B+ models

Features:
- FSDP for distributed LoRA training across multiple GPUs
- vLLM rollout generation with co-located weight sharing
- Ray-based orchestration for scalable training
- Supports GRPO, Dr.GRPO, DAPO and other RL algorithms

**Learn more:** [verl Backend Documentation](/api/backends/verl)

### NeMo RL (GRPO on NeMo Gym)

**Class:** [`NeMoRLGymGRPOBackend`](/api/backends/nemo-rl)

**Algorithm Support:** LoRA + GRPO, GRPO

**Package:** none in training_hub's Python; runs from a NeMo RL v0.8.0 source checkout (`NEMO_RL_ROOT`, set up with `examples/scripts/setup_nemo_rl.sh`)

**Use Case:** GRPO on NeMo Gym 0.7.0 environments (multi-turn tool use, verifiers, judge-scored tasks)

Features:
- Environments, agent loop and rewards come from NeMo Gym, used unmodified
- Automodel / FSDP2 training with colocated vLLM generation
- LoRA or full fine-tuning, multi-GPU and multi-node
- Judge-model endpoints for environments scored by an LLM

**Learn more:** [NeMo RL Backend Documentation](/api/backends/nemo-rl)

## Backend Architecture

```mermaid
graph TD
    subgraph UserSpace["User Space"]
        A["User Code<br/>sft(), osft()"]
    end

    subgraph TrainingHub["Training Hub Framework"]
        B["Algorithm Layer<br/>SFTAlgorithm, OSFTAlgorithm"]
        C["Backend Layer<br/>InstructLab, Mini-Trainer"]
    end

    subgraph External["External Frameworks"]
        D["Training Framework<br/>PyTorch, Transformers, etc."]
    end

    A -->|"API call"| B
    B -->|"delegates"| C
    C -->|"executes via"| D

    style A fill:#e1f5ff,stroke:#0288d1,stroke-width:2px
    style B fill:#d4edda,stroke:#388e3c,stroke-width:2px
    style C fill:#fff3cd,stroke:#f57c00,stroke-width:2px
    style D fill:#f8d7da,stroke:#d32f2f,stroke-width:2px
    style UserSpace fill:#f0f8ff,stroke:#4682b4,stroke-width:2px
    style TrainingHub fill:#f0fff0,stroke:#228b22,stroke-width:2px
    style External fill:#fff5f5,stroke:#c62828,stroke-width:2px
```

## How Backends are Selected

### Automatic Selection (Default)

When you don't specify a backend, Training Hub uses the default backend for that algorithm:

```python
from training_hub import sft

# Uses default backend (instructlab-training)
result = sft(
    model_path="./model",
    data_path="./data.jsonl",
    ckpt_output_dir="./output",
    num_epochs=3,
    effective_batch_size=8,
    learning_rate=2e-5,
    max_seq_len=2048,
    max_tokens_per_gpu=45000
)
```

### Explicit Backend Selection

You can specify a backend explicitly using the `backend` parameter. In this example, we use the `instructlab-training` backend when invoking the `sft()` function.

```python
from training_hub import sft

# Explicitly use instructlab-training backend
result = sft(
    model_path="./model",
    data_path="./data.jsonl",
    ckpt_output_dir="./output",
    num_epochs=3,
    effective_batch_size=8,
    learning_rate=2e-5,
    max_seq_len=2048,
    max_tokens_per_gpu=45000,
    backend="instructlab-training"
)
```

### Using `create_algorithm()`

The `create_algorithm()` function is a factory function that creates an algorithm instance with a specified backend. In this example, we create an SFT algorithm instance with the `instructlab-training` backend.

```python
from training_hub import create_algorithm

# Create algorithm with specific backend
algorithm = create_algorithm("sft", backend_name="instructlab-training")
```

## Creating Custom Backends

You can create custom backends by inheriting from the [`Backend`](/api/classes/Backend) base class and implementing the `execute_training()` method.

**Example:**

```python
from training_hub import Backend, AlgorithmRegistry
from typing import Dict, Any

class MyCustomBackend(Backend):
    """Custom backend for a specific training framework."""

    def execute_training(self, algorithm_params: Dict[str, Any]) -> Any:
        """Execute training with custom framework."""
        # Your implementation here
        pass

# Register the backend
AlgorithmRegistry.register_backend("sft", "my_backend", MyCustomBackend)
```

See the [Extending the Framework Guide](/guides/extending-framework) for detailed instructions.

## Backend-Specific Parameters

Each backend may support additional parameters beyond the standard algorithm parameters. These can be passed via `**kwargs`:

```python
from training_hub import sft

result = sft(
    model_path="./model",
    data_path="./data.jsonl",
    ckpt_output_dir="./output",
    num_epochs=3,
    effective_batch_size=8,
    learning_rate=2e-5,
    max_seq_len=2048,
    max_tokens_per_gpu=45000,
    # Backend-specific parameter
    custom_optimization_flag=True
)
```

Check individual backend documentation for supported parameters:
- [InstructLab Training Parameters](/api/backends/instructlab-training#additional-parameters)
- [Mini-Trainer Parameters](/api/backends/mini-trainer#additional-parameters)

## Switching Backends

Training Hub's architecture makes it easy to switch between backends for the same algorithm:

```python
from training_hub import create_algorithm

# Try backend A
algo_a = create_algorithm("sft", backend_name="instructlab-training")
result_a = algo_a.train(model_path="./model", data_path="./data.jsonl", ckpt_output_dir="./out_a")

# Try backend B (when available)
# algo_b = create_algorithm("sft", backend_name="alternative_backend")
# result_b = algo_b.train(model_path="./model", data_path="./data.jsonl", ckpt_output_dir="./out_b")
```

## Performance Considerations

Different backends may have different performance characteristics:

- **Memory usage:** Some backends are more memory-efficient
- **Training speed:** Optimization levels vary between frameworks
- **Distributed scaling:** Multi-node efficiency differs
- **Hardware support:** GPU utilization and CUDA kernel optimizations

**Recommendation:** Start with the default backend for each algorithm, which represents the recommended choice for most use cases.

## See Also

- [**InstructLab Training Backend**](/api/backends/instructlab-training) - SFT backend documentation
- [**Mini-Trainer Backend**](/api/backends/mini-trainer) - OSFT backend documentation
- [**Unsloth Backend**](/api/backends/unsloth) - LoRA backend documentation
- [**Backend Base Class**](/api/classes/Backend) - Backend interface specification
- [**AlgorithmRegistry**](/api/classes/AlgorithmRegistry) - Registry for backends
- [**Extending the Framework**](/guides/extending-framework) - Creating custom backends
