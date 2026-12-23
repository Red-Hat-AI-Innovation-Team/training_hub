<!-- docs/_sidebar.md -->

* [Home](/)

* Getting Started
  * [Installation](/#installation)
  * [Quick Start](/#getting-started)
  * [Support Matrix](/#support-matrix)
  * [Supported Backends](/#supported-backends)

* Algorithms
  * [SFT - Supervised Fine-Tuning](/algorithms/sft)
  * [OSFT - Orthogonal Subspace Fine-Tuning](/algorithms/osft)
  * [LoRA - Low-Rank Adaptation](/algorithms/lora)
  * [LoRA + GRPO - Adapter RLVR](/algorithms/lora_grpo)
  * [GRPO - Full Fine-Tuning RLVR](/algorithms/grpo)
  * [GEPA - Prompt Optimization](/algorithms/gepa)
  * [Embedding SFT - Semantic Routing](/algorithms/embedding_sft)
  * [Classifier SFT - Classification Head](/algorithms/classifier_sft)

* API Reference
  * [API Overview](/api/)
  * Functions
    * [sft()](/api/functions/sft)
    * [osft()](/api/functions/osft)
    * [lora_sft()](/api/functions/lora_sft)
    * [lora_grpo()](/api/functions/lora_grpo)
    * [grpo()](/api/functions/grpo)
    * [gepa()](/api/functions/gepa)
    * [embedding_sft()](/api/functions/embedding_sft)
    * [classifier_sft()](/api/functions/classifier_sft)
    * [create_algorithm()](/api/functions/create-algorithm)
  * Classes
    * [Algorithm](/api/classes/Algorithm)
    * [Backend](/api/classes/Backend)
    * [SFTAlgorithm](/api/classes/SFTAlgorithm)
    * [OSFTAlgorithm](/api/classes/OSFTAlgorithm)
    * [LoRASFTAlgorithm](/api/classes/LoRASFTAlgorithm)
    * [LoRAGRPOAlgorithm](/api/classes/LoRAGRPOAlgorithm)
    * [GEPAAlgorithm](/api/classes/GEPAAlgorithm)
    * [EmbeddingSFTAlgorithm](/api/classes/EmbeddingSFTAlgorithm)
    * [ClassifierSFTAlgorithm](/api/classes/ClassifierSFTAlgorithm)
    * [PEFTExtender](/api/classes/PEFTExtender)
    * [LoRAPEFTExtender](/api/classes/LoRAPEFTExtender)
    * [AlgorithmRegistry](/api/classes/AlgorithmRegistry)
  * Backends
    * [Overview](/api/backends/)
    * [InstructLab Training](/api/backends/instructlab-training)
    * [Mini-Trainer](/api/backends/mini-trainer)
    * [Unsloth](/api/backends/unsloth)
    * [ART (GRPO)](/api/backends/art-grpo)
    * [verl (GRPO)](/api/backends/verl)
    * [NeMo RL (GRPO on NeMo Gym)](/api/backends/nemo-rl)
    * [GEPA (Prompt Optimization)](/api/backends/gepa)
    * [SentenceTransformers (Embedding)](/api/backends/embedding_sft)
    * [HuggingFace Transformers (Classifier)](/api/backends/classifier_sft)
  * [Data Formats](/api/data-formats)

* Guides
  * [Experiment Tracking & Logging](/guides/logging)
  * [Validation Loss](/guides/validation-loss)
  * [Distributed Training](/guides/distributed-training)
  * [JIT Preemption Checkpointing](/guides/jit-checkpointing)
  * [Data Preparation](/guides/data-preparation)
  * [Continual Pretraining](/guides/continual-pretraining)
  * [Runtime Estimates](/guides/runtime-estimates)
  * [Troubleshooting](/guides/troubleshooting)
  * [Extending the Framework](/guides/extending-framework)

* Examples
  * [Examples Overview](/examples/)

* Reference
  * [Development Guide](/DEVELOPING)
  * [GitHub Repository](https://github.com/Red-Hat-AI-Innovation-Team/training_hub)
  * [PyPI Package](https://pypi.org/project/training-hub/)
