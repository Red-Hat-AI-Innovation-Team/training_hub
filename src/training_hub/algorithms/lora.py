import json
import logging
import os
from typing import Any, Dict, List, Optional, Type, Union
from pathlib import Path

from . import Algorithm, Backend, AlgorithmRegistry
from .sft import SFTAlgorithm
from .peft_extender import LoRAPEFTExtender, get_lora_parameters, apply_lora_defaults
from training_hub import utils
from training_hub.callbacks import TrainingHubCallback, merge_default_callbacks
from training_hub.checkpoint_utils import apply_native_jit_params

# TrainerCallback import - transformers is required for LoRA functionality
from transformers import TrainerCallback

logger = logging.getLogger(__name__)


class JSONLLoggingCallback(TrainerCallback):
    """
    Custom callback to write training metrics to JSONL format.

    This provides consistency with SFT/OSFT backends which output training_metrics.jsonl.
    Writes live metrics during training, not just at the end.
    """

    def __init__(self, output_dir: str):
        """
        Initialize the callback.

        Args:
            output_dir: Directory where training_metrics.jsonl will be written
        """
        self.output_file = os.path.join(output_dir, 'training_metrics.jsonl')
        # Ensure directory exists
        os.makedirs(output_dir, exist_ok=True)

    def on_log(self, args, state, control, logs=None, **kwargs):
        """
        Called when trainer logs metrics.

        Writes entries in the same format as SFT/OSFT:
        {"step": 1, "loss": 4.2727, "epoch": 0.015625, "learning_rate": 2e-6, "max_steps": 1000}
        """
        if logs is None:
            return

        # Only write from global rank 0 to avoid duplicate entries in distributed training
        if not state.is_world_process_zero:
            return

        # Create entry with consistent format
        entry = {
            "step": state.global_step,
            "epoch": state.epoch,
            "max_steps": state.max_steps,
        }

        # Add metrics from logs (loss, learning_rate, etc.)
        for key, value in logs.items():
            # Skip keys that already exist to avoid overwriting our structured data
            if key in entry:
                continue
            # Convert numpy/torch values to Python types for JSON serialization
            if hasattr(value, 'item'):
                entry[key] = value.item()
            else:
                entry[key] = value

        # Write to JSONL file
        with open(self.output_file, 'a') as f:
            f.write(json.dumps(entry) + '\n')
            f.flush()  # Ensure immediate write for real-time monitoring


class UnslothLoRABackend(Backend):
    """Unsloth backend for LoRA algorithm with performance optimizations."""

    @staticmethod
    def _is_vlm_architecture(model: Any) -> bool:
        """Detect whether a model uses a VLM (vision-language) architecture.

        VLM models like Mistral3ForConditionalGeneration require different
        training configuration even when fine-tuned with text-only data.

        Detection logic:
        1. If any architecture name ends with 'ForConditionalGeneration', it's a VLM.
        2. If any architecture name ends with 'ForCausalLM', it's NOT a VLM — even
           if the config has a vision_config attribute (e.g. Qwen3_5Config always
           has vision_config as a composite config, but Qwen3_5ForCausalLM is a
           text-only CausalLM model).
        3. Fall back to checking for vision_config only when no architecture name
           provides a clear signal.

        Args:
            model: The loaded model to check.

        Returns:
            True if the model has a VLM architecture, False otherwise.
        """
        config = getattr(model, 'config', None)
        if config is None:
            return False
        architectures = getattr(config, 'architectures', []) or []
        # Architecture name is the most reliable signal
        if any(arch.endswith('ForConditionalGeneration') for arch in architectures):
            return True
        # If it's explicitly a CausalLM, it's not a VLM — even if the composite
        # config happens to carry a vision_config attribute
        if any(arch.endswith('ForCausalLM') for arch in architectures):
            return False
        # Fallback: check for vision_config when architecture name is ambiguous
        return hasattr(config, 'vision_config')

    def execute_training(self, algorithm_params: Dict[str, Any]) -> Any:
        """Execute LoRA training using Unsloth optimizations."""
        try:
            from unsloth import FastModel, FastLanguageModel  # noqa: F401
            from trl import SFTTrainer, SFTConfig
            from transformers import TrainingArguments
        except ImportError as e:
            # Handle common import issues with specific guidance
            error_msg = str(e).lower()
            if "unsloth" in error_msg:
                raise ImportError(
                    "Unsloth is not available. Install with:\n"
                    "pip install 'training-hub[lora]'"
                ) from e
            elif "trl" in error_msg:
                raise ImportError(
                    "TRL is required for Unsloth LoRA training. Install with:\n"
                    "pip install 'training-hub[lora]'"
                ) from e
            else:
                raise ImportError(
                    f"Failed to import dependencies for Unsloth backend: {e}\n"
                    "Install LoRA dependencies with: pip install 'training-hub[lora]'"
                ) from e

        # Use all parameters as training parameters
        # Note: Torchrun parameters (nproc_per_node, etc.) are handled by the torchrun launcher,
        # not by the Python training code. The training code auto-detects distributed environment
        # via environment variables (WORLD_SIZE, LOCAL_RANK, etc.) set by torchrun.
        training_params = algorithm_params

        # Unsloth multi-GPU setup: Let Accelerate/torchrun handle distributed training
        # No custom distributed initialization needed - Unsloth works with standard PyTorch DDP

        # Load model with Unsloth optimizations
        model, tokenizer_or_processor = self._load_unsloth_model(training_params)

        # Detect VLM architecture (e.g., Mistral3ForConditionalGeneration)
        is_vlm = self._is_vlm_architecture(model)
        supports_grad_ckpt = getattr(model, 'supports_gradient_checkpointing', False)

        # Apply LoRA with Unsloth optimizations
        model = self._apply_lora_config(model, training_params, supports_grad_ckpt)

        # Prepare dataset (VLMs skip preprocessing — the data collator handles it)
        train_dataset = self._prepare_dataset(
            training_params, tokenizer_or_processor, is_vlm=is_vlm
        )

        # Optional eval set (enables HF on_evaluate / TrainingHubCallback.on_evaluate)
        eval_dataset = None
        if training_params.get('eval_data_path'):
            eval_params = dict(training_params)
            eval_params['data_path'] = training_params['eval_data_path']
            eval_dataset = self._prepare_dataset(
                eval_params, tokenizer_or_processor, is_vlm=is_vlm
            )
        elif training_params.get('eval_steps') is not None:
            logger.warning(
                "eval_steps=%s was set but eval_data_path is not provided; "
                "evaluation will be skipped.",
                training_params['eval_steps'],
            )

        # Configure training arguments
        training_args = self._build_training_args(
            training_params,
            is_vlm=is_vlm,
            supports_grad_ckpt=supports_grad_ckpt,
            has_eval=eval_dataset is not None,
        )

        # Build SFTTrainer with VLM-specific or standard configuration
        trainer_kwargs = {
            'model': model,
            'processing_class': tokenizer_or_processor,
            'train_dataset': train_dataset,
            'args': training_args,
        }
        if eval_dataset is not None:
            trainer_kwargs['eval_dataset'] = eval_dataset

        if is_vlm:
            try:
                from unsloth import UnslothVisionDataCollator
            except ImportError as e:
                raise ImportError(
                    "UnslothVisionDataCollator is required for VLM LoRA training.\n"
                    "Install or upgrade with: pip install 'training-hub[lora]'"
                ) from e

            trainer_kwargs['data_collator'] = UnslothVisionDataCollator(
                model=model,
                processor=tokenizer_or_processor,
                max_seq_length=training_params.get('max_seq_len', 2048),
            )

        trainer = SFTTrainer(**trainer_kwargs)

        # Add custom callback for JSONL logging (consistent with SFT/OSFT backends)
        jsonl_callback = JSONLLoggingCallback(training_params['ckpt_output_dir'])
        trainer.add_callback(jsonl_callback)

        # Add user-provided TrainingHub callbacks (adapted to HuggingFace)
        hub_callbacks = training_params.get('callbacks') or []
        if hub_callbacks:
            from training_hub.adapters.unsloth import adapt_hub_callbacks
            from training_hub.callbacks import TrainingHubControl

            hub_control = TrainingHubControl()
            for hf_cb in adapt_hub_callbacks(hub_callbacks, hub_control=hub_control):
                trainer.add_callback(hf_cb)

        from training_hub.checkpoint_manager import (
            maybe_restore_checkpoint,
            raise_pending_upload_error,
            shutdown_upload_worker,
            storage_uri,
        )
        from training_hub.checkpoint_utils import (
            HF_LAYOUT,
            find_latest_valid_checkpoint,
            jit_checkpoint_enabled,
        )

        output_dir = training_params['ckpt_output_dir']
        # HF layout only, both for the restore gate and the resume path: an
        # unrelated native full-state dir must not suppress the download.
        maybe_restore_checkpoint(output_dir, layouts=(HF_LAYOUT,))
        # Remote storage is an explicit opt-in to checkpoint persistence, so it
        # implies resume even without the JIT flag; restoring a checkpoint and
        # then ignoring it would silently retrain from step 0.
        resume_path = None
        if storage_uri() or jit_checkpoint_enabled(
            training_params.get("enable_jit_checkpoint"), output_dir
        ):
            resume_path = find_latest_valid_checkpoint(
                output_dir, layouts=(HF_LAYOUT,)
            )
            # The resume decision was previously silent, so a run that picked up
            # mid-training looked identical to one starting fresh.
            if resume_path:
                logger.info("Resuming training from checkpoint: %s", resume_path)
            else:
                logger.info(
                    "No valid checkpoint under %s; training starts from step 0",
                    output_dir,
                )

        # Execute training with error handling for known Unsloth issues
        try:
            try:
                trainer.train(resume_from_checkpoint=resume_path)
            except AssertionError as e:
                if "wrong number of dimensions" in str(e) and "int8_mixed_scaled_mm" in str(e):
                    raise RuntimeError(
                        f"❌ Unsloth 8-bit quantization compatibility issue detected.\n"
                        f"This is a known issue with Unsloth + 8-bit quantization + some model architectures.\n"
                        f"See: https://github.com/unslothai/unsloth/issues/3501\n\n"
                        f"💡 Recommended solutions:\n"
                        f"• Try 4-bit quantization instead: load_in_4bit=True, load_in_8bit=False\n"
                        f"• Use standard training without quantization: load_in_4bit=False, load_in_8bit=False\n"
                        f"• Update Unsloth to the latest version in case this issue is fixed\n\n"
                        f"Original error: {e}"
                    ) from e
                raise

            # Save model
            if training_params.get('save_model', True):
                trainer.save_model(training_params['ckpt_output_dir'])
                tokenizer_or_processor.save_pretrained(training_params['ckpt_output_dir'])

            result = {
                'model': model,
                'tokenizer': tokenizer_or_processor,
                'trainer': trainer
            }
        finally:
            shutdown_upload_worker()
        # Callback adapters isolate hook exceptions, so an upload failure is
        # surfaced here instead: the run must not finish green with no mirror.
        raise_pending_upload_error()
        return result

    @staticmethod
    def _is_vlm_model_id(model_path: str, trust_remote_code: bool = False) -> bool:
        """Check if a model ID points to a VLM architecture before loading.

        Uses the HuggingFace config to detect architecture without loading
        the full model weights, so we can choose the right Unsloth loader.
        """
        try:
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(
                model_path, trust_remote_code=trust_remote_code
            )
            architectures = getattr(config, 'architectures', []) or []
            if any(a.endswith('ForConditionalGeneration') for a in architectures):
                return True
            if any(a.endswith('ForCausalLM') for a in architectures):
                return False
            return hasattr(config, 'vision_config')
        except (OSError, ValueError, KeyError):
            return False

    _mamba_kernels_initialized = False

    @classmethod
    def _use_local_mamba_kernels(cls):
        """Pre-populate transformers Hub kernel cache with local packages.

        Without this, transformers downloads pre-built hub kernels for
        mamba-ssm and causal-conv1d. The hub builds lack cpp_functions,
        causing 'causal_conv1d_cuda is not available' errors at runtime.
        """
        if cls._mamba_kernels_initialized:
            return
        try:
            import causal_conv1d
            import mamba_ssm
            from mamba_ssm.ops.triton.selective_state_update import selective_state_update
            from mamba_ssm.ops.triton.ssd_combined import (
                mamba_chunk_scan_combined,
                mamba_split_conv1d_scan_combined,
            )
            from transformers.integrations.hub_kernels import _KERNEL_MODULE_MAPPING

            mamba_ssm.selective_state_update = selective_state_update
            mamba_ssm.mamba_chunk_scan_combined = mamba_chunk_scan_combined
            mamba_ssm.mamba_split_conv1d_scan_combined = mamba_split_conv1d_scan_combined

            _KERNEL_MODULE_MAPPING["causal-conv1d"] = causal_conv1d
            _KERNEL_MODULE_MAPPING["mamba-ssm"] = mamba_ssm
            cls._mamba_kernels_initialized = True
        except Exception as e:
            # Runtime images may ship a broken mamba_ssm/tilelang/tvm stack that
            # raises OSError/RuntimeError (not ImportError) on import. Non-Mamba
            # models (e.g. Qwen2.5) do not need these kernels.
            logger.debug(
                "Skipping local mamba kernel preload (%s: %s)",
                type(e).__name__,
                e,
            )

    def _load_unsloth_model(self, params: Dict[str, Any]) -> tuple:
        """Load model with Unsloth optimizations.

        Uses FastLanguageModel for text-only models (faster monkey-patched
        forward methods) and FastModel for VLMs (handles vision architectures
        and returns a processor instead of a plain tokenizer).

        Returns:
            Tuple of (model, tokenizer_or_processor).
        """
        trust_remote_code = params.get('trust_remote_code', False)
        self._use_local_mamba_kernels()
        is_vlm = self._is_vlm_model_id(params['model_path'], trust_remote_code)

        if is_vlm:
            from unsloth import FastModel as _Loader
        else:
            from unsloth import FastLanguageModel as _Loader

        # Determine quantization settings - only use if explicitly requested by user
        load_in_4bit = params.get('load_in_4bit', False)
        load_in_8bit = params.get('load_in_8bit', False)

        # Handle device placement for multi-GPU training
        device_map_config = {}
        if params.get('enable_model_splitting', False):
            # Use balanced device mapping for large models
            device_map_config['device_map'] = "balanced"
        elif 'LOCAL_RANK' in os.environ:
            # For DDP training, explicitly set device based on LOCAL_RANK
            from training_hub.utils import get_accelerator_module
            local_rank = int(os.environ['LOCAL_RANK'])
            accelerator = get_accelerator_module()
            if accelerator is not None:
                accelerator.set_device(local_rank)
            device_map_config['device_map'] = {"": local_rank}

        # Configure quantization options - only add BitsAndBytes parameters if explicitly provided
        quantization_kwargs = {}
        if load_in_4bit:
            # Only add BitsAndBytes-specific parameters if they were explicitly set by the user
            if 'bnb_4bit_quant_type' in params:
                quantization_kwargs['bnb_4bit_quant_type'] = params['bnb_4bit_quant_type']
            if 'bnb_4bit_compute_dtype' in params:
                quantization_kwargs['bnb_4bit_compute_dtype'] = params['bnb_4bit_compute_dtype']
            if 'bnb_4bit_use_double_quant' in params:
                quantization_kwargs['bnb_4bit_use_double_quant'] = params['bnb_4bit_use_double_quant']

        # Check if model supports gradient checkpointing before loading.
        # Unsloth's from_pretrained enables it by default, which crashes
        # models that don't support it (e.g. NemotronH).
        from transformers import AutoConfig, AutoModelForCausalLM
        _supports_gc = False
        try:
            _cfg = AutoConfig.from_pretrained(
                params['model_path'], trust_remote_code=trust_remote_code
            )
            _model_cls = AutoModelForCausalLM._model_mapping[type(_cfg)]
            _supports_gc = getattr(_model_cls, 'supports_gradient_checkpointing', True)
        except Exception:
            pass

        model, tokenizer_or_processor = _Loader.from_pretrained(
            model_name=params['model_path'],
            max_seq_length=params.get('max_seq_len', 2048),
            dtype=None,
            load_in_4bit=load_in_4bit,
            load_in_8bit=load_in_8bit,
            trust_remote_code=trust_remote_code,
            use_gradient_checkpointing="unsloth" if _supports_gc else False,
            **quantization_kwargs,
            **device_map_config,
        )

        return model, tokenizer_or_processor

    def _apply_lora_config(self, model, params: Dict[str, Any],
                           supports_grad_ckpt: bool = True):
        """Apply LoRA configuration using Unsloth optimizations."""
        from unsloth import FastModel

        target_modules = params.get('target_modules')

        lora_config = {
            'r': params.get('lora_r', 16),
            'target_modules': target_modules,
            'lora_alpha': params.get('lora_alpha', 32),
            'lora_dropout': params.get('lora_dropout', 0.0),
            'bias': "none",
            'use_gradient_checkpointing': "unsloth" if supports_grad_ckpt else False,
            'random_state': params.get('seed', 3407),
            'use_rslora': params.get('use_rslora', False),
        }

        # Add VLM-specific parameters for vision-language model architectures
        if self._is_vlm_architecture(model):
            lora_config['finetune_vision_layers'] = params.get(
                'finetune_vision_layers', False
            )
            lora_config['finetune_language_layers'] = params.get(
                'finetune_language_layers', True
            )

        # Add optional advanced parameters if specified
        if params.get('loftq_config') is not None:
            lora_config['loftq_config'] = params.get('loftq_config')
        if params.get('use_dora') is not None:
            lora_config['use_dora'] = params.get('use_dora')
        if params.get('init_lora_weights') is not None:
            lora_config['init_lora_weights'] = params.get('init_lora_weights')
        if params.get('rank_pattern') is not None:
            lora_config['rank_pattern'] = params.get('rank_pattern')
        if params.get('alpha_pattern') is not None:
            lora_config['alpha_pattern'] = params.get('alpha_pattern')

        model = FastModel.get_peft_model(model, **lora_config)

        return model

    def _prepare_dataset(self, params: Dict[str, Any], tokenizer,
                         is_vlm: bool = False) -> Any:
        """Prepare dataset for training.

        Args:
            params: Training parameters including data_path and dataset_type.
            tokenizer: Tokenizer or processor for the model.
            is_vlm: If True, skip chat template preprocessing since the
                UnslothVisionDataCollator handles it.
        """
        from training_hub.utils import load_training_dataset, normalize_messages_column

        # Load dataset (auto-detects jsonl/json/parquet/csv, HF-name fallback).
        dataset = load_training_dataset(params['data_path'])

        # For VLMs, the UnslothVisionDataCollator handles chat template
        # application and tokenization, so return the raw dataset
        if is_vlm:
            return dataset

        # Handle different dataset formats
        dataset_type = params.get('dataset_type', 'chat_template')

        if dataset_type == 'chat_template':
            # Convert messages format using chat template
            messages_field = params.get('field_messages', 'messages')

            # CSV/parquet sources may serialize each conversation as a JSON
            # string; decode to a list of message dicts before templating.
            dataset = normalize_messages_column(dataset, messages_field)

            def format_chat_template(examples):
                # examples[messages_field] is a list of conversations (batched)
                texts = []
                for conversation in examples[messages_field]:
                    text = tokenizer.apply_chat_template(
                        conversation,
                        tokenize=False,
                        add_generation_prompt=False
                    )
                    texts.append(text)
                return {"text": texts}

            dataset = dataset.map(format_chat_template, batched=True)

        elif dataset_type == 'alpaca':
            # Convert alpaca format to text
            instruction_field = params.get('field_instruction', 'instruction')
            input_field = params.get('field_input', 'input')
            output_field = params.get('field_output', 'output')

            def format_alpaca(examples):
                texts = []
                for i in range(len(examples[instruction_field])):
                    instruction = examples[instruction_field][i]
                    input_text = examples.get(input_field, [''] * len(examples[instruction_field]))[i]
                    output = examples[output_field][i]

                    if input_text:
                        text = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n{output}"
                    else:
                        text = f"### Instruction:\n{instruction}\n\n### Response:\n{output}"
                    texts.append(text)
                return {"text": texts}

            dataset = dataset.map(format_alpaca, batched=True)

        elif dataset_type == 'passthrough':
            # Pass dataset through without any preprocessing - user handles all formatting
            # Useful for pre-tokenized data, custom formats, or when users want full control
            pass

        return dataset


    def _build_training_args(self, params: Dict[str, Any],
                             is_vlm: bool = False,
                             supports_grad_ckpt: bool = True,
                             has_eval: bool = False):
        """Build training arguments for SFTTrainer using SFTConfig.

        Args:
            params: Training Hub parameter dict.
            is_vlm: Whether the model is a vision-language architecture.
            supports_grad_ckpt: Whether the model supports gradient checkpointing.
            has_eval: Whether an eval dataset is available (enables eval_strategy).

        Returns:
            Configured ``SFTConfig`` instance for ``SFTTrainer``.
        """
        from trl import SFTConfig

        # Populate logging params from environment variables if not explicitly set
        if not params.get('mlflow_tracking_uri'):
            params['mlflow_tracking_uri'] = os.environ.get('MLFLOW_TRACKING_URI')
        if not params.get('mlflow_experiment_name'):
            params['mlflow_experiment_name'] = os.environ.get('MLFLOW_EXPERIMENT_NAME')
        if not params.get('mlflow_run_name'):
            params['mlflow_run_name'] = os.environ.get('MLFLOW_RUN_NAME')
        if not params.get('wandb_project'):
            params['wandb_project'] = os.environ.get('WANDB_PROJECT')
        if not params.get('wandb_entity'):
            params['wandb_entity'] = os.environ.get('WANDB_ENTITY')
        if not params.get('wandb_run_name'):
            params['wandb_run_name'] = os.environ.get('WANDB_RUN_NAME')

        # Calculate steps and batch sizes
        num_epochs = params.get('num_epochs', 3)

        # Determine actual number of GPUs being used
        from training_hub.utils import get_accelerator_module
        accelerator = get_accelerator_module()

        # If we're in a distributed environment, use world size
        if 'WORLD_SIZE' in os.environ:
            num_gpus = int(os.environ['WORLD_SIZE'])
        elif accelerator is not None:
            # Otherwise use the specified nproc_per_node or 1
            num_gpus = params.get('nproc_per_node', 1)
            if isinstance(num_gpus, str):
                num_gpus = accelerator.device_count() if num_gpus == 'auto' else 1
            # But don't use more GPUs than we're actually planning to use
            if num_gpus > 1 and ('RANK' not in os.environ and 'LOCAL_RANK' not in os.environ):
                # Single process mode - only using 1 GPU
                num_gpus = 1
        else:
            num_gpus = 1

        # Handle batch size calculation: effective_batch_size = micro_batch_size * gradient_accumulation_steps * num_gpus
        effective_batch_size = params.get('effective_batch_size')
        gradient_accumulation_steps = params.get('gradient_accumulation_steps', 1)

        if effective_batch_size is not None:
            batch_size_multiple = gradient_accumulation_steps * num_gpus
            if effective_batch_size % batch_size_multiple != 0:
                lower = (
                    effective_batch_size // batch_size_multiple * batch_size_multiple
                )
                upper = lower + batch_size_multiple
                suggested = f"{lower} or {upper}" if lower else str(upper)
                raise ValueError(
                    f"effective_batch_size ({effective_batch_size}) must be divisible by "
                    f"gradient_accumulation_steps ({gradient_accumulation_steps}) * "
                    f"num_gpus ({num_gpus}) = {batch_size_multiple}. "
                    f"Try effective_batch_size={suggested}."
                )
            # Calculate micro_batch_size from effective_batch_size
            micro_batch_size = max(1, effective_batch_size // batch_size_multiple)
        else:
            # Use provided micro_batch_size or default
            micro_batch_size = params.get('micro_batch_size', 2)

        training_args = SFTConfig(
            output_dir=params['ckpt_output_dir'],
            max_length=params.get('max_seq_len', 2048),
            num_train_epochs=num_epochs,
            per_device_train_batch_size=micro_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            gradient_checkpointing=supports_grad_ckpt,
            learning_rate=params.get('learning_rate', 2e-4),
            weight_decay=params.get('weight_decay', 0.01),
            fp16=params.get('fp16', False),
            bf16=params.get('bf16', True),
            max_grad_norm=params.get('max_grad_norm', 0.3),
            warmup_steps=params.get('warmup_steps', 10),
            lr_scheduler_type=params.get('lr_scheduler', 'linear'),

            # Logging
            logging_steps=params.get('logging_steps', 1),
            logging_dir=params.get('tensorboard_log_dir'),
            save_steps=params.get('save_steps', 500),
            eval_strategy="steps" if has_eval else "no",
            eval_steps=params.get('eval_steps', 500),
            save_total_limit=params.get('save_total_limit', 3),
            per_device_eval_batch_size=params.get(
                'per_device_eval_batch_size',
                micro_batch_size,
            ),

            # Performance optimizations
            dataloader_pin_memory=False,  # Unsloth recommendation
            remove_unused_columns=False,  # Required for custom datasets

            # Multi-GPU / DDP configuration (required by Unsloth for multi-GPU)
            ddp_find_unused_parameters=False,  # Required for Unsloth DDP

            # Packing configuration — must be in SFTConfig (not SFTTrainer kwargs)
            # so trl 1.x validates padding_free + packing together correctly
            packing=False if is_vlm else params.get('sample_packing', True),
            packing_strategy="bfd",

            # Chat template and conversation handling
            dataset_text_field="" if is_vlm else "text",
            # assistant_only_loss requires a conversational dataset (messages format).
            # Our backend pre-renders messages to a "text" column via apply_chat_template,
            # so the dataset is no longer conversational — TRL 1.x rejects True here.
            assistant_only_loss=False,

            # Logging configuration - use loggers list if provided, otherwise fallback to wandb_project
            report_to=self._get_report_to(params),
            # Use wandb_run_name or mlflow_run_name for the HuggingFace Trainer run_name
            # (used by both wandb and MLflow integrations)
            run_name=params.get('wandb_run_name') or params.get('mlflow_run_name'),
        )

        # VLMs need to skip TRL's dataset preparation (collator handles it)
        if is_vlm:
            training_args.dataset_kwargs = {"skip_prepare_dataset": True}

        # Set Weights & Biases project and entity via environment variables if provided
        if params.get('wandb_project'):
            os.environ['WANDB_PROJECT'] = params.get('wandb_project')
            if params.get('wandb_entity'):
                os.environ['WANDB_ENTITY'] = params.get('wandb_entity')

        # Set MLflow tracking URI and related config if provided
        if params.get('mlflow_tracking_uri'):
            os.environ['MLFLOW_TRACKING_URI'] = params.get('mlflow_tracking_uri')
        if params.get('mlflow_experiment_name'):
            os.environ['MLFLOW_EXPERIMENT_NAME'] = params.get('mlflow_experiment_name')
        if params.get('mlflow_run_name'):
            os.environ['MLFLOW_RUN_NAME'] = params.get('mlflow_run_name')

        return training_args

    def _get_report_to(self, params: Dict[str, Any]) -> Optional[Union[str, List[str]]]:
        """Determine which loggers to report to based on config params."""
        # Auto-detect loggers from their config parameters
        detected = []
        if (
            params.get('wandb_project')
            or params.get('wandb_run_name')
            or params.get('wandb_entity')
            or os.environ.get('WANDB_PROJECT')
        ):
            detected.append("wandb")
        if (
            params.get('mlflow_tracking_uri')
            or params.get('mlflow_experiment_name')
            or params.get('mlflow_run_name')
            or os.environ.get('MLFLOW_TRACKING_URI')
            or os.environ.get('MLFLOW_EXPERIMENT_NAME')
        ):
            detected.append("mlflow")
        if params.get('tensorboard_log_dir'):
            detected.append("tensorboard")

        if detected:
            return detected if len(detected) > 1 else detected[0]
        return "none"




class LoRASFTAlgorithm(Algorithm):
    """LoRA + SFT algorithm combining Supervised Fine-Tuning with LoRA parameter-efficient training."""

    def __init__(self, backend: Backend, **kwargs):
        self.backend = backend
        self.config = kwargs
        self.peft_extender = LoRAPEFTExtender()

    def train(self,
              model_path: str,
              data_path: str,
              ckpt_output_dir: str,
              # SFT parameters (inherited from SFT algorithm)
              num_epochs: Optional[int] = None,
              effective_batch_size: Optional[int] = None,
              learning_rate: Optional[float] = None,
              max_seq_len: Optional[int] = None,
              max_tokens_per_gpu: Optional[int] = None,
              data_output_dir: Optional[str] = None,
              save_samples: Optional[int] = None,
              warmup_steps: Optional[int] = None,
              accelerate_full_state_at_epoch: Optional[bool] = None,
              checkpoint_at_epoch: Optional[bool] = None,
              # LoRA-specific parameters (from PEFT extender)
              lora_r: Optional[int] = None,
              lora_alpha: Optional[int] = None,
              lora_dropout: Optional[float] = None,
              target_modules: Optional[List[str]] = None,
              use_rslora: Optional[bool] = None,
              use_dora: Optional[bool] = None,
              init_lora_weights: Optional[Union[bool, str]] = None,
              rank_pattern: Optional[Dict[str, int]] = None,
              alpha_pattern: Optional[Dict[str, int]] = None,
              loftq_config: Optional[Dict[str, Any]] = None,
              # Quantization parameters (QLoRA)
              load_in_4bit: Optional[bool] = None,
              load_in_8bit: Optional[bool] = None,
              bnb_4bit_quant_type: Optional[str] = None,
              bnb_4bit_compute_dtype: Optional[str] = None,
              bnb_4bit_use_double_quant: Optional[bool] = None,
              # Additional training parameters (extending SFT)
              micro_batch_size: Optional[int] = None,
              gradient_accumulation_steps: Optional[int] = None,
              lr_scheduler: Optional[str] = None,
              weight_decay: Optional[float] = None,
              max_grad_norm: Optional[float] = None,
              # Optimization parameters
              flash_attention: Optional[bool] = None,
              sample_packing: Optional[bool] = None,
              bf16: Optional[bool] = None,
              fp16: Optional[bool] = None,
              tf32: Optional[bool] = None,
              # Saving and logging
              save_steps: Optional[int] = None,
              eval_steps: Optional[int] = None,
              logging_steps: Optional[int] = None,
              save_total_limit: Optional[int] = None,
              # Logging configuration
              wandb_project: Optional[str] = None,
              wandb_entity: Optional[str] = None,
              wandb_run_name: Optional[str] = None,
              tensorboard_log_dir: Optional[str] = None,
              mlflow_tracking_uri: Optional[str] = None,
              mlflow_experiment_name: Optional[str] = None,
              mlflow_run_name: Optional[str] = None,
              # Dataset format parameters
              dataset_type: Optional[str] = None,
              field_messages: Optional[str] = None,
              field_instruction: Optional[str] = None,
              field_input: Optional[str] = None,
              field_output: Optional[str] = None,
              # Distributed training parameters (inherited from SFT)
              nproc_per_node: Optional[Union[str, int]] = None,
              nnodes: Optional[int] = None,
              node_rank: Optional[int] = None,
              rdzv_id: Optional[Union[str, int]] = None,
              rdzv_endpoint: Optional[str] = None,
              master_addr: Optional[str] = None,
              master_port: Optional[int] = None,
              # Multi-GPU model splitting
              enable_model_splitting: Optional[bool] = None,
              # VLM fine-tuning parameters
              finetune_vision_layers: Optional[bool] = None,
              finetune_language_layers: Optional[bool] = None,
              # Model loading parameters
              trust_remote_code: Optional[bool] = None,
              # Callback / eval parameters (keyword-only)
              *,
              callbacks: Optional[list[TrainingHubCallback] | TrainingHubCallback] = None,
              eval_data_path: Optional[str] = None,
              per_device_eval_batch_size: Optional[int] = None,
              enable_jit_checkpoint: Optional[bool] = None,
              checkpoint_storage: Optional[str] = None,
              **kwargs) -> Any:
        """Execute LoRA + SFT training combining supervised fine-tuning with LoRA parameter-efficient training.

        This method combines all SFT parameters with LoRA-specific parameters to enable
        parameter-efficient fine-tuning with the performance and flexibility of SFT.

        Args:
            model_path: Path to the model to fine-tune (local path or HuggingFace model ID)
            data_path: Path to the training data (JSON/JSONL format)
            ckpt_output_dir: Directory to save checkpoints and outputs

            SFT Parameters (inherited from SFT algorithm):
            num_epochs: Number of training epochs (default: 3)
            effective_batch_size: Effective batch size across all GPUs
            learning_rate: Learning rate (default: 2e-4)
            max_seq_len: Maximum sequence length (default: 2048)
            max_tokens_per_gpu: Maximum tokens per GPU (reserved for future implementation)
            data_output_dir: Directory to save processed data
            save_samples: Number of samples to save after training
            warmup_steps: Number of warmup steps
            accelerate_full_state_at_epoch: Whether to save full state at epoch
            checkpoint_at_epoch: Whether to checkpoint at each epoch

            LoRA Parameters (from PEFT extender):
            lora_r: LoRA rank (default: 16)
            lora_alpha: LoRA alpha parameter (default: 32)
            lora_dropout: LoRA dropout rate (default: 0.0, optimized for Unsloth)
            target_modules: List of module names to apply LoRA to (default: auto-detect)
            use_rslora: Use Rank-Stabilized LoRA (default: False)
            use_dora: Use DoRA (Weight-Decomposed Low-Rank Adaptation) (default: False)
            init_lora_weights: How to initialize LoRA weights (default: True)
            rank_pattern: Custom rank pattern for different modules
            alpha_pattern: Custom alpha pattern for different modules
            loftq_config: LoFTQ configuration for quantization-aware LoRA

            Extended Training Parameters:
            micro_batch_size: Batch size per GPU (default: 2)
            gradient_accumulation_steps: Steps to accumulate gradients (default: 1)
            lr_scheduler: Learning rate scheduler (default: 'linear')
            weight_decay: Weight decay for regularization (default: 0.01)
            max_grad_norm: Maximum gradient norm for clipping (default: 0.3)

            Quantization Parameters:
            load_in_4bit: Use 4-bit quantization (QLoRA)
            load_in_8bit: Use 8-bit quantization
            bnb_4bit_quant_type: 4-bit quantization type (default: 'nf4')
            bnb_4bit_compute_dtype: Compute dtype for 4-bit (default: 'bfloat16')
            bnb_4bit_use_double_quant: Use double quantization (default: True)

            Optimization Parameters:
            flash_attention: Use flash attention as default over installed xformers (reserved for future implementation)
            sample_packing: Pack multiple samples per sequence (default: True)
            bf16: Use bfloat16 precision (default: True)
            fp16: Use float16 precision (default: False)
            tf32: Use TensorFloat-32 (reserved for future implementation)

            Logging and Saving:
            save_steps: Steps between checkpoints (default: 500)
            eval_steps: Steps between evaluations (default: 500)
            logging_steps: Steps between log outputs (default: 10)
            save_total_limit: Maximum number of checkpoints to keep (default: 3)
            wandb_project: Weights & Biases project name
            wandb_entity: Weights & Biases entity name
            wandb_run_name: Weights & Biases run name
            tensorboard_log_dir: TensorBoard log directory
            mlflow_tracking_uri: MLflow tracking URI
            mlflow_experiment_name: MLflow experiment name
            mlflow_run_name: MLflow run name

            Dataset Format Parameters:
            dataset_type: Dataset format type ('chat_template', 'alpaca', 'passthrough')
            field_messages: Field name for messages (default: 'messages' for chat_template)
            field_instruction: Field name for instruction (for alpaca format)
            field_input: Field name for input (for alpaca format)
            field_output: Field name for output (for alpaca format)

            Distributed Training:
            nproc_per_node: Number of processes (GPUs) per node
            nnodes: Total number of nodes
            node_rank: Rank of this node (0 to nnodes-1)
            rdzv_id: Unique job ID for rendezvous
            rdzv_endpoint: Master node endpoint for multi-node training
            master_addr: Master node address for distributed training
            master_port: Master node port for distributed training

            Multi-GPU Configuration:
            enable_model_splitting: Enable device_map="balanced" for large models (default: False)
                                   Use for models that don't fit on a single GPU (e.g., Llama 70B)
                                   For smaller models, use standard DDP instead

            VLM Fine-Tuning:
            finetune_vision_layers: Include vision encoder layers in LoRA targets (default: False for VLMs)
            finetune_language_layers: Include language layers in LoRA targets (default: True)

            Callbacks / Evaluation:
            callbacks: TrainingHubCallback or list of them for lifecycle hooks
            enable_jit_checkpoint: When True, enable SIGTERM JIT checkpointing
                (requires ckpt_output_dir). Off by default.
            eval_data_path: Optional JSON/JSONL (or HF dataset) path for evaluation.
                            When set, enables eval_strategy=steps and fires on_evaluate.
            per_device_eval_batch_size: Per-device eval batch size (defaults to
                            the computed train micro_batch_size).

            Advanced:
            **kwargs: Additional parameters passed to the backend

        Returns:
            Dictionary containing trained model, tokenizer, and trainer
        """
        if isinstance(callbacks, TrainingHubCallback):
            callbacks = [callbacks]

        from training_hub.checkpoint_utils import configure_checkpoint_storage

        configure_checkpoint_storage(checkpoint_storage)
        callbacks = merge_default_callbacks(
            callbacks,
            enable_jit_checkpoint=bool(enable_jit_checkpoint),
            ckpt_output_dir=ckpt_output_dir,
            backend="lora_sft",
            checkpoint_storage=checkpoint_storage,
        )

        # Build base parameters dict (required parameters)
        params = {
            'model_path': model_path,
            'data_path': data_path,
            'ckpt_output_dir': ckpt_output_dir
        }

        # Add all optional parameters (SFT + LoRA + additional)
        optional_params = {
            # SFT parameters (inherited from SFT algorithm)
            'num_epochs': num_epochs,
            'effective_batch_size': effective_batch_size,
            'learning_rate': learning_rate,
            'max_seq_len': max_seq_len,
            'max_tokens_per_gpu': max_tokens_per_gpu,
            'data_output_dir': data_output_dir,
            'save_samples': save_samples,
            'warmup_steps': warmup_steps,
            'accelerate_full_state_at_epoch': accelerate_full_state_at_epoch,
            'checkpoint_at_epoch': checkpoint_at_epoch,
            # LoRA parameters (from PEFT extender)
            'lora_r': lora_r,
            'lora_alpha': lora_alpha,
            'lora_dropout': lora_dropout,
            'target_modules': target_modules,
            'use_rslora': use_rslora,
            'use_dora': use_dora,
            'init_lora_weights': init_lora_weights,
            'rank_pattern': rank_pattern,
            'alpha_pattern': alpha_pattern,
            'loftq_config': loftq_config,
            # Quantization parameters (QLoRA)
            'load_in_4bit': load_in_4bit,
            'load_in_8bit': load_in_8bit,
            'bnb_4bit_quant_type': bnb_4bit_quant_type,
            'bnb_4bit_compute_dtype': bnb_4bit_compute_dtype,
            'bnb_4bit_use_double_quant': bnb_4bit_use_double_quant,
            # Extended training parameters
            'micro_batch_size': micro_batch_size,
            'gradient_accumulation_steps': gradient_accumulation_steps,
            'lr_scheduler': lr_scheduler,
            'weight_decay': weight_decay,
            'max_grad_norm': max_grad_norm,
            # Optimization parameters
            'flash_attention': flash_attention,
            'sample_packing': sample_packing,
            'bf16': bf16,
            'fp16': fp16,
            'tf32': tf32,
            # Saving and logging
            'save_steps': save_steps,
            'eval_steps': eval_steps,
            'logging_steps': logging_steps,
            'save_total_limit': save_total_limit,
            # Logging configuration
            'wandb_project': wandb_project,
            'wandb_entity': wandb_entity,
            'wandb_run_name': wandb_run_name,
            'tensorboard_log_dir': tensorboard_log_dir,
            'mlflow_tracking_uri': mlflow_tracking_uri,
            'mlflow_experiment_name': mlflow_experiment_name,
            'mlflow_run_name': mlflow_run_name,
            # Dataset format parameters
            'dataset_type': dataset_type,
            'field_messages': field_messages,
            'field_instruction': field_instruction,
            'field_input': field_input,
            'field_output': field_output,
            # Distributed training parameters (inherited from SFT)
            'nproc_per_node': nproc_per_node,
            'nnodes': nnodes,
            'node_rank': node_rank,
            'rdzv_id': rdzv_id,
            'rdzv_endpoint': rdzv_endpoint,
            'master_addr': master_addr,
            'master_port': master_port,
            # Multi-GPU model splitting
            'enable_model_splitting': enable_model_splitting,
            # VLM fine-tuning parameters
            'finetune_vision_layers': finetune_vision_layers,
            'finetune_language_layers': finetune_language_layers,
            # Model loading parameters
            'trust_remote_code': trust_remote_code,
            # Callback / eval parameters
            'callbacks': callbacks,
            'eval_data_path': eval_data_path,
            'per_device_eval_batch_size': per_device_eval_batch_size,
            'enable_jit_checkpoint': enable_jit_checkpoint,
            'checkpoint_storage': checkpoint_storage,
        }

        # Only add non-None parameters
        for key, value in optional_params.items():
            if value is not None:
                params[key] = value

        # Add any additional kwargs
        params.update(kwargs)

        # Apply PEFT configuration using the extender
        params = self.peft_extender.apply_peft_config(params)

        return self.backend.execute_training(params)

    def get_required_params(self) -> Dict[str, Type]:
        """Return required parameters for LoRA SFT (same as base SFT)."""
        return {
            'model_path': str,
            'data_path': str,
            'ckpt_output_dir': str,
        }

    def get_optional_params(self) -> Dict[str, Type]:
        """Return optional parameters for LoRA SFT (combines SFT + LoRA parameters)."""
        # Get SFT parameters from the base algorithm
        sft_params = {
            # SFT parameters (inherited from SFT algorithm)
            'num_epochs': int,
            'effective_batch_size': int,
            'learning_rate': float,
            'max_seq_len': int,
            'max_tokens_per_gpu': int,
            'data_output_dir': str,
            'save_samples': int,
            'warmup_steps': int,
            'accelerate_full_state_at_epoch': bool,
            'checkpoint_at_epoch': bool,
            # Distributed training parameters (inherited from SFT)
            'nproc_per_node': Union[str, int],
            'nnodes': int,
            'node_rank': int,
            'rdzv_id': Union[str, int],
            'rdzv_endpoint': str,
            'master_addr': str,
            'master_port': int,
        }

        # Get LoRA parameters from the PEFT extender
        lora_params = self.peft_extender.get_peft_params()

        # Extended training parameters
        extended_params = {
            'micro_batch_size': int,
            'gradient_accumulation_steps': int,
            'lr_scheduler': str,
            'weight_decay': float,
            'max_grad_norm': float,
            # Optimization parameters
            'flash_attention': bool,
            'sample_packing': bool,
            'bf16': bool,
            'fp16': bool,
            'tf32': bool,
            # Saving and logging
            'save_steps': int,
            'eval_steps': int,
            'logging_steps': int,
            'save_total_limit': int,
            # Logging configuration
            'wandb_project': str,
            'wandb_entity': str,
            'wandb_run_name': str,
            'tensorboard_log_dir': str,
            'mlflow_tracking_uri': str,
            'mlflow_experiment_name': str,
            'mlflow_run_name': str,
            # Dataset format parameters
            'dataset_type': str,
            'field_messages': str,
            'field_instruction': str,
            'field_input': str,
            'field_output': str,
            # Multi-GPU model splitting
            'enable_model_splitting': bool,
            # Model saving
            'save_model': bool,
            # Model loading
            'trust_remote_code': bool,
            # VLM fine-tuning
            'finetune_vision_layers': bool,
            'finetune_language_layers': bool,
            # Callbacks / evaluation
            'callbacks': list,
            'eval_data_path': str,
            'per_device_eval_batch_size': int,
            'enable_jit_checkpoint': bool,
            'checkpoint_storage': str,
        }

        # Combine all parameter types
        all_params = {}
        all_params.update(sft_params)
        all_params.update(lora_params)
        all_params.update(extended_params)

        return all_params


# Register the algorithm and backend
AlgorithmRegistry.register_algorithm('lora_sft', LoRASFTAlgorithm)
AlgorithmRegistry.register_backend('lora_sft', 'unsloth', UnslothLoRABackend)


def lora_sft(model_path: str,
         data_path: str,
         ckpt_output_dir: str,
         backend: str = "unsloth",
         # LoRA-specific parameters
         lora_r: Optional[int] = None,
         lora_alpha: Optional[int] = None,
         lora_dropout: Optional[float] = None,
         target_modules: Optional[List[str]] = None,
         # Training parameters
         num_epochs: Optional[int] = None,
         effective_batch_size: Optional[int] = None,
         micro_batch_size: Optional[int] = None,
         gradient_accumulation_steps: Optional[int] = None,
         learning_rate: Optional[float] = None,
         max_seq_len: Optional[int] = None,
         lr_scheduler: Optional[str] = None,
         warmup_steps: Optional[int] = None,
         # Quantization parameters
         load_in_4bit: Optional[bool] = None,
         load_in_8bit: Optional[bool] = None,
         bnb_4bit_quant_type: Optional[str] = None,
         bnb_4bit_compute_dtype: Optional[str] = None,
         bnb_4bit_use_double_quant: Optional[bool] = None,
         # Optimization parameters
         flash_attention: Optional[bool] = None,
         sample_packing: Optional[bool] = None,
         bf16: Optional[bool] = None,
         fp16: Optional[bool] = None,
         tf32: Optional[bool] = None,
         # Saving and logging
         save_steps: Optional[int] = None,
         eval_steps: Optional[int] = None,
         logging_steps: Optional[int] = None,
         save_total_limit: Optional[int] = None,
         # Logging configuration
         wandb_project: Optional[str] = None,
         wandb_entity: Optional[str] = None,
         wandb_run_name: Optional[str] = None,
         tensorboard_log_dir: Optional[str] = None,
         mlflow_tracking_uri: Optional[str] = None,
         mlflow_experiment_name: Optional[str] = None,
         mlflow_run_name: Optional[str] = None,
         # Dataset format parameters
         dataset_type: Optional[str] = None,
         field_messages: Optional[str] = None,
         field_instruction: Optional[str] = None,
         field_input: Optional[str] = None,
         field_output: Optional[str] = None,
         # Distributed training parameters
         nproc_per_node: Optional[Union[str, int]] = None,
         nnodes: Optional[int] = None,
         node_rank: Optional[int] = None,
         rdzv_id: Optional[Union[str, int]] = None,
         rdzv_endpoint: Optional[str] = None,
         master_addr: Optional[str] = None,
         master_port: Optional[int] = None,
         # Multi-GPU model splitting
         enable_model_splitting: Optional[bool] = None,
         # VLM fine-tuning parameters
         finetune_vision_layers: Optional[bool] = None,
         finetune_language_layers: Optional[bool] = None,
         # Model loading parameters
         trust_remote_code: Optional[bool] = None,
         # Callback / eval parameters (keyword-only)
         *,
         callbacks: Optional[list[TrainingHubCallback] | TrainingHubCallback] = None,
         eval_data_path: Optional[str] = None,
         per_device_eval_batch_size: Optional[int] = None,
         enable_jit_checkpoint: Optional[bool] = None,
         checkpoint_storage: Optional[str] = None,
         **kwargs) -> Any:
    """Convenience function to run LoRA + SFT training.

    Args:
        model_path: Path to the model to fine-tune (local path or HuggingFace model ID)
        data_path: Path to the training data (JSON/JSONL format)
        ckpt_output_dir: Directory to save checkpoints and outputs
        backend: Backend implementation to use (default: "unsloth")

        LoRA Parameters:
        lora_r: LoRA rank (default: 16)
        lora_alpha: LoRA alpha parameter (default: 32)
        lora_dropout: LoRA dropout rate (default: 0.0, optimized for Unsloth)
        target_modules: List of module names to apply LoRA to (default: auto-detect)

        Training Parameters:
        num_epochs: Number of training epochs (default: 3)
        effective_batch_size: Effective batch size across all GPUs
        micro_batch_size: Batch size per GPU (default: 2)
        gradient_accumulation_steps: Steps to accumulate gradients (default: 1)
        learning_rate: Learning rate (default: 2e-4)
        max_seq_len: Maximum sequence length (default: 2048)
        lr_scheduler: Learning rate scheduler (default: 'linear')
        warmup_steps: Number of warmup steps (default: 10)

        Quantization Parameters (QLoRA):
        load_in_4bit: Use 4-bit quantization for QLoRA
        load_in_8bit: Use 8-bit quantization
        bnb_4bit_quant_type: 4-bit quantization type (default: 'nf4')
        bnb_4bit_compute_dtype: Compute dtype for 4-bit (default: 'bfloat16')
        bnb_4bit_use_double_quant: Use double quantization (default: True)

        Optimization Parameters:
        flash_attention: Use Flash Attention for memory efficiency (default: True)
        sample_packing: Pack multiple samples per sequence (default: True)
        bf16: Use bfloat16 precision (default: True)
        fp16: Use float16 precision (default: False)
        tf32: Use TensorFloat-32 (default: True)

        Logging and Saving:
        save_steps: Steps between checkpoints (default: 500)
        eval_steps: Steps between evaluations (default: 500)
        logging_steps: Steps between log outputs (default: 10)
        save_total_limit: Maximum number of checkpoints to keep (default: 3)
        wandb_project: Weights & Biases project name
        wandb_entity: Weights & Biases entity name
        wandb_run_name: Weights & Biases run name
        tensorboard_log_dir: TensorBoard log directory
        mlflow_tracking_uri: MLflow tracking URI
        mlflow_experiment_name: MLflow experiment name
        mlflow_run_name: MLflow run name

        Distributed Training:
        nproc_per_node: Number of processes (GPUs) per node
        nnodes: Total number of nodes
        node_rank: Rank of this node (0 to nnodes-1)
        rdzv_id: Unique job ID for rendezvous
        rdzv_endpoint: Master node endpoint for multi-node training
        master_addr: Master node address for distributed training
        master_port: Master node port for distributed training

        Multi-GPU Configuration:
        enable_model_splitting: Enable device_map="balanced" for large models (default: False)
                               Use for models that don't fit on a single GPU (e.g., Llama 70B)
                               For smaller models, use standard DDP with torchrun instead

        VLM Fine-Tuning:
        finetune_vision_layers: Include vision encoder layers in LoRA targets (default: False for VLMs)
        finetune_language_layers: Include language layers in LoRA targets (default: True)

        Callbacks / Evaluation:
        callbacks: TrainingHubCallback or list of them for lifecycle hooks
        eval_data_path: Optional eval dataset path. When set, enables periodic
                        evaluation (eval_strategy=steps) and on_evaluate callbacks.
        per_device_eval_batch_size: Per-device eval batch size (defaults to the
                        computed train micro_batch_size).

        Advanced:
        **kwargs: Additional parameters passed to the backend

    Returns:
        Dictionary containing trained model, tokenizer, and trainer

    Example:
        # Basic LoRA training
        result = lora_sft(
            model_path="Qwen/Qwen2.5-1.5B-Instruct",
            data_path="./training_data.jsonl",
            ckpt_output_dir="./outputs",
            lora_r=16,
            lora_alpha=32,
            num_epochs=3,
            learning_rate=2e-4
        )

        # QLoRA with 4-bit quantization
        result = lora_sft(
            model_path="Qwen/Qwen2.5-1.5B-Instruct",
            data_path="./training_data.jsonl",
            ckpt_output_dir="./outputs",
            load_in_4bit=True,
            lora_r=64,
            lora_alpha=128,
            max_seq_len=4096
        )
    """
    from . import create_algorithm

    algorithm = create_algorithm('lora_sft', backend)
    return algorithm.train(
        model_path=model_path,
        data_path=data_path,
        ckpt_output_dir=ckpt_output_dir,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        num_epochs=num_epochs,
        effective_batch_size=effective_batch_size,
        micro_batch_size=micro_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        max_seq_len=max_seq_len,
        lr_scheduler=lr_scheduler,
        warmup_steps=warmup_steps,
        load_in_4bit=load_in_4bit,
        load_in_8bit=load_in_8bit,
        bnb_4bit_quant_type=bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=bnb_4bit_compute_dtype,
        bnb_4bit_use_double_quant=bnb_4bit_use_double_quant,
        flash_attention=flash_attention,
        sample_packing=sample_packing,
        bf16=bf16,
        fp16=fp16,
        tf32=tf32,
        save_steps=save_steps,
        eval_steps=eval_steps,
        logging_steps=logging_steps,
        save_total_limit=save_total_limit,
        wandb_project=wandb_project,
        wandb_entity=wandb_entity,
        wandb_run_name=wandb_run_name,
        tensorboard_log_dir=tensorboard_log_dir,
        mlflow_tracking_uri=mlflow_tracking_uri,
        mlflow_experiment_name=mlflow_experiment_name,
        mlflow_run_name=mlflow_run_name,
        dataset_type=dataset_type,
        field_messages=field_messages,
        field_instruction=field_instruction,
        field_input=field_input,
        field_output=field_output,
        nproc_per_node=nproc_per_node,
        nnodes=nnodes,
        node_rank=node_rank,
        rdzv_id=rdzv_id,
        rdzv_endpoint=rdzv_endpoint,
        master_addr=master_addr,
        master_port=master_port,
        enable_model_splitting=enable_model_splitting,
        finetune_vision_layers=finetune_vision_layers,
        finetune_language_layers=finetune_language_layers,
        trust_remote_code=trust_remote_code,
        callbacks=callbacks,
        eval_data_path=eval_data_path,
        per_device_eval_batch_size=per_device_eval_batch_size,
        enable_jit_checkpoint=enable_jit_checkpoint,
        checkpoint_storage=checkpoint_storage,
        **kwargs
    )
