try: from typing import override
except ImportError: from typing_extensions import override
import logging
import warnings
import torch
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, PretrainedConfig, PreTrainedModel
from mini_trainer.osft_utils import MODEL_CONFIGS

from torch.distributed.fsdp import ShardingStrategy 

import os
from collections import defaultdict
from collections.abc import Callable
import pandas as pd

"""
Code assisted by Cursor/Claude4
"""

sh = ShardingStrategy.NO_SHARD

# Constants that specify
FLOAT32_BYTES_N: int = 4
FLOAT16_BYTES_N: int = 2
FLOAT8_BYTES_N: int = 1
FLOAT4_BYTES_N: float = 0.5
ADAMW_PARAMS_N: int = 2

# Module-name terms marking non-text parts of multimodal models, which LoRA leaves frozen by default
NON_TEXT_MODULE_TERMS: tuple[str, ...] = ("vision", "visual", "audio", "multi_modal_projector")

# Peak bytes per token per unit of MLP width for the decoder layer being computed. With Unsloth's
# offloaded gradient checkpointing, each GPU holds about one layer's live working set, no matter
# how many layers it holds. Fitted on Muse Glimmer 30B; holds for Gemma 4 31B and Nemotron 30B-A3B.
WS_BYTES_PER_MLP_UNIT: int = 30

# Model types whose lm_head runs every step under Unsloth, so the logits are materialized
# (fp32 + a bf16 copy). Other models use Unsloth's fused linear + cross-entropy loss, which
# never materializes them. Extend from measurements.
MATERIALIZES_LOGITS: tuple[str, ...] = ("gemma4",)

# Per-GPU memory that multi-GPU FSDP training (sft, osft) uses outside PyTorch's caching allocator:
# the CUDA context, NCCL communicator buffers and cuBLAS workspaces. nvidia-smi counts it, but
# PyTorch's memory stats and the estimate's tensor terms don't. Measured as the nvidia-smi peak
# minus torch.cuda.max_memory_reserved on Qwen3.5-4B, 2x H100, max_tokens_per_gpu=4000: 2.6 GiB
# for both sft (instructlab-training) and osft (mini_trainer).
FSDP_RUNTIME_OVERHEAD_BYTES: int = int(2.6 * 1024**3)

# lora_grpo / grpo (verl backend): see GRPOEstimator. Fitted on 5 verl 0.9.1 runs of
# Qwen/Qwen3-4B on 1 x H100 80GB (lora_r 16-128); other models and GPU counts are extrapolated.
# Per-GPU memory verl uses on top of the tensors counted here and vLLM's reservation: CUDA
# contexts, NCCL and cuBLAS workspaces, allocator slack. Fitted as the nvidia-smi peak minus
# (vLLM reservation + resident actor state): 3.4-4.0 GiB over the 5 Qwen3-4B runs, mean 3.77.
VERL_RUNTIME_OVERHEAD_BYTES: int = int(3.8 * 1024**3)

# lora_grpo runs verl with use_fused_kernels=True, so the actor never materializes the full
# sequence x vocab logits: FusedLinearForPPO computes the logits, log-probs and their gradient
# in chunks of 512 tokens. Each chunk's backward holds the bf16 logits, their fp32 upcast, the
# softmax probs, the one-hot targets and the fp32 logit gradient: ~18 bytes per token per vocab
# entry. Measured as the training transient minus activations on gemma-3-1b (262k vocab,
# 17 bytes) and granite-3.3-2b (49k vocab, 18 bytes), verl 0.9.1.
VERL_FUSED_LOGITS_CHUNK_TOKENS: int = 512
VERL_FUSED_LOGITS_BYTES: int = 18

# Activation memory of the actor's forward/backward per token, per hidden unit, per layer:
# the bf16 checkpointed hidden states (2 bytes) plus the block recomputed during backward.
# Fitted on the per-token slope of the training transient (gemma-3-1b 2.6, granite-3.3-2b 2.76,
# 1k-30k tokens, micro-batch 1).
VERL_ACTIVATION_BYTES_PER_TOKEN_HIDDEN_LAYER: float = 2.7

# The weight sync streams the actor's weights to vLLM through one GPU buffer of
# rollout.checkpoint_engine.update_weights_bucket_megabytes, which the verl backend sets to 3072
# (lora_grpo_verl.py). verl's BucketedWeightSender allocates it in the actor process for the whole
# sync, whatever the model size and GPU count.
VERL_WEIGHT_BUCKET_BYTES: int = 3072 * 1024**2

# Where the estimator caches each model's sizes: a user cache directory, not the package
# directory, which is often read-only (e.g. site-packages in containers). Tests point this
# somewhere temporary. The cache is optional: if it can't be written, the estimate still works.
MODEL_STORAGE_PATH: str = os.path.join(
    os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"),
    "training_hub", "model_storage.csv")
# Bump when the cached values change meaning, so rows from older versions are rebuilt.
# 2: counts the lm_head of untied models and adds lora_weight_size / max_block_params.
MODEL_STORAGE_VERSION: int = 2

# Helper function to do the rounding when printing 
def ROUNDER(value: int) -> str: return str(round(value / 1073741824, 1))

# Helper function to calculate how much the given unfrozen_rank_ratio 
# will be affecting the OSFT estimation (through a quadratic mapping where
# 0 is 0.5 of SFT's value, 1/3 is equal to SFT's value, and 1 is twice of SFT's value)
def OSFT_RATIO(value: float) -> float: return 0.5 + (1.5 * value)

class _ModelStorage:
    """
    To reduce the amount of hard disk space and RAM needed to run the estimator, we're going
    to store the essential information of various models into a CSV file. This CSV
    will be updated whenever a new model is used for the estimator. 
    """
    def __init__(self, data: dict):
        load_param = lambda key: data[key] if key in data else None # store None if the param doesn't exist

        self.num_params = load_param('num_params')
        self.num_trainable_params = load_param('num_trainable_params')
        self.num_layers = load_param('num_layers') 
        self.hidden_size = load_param('hidden_size')
        self.vocab_size = load_param('vocab_size')
        self.lora_weight_size = load_param('lora_weight_size')
        self.osft_params = load_param('osft_params') 
        self.max_block_params = load_param('max_block_params')
        self.max_param_numel = load_param('max_param_numel')


class _PlacementSizer:
    """
    Stands in for a transformers HfQuantizer so its device_map helpers size each parameter
    as Unsloth loads it: bf16, or 4-bit for the nn.Linear weights that bitsandbytes quantizes
    under QLoRA (everything except the lm_head and the model's fp32 modules).
    The real bitsandbytes quantizer needs the bitsandbytes package, even just for sizing.
    Only the methods those helpers call are implemented.

    Args:
        model (PreTrainedModel): The meta model to size
        quantize_4bit (bool): If true, size the quantized weights at 4 bits
    """
    def __init__(self, model: PreTrainedModel, quantize_4bit: bool):
        self.quantize_4bit = quantize_4bit
        self.quantized_params: set[str] = set()
        if quantize_4bit:
            skip = set(getattr(model, '_keep_in_fp32_modules', None) or [])
            output_embeddings = model.get_output_embeddings()
            for name, module in model.named_modules():
                if module is output_embeddings or not isinstance(module, torch.nn.Linear):
                    continue
                if any(name == key or name.endswith("." + key) or name.startswith(key + ".") for key in skip):
                    continue
                self.quantized_params.add(name + ".weight")

    def param_element_size(self, model: torch.nn.Module, param_name: str, param: torch.Tensor) -> float:
        """
        Bytes per element of the given parameter once loaded.

        Returns:
            float: 0.5 for 4-bit quantized weights, 2 for other float tensors (bf16)
        """
        if param_name in self.quantized_params:
            return FLOAT4_BYTES_N
        return FLOAT16_BYTES_N if param.is_floating_point() else param.element_size()

    def adjust_max_memory(self, max_memory: dict[int | str, float]) -> dict[int | str, float]:
        """
        Leave 10% for quantization buffers, as transformers' bitsandbytes quantizer does.

        Returns:
            dict[int | str, float]: The adjusted per-device memory caps
        """
        if not self.quantize_4bit:
            return max_memory
        return {device: memory * 0.9 for device, memory in max_memory.items()}

    def total_size(self, model: PreTrainedModel) -> float:
        """
        Returns:
            float: The model's total loaded size in bytes
        """
        return sum(param.numel() * self.param_element_size(model, name, param)
                   for name, param in model.named_parameters())


class BasicEstimator:
    """
    An estimator for the memory usage of a typical LLM training pass via SFT.
    Estimators for other methods can subclass this class.

    Args:
        num_gpus (int): Number of GPUs to use for training (default: 8)
        gpu_memory (int): The VRAM of each GPU in bytes (default: 85899345920 for 80 GB)
        model_path (str): HuggingFace model path to the model to fine-tune
                        (default: "ibm-granite/granite-3.3-8b-instruct")
        batch_size (int): The number of samples in a minibatch that the model
                            has to see before backpropping.
        max_seq_len (int): Maximum sequence length of dataset samples 
        max_tokens_per_gpu (int): The maximum number of tokens that can be placed
                                on a single GPU during each mini-batch.
        use_liger (bool): If true, estimate assuming Liger Kernels are used.
        verbose (int): The level of verbosity to print out. Set to 0 for no printing,
                        set to 1 to print out only hardware recommendations,
                        set to 2 for a detailed memory breakdown.
        count_fsdp_gather (bool): If true and num_gpus > 1, add the memory each GPU needs
                        to gather the largest FSDP unit (default: False).
    """

    def __init__(
        self,
        num_gpus: int = 8,
        gpu_memory: int = 85899345920,
        model_path: str = "ibm-granite/granite-3.3-8b-instruct",
        batch_size: int | None = None,
        max_seq_len: int | None = None,
        max_tokens_per_gpu: int | None = None,
        use_liger: bool = False,
        verbose: int = 1,
        trust_remote_code: bool = False,
        count_fsdp_gather: bool = False,
    ):
        self.num_gpus = num_gpus
        self.gpu_memory = gpu_memory
        self.model_path = model_path
        self.use_liger = use_liger
        self.verbose = verbose
        self.trust_remote_code = trust_remote_code
        self.count_fsdp_gather = count_fsdp_gather

        self.storage_path = MODEL_STORAGE_PATH

        # Load model information from the CSV, or load it directly if it's not in the CSV.
        # TODO: Adjust this code so that we download and preprocess the information from safetensors instead
        # of downloading the entire model. 
        self.found_model = False
        if os.path.exists(self.storage_path):
                read_csv = pd.read_csv(self.storage_path, index_col='name') 
                self.model_storage = read_csv.to_dict(orient='index')
                cached_version = self.model_storage.get(model_path, {}).get('cache_version')
                if model_path in self.model_storage and cached_version == MODEL_STORAGE_VERSION:
                    try:
                        self.found_model = True
                        self.model = _ModelStorage(self.model_storage[model_path])
                        self.num_params: int = self.model.num_params
                        self.num_trainable_params: int = self.model.num_trainable_params
                        self.num_layers: int = self.model.num_layers
                        self.hidden_size: int = self.model.hidden_size
                    except:
                        self.found_model = False
                        self._load_model("Model missing necessary parameters.", trust_remote_code=trust_remote_code)
                elif model_path in self.model_storage:
                    self._load_model("The CSV entry was written by an older version of the estimator.",
                                     trust_remote_code=trust_remote_code)
                else: self._load_model("Model not found in the CSV.", trust_remote_code=trust_remote_code)
        else:
            self.model_storage = {}
            self._load_model("No CSV file found.", trust_remote_code=trust_remote_code)

        # This is a scalar that's applied during the output memory calculation
        self.output_constant = 8/3
        self.main_dtype_bytes = FLOAT32_BYTES_N
        self.opt_params = ADAMW_PARAMS_N

        # Set the multipliers to define the estimation bounds
        self.LOW_MULTIPLIER = 1.0
        self.MEDIUM_MULTIPLIER = 1.1
        self.HIGH_MULTIPLIER = 1.3

        # Determine how many tokens will be placed on each GPU
        self._resolve_tokens_per_gpu(batch_size, max_seq_len, max_tokens_per_gpu)

        # Update the CSV if necessary.
        if not self.found_model: self._update_model_storage()


    def _load_model(self, warn: str, trust_remote_code: bool = False):
        """
        Load the model if we can't find the information locally.
        """
        warnings.warn(warn + "\nThe model's config will be downloaded from HuggingFace and the model built on the meta device.")
        config = AutoConfig.from_pretrained(self.model_path, trust_remote_code=trust_remote_code)
        self.model = self._build_meta_model(config, trust_remote_code)

        # Determine parameters needed for calculations. Multimodal models (e.g. Gemma 4) keep
        # the language model's settings in a nested text config, not at the top level.
        text_config = config.get_text_config()
        self.num_params: int = self.model.num_parameters(only_trainable=False)
        self.num_trainable_params: int = self.model.num_parameters(only_trainable=True)
        self.num_layers: int = text_config.num_hidden_layers
        self.hidden_size: int = text_config.hidden_size


    def _get_config(self) -> PretrainedConfig:
        """
        The model's config: the meta model's, or, when the sizes came from the CSV cache
        (which doesn't store the config), the (small) config file, fetched once.

        Returns:
            PretrainedConfig: The model's config
        """
        config = getattr(self.model, 'config', None)
        if config is not None:
            return config
        if getattr(self, '_config', None) is None:
            self._config = AutoConfig.from_pretrained(self.model_path, trust_remote_code=self.trust_remote_code)
        return self._config


    @staticmethod
    def _build_meta_model(config: PretrainedConfig, trust_remote_code: bool = False) -> PreTrainedModel:
        """
        Build the model on the meta device from its config, so no weights are downloaded.

        Uses a class with an lm_head (AutoModelForCausalLM, then AutoModelForImageTextToText for
        multimodal models) so untied output heads are counted. Falls back to AutoModel.

        Args:
            config (PretrainedConfig): The model's config
            trust_remote_code (bool): Whether to allow custom model code from the Hub

        Returns:
            PreTrainedModel: The model with all parameters on the meta device
        """
        auto_classes = [AutoModelForCausalLM]
        try:
            from transformers import AutoModelForImageTextToText
            auto_classes.append(AutoModelForImageTextToText)
        except ImportError:
            pass
        auto_classes.append(AutoModel)

        with torch.device('meta'):
            for auto_class in auto_classes:
                try:
                    return auto_class.from_config(config, trust_remote_code=trust_remote_code)
                except ValueError:  # this config isn't registered for this auto class
                    continue
        raise ValueError(f"Could not build a model for config type '{config.model_type}'")


    def _update_model_storage(self):
        """
        Utility function to store the models' information into a CSV.
        The CSV is only a cache, so if it can't be written (e.g. a read-only filesystem),
        this warns and the estimate carries on without it.
        """
        self.model_storage[self.model_path] = \
            {
                'num_params': self.num_params,
                'num_trainable_params': self.num_trainable_params,
                'num_layers': self.num_layers,
                'hidden_size': self.hidden_size,
                'vocab_size': self._get_vocab_size(),
                'lora_weight_size': self._calc_lora_weight_size(),
                'osft_params': self._calc_osft_params(),
                'max_block_params': self._calc_max_block_params(),
                'max_param_numel': self._calc_max_param_numel(),
                'cache_version': MODEL_STORAGE_VERSION,
            }
        data_out = pd.DataFrame.from_dict(self.model_storage, orient='index')
        try:
            os.makedirs(os.path.dirname(self.storage_path) or ".", exist_ok=True)
            data_out.to_csv(self.storage_path, index=True, index_label='name')
        except OSError as e:
            warnings.warn(f"Could not write the model size cache to {self.storage_path} ({e}). "
                          "The estimate is unaffected, but the model's sizes will be recomputed next time. "
                          "Set training_hub.profiling.memory_estimator.MODEL_STORAGE_PATH to a writable path to cache them.",
                          stacklevel=2)


    def _resolve_tokens_per_gpu(self, batch_size: int | None, max_seq_len: int | None, max_tokens_per_gpu: int | None):
        """
        Determine how many tokens will be placed on each GPU during each mini-batch
        It will be bounded by either the largest number of tokens in a batch (divided by # GPUs)
        *or* the value of max_tokens_per_gpu.
        """
        self.tokens_per_gpu = None            
        if batch_size is None or max_seq_len is None:
            self.tokens_per_gpu: int = max_tokens_per_gpu
        elif max_tokens_per_gpu is None:
            self.tokens_per_gpu: int = batch_size * max_seq_len / self.num_gpus
        else:
            self.tokens_per_gpu: int = min(max_tokens_per_gpu,
                                            batch_size * max_seq_len / self.num_gpus)

        if self.tokens_per_gpu is None:
            raise ValueError("At least one of (batch_size, max_seq_len) or " +
                                "max_tokens_per_gpu must be provided")


    def _find_decoder_blocks(self) -> str:
        """
        Find the module list holding the text decoder blocks (e.g. "model.layers" or
        "model.language_model.layers"): the shallowest nn.ModuleList outside the vision/audio
        towers with one entry per decoder layer. MoE layers can hold a longer per-layer list of
        experts (e.g. 128 experts vs. 48 layers), so length alone isn't enough. Falls back to
        the longest list if none has num_hidden_layers entries.

        Returns:
            str: The module name of the decoder block list
        """
        candidates = [(name, module) for name, module in self.model.named_modules()
                      if isinstance(module, torch.nn.ModuleList) and len(module) > 1
                      and not any(term in name for term in NON_TEXT_MODULE_TERMS)]
        if not candidates:
            raise ValueError(f"Could not find the decoder blocks of {self.model_path}")
        num_layers = getattr(self.model.config.get_text_config(), "num_hidden_layers", None)
        matching = [candidate for candidate in candidates if len(candidate[1]) == num_layers]
        if matching:
            return min(matching, key=lambda candidate: candidate[0].count("."))[0]
        return max(candidates, key=lambda candidate: len(candidate[1]))[0]


    def _calc_lora_weight_size_per_layer(self, target_modules: list[str] | None = None) -> dict[int, int]:
        """
        Sum of (in_features + out_features) over the weights LoRA adapts, per decoder block.
        Multiplying by lora_r gives the number of LoRA A+B parameters.

        Matches Unsloth's default (target_modules=None): every nn.Linear in the text decoder
        blocks except MoE routers, plus fused [num_experts, out, in] expert weights, which get
        one adapter per expert. Embeddings, lm_head and vision/audio towers are left out.

        Args:
            target_modules (list[str] | None): Only count modules (or fused expert parameters)
                                whose name ends with one of these names. None counts all of them.

        Returns:
            dict[int, int]: Block index -> summed weight dimensions in that block
        """
        text_config = self.model.config.get_text_config()
        num_experts = (getattr(text_config, "n_routed_experts", None)
                       or getattr(text_config, "num_experts", None)
                       or getattr(text_config, "num_local_experts", None))
        blocks = self._find_decoder_blocks()

        def is_target(name: str) -> bool:
            """Whether a module or parameter name is one of target_modules (all are, if None)."""
            return target_modules is None or name.split(".")[-1] in target_modules

        per_layer: dict[int, int] = {}
        for name, module in self.model.named_modules():
            if not name.startswith(blocks + ".") or any(term in name for term in NON_TEXT_MODULE_TERMS):
                continue
            layer = int(name[len(blocks) + 1:].split(".")[0])
            size = 0
            # A router has one output per expert; LoRA doesn't adapt it
            if isinstance(module, torch.nn.Linear) and module.out_features != num_experts and is_target(name):
                size += module.in_features + module.out_features
            # Fused expert weights are stored as one [num_experts, out, in] parameter
            for param_name, param in module.named_parameters(recurse=False):
                if (num_experts and param.dim() == 3 and param.shape[0] == num_experts
                        and (is_target(name) or is_target(param_name))):
                    size += param.shape[0] * (param.shape[1] + param.shape[2])
            per_layer[layer] = per_layer.get(layer, 0) + size
        return per_layer


    def _calc_lora_weight_size(self, target_modules: list[str] | None = None) -> int:
        """
        Sum of (in_features + out_features) over all the weights LoRA adapts.
        See _calc_lora_weight_size_per_layer.

        Args:
            target_modules (list[str] | None): Only count modules with these names. None counts all.

        Returns:
            int: The summed weight dimensions. Multiply by lora_r for the LoRA A+B parameters.
        """
        return sum(self._calc_lora_weight_size_per_layer(target_modules).values())


    def _calc_max_block_params(self) -> int:
        """
        The number of parameters in the largest decoder block. For MoE and hybrid models the
        blocks differ a lot (e.g. Nemotron's MoE blocks are ~2.2x the average block).

        Returns:
            int: The largest decoder block's parameter count
        """
        return max(sum(param.numel() for param in block.parameters())
                   for block in self.model.get_submodule(self._find_decoder_blocks()))


    def _calc_max_param_numel(self) -> int:
        """
        The number of elements in the model's largest single parameter. Usually the embedding,
        but not always: e.g. an MoE whose experts are stored as one fused tensor, or a small
        vocabulary with a wide MLP.

        Returns:
            int: The largest parameter's element count
        """
        return max(param.numel() for param in self.model.parameters())


    def _calc_osft_params(self) -> int:
        """
        Iterate through the layers in this model and determine how
        many bytes would be needed to store this model when trained with OSFT
        """
        total_bytes: int = 0
        # named_parameters() lists tied weights (e.g. embeddings shared with lm_head) once
        for layer_name, _ in self.model.named_parameters():
            total_bytes += self._check_layer_params(layer_name)
        return total_bytes


    def _check_layer_params(
                        self,
                        layer_name: str
                    ) -> int:
        """
        For the given layer, determine how many bytes would be needed
        to store this layer when trained with OSFT
        """

        # If the layer is trainable, i.e. it contains any of these terms,
        # then we will need to store a SVD decomposition of the layer in memory.
        layer_data = self.model.state_dict()[layer_name]
        if layer_data.dim() < 2:
            return layer_data.numel() * FLOAT32_BYTES_N
        for term in self._find_valid_layers():
            lowest_dim = layer_data.shape[0] if layer_data.shape[0] < \
                            layer_data.shape[1] else layer_data.shape[1]
            if layer_name.find(term) > -1 and layer_name.find('weight') > -1:
                U_bytes_n: int = layer_data.shape[0] * lowest_dim
                S_bytes_n: int = lowest_dim
                V_bytes_n: int = lowest_dim * layer_data.shape[1]
                return (U_bytes_n + S_bytes_n + V_bytes_n) * FLOAT32_BYTES_N

        # If not, we'll only be storing the layer itself in memory. 
        byte_val = layer_data.numel() * FLOAT32_BYTES_N
        return byte_val


    def _calc_model_params(self):
        """
        Calcuate the VRAM for storing the model parameters
        """
        return self.num_params * self.main_dtype_bytes / self.num_gpus


    def _calc_gradients(self):
        """
        Calcuate the VRAM for storing the gradients
        """
        return (self.main_dtype_bytes * self.num_trainable_params / self.num_gpus)


    def _calc_optimizer(self):
        """
        Calculate the VRAM for storing the optimizer states
        """
        return (self.main_dtype_bytes * self.num_trainable_params * self.opt_params / self.num_gpus)


    def _calc_intermediate_activations(self):
        """
        Calculate the VRAM for storing the model's intermediate activations
        """
        return (self.tokens_per_gpu * self.main_dtype_bytes  * self.num_layers * self.hidden_size) 


    def _get_vocab_size(self):
        """
        Get the vocabulary size of the model
        """
        if hasattr(self.model, 'embed_tokens') and hasattr(self.model.embed_tokens, 'num_embeddings'):
            vocab_size = self.model.embed_tokens.num_embeddings
        elif hasattr(self.model, 'config') and hasattr(self.model.config.get_text_config(), 'vocab_size'):
            vocab_size = self.model.config.get_text_config().vocab_size
        elif hasattr(self.model, 'vocab_size'):
            vocab_size = self.model.vocab_size
        else:
            try:
                vocab_size = self.model.get_input_embeddings().num_embeddings
            except AttributeError as e:
                raise ValueError("Could not find the given model's vocabulary size") from e
        return vocab_size


    def _calc_outputs(self):
        """
        Calculate the VRAM for storing the model's activated outputs.
        Note that this value is 0 if Liger Kernels are used.
        """
        if not self.use_liger:
            self.vocab_size = self._get_vocab_size()
            return (self.tokens_per_gpu * self.main_dtype_bytes * self.vocab_size) * self.output_constant
        else:
            return 0


    def _calc_additional(self, **kwargs):
        """
        Calculate any additional VRAM that this training method might need.
        With count_fsdp_gather on more than one GPU, each GPU also needs:
            the gathered FSDP unit: 4 bytes (16-bit weight + gradient) x the largest unit's
              parameters, as in DeepSpeed's estimate_zero3_model_states_mem_needs. The units are
              each decoder block and the root (the embeddings, plus the lm_head when it isn't tied).
            + the prefetched unit: 2 bytes (bf16 weight) x the largest decoder block. Both backends
              gather the next block during backward while the current one is still held:
              instructlab-training (sft, FSDP1) uses BackwardPrefetch.BACKWARD_PRE for full
              fine-tuning, and mini_trainer (osft, FSDP2) prefetches one block by default.
              Measured +0.188 GiB on Qwen3-4B, which matches 2 bytes x one block.
            + FSDP_RUNTIME_OVERHEAD_BYTES: memory outside PyTorch's allocator (see the constant).
        """
        if not self.count_fsdp_gather or self.num_gpus <= 1:
            return 0
        # The largest block needs the model structure, unless the CSV cache already has it
        cached = getattr(self.model, 'max_block_params', None) if self.found_model else None
        if self.found_model and (cached is None or pd.isna(cached)):
            self._load_model("Could not find the largest decoder block's size in the CSV cache.",
                            trust_remote_code=self.trust_remote_code)
            self._update_model_storage()
            cached = None
        block = int(cached) if cached is not None else self._calc_max_block_params()
        embed = self._get_vocab_size() * self.hidden_size
        root = embed if self._get_config().get_text_config().tie_word_embeddings else 2 * embed
        gathered = FLOAT32_BYTES_N * max(root, block)  # 16-bit weight + 16-bit gradient
        prefetched = FLOAT16_BYTES_N * block
        return gathered + prefetched + FSDP_RUNTIME_OVERHEAD_BYTES


    def _apply_overhead(self, subtotal):
        """
        Apply 0-30% overhead to the subtotal of VRAM needed

        Args:
            subtotal (int): The subtotal of VRAM needed

        Returns:
            gpu_tuple: A triplet of the lower bound, the specific estimate,
                        and upper bound of VRAM required to train this model
            overhead_tuple: A triplet of the lowest, expected, and highest amount of
                            overhead memory required for training
        """
        gpu_vram_total_low: int = int(self.LOW_MULTIPLIER * subtotal)
        gpu_vram_total_mid: int = int(self.MEDIUM_MULTIPLIER *  subtotal)
        gpu_vram_total_high: int = int(self.HIGH_MULTIPLIER * subtotal)
        extra_low: int = max(gpu_vram_total_low - subtotal, 0)
        extra_mid: int = gpu_vram_total_mid - subtotal
        extra_high: int = gpu_vram_total_high - subtotal
        return(gpu_vram_total_low, gpu_vram_total_mid, gpu_vram_total_high), \
                (extra_low, extra_mid, extra_high)


    def _print_results(self, results, overhead, gpu_vram_par, gpu_vram_opt,
                        gpu_vram_grad, gpu_vram_act, gpu_vram_outputs, gpu_vram_additional):
        """
        Print out a breakdown of the estimated memory requirements
        """

        print("Estimations for " + self.model_path + ":\n\n")

        print("Summary:")
        print("The expected amount of memory needed to run this model is about " + 
                ROUNDER(results[1] * self.num_gpus) + " GB") 
        print("The lower and upper bounds are " + 
                ROUNDER(results[0] * self.num_gpus)  + " - " + 
                ROUNDER(results[2] * self.num_gpus) + " GB") 
        print("If you have " + str(self.num_gpus) + " GPUs, you will need about " + \
                ROUNDER(results[1]) + " GB, with bounds of " +
                ROUNDER(results[0]) + " - " + ROUNDER(results[2]) + " GB per GPU")
        print("\n")

        print("Component Breakdown:")
        comp_str = lambda val, name: "Each GPU will need " + ROUNDER(val) + " GB to store the " + name
        print(comp_str(gpu_vram_par, "model parameters"))
        print(comp_str(gpu_vram_opt, "optimizer states"))
        print(comp_str(gpu_vram_grad, "gradients"))
        print(comp_str(gpu_vram_act, "intermediate activations"))

        if self.use_liger:
            print("Since Liger Kernels are being used, no additional memory is needed to store the outputs")
        else:
            print(comp_str(gpu_vram_outputs, "outputs"))
        if gpu_vram_additional > 0:
            print("This method also requires each GPU to use an additional " + ROUNDER(gpu_vram_additional) + " GB")
        print("Up to " + ROUNDER(overhead[2]) + " GB can be expected as overhead")


    def _print_tips(self, results):
        """
        Print out information on how feasible it is to train the model on
        the user's given hardware and, if necessary, recommend the necessary
        amount of additional memory. 
        """

        min_message = "Minimum extra memory required (to reach the low bound of memory requirements): " + \
            ROUNDER(results[0] - self.gpu_memory) + " GB"
        mid_message = "Recommended amount of extra memory (to reach the likely estimated memory requirements): " + \
            ROUNDER(results[1] - self.gpu_memory) + " GB"
        max_message = "Ideal amount of extra memory required (to reach the upper bound of memory requirements): " + \
            ROUNDER(results[2] - self.gpu_memory) + " GB"

        print("\nDecision:")
        
        if results[2] <= self.gpu_memory:
            print("The proposed training setup should work for your hardware.\n")
        elif results[1] <= self.gpu_memory: 
            print("The proposed training setup will likely work for your hardware.\n")
            print(max_message)
        elif results[0] <= self.gpu_memory:
            print("The proposed training setup may work but isn't recommended for your hardware.\n")
            print(mid_message)
            print(max_message)
        else: 
            print("The proposed training setup is impossible for your hardware.\n\n")
            print(min_message)
            print(mid_message)
            print(max_message)
        

    def _calc_subtotal(self):
        """
        Calculate the amount of memory expected before applying overhead.
        """
        # Calculate each piece of memory to be factored into the estimation
        gpu_vram_par = self._calc_model_params()
        gpu_vram_opt: int = self._calc_optimizer()
        gpu_vram_grad: int = self._calc_gradients()
        gpu_vram_act: int = self._calc_intermediate_activations()
        gpu_vram_outputs: int = self._calc_outputs()
        gpu_vram_additional: int = self._calc_additional()

        # Sum up each proposed amount of memory
        subtotal: int = gpu_vram_par + gpu_vram_opt + gpu_vram_grad + \
                        gpu_vram_act + gpu_vram_outputs + gpu_vram_additional

        return subtotal, gpu_vram_par, gpu_vram_opt, gpu_vram_grad, \
            gpu_vram_act, gpu_vram_outputs, gpu_vram_additional


    def estimate(self) -> tuple[int, int, int]:
        """
        Calculate the memory needed to fine tune the given model for the 
        given hyperparameters. After that, determine how possible it is for
        the given hardware to run the model, and note how much more memory
        is needed to make the training more feasible. 

        Note that this estimate assumes training_hub will be used, 
        in which all data types are float32 and the optimizer is always AdamW.

        Return:
            A tuple containing three values:
                lower_bound (int): The lower bound of the memory usage (in bytes)
                expected (int): The expected amount of memory usage (in bytes)
                upper_bound (int): The upper bound of the memory usage (in bytes)
        """  

        subtotal, gpu_vram_par, gpu_vram_opt, gpu_vram_grad, \
            gpu_vram_act, gpu_vram_outputs, gpu_vram_additional = self._calc_subtotal()
    
        # Apply some proportion of overhead to get the final memory calculations
        results, overhead = self._apply_overhead(subtotal)

        # Print out details of the memory breakdown and recommendations based
        # on the user's given hardware. 
        if self.verbose > 1:
            self._print_results(results, overhead, gpu_vram_par,
                                gpu_vram_opt, gpu_vram_grad, gpu_vram_act,
                                gpu_vram_outputs, gpu_vram_additional)
        if self.verbose > 0:
            self._print_tips(results)

        # Return the lower bound, estimated value, and upper bound 
        return results 

    def _find_valid_layers(self):
        """
        Check to see which terms need to be included in the search for valid layers
        """
        target_terms = MODEL_CONFIGS['default']['patterns']
        lowered_model_path = self.model_path.lower()
        if lowered_model_path.find('phi-3') > -1:
            target_terms = MODEL_CONFIGS['phi3']['patterns']
            return target_terms
        for key in MODEL_CONFIGS.keys():
            if lowered_model_path.find(key.lower()) > -1:
                target_terms = MODEL_CONFIGS[key]['patterns']
                return target_terms
        return target_terms


class LoRAEstimator(BasicEstimator):
    """
    An estimator for the memory usage of an LLM trained via LoRA.
    Subclasses the BasicEstimator class.

    batch_size is the micro-batch per process (lora_sft's micro_batch_size), not the
    effective batch size: gradient accumulation doesn't change the peak memory.

    Args (in addition to the BasicEstimator args):
        lora_r (int): The rank size of LoRA's approximation matrices
        enable_model_splitting (bool): If true, estimate for model splitting
                        (device_map="balanced"): work out which GPU holds each layer
                        and return the busiest GPU's memory (default: False). If false
                        and num_gpus > 1, estimate for DDP: one full replica per GPU.
        target_modules (list[str] | None): Module names LoRA is applied to. None (default)
                        matches Unsloth's default: every linear layer in the text decoder.
        fused_loss (bool | None): Whether the loss fuses the lm_head into the cross-entropy, so the
                        logits are never materialized. None (default) decides from measurements:
                        fused, except for the model types in MATERIALIZES_LOGITS. Set it for
                        models whose behavior hasn't been measured yet.
    """
    # QLoRA loads the quantized weights at 4 bits; used when working out the GPU placement
    quantize_4bit: bool = False

    @override
    def __init__(
        self,
        num_gpus: int = 8,
        gpu_memory: int = 85899345920,
        model_path: str = "ibm-granite/granite-3.3-8b-instruct",
        batch_size: int | None = None,
        max_seq_len: int | None = None,
        use_liger: bool = False,
        verbose: int = 1,
        trust_remote_code: bool = False,
        lora_r: int = 32,
        enable_model_splitting: bool = False,
        target_modules: list[str] | None = None,
        fused_loss: bool | None = None,
    ):
        self.enable_model_splitting = enable_model_splitting  # used by _resolve_tokens_per_gpu
        super().__init__(num_gpus=num_gpus,
                        gpu_memory=gpu_memory,
                        model_path=model_path,
                        batch_size=batch_size,
                        max_seq_len=max_seq_len,
                        max_tokens_per_gpu=None,
                        use_liger=use_liger,
                        verbose=verbose,
                        trust_remote_code=trust_remote_code)

        # LoRA estimates need a looser lower bound but can afford a tighter upper bound
        self.LOW_MULTIPLIER = 0.95
        self.MEDIUM_MULTIPLIER = 1.1
        self.HIGH_MULTIPLIER = 1.2

        # LoRA stores everything in Float16
        self.main_dtype_bytes = FLOAT16_BYTES_N
        self.model_bytes = FLOAT16_BYTES_N

        self.lora_r = lora_r
        self.target_modules = target_modules
        self.fused_loss = fused_loss

        # Determine the number of parameters needed by LoRA. The CSV cache only holds the
        # default (all linear layers), so custom target_modules need the meta model, and so
        # does model splitting, to work out which GPU holds each layer, and QLoRA, to work out
        # which weights bitsandbytes quantizes.
        cached = getattr(self.model, 'lora_weight_size', None) if self.found_model else None
        has_cached = cached is not None and not pd.isna(cached)
        needs_structure = target_modules is not None or enable_model_splitting or self.quantize_4bit
        if self.found_model and (needs_structure or not has_cached):
            self._load_model("The estimate needs the model structure.", trust_remote_code=trust_remote_code)
            if not has_cached:
                self._update_model_storage()
        if target_modules is None and has_cached:
            self.lora_weight_size = int(cached)
        else:
            self.lora_weight_size = self._calc_lora_weight_size(target_modules)
        self.AB_params = self.lora_weight_size * lora_r


    @override
    def _resolve_tokens_per_gpu(self, batch_size: int | None,
                                max_seq_len: int | None, max_tokens_per_gpu: int | None):
        """
        Find the number of tokens that will be processed by each GPU.
        For LoRA, batch_size is the micro-batch (lora_sft's micro_batch_size, i.e. the
        per_device_train_batch_size), so each GPU processes batch_size * max_seq_len tokens in
        both modes: with model splitting the one process's micro-batch passes through every GPU,
        and without it (DDP) every process runs its own micro-batch.
        """
        if batch_size is None or max_seq_len is None:
            raise ValueError("batch_size and max_seq_len must be provided")
        self.tokens_per_gpu = batch_size * max_seq_len


    def _calc_weight_bytes(self) -> float:
        """
        The size of the whole model's frozen weights as loaded: bf16 for LoRA (see QLoRAEstimator).

        Returns:
            float: The weights' bytes
        """
        return self.num_params * self.model_bytes


    def _gpu_components(self, weights: float, lora_weight_size: float, outputs: float) -> tuple[float, ...]:
        """
        One GPU's memory, the same per-GPU formula for every mode:
            weights on the GPU (bf16, or 4-bit for QLoRA)
            + LoRA params on the GPU x 16 bytes: fp32 weight (4), fp32 gradient (4), 2 fp32 AdamW moments (8)
            + one decoder layer's working set (_calc_intermediate_activations)
            + the outputs (logits and lm_head workspace), on the lm_head GPU only

        Args:
            weights (float): Bytes of frozen weights on the GPU
            lora_weight_size (float): LoRA weight dims (in + out) on the GPU, before multiplying by lora_r
            outputs (float): Bytes of logits and lm_head workspace on the GPU

        Returns:
            tuple: (params, optimizer, gradients, activations, outputs), in bytes
        """
        lora_params = lora_weight_size * self.lora_r
        return (
            weights + lora_params * FLOAT32_BYTES_N,
            lora_params * FLOAT32_BYTES_N * ADAMW_PARAMS_N,
            lora_params * FLOAT32_BYTES_N,
            self._calc_intermediate_activations(),
            outputs,
        )


    @override
    def _calc_model_params(self):
        """
        Calcuate the VRAM for storing one full replica's parameters: the frozen weights plus
        the fp32 LoRA matrices. Without model splitting (DDP) every GPU holds this.
        """
        return self._gpu_components(self._calc_weight_bytes(), self.lora_weight_size, 0)[0]


    @override
    def _calc_gradients(self):
        """
        Calcuate the VRAM for storing one full replica's gradients: fp32, LoRA matrices only.
        """
        return self._gpu_components(0, self.lora_weight_size, 0)[2]


    @override
    def _calc_optimizer(self):
        """
        Calculate the VRAM for storing one full replica's optimizer states: 2 fp32 AdamW
        moments, LoRA matrices only.
        """
        return self._gpu_components(0, self.lora_weight_size, 0)[1]


    @override
    def _calc_intermediate_activations(self):
        """
        One decoder layer's live working set: WS_BYTES_PER_MLP_UNIT x MLP width x tokens.
        With Unsloth's offloaded gradient checkpointing each GPU holds about one layer's working
        set, so it isn't multiplied by the number of layers or divided by the number of GPUs.
        """
        return WS_BYTES_PER_MLP_UNIT * self._calc_mlp_width() * self.tokens_per_gpu


    def _calc_split_placement(self) -> tuple[dict[str, int | str], dict[int | str, float]] | None:
        """
        Work out which device holds each module under device_map="balanced", using the same
        transformers helpers that from_pretrained runs, on the meta model.

        transformers' get_balanced_memory is used rather than accelerate's: accelerate sizes the
        per-GPU buffer from the first no-split block, transformers from the largest one, which
        matters for models mixing block types (e.g. Nemotron's MoE and Mamba layers).

        Returns:
            tuple | None: (device_map, loaded weight bytes per device), or None if this
                          transformers version doesn't provide the helpers or accelerate
                          (which they need) isn't installed
        """
        from transformers.utils import is_accelerate_available
        if not is_accelerate_available():
            return None
        try:
            from transformers.integrations.accelerate import (
                compute_module_sizes,
                get_balanced_memory,
                infer_auto_device_map,
            )
        except ImportError:
            return None

        sizer = _PlacementSizer(self.model, self.quantize_4bit)
        no_split = self.model._no_split_modules
        max_memory = {gpu: self.gpu_memory for gpu in range(self.num_gpus)} | {"cpu": 10 * 1024**4}
        # accelerate warns about every GPU in max_memory that this machine doesn't have,
        # but the estimate is usually run away from the training hardware
        accelerate_logger = logging.getLogger("accelerate.utils.modeling")
        old_level = accelerate_logger.level
        accelerate_logger.setLevel(logging.ERROR)
        try:
            balanced = get_balanced_memory(self.model, max_memory=max_memory,
                                           no_split_module_classes=no_split, hf_quantizer=sizer)
            balanced = sizer.adjust_max_memory(balanced)
            device_map = infer_auto_device_map(self.model, max_memory=balanced,
                                               no_split_module_classes=no_split, hf_quantizer=sizer)
        finally:
            accelerate_logger.setLevel(old_level)
        module_sizes, _ = compute_module_sizes(self.model, sizer)
        weights: dict[int | str, float] = defaultdict(float)
        for module_name, device in device_map.items():
            weights[device] += module_sizes[module_name]
        return device_map, dict(weights)


    @staticmethod
    def _device_of(module_name: str, device_map: dict[str, int | str]) -> int | str | None:
        """
        Find the device a module was placed on.

        Args:
            module_name (str): The module's name
            device_map (dict[str, int | str]): Module name -> device, as from infer_auto_device_map

        Returns:
            int | str | None: The device of the most specific entry containing the module, or of the
                              module's first child if it was split across devices
        """
        best_len, device = -1, None
        for key, dev in device_map.items():
            if (key == "" or module_name == key or module_name.startswith(key + ".")) and len(key) > best_len:
                best_len, device = len(key), dev
        if device is None:
            device = next((dev for key, dev in device_map.items() if key.startswith(module_name + ".")), None)
        return device


    def _calc_mlp_width(self) -> int:
        """
        The MLP width a token goes through in one decoder layer: intermediate_size for dense
        models, or experts per token x expert width + shared expert width for MoE models.

        Returns:
            int: The MLP width
        """
        text_config = self._get_config().get_text_config()

        def first(*names: str) -> int | None:
            """The first of these text config attributes that is set (the largest, if per-layer)."""
            for name in names:
                value = getattr(text_config, name, None)
                if value:
                    return max(value) if isinstance(value, (list, tuple)) else value
            return None

        experts_per_token = first("num_experts_per_tok")
        if experts_per_token and first("n_routed_experts", "num_experts", "num_local_experts"):
            expert_width = first("moe_intermediate_size", "expert_intermediate_size", "intermediate_size")
            shared_width = (first("moe_shared_expert_intermediate_size", "shared_expert_intermediate_size")
                            or (first("n_shared_experts") or 0) * expert_width)
            return experts_per_token * expert_width + shared_width
        return first("intermediate_size") or 4 * self.hidden_size


    def _materializes_logits(self) -> bool:
        """
        Whether training materializes the output logits. Unsloth fuses the lm_head into the
        cross-entropy loss by default, so the logits never exist, except for the model types
        in MATERIALIZES_LOGITS, whose lm_head was observed to run every step.

        Returns:
            bool: True if the logits are materialized
        """
        if self.fused_loss is not None:
            return not self.fused_loss
        if self.use_liger:  # Liger's loss is a fused linear + cross-entropy too
            return False
        config = self._get_config()  # the CSV cache doesn't store the model type
        model_types = (config.model_type, config.get_text_config().model_type)
        return any(model_type.startswith(MATERIALIZES_LOGITS) for model_type in model_types)


    def _calc_logits(self) -> int:
        """
        Memory for the output logits of one GPU's tokens, or 0 if they're never materialized
        (see _materializes_logits).

        Returns:
            int: The logits' bytes: fp32 logits plus a bf16 copy
        """
        if not self._materializes_logits():
            return 0
        return int(self.tokens_per_gpu * self._get_vocab_size() * (FLOAT32_BYTES_N + FLOAT16_BYTES_N))


    def _calc_lm_head_workspace(self) -> int:
        """
        Extra memory the loss needs next to the lm_head. None for LoRA; see QLoRAEstimator.

        Returns:
            int: The workspace's bytes
        """
        return 0


    @override
    def _calc_outputs(self):
        """
        Calculate the VRAM for storing the output logits and the loss's lm_head workspace.
        Without model splitting every GPU runs its own lm_head on its own tokens.
        """
        return self._calc_logits() + self._calc_lm_head_workspace()


    def _calc_split_subtotal(self):
        """
        Estimate each GPU's memory under model splitting and return the busiest GPU's.

        device_map="balanced" doesn't divide the model evenly, and the lm_head lives on a single
        GPU, so each GPU gets its own estimate:
            weights on the GPU (bf16, or 4-bit for QLoRA)
            + LoRA params on the GPU x 16 bytes (fp32 weight, gradient and 2 AdamW moments)
            + one decoder layer's working set: 30 bytes x MLP width x tokens. Not divided by the
              number of GPUs, and not multiplied by the number of layers.
            + logits, on the lm_head GPU only, and only if they're materialized (_calc_logits),
              plus QLoRA's lm_head workspace there (_calc_lm_head_workspace).
        This is _gpu_components, the formula the DDP / one-GPU path applies to the whole model.
        Falls back to an even split if transformers can't work out the placement.

        Returns:
            The busiest GPU's subtotal and its components, in the same order as _calc_subtotal
        """
        blocks = self._find_decoder_blocks()
        lora_per_layer = self._calc_lora_weight_size_per_layer(self.target_modules)
        head = self.model.get_output_embeddings()
        head_name = next((name for name, module in self.model.named_modules() if module is head), None)

        placement = self._calc_split_placement()
        lora_on: dict[int | str, int] = defaultdict(int)
        if placement is not None:
            device_map, weights = placement
            gpus = sorted(device for device in weights if isinstance(device, int))
            for layer, size in lora_per_layer.items():
                lora_on[self._device_of(f"{blocks}.{layer}", device_map)] += size
            head_gpu = self._device_of(head_name, device_map) if head_name else gpus[-1]
            # If the model doesn't fit, the placement offloads the rest to the CPU or disk. Count it
            # on the GPUs anyway, so the estimate shows how much memory a fitting setup needs.
            offloaded = sum(size for device, size in weights.items() if not isinstance(device, int))
            if offloaded:
                warnings.warn("The model doesn't fit on " + str(self.num_gpus) + " GPUs: "
                              "device_map=\"balanced\" would offload part of it to the CPU or disk.",
                              stacklevel=2)
                for gpu in gpus:
                    weights[gpu] += offloaded / len(gpus)
        else:
            warnings.warn("Could not work out the device_map=\"balanced\" placement with this "
                          "transformers version. Assuming the model is split evenly across GPUs.")
            gpus = list(range(self.num_gpus))
            total = _PlacementSizer(self.model, self.quantize_4bit).total_size(self.model)
            weights = {gpu: total / self.num_gpus for gpu in gpus}
            lora_on = {gpu: sum(lora_per_layer.values()) / self.num_gpus for gpu in gpus}
            head_gpu = gpus[-1]

        outputs = self._calc_outputs()
        self.split_components: dict[int, tuple[float, ...]] = {
            gpu: self._gpu_components(weights[gpu], lora_on.get(gpu, 0), outputs if gpu == head_gpu else 0)
            for gpu in gpus
        }
        busiest = max(gpus, key=lambda gpu: sum(self.split_components[gpu]))
        par, opt, grad, act, outputs = self.split_components[busiest]
        subtotal = par + opt + grad + act + outputs
        return subtotal, par, opt, grad, act, outputs, 0


    @override
    def _calc_subtotal(self):
        """
        Calculate the amount of memory expected before applying overhead.
        With model splitting, this is the busiest GPU's memory (see _calc_split_subtotal).
        Without it (one GPU or DDP), every GPU holds a full replica, its own LoRA and optimizer
        state and its own micro-batch, so the same per-GPU formula (_gpu_components) is applied
        to the whole model on one GPU.
        """
        if self.enable_model_splitting:
            return self._calc_split_subtotal()

        par, opt, grad, act, outputs = self._gpu_components(
            self._calc_weight_bytes(), self.lora_weight_size, self._calc_outputs())
        subtotal = par + opt + grad + act + outputs
        return subtotal, par, opt, grad, act, outputs, 0

    def _print_results(self, results, overhead, gpu_vram_par, gpu_vram_opt,
                        gpu_vram_grad, gpu_vram_act, gpu_vram_outputs, gpu_vram_additional):
        if self.verbose > 0:
            print("NOTE: Due to its memory efficiency, " + \
                    "LoRA's lower bound estimate is lower than the basic sum of the components.\n")
        if self.enable_model_splitting:
            print("With model splitting, the GPUs don't use the same amount of memory. Before overhead:")
            for gpu, components in self.split_components.items():
                print("  GPU " + str(gpu) + ": " + ROUNDER(sum(components)) + " GB")
            print("The estimate below is for the busiest GPU.\n")
        super()._print_results(results, overhead, gpu_vram_par, gpu_vram_opt,
                        gpu_vram_grad, gpu_vram_act, gpu_vram_outputs, gpu_vram_additional)


class QLoRAEstimator(LoRAEstimator):
    """
    An estimator for the memory usage of an LLM trained via QLoRA.
    It's the same as LoRA, except that bitsandbytes loads the nn.Linear weights in 4 bits.
    Everything else (embeddings, lm_head, norms, vision towers, fused 3D expert tensors)
    stays in bf16, so MoE models with fused experts save much less than num_params x 0.5.
    """
    quantize_4bit: bool = True
    @override
    def __init__(
        self,
        num_gpus: int = 8,
        gpu_memory: int = 85899345920,
        model_path: str = "ibm-granite/granite-3.3-8b-instruct",
        batch_size: int | None = None,
        max_seq_len: int | None = None,
        use_liger: bool = False,
        verbose: int = 1,
        trust_remote_code: bool = False,
        lora_r: int = 32,
        enable_model_splitting: bool = False,
        target_modules: list[str] | None = None,
        fused_loss: bool | None = None,
    ):
        super().__init__(num_gpus=num_gpus,
                        gpu_memory=gpu_memory,
                        model_path=model_path,
                        batch_size=batch_size,
                        max_seq_len=max_seq_len,
                        use_liger=use_liger,
                        verbose=verbose,
                        trust_remote_code=trust_remote_code,
                        lora_r=lora_r,
                        enable_model_splitting=enable_model_splitting,
                        target_modules=target_modules,
                        fused_loss=fused_loss)
        self.HIGH_MULTIPLIER = 1.3 # Use a looser upper bound
        self.model_bytes = FLOAT4_BYTES_N # The quantized weights are stored in 4 bits
        # The size bitsandbytes actually loads: the same sizes transformers uses for the placement
        self.loaded_weight_bytes = _PlacementSizer(self.model, quantize_4bit=True).total_size(self.model)


    @override
    def _calc_weight_bytes(self) -> float:
        """
        The size of the whole model's frozen weights as bitsandbytes loads them: 4-bit
        nn.Linear weights, everything else bf16.

        Returns:
            float: The weights' bytes
        """
        return self.loaded_weight_bytes


    @override
    def _calc_lm_head_workspace(self) -> int:
        """
        With the fused loss, an untied lm_head needs a workspace the size of a bf16 copy of
        itself on its GPU. Measured on Muse Glimmer 30B (PR #163 review).

        Returns:
            int: lm_head parameters x 2 bytes for untied models with a fused loss, otherwise 0
        """
        head = self.model.get_output_embeddings()
        if head is None or self._materializes_logits() or self.model.config.get_text_config().tie_word_embeddings:
            return 0
        return head.weight.numel() * FLOAT16_BYTES_N


class OSFTEstimator(BasicEstimator):
    """
    An estimator for the memory usage of an LLM trained via OSFT. 
    Subclasses the BasicEstimator class. Note that OSFT uses Liger Kernels, so use_liger
    is set to True by default. 

    Args (in addition to the BasicEstimator args):
        unfreeze_rank_ratio (float): The portion of the weight matrix that is unfrozen
                                    during OSFT.
    """
    @override
    def __init__(
        self,
        num_gpus: int = 8,
        gpu_memory: int = 85899345920,
        model_path: str = "ibm-granite/granite-3.3-8b-instruct",
        batch_size: int | None = None,
        max_seq_len: int | None = None,
        max_tokens_per_gpu: int | None = None,
        use_liger: bool = True,
        verbose: int = 1,
        trust_remote_code: bool = False,
        unfreeze_rank_ratio: float = 0.25,
        count_fsdp_gather: bool = False,
    ):
        super().__init__(num_gpus=num_gpus,
                        gpu_memory=gpu_memory,
                        model_path=model_path,
                        batch_size=batch_size,
                        max_seq_len=max_seq_len,
                        max_tokens_per_gpu=max_tokens_per_gpu,
                        use_liger=use_liger,
                        verbose=verbose,
                        trust_remote_code=trust_remote_code,
                        count_fsdp_gather=count_fsdp_gather)

        self.output_constant = 7/3
        self.unfreeze_rank_ratio = unfreeze_rank_ratio
        if not (0.0 <= self.unfreeze_rank_ratio <= 1.0):
            raise ValueError("Ratio must be in the range [0, 1]")

        # Check to see which terms need to be included in the search for valid layers
        self.target_terms = self._find_valid_layers()

        # Determine the number of additional OSFT params
        if self.found_model:
            if hasattr(self.model, 'osft_params'):
                self.osft_params = self.model.osft_params
            else:
                self.found_model = False
                self._load_model("Could not find the number of OSFT parameters in the CSV cache.", 
                                trust_remote_code=trust_remote_code)
                self.osft_params = self._calc_osft_params()
                self._update_model_storage()
        else:
            self.osft_params = self._calc_osft_params()


    @override
    def _calc_model_params(self):
        """
        Override the model parameter calculation by calculating based on OSFT's parameters
        """
        return self.osft_params / self.num_gpus 


    @override
    def _calc_gradients(self):
        """
        Calculate the VRAM for storing the gradients.
        In OSFT, only the unfrozen gradients are stored in memory,
        so we factor in the unfreeze rank ratio
        """
        return self.num_trainable_params * self.main_dtype_bytes * self.unfreeze_rank_ratio / self.num_gpus 

    
    @override
    def _calc_intermediate_activations(self):
        """
        Calculate the VRAM for storing the intermediate activations.
        In OSFT, the intermediate activations are only stored for the unfrozen parameters,
        so we factor in the unfreeze rank ratio
        """
        return (self.tokens_per_gpu * self.main_dtype_bytes  * self.num_layers * self.hidden_size)  * self.unfreeze_rank_ratio


class OSFTEstimatorExperimental(OSFTEstimator):
    def __init__(self,
                num_gpus: int = 8,
                gpu_memory: int = 85899345920,
                model_path: str = "ibm-granite/granite-3.3-8b-instruct",
                batch_size: int | None = None,
                max_seq_len: int | None = None,
                max_tokens_per_gpu: int | None = None,
                use_liger: bool = True,
                verbose: int = 1,
                trust_remote_code: bool = False,
                unfreeze_rank_ratio: float = 0.25,
                count_fsdp_gather: bool = False,
                ):
        reason = "All experimental functionality has been moved into the main OSFTEstimator class, " + \
            "please use that instead.\nIf you are seeing this by using the 'osft-e' option in the " + \
            "estimate function, please use 'osft' instead."
        warnings.warn(reason, category=DeprecationWarning, stacklevel=2)
        
        super().__init__(num_gpus=num_gpus,
                        gpu_memory=gpu_memory,
                        model_path=model_path,
                        batch_size=batch_size,
                        max_seq_len=max_seq_len,
                        max_tokens_per_gpu=max_tokens_per_gpu,
                        use_liger=use_liger,
                        verbose=verbose,
                        trust_remote_code=trust_remote_code,
                        unfreeze_rank_ratio=unfreeze_rank_ratio,
                        count_fsdp_gather=count_fsdp_gather)

class GRPOEstimator(BasicEstimator):
    """
    An estimator for the per-GPU memory of an LLM trained via lora_grpo / grpo on the verl backend.
    Subclasses the BasicEstimator class.

    verl runs FSDP training and vLLM rollout on the same GPUs and takes turns, so the estimate
    is the busiest of four phases (see _calc_subtotal):
        rollout:        model params + optimizer states + vLLM's reservation
        training:       model params + optimizer states + gradients + activations + outputs
        optimizer step: model params + optimizer states + gradients + AdamW's fp32 temporaries
        weight sync:    model params + optimizer states + vLLM's bf16 weights + the fp32
                        copies verl makes to send the weights (see _calc_additional)

    Calibrated on 5 verl 0.9.1 runs of Qwen/Qwen3-4B on 1 x H100 80GB (lora_r 16-128,
    gpu_memory_utilization=0.45, max_tokens=512, max_prompt_length=16384, load_format=dummy,
    Dr. GRPO, longest prompt 14,721 tokens): the expected value is within 0.4 GiB of the
    nvidia-smi peak. The optimizer-step and weight-sync copies were measured per verl call
    (torch.cuda.max_memory_allocated) on granite-3.3-2b LoRA and full GRPO, and checked on 13
    LoRA and 7 full-GRPO models (1-8B, 1 GPU): the actor peaks at 8 bytes/param (LoRA) and
    20 bytes/param (full GRPO). Multi-GPU runs are extrapolated.

    The actor loads the model the way verl does: configs registered for
    AutoModelForImageTextToText (e.g. Qwen3.5) are loaded with their vision tower, which
    verl's all-linear LoRA also adapts, so the actor counts those weights. vLLM's weights are
    the text model only, as with lora_grpo's language_model_only=True.

    Not counted: during rollout, nvidia-smi can show vLLM well above gpu_memory_utilization
    (up to ~28 GiB more on gemma-3-1b full GRPO). The sampler's per-step fp32 buffers
    (requests x vocab) grow as requests join, and PyTorch caches each outgrown block. That cache
    is reclaimable, not required: PyTorch frees it when an allocation fails, and the same run
    capped to ~52 GiB peaked at 50.9 GiB (50.8 GiB predicted). So the estimate is the memory the
    run needs, not the nvidia-smi peak on an otherwise empty GPU.
    Not modeled: without flash-attn, attention falls back to sdpa, which
    needs an explicit T x T mask for packed micro-batches (the old-logprob pass packs 2
    sequences) and sliding-window layers (e.g. gemma-3). That transient grows with the square of
    the tokens: 15 GiB for 2 x 30k tokens on gemma-3-1b, more than the training phase above
    ~16k-token sequences. The estimate assumes flash-attn's variable-length kernels.

    vLLM reserves gpu_memory_utilization x the GPU's total memory, so pass the device's real
    total (nvidia-smi memory.total, e.g. 81559 MiB for an H100 80GB) as gpu_memory.

    Args (in addition to the BasicEstimator args):
        max_seq_len (int): Longest prompt + response. verl trains one sequence per GPU per
                        micro-batch, so this is the token count of the activations. Use the
                        longest prompt in the data plus max_tokens.
        lora_r (int | None): The LoRA rank. 0 or None means full GRPO (every weight trained).
        gpu_memory_utilization (float): vLLM's share of each GPU (lora_grpo's default: 0.45)
        load_format (str): vLLM's rollout.load_format. The full fp32 copy at weight sync is
                        made with "dummy" and "safetensors" alike; only layered_summon needs
                        "safetensors" (the base weights preloaded in vLLM).
        tensor_parallel_size (int): vLLM's tensor parallel size
        layered_summon (bool): verl's rollout.layered_summon. Meant to gather one FSDP unit at a
                        time, but with verl 0.9.1's LoRA wrap policy it finds no unit to gather and
                        falls back to a sharded state_dict of the whole model (see
                        _calc_additional), which still avoids the 2 full copies of the default sync.
    """
    @override
    def __init__(
        self,
        num_gpus: int = 1,
        gpu_memory: int = 85899345920,
        model_path: str = "Qwen/Qwen3-4B",
        max_seq_len: int | None = None,
        verbose: int = 1,
        trust_remote_code: bool = False,
        lora_r: int | None = 32,
        gpu_memory_utilization: float = 0.45,
        load_format: str = "dummy",
        tensor_parallel_size: int = 1,
        layered_summon: bool = False,
    ):
        if not 0.0 < gpu_memory_utilization < 1.0:
            raise ValueError("gpu_memory_utilization must be in (0, 1)")
        if layered_summon and lora_r and load_format == "dummy":
            # verl's collect_lora_params raises the same error at the first weight sync
            raise ValueError("layered_summon needs the base model preloaded in vLLM; "
                             "set load_format='safetensors'")
        if lora_r is None:
            lora_r = 0  # as in the verl backend, None means full GRPO
        if lora_r < 0:
            raise ValueError("lora_r must be >= 0 (0 or None means full GRPO)")
        super().__init__(num_gpus=num_gpus,
                        gpu_memory=gpu_memory,
                        model_path=model_path,
                        batch_size=1,
                        max_seq_len=max_seq_len,
                        max_tokens_per_gpu=None,
                        use_liger=False,
                        verbose=verbose,
                        trust_remote_code=trust_remote_code)

        # The phases are calibrated to the measured peak, so the expected value isn't padded
        self.LOW_MULTIPLIER = 0.95
        self.MEDIUM_MULTIPLIER = 1.0
        self.HIGH_MULTIPLIER = 1.1

        self.lora_r = lora_r
        self.gpu_memory_utilization = gpu_memory_utilization
        self.load_format = load_format
        self.tensor_parallel_size = tensor_parallel_size
        self.layered_summon = layered_summon

        # The actor's model: the text model, plus the vision tower for image-text configs.
        # verl's default target_modules="all-linear" adapts every linear layer except the
        # lm_head: the text decoder (the estimator's LoRA count) and any vision tower.
        # LoRA trains only the adapters; full GRPO trains every actor weight.
        self.actor_params, non_text_lora_weight_size = self._calc_actor_sizes()
        self.lora_weight_size = (self._cached_or_computed('lora_weight_size', self._calc_lora_weight_size)
                                 + non_text_lora_weight_size) if lora_r else 0
        self.lora_params = self.lora_weight_size * lora_r
        self.num_trainable_params = self.lora_params if lora_r else self.actor_params


    def _calc_actor_sizes(self) -> tuple[int, int]:
        """
        The parameter count of the model verl's actor loads, and the LoRA weight size of its
        non-text linear layers. verl loads configs registered for AutoModelForImageTextToText
        with that class (verl.utils.model.get_hf_auto_model_class), so the vision tower is on
        the actor even when vLLM runs text-only. Other configs load the text model.

        Returns:
            tuple[int, int]: (actor params, summed in + out features of the non-text
                            nn.Linear layers; multiply by lora_r for their LoRA params)
        """
        try:
            from transformers import AutoModelForImageTextToText
        except ImportError:
            return self.num_params, 0
        # The checkpoint's own config: the meta model's config can be the text sub-config
        # (AutoModelForCausalLM builds e.g. Qwen3.5's text model from its Qwen3_5TextConfig)
        config = AutoConfig.from_pretrained(self.model_path, trust_remote_code=self.trust_remote_code)
        if type(config) not in AutoModelForImageTextToText._model_mapping.keys():
            return self.num_params, 0
        with torch.device('meta'):
            model = AutoModelForImageTextToText.from_config(config, trust_remote_code=self.trust_remote_code)
        head = model.get_output_embeddings()
        non_text = sum(module.in_features + module.out_features for name, module in model.named_modules()
                       if isinstance(module, torch.nn.Linear) and module is not head
                       and any(term in name for term in NON_TEXT_MODULE_TERMS))
        return model.num_parameters(), non_text


    @override
    def _resolve_tokens_per_gpu(self, batch_size: int | None,
                                max_seq_len: int | None, max_tokens_per_gpu: int | None):
        """
        verl trains one sequence per GPU per micro-batch (ppo_micro_batch_size_per_gpu=1),
        so each GPU processes one longest sequence.
        """
        if max_seq_len is None:
            raise ValueError("max_seq_len (longest prompt + response) must be provided")
        self.tokens_per_gpu = max_seq_len


    def _cached_or_computed(self, key: str, compute: Callable[[], int]) -> int:
        """
        A model size from the CSV cache, or computed from the meta model (built if needed).

        Args:
            key (str): The CSV cache column, e.g. 'lora_weight_size' or 'max_block_params'
            compute (Callable[[], int]): Computes the value from the meta model on a cache miss

        Returns:
            int: The cached or computed value
        """
        cached = getattr(self.model, key, None) if self.found_model else None
        if cached is not None and not pd.isna(cached):
            return int(cached)
        if self.found_model:
            # _load_model resets num_trainable_params to every weight of the meta model;
            # keep this estimator's count (the LoRA params for LoRA runs)
            trainable = getattr(self, "num_trainable_params", None)
            self._load_model(f"Could not find {key} in the CSV cache.", trust_remote_code=self.trust_remote_code)
            self.found_model = False
            self._update_model_storage()
            if trainable is not None:
                self.num_trainable_params = trainable
        return int(compute())


    @override
    def _calc_model_params(self):
        """
        Calculate the VRAM for the model parameters: verl trains in fp32 (with bf16 mixed
        precision), so the base weights and the LoRA weights are fp32, sharded by FSDP.
        """
        return (self.actor_params + self.lora_params) * FLOAT32_BYTES_N / self.num_gpus


    @override
    def _calc_gradients(self):
        """
        Calculate the VRAM for the fp32 gradients of the trained params (training phase only).
        """
        return self.num_trainable_params * FLOAT32_BYTES_N / self.num_gpus


    @override
    def _calc_optimizer(self):
        """
        Calculate the VRAM for the 2 fp32 AdamW moments of the trained params.
        """
        return self.num_trainable_params * FLOAT32_BYTES_N * ADAMW_PARAMS_N / self.num_gpus


    @override
    def _calc_intermediate_activations(self):
        """
        Calculate the VRAM for the activations of one sequence during the forward/backward pass:
        the bf16 checkpointed hidden states of every layer plus the block recomputed during
        backward (VERL_ACTIVATION_BYTES_PER_TOKEN_HIDDEN_LAYER).
        """
        return (self.tokens_per_gpu * VERL_ACTIVATION_BYTES_PER_TOKEN_HIDDEN_LAYER
                * self.hidden_size * self.num_layers)


    @override
    def _calc_outputs(self):
        """
        Calculate the VRAM for the logits during the forward/backward pass. verl's fused kernel
        (use_fused_kernels=True, set by lora_grpo) works on 512 tokens at a time, so this is one
        chunk's buffers and doesn't grow with the sequence length.
        """
        chunk = min(self.tokens_per_gpu, VERL_FUSED_LOGITS_CHUNK_TOKENS)
        return chunk * self._get_vocab_size() * VERL_FUSED_LOGITS_BYTES


    @override
    def _calc_additional(self, phase: str = "training"):
        """
        Calculate the memory each phase needs on top of the training state:
            every phase: VERL_RUNTIME_OVERHEAD_BYTES (CUDA contexts, NCCL, allocator slack)
            rollout:     vLLM's reservation, gpu_memory_utilization x gpu_memory
            training:    with num_gpus > 1, FSDP gathering one decoder block and prefetching the next (bf16)
            optimizer step: torch AdamW's temporaries, one fp32 copy of the trained params
                         (sharded). Large for full GRPO (the actor's peak), tiny for LoRA.
            weight sync: vLLM's bf16 weights + the fp32 copies verl makes to send the weights,
                         on every sync (allocation traces of verl 0.9.1, 2 x H100):
                         LoRA: collect_lora_params wraps the whole model in FSDP1's
                         summon_full_params, which materializes every weight in fp32 although
                         only the adapters are sent. With more than one GPU, the model is
                         also moved to the CPU and back inside the summon, so a second full
                         fp32 copy coexists with the gathered one (measured: 2.04x a full fp32
                         model on the first sync, 1.86x later, on 2-8 GPUs; 1.02x on 1 GPU).
                         The tensors are moved to the CPU before they are sent, so the transfer
                         bucket (VERL_WEIGHT_BUCKET_BYTES) comes after the copies are freed.
                         layered_summon (LoRA, more than one GPU, load_format != "dummy"):
                         layered_summon_lora_params looks for "lora_" parameters in each FSDP
                         unit, but verl's LoRA wrap policy makes every lora_A / lora_B Linear its
                         own unit (parameter "weight"), so it finds none and falls back to
                         get_peft_model_state_dict on the whole model. That FSDP1 state_dict()
                         makes a sharded fp32 copy of every entry: the state_dict / num_gpus
                         (Mistral-7B, 2 GPUs: 13.4 GiB measured, 13.5 predicted).
                         Upstream fix (open): https://github.com/verl-project/verl/pull/8673;
                         it would bound the sync to one FSDP unit at a time (revisit this term).
                         Full GRPO: state_dict() makes the same sharded fp32 copies; then each
                         entry is gathered in full (with more than one GPU) and copied into the
                         transfer bucket, which is held for the whole sync. Llama-3.2-1B, 2 GPUs:
                         2.79 (copies) + 3.00 (bucket) + 0.99 (the embedding gathered) GiB.
                         The gather is the largest entry: usually the embedding, but e.g. an MoE's
                         fused expert tensor or a wide MLP projection can be larger.
                         The state_dict lists tied embeddings twice (embed_tokens and lm_head).
        """
        if phase == "rollout":
            return self.gpu_memory_utilization * self.gpu_memory + VERL_RUNTIME_OVERHEAD_BYTES
        if phase == "training":
            gather = 0
            if self.num_gpus > 1:
                gather = 2 * FLOAT16_BYTES_N * self._cached_or_computed('max_block_params', self._calc_max_block_params)
            return gather + VERL_RUNTIME_OVERHEAD_BYTES
        if phase == "optimizer step":
            return self.num_trainable_params * FLOAT32_BYTES_N / self.num_gpus + VERL_RUNTIME_OVERHEAD_BYTES
        embed = self._get_vocab_size() * self.hidden_size
        tied = self._get_config().get_text_config().tie_word_embeddings
        state_dict_copies = (self.actor_params + (embed if tied else 0)) * FLOAT32_BYTES_N / self.num_gpus
        if not self.lora_r:
            # Each entry is gathered in full, one at a time: the largest one sets the peak.
            # (A cache from before max_param_numel was added lacks it: it's then computed.)
            largest = max(embed, self._cached_or_computed('max_param_numel', self._calc_max_param_numel))
            gathered = largest * FLOAT32_BYTES_N if self.num_gpus > 1 else 0
            synced = state_dict_copies + gathered + VERL_WEIGHT_BUCKET_BYTES
        elif self.layered_summon and self.load_format != "dummy" and self.num_gpus > 1:
            synced = max(state_dict_copies, VERL_WEIGHT_BUCKET_BYTES)
        else:
            copies = 2 if self.num_gpus > 1 else 1
            synced = max(copies * self.actor_params * FLOAT32_BYTES_N, VERL_WEIGHT_BUCKET_BYTES)
        vllm_weights = self.num_params * FLOAT16_BYTES_N / self.tensor_parallel_size
        return vllm_weights + synced + VERL_RUNTIME_OVERHEAD_BYTES


    @override
    def _calc_subtotal(self):
        """
        Calculate the busiest phase's memory before applying overhead. The model params and
        optimizer states stay on the GPU throughout; the gradients only exist while training,
        the activations and outputs only during the forward/backward pass, and vLLM's
        reservation only while it is awake.
        """
        par, opt, grad = self._calc_model_params(), self._calc_optimizer(), self._calc_gradients()
        self.phases = {
            "rollout": (par, opt, 0, 0, 0, self._calc_additional("rollout")),
            "training": (par, opt, grad, self._calc_intermediate_activations(),
                         self._calc_outputs(), self._calc_additional("training")),
            "optimizer step": (par, opt, grad, 0, 0, self._calc_additional("optimizer step")),
            "weight sync": (par, opt, 0, 0, 0, self._calc_additional("weight sync")),
        }
        self.peak_phase = max(self.phases, key=lambda name: sum(self.phases[name]))
        components = self.phases[self.peak_phase]
        return (sum(components), *components)


    @override
    def _print_results(self, results, overhead, gpu_vram_par, gpu_vram_opt,
                        gpu_vram_grad, gpu_vram_act, gpu_vram_outputs, gpu_vram_additional):
        print("verl alternates between phases. Per GPU, before overhead:")
        for name, components in self.phases.items():
            print("  " + name + ": " + ROUNDER(sum(components)) + " GB")
        print("The estimate below is for the " + self.peak_phase + " phase.\n")
        super()._print_results(results, overhead, gpu_vram_par, gpu_vram_opt,
                        gpu_vram_grad, gpu_vram_act, gpu_vram_outputs, gpu_vram_additional)


def estimate(
        training_method: str = "sft",
        num_gpus: int = 8,
        gpu_memory: int = 85899345920,
        model_path: str = "ibm-granite/granite-3.3-8b-instruct",
        batch_size: int | None = None,
        max_seq_len: int | None = None,
        max_tokens_per_gpu: int | None = None,
        use_liger: bool = None,
        verbose: int = 1,
        trust_remote_code: bool = False,
        unfreeze_rank_ratio: float = 0.25,
        lora_r: int = 32,
        count_fsdp_gather: bool = False,
        enable_model_splitting: bool = False,
        target_modules: list[str] | None = None,
        fused_loss: bool | None = None,
        gpu_memory_utilization: float = 0.45,
        load_format: str = "dummy",
        tensor_parallel_size: int = 1,
        layered_summon: bool = False,
    ):
    """
    Convenience function for performing estimation

    The lora/qlora estimates are calibrated against the Unsloth backend (lora_sft), which uses
    a fused linear + cross-entropy loss and offloaded gradient checkpointing. WS_BYTES_PER_MLP_UNIT
    (one decoder layer's working set) and MATERIALIZES_LOGITS (model types whose logits are
    materialized anyway) come from Unsloth measurements, so other backends may differ.

    The sft/osft estimates are for nvidia-smi peaks with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.
    With the default allocator, fragmentation can make nvidia-smi read much higher than the memory
    training actually uses (76 vs. 44 GiB allocated on Qwen3.5-4B sft), and the job may OOM sooner.

    Args:
        training_method (str): The training method to estimate the memory for. 
                                Set to "osft" to estimate for OSFT,
                                By default, SFT is assumed.
        num_gpus (int): Number of GPUs to use for training (default: 8)
        gpu_memory (int): The VRAM of each GPU in bytes (default: 85899345920 for 80 GB)
        model_path (str): HuggingFace model path to the model to fine-tune
                        (default: "ibm-granite/granite-3.3-8b-instruct")
        batch_size (int): The number of samples in a minibatch that the model
                            has to see before backpropping.
        max_seq_len (int): Maximum sequence length of dataset samples 
        max_tokens_per_gpu (int): The maximum number of tokens that can be placed
                                on a single GPU during each mini-batch.
        use_liger (bool): If true, estimate assuming Liger Kernels are used.
        verbose (int): The level of verbosity to print out. Set to 0 for no printing,
                        set to 1 to print out only hardware recommendations,
                        set to 2 for a detailed memory breakdown.
        unfreeze_rank_ratio (float): The portion of the weight matrix that is unfrozen
                                    during OSFT.
        count_fsdp_gather (bool): sft/osft only. When num_gpus > 1, add the per-GPU FSDP unit gather,
                                    the backward-prefetched unit and the memory outside PyTorch's
                                    allocator (see BasicEstimator._calc_additional).
        enable_model_splitting (bool): lora/qlora only. Estimate for model splitting
                                    (device_map="balanced"). If false and num_gpus > 1, estimate
                                    for DDP (one full replica per GPU). For lora/qlora, batch_size
                                    is the micro-batch per process (lora_sft's micro_batch_size)
                                    in both modes.
        target_modules (list[str] | None): lora/qlora only. Module names LoRA is applied to.
                                    None (default) means every linear layer in the text decoder.
        fused_loss (bool | None): lora/qlora only. Whether the loss fuses away the logits.
                                    None (default) decides from the model type (see MATERIALIZES_LOGITS).
        gpu_memory_utilization (float): lora_grpo/grpo only. vLLM's share of each GPU (default 0.45,
                                    lora_grpo's default). vLLM reserves this share of gpu_memory, so
                                    pass the GPU's real total (nvidia-smi memory.total).
        load_format (str): lora_grpo/grpo only. verl's rollout.load_format (default "dummy").
        tensor_parallel_size (int): lora_grpo/grpo only. vLLM's tensor parallel size (default 1).
        layered_summon (bool): lora_grpo only. verl's rollout.layered_summon (default False). Needs
                                    load_format="safetensors"; lowers the weight-sync peak on more than one GPU.

    For lora_grpo/grpo (verl backend, see GRPOEstimator), num_gpus is n_gpus,
    max_seq_len is the longest prompt + response (verl trains one sequence per GPU per
    micro-batch), lora_r is the LoRA rank (grpo always uses 0, full GRPO) and the result is
    per GPU: the busiest of verl's rollout, training, optimizer-step and weight-sync phases.

    Return:
        A tuple containing three values:
            lower_bound (int): The lower bound of the memory usage (in bytes)
            expected (int): The expected amount of memory usage (in bytes)
            upper_bound (int): The upper bound of the memory usage (in bytes)
    """
    
    if training_method.lower() in ("lora_grpo", "grpo"):
        estimator = GRPOEstimator(num_gpus=num_gpus,
                                    gpu_memory=gpu_memory,
                                    model_path=model_path,
                                    max_seq_len=max_seq_len,
                                    lora_r=0 if training_method.lower() == "grpo" else lora_r,
                                    gpu_memory_utilization=gpu_memory_utilization,
                                    load_format=load_format,
                                    tensor_parallel_size=tensor_parallel_size,
                                    layered_summon=layered_summon,
                                    verbose=verbose,
                                    trust_remote_code=trust_remote_code)
    elif training_method.lower() == "osft":
        if use_liger is None:
            use_liger = True
        estimator = OSFTEstimator(num_gpus=num_gpus,
                                    gpu_memory=gpu_memory,
                                    model_path=model_path,
                                    batch_size=batch_size,
                                    max_seq_len=max_seq_len,
                                    max_tokens_per_gpu=max_tokens_per_gpu,
                                    use_liger=use_liger,
                                    verbose=verbose,
                                    trust_remote_code=trust_remote_code,
                                    unfreeze_rank_ratio=unfreeze_rank_ratio,
                                    count_fsdp_gather=count_fsdp_gather)
    elif training_method.lower() == "osft-e":
        if use_liger is None:
            use_liger = True
        estimator = OSFTEstimatorExperimental(num_gpus=num_gpus,
                                                gpu_memory=gpu_memory,
                                                model_path=model_path,
                                                batch_size=batch_size,
                                                max_seq_len=max_seq_len,
                                                max_tokens_per_gpu=max_tokens_per_gpu,
                                                use_liger=use_liger,
                                                verbose=verbose,
                                                trust_remote_code=trust_remote_code,
                                                unfreeze_rank_ratio=unfreeze_rank_ratio,
                                                count_fsdp_gather=count_fsdp_gather)
    elif training_method.lower() == "lora":
        if use_liger is None:
            use_liger = False
        estimator = LoRAEstimator(num_gpus=num_gpus,
                                    gpu_memory=gpu_memory,
                                    model_path=model_path,
                                    batch_size=batch_size,
                                    max_seq_len=max_seq_len,
                                    use_liger=use_liger,
                                    verbose=verbose,
                                    trust_remote_code=trust_remote_code,
                                    lora_r=lora_r,
                                    enable_model_splitting=enable_model_splitting,
                                    target_modules=target_modules,
                                    fused_loss=fused_loss)
    elif training_method.lower() == "qlora":
        if use_liger is None:
            use_liger = False
        estimator = QLoRAEstimator(num_gpus=num_gpus,
                                    gpu_memory=gpu_memory,
                                    model_path=model_path,
                                    batch_size=batch_size,
                                    max_seq_len=max_seq_len,
                                    use_liger=use_liger,
                                    verbose=verbose,
                                    trust_remote_code=trust_remote_code,
                                    lora_r=lora_r,
                                    enable_model_splitting=enable_model_splitting,
                                    target_modules=target_modules,
                                    fused_loss=fused_loss)
    else:
        if use_liger is None:
            use_liger = False
        estimator = BasicEstimator(num_gpus=num_gpus,
                                    gpu_memory=gpu_memory,
                                    model_path=model_path,
                                    batch_size=batch_size,
                                    max_seq_len=max_seq_len,
                                    max_tokens_per_gpu=max_tokens_per_gpu,
                                    use_liger=use_liger,
                                    verbose=verbose,
                                    trust_remote_code=trust_remote_code,
                                    count_fsdp_gather=count_fsdp_gather)

    
    return estimator.estimate()
