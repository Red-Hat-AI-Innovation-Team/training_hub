"""Tests for the verl lora_grpo / grpo memory estimate and the sample-run time estimate.

Memory: tiny configs on the meta device (no network, GPU or weights); the calibration against the
Qwen3-4B runs needs the real config, so it lives outside the test suite; these tests check the
formulas' structure. Time: a fake lora_grpo writes the step times.
"""

import copy
import json
import os
from pathlib import Path
from typing import Any, Callable

import pytest
from transformers import PretrainedConfig, Qwen2Config

from training_hub.profiling import memory_estimator as me
from training_hub.profiling import timing_estimator as te

HIDDEN, INTERMEDIATE, LAYERS, VOCAB = 64, 128, 2, 256
# LoRA weight dims (in + out) of one decoder layer, as in test_memory_estimator.py
DENSE_LAYER = 128 + 96 + 96 + 128 + 192 + 192 + 192
GPU = 80 * 1024**3


@pytest.fixture
def configs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Serve a local config instead of downloading it, and keep the CSV cache in tmp_path."""
    config = Qwen2Config(hidden_size=HIDDEN, intermediate_size=INTERMEDIATE, num_hidden_layers=LAYERS,
                         num_attention_heads=4, num_key_value_heads=2, vocab_size=VOCAB, tie_word_embeddings=True)
    monkeypatch.setattr(me, "MODEL_STORAGE_PATH", str(tmp_path / "model_storage.csv"))
    monkeypatch.setattr(me.AutoConfig, "from_pretrained", lambda path, **kwargs: copy.deepcopy(config))


def grpo(**kwargs) -> me.GRPOEstimator:
    kwargs = {"num_gpus": 1, "gpu_memory": GPU, "model_path": "dense", "max_seq_len": 1000,
              "lora_r": 8, "verbose": 0, **kwargs}
    return me.GRPOEstimator(**kwargs)


def test_components_follow_verl_precision(configs: None) -> None:
    est = grpo()
    # fp32 base + fp32 LoRA weights; gradients and 2 AdamW moments for the LoRA params only
    assert est.lora_params == LAYERS * DENSE_LAYER * 8
    assert est._calc_model_params() == (est.num_params + est.lora_params) * 4
    assert est._calc_gradients() == est.lora_params * 4
    assert est._calc_optimizer() == est.lora_params * 8
    # checkpointed bf16 hidden states + the recomputed block
    assert est._calc_intermediate_activations() == pytest.approx(1000 * 2.7 * HIDDEN * LAYERS)
    # verl's fused kernel: one 512-token chunk of logits buffers (18 bytes per vocab entry)
    assert est._calc_outputs() == 512 * VOCAB * 18


def test_logits_dont_grow_with_the_sequence(configs: None) -> None:
    """use_fused_kernels=True chunks the logits by 512 tokens; only activations grow."""
    short, long = grpo(max_seq_len=300), grpo(max_seq_len=30_000)
    assert short._calc_outputs() == 300 * VOCAB * 18
    assert long._calc_outputs() == 512 * VOCAB * 18
    assert long._calc_intermediate_activations() == pytest.approx(100 * short._calc_intermediate_activations())


def test_rollout_phase_is_resident_state_plus_vllm(configs: None) -> None:
    est = grpo(gpu_memory_utilization=0.45)
    est._calc_subtotal()
    _, _, grad, act, outputs, additional = est.phases["rollout"]
    assert (grad, act, outputs) == (0, 0, 0)
    assert additional == 0.45 * GPU + me.VERL_RUNTIME_OVERHEAD_BYTES


def test_estimate_is_the_peak_phase_with_the_multipliers(configs: None) -> None:
    est = grpo()
    low, mid, high = est.estimate()
    assert est.peak_phase == "rollout"
    subtotal = sum(est.phases["rollout"])
    assert (low, mid, high) == (int(0.95 * subtotal), int(subtotal), int(1.1 * subtotal))


def test_long_sequences_move_the_peak_to_training(configs: None) -> None:
    short, long = grpo(max_seq_len=1000), grpo(max_seq_len=1_000_000_000)
    short.estimate()
    long.estimate()
    assert short.peak_phase == "rollout" and long.peak_phase == "training"


def test_training_state_shards_across_gpus(configs: None) -> None:
    one, four = grpo(num_gpus=1), grpo(num_gpus=4)
    assert four._calc_model_params() == pytest.approx(one._calc_model_params() / 4)
    assert four._calc_optimizer() == pytest.approx(one._calc_optimizer() / 4)
    # FSDP's block gather only exists with more than one GPU
    assert four._calc_additional("training") > one._calc_additional("training") == me.VERL_RUNTIME_OVERHEAD_BYTES


def test_full_grpo_trains_every_weight(configs: None) -> None:
    est = grpo(lora_r=0)
    assert est.lora_params == 0 and est.num_trainable_params == est.num_params
    assert est._calc_gradients() + est._calc_optimizer() == est.num_params * 12


@pytest.fixture
def no_bucket(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tiny test model is far smaller than verl's 3 GiB transfer bucket, which would hide the copies."""
    monkeypatch.setattr(me, "VERL_WEIGHT_BUCKET_BYTES", 0)


@pytest.mark.parametrize("num_gpus, copies", [(1, 1), (2, 2), (4, 2)])
@pytest.mark.parametrize("load_format", ["dummy", "safetensors"])
def test_lora_weight_sync_holds_full_fp32_copies(configs: None, no_bucket: None, num_gpus: int, copies: int, load_format: str) -> None:
    """collect_lora_params wraps the whole model in FSDP1's summon_full_params, which materializes
    it in fp32 on every sync, whatever the load_format. On more than one GPU it also moves the
    model to the CPU and back inside the summon, so a second full fp32 copy coexists with the
    gathered one (measured 2.04x / 1.86x on 2-8 GPUs)."""
    est = grpo(num_gpus=num_gpus, load_format=load_format)
    vllm_weights = est.num_params * 2
    assert est._calc_additional("weight sync") == (vllm_weights + copies * est.num_params * 4
                                                   + me.VERL_RUNTIME_OVERHEAD_BYTES)


def test_lora_weight_sync_is_at_least_the_transfer_bucket(configs: None) -> None:
    """LoRA tensors go to the CPU before they are sent, so the bucket follows the copies: the sync
    needs the larger of the two. The tiny test model's copies are smaller than the bucket."""
    est = grpo(num_gpus=2)
    assert est.num_params * 4 * 2 < me.VERL_WEIGHT_BUCKET_BYTES
    assert est._calc_additional("weight sync") == (est.num_params * 2 + me.VERL_WEIGHT_BUCKET_BYTES
                                                   + me.VERL_RUNTIME_OVERHEAD_BYTES)


@pytest.mark.parametrize("num_gpus", [1, 2, 4])
@pytest.mark.parametrize("load_format", ["dummy", "safetensors"])
def test_full_grpo_sync_streams_sharded_copies_through_the_bucket(configs: None, num_gpus: int, load_format: str) -> None:
    """FSDP1 state_dict() makes a sharded fp32 copy of every entry (tied embeddings are listed
    twice); each entry is then gathered in full (more than one GPU) and copied into the transfer
    bucket, which is held for the whole sync. Measured on Llama-3.2-1B, 2 GPUs: 2.79 + 0.99 + 3.00 GiB."""
    est = grpo(lora_r=0, num_gpus=num_gpus, load_format=load_format)
    embed = VOCAB * HIDDEN
    copies = (est.num_params + embed) * 4 / num_gpus  # the test config ties its embeddings
    gathered = embed * 4 if num_gpus > 1 else 0
    assert est._calc_additional("weight sync") == (est.num_params * 2 + copies + gathered
                                                   + me.VERL_WEIGHT_BUCKET_BYTES + me.VERL_RUNTIME_OVERHEAD_BYTES)


def test_full_grpo_gathers_the_largest_entry_not_always_the_embedding(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, no_bucket: None) -> None:
    """A wide MLP (or an MoE's fused expert tensor) can outgrow the embedding: here each MLP
    projection is 2048 x 64 against a 256 x 64 embedding, so the gather is an MLP projection."""
    wide = Qwen2Config(hidden_size=HIDDEN, intermediate_size=2048, num_hidden_layers=LAYERS, num_attention_heads=4,
                       num_key_value_heads=2, vocab_size=VOCAB, tie_word_embeddings=True)
    monkeypatch.setattr(me, "MODEL_STORAGE_PATH", str(tmp_path / "model_storage.csv"))
    monkeypatch.setattr(me.AutoConfig, "from_pretrained", lambda path, **kwargs: copy.deepcopy(wide))
    single, multi = grpo(lora_r=0, num_gpus=1), grpo(lora_r=0, num_gpus=2)
    embed = VOCAB * HIDDEN
    assert 2048 * HIDDEN > embed
    vllm_weights = multi.num_params * 2
    copies = (multi.num_params + embed) * 4 / 2
    assert multi._calc_additional("weight sync") == (vllm_weights + copies + 2048 * HIDDEN * 4
                                                     + me.VERL_RUNTIME_OVERHEAD_BYTES)
    # one GPU gathers nothing
    assert single._calc_additional("weight sync") == (vllm_weights + copies * 2 + me.VERL_RUNTIME_OVERHEAD_BYTES)


def test_the_largest_entry_is_cached_and_old_caches_recompute_it(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, configs: None, no_bucket: None) -> None:
    """The CSV cache stores max_param_numel; a row written before it existed lacks the column,
    and the estimate computes it instead of failing."""
    import pandas as pd

    first = grpo(lora_r=0, num_gpus=2)
    sync = first._calc_additional("weight sync")
    cache = pd.read_csv(me.MODEL_STORAGE_PATH)
    assert cache["max_param_numel"].tolist() == [VOCAB * HIDDEN]
    cache.drop(columns="max_param_numel").to_csv(me.MODEL_STORAGE_PATH, index=False)
    assert grpo(lora_r=0, num_gpus=2)._calc_additional("weight sync") == sync


def test_layered_summon_falls_back_to_a_sharded_state_dict(configs: None, no_bucket: None) -> None:
    """verl's LoRA wrap policy makes every lora_A / lora_B Linear its own FSDP unit, so
    layered_summon_lora_params finds no "lora_" parameters and falls back to
    get_peft_model_state_dict on the whole model: a sharded fp32 copy of every state_dict entry.
    Measured on Mistral-7B, 2 GPUs: 13.4 GiB. Still well below the 2 full copies of the plain sync."""
    est = grpo(num_gpus=2, load_format="safetensors", layered_summon=True)
    copies = (est.num_params + VOCAB * HIDDEN) * 4 / 2
    assert est._calc_additional("weight sync") == est.num_params * 2 + copies + me.VERL_RUNTIME_OVERHEAD_BYTES
    assert est._calc_additional("weight sync") < grpo(num_gpus=2, load_format="safetensors")._calc_additional("weight sync")


@pytest.mark.parametrize("lora_r, num_gpus", [(8, 1), (0, 2)])
def test_layered_summon_changes_nothing_outside_multi_gpu_lora(configs: None, lora_r: int, num_gpus: int) -> None:
    """1 GPU has a single FSDP unit, and full GRPO doesn't go through collect_lora_params."""
    plain = grpo(lora_r=lora_r, num_gpus=num_gpus, load_format="safetensors")
    layered = grpo(lora_r=lora_r, num_gpus=num_gpus, load_format="safetensors", layered_summon=True)
    assert layered._calc_additional("weight sync") == plain._calc_additional("weight sync")


def test_layered_summon_needs_preloaded_weights(configs: None) -> None:
    """verl's collect_lora_params raises if layered_summon is used with load_format=dummy."""
    with pytest.raises(ValueError, match="safetensors"):
        grpo(num_gpus=2, layered_summon=True)
    grpo(lora_r=0, num_gpus=2, layered_summon=True)  # full GRPO ignores it


def test_estimate_passes_layered_summon(configs: None) -> None:
    kwargs = {"training_method": "lora_grpo", "num_gpus": 2, "gpu_memory": GPU, "model_path": "dense",
              "max_seq_len": 1000, "lora_r": 8, "load_format": "safetensors", "verbose": 0}
    assert (me.estimate(**kwargs, layered_summon=True)
            == grpo(num_gpus=2, load_format="safetensors", layered_summon=True).estimate())


def test_optimizer_step_adds_an_fp32_copy_of_the_trained_params(configs: None) -> None:
    for lora_r in (8, 0):
        est = grpo(lora_r=lora_r, num_gpus=2)
        est._calc_subtotal()
        par, opt, grad, act, outputs, additional = est.phases["optimizer step"]
        assert (act, outputs) == (0, 0)
        assert grad == est._calc_gradients()
        assert additional == est.num_trainable_params * 4 / 2 + me.VERL_RUNTIME_OVERHEAD_BYTES


def test_actor_peaks_match_the_measured_bytes_per_param(configs: None, no_bucket: None) -> None:
    """Measured on 1 GPU: the actor (excluding vLLM and the runtime overhead) peaks at
    8 bytes/param for LoRA (weight sync) and 20 for full GRPO (optimizer step)."""
    lora, full = grpo(lora_r=8), grpo(lora_r=0)
    lora._calc_subtotal()
    full._calc_subtotal()
    overhead = me.VERL_RUNTIME_OVERHEAD_BYTES
    lora_sync = sum(lora.phases["weight sync"]) - overhead - lora.num_params * 2  # minus vLLM's bf16 weights
    assert lora_sync == 8 * lora.num_params + 12 * lora.lora_params  # + fp32 LoRA weights and AdamW moments
    assert sum(full.phases["optimizer step"]) - overhead == 20 * full.num_params


@pytest.fixture
def vlm_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> PretrainedConfig:
    """A tiny Qwen3.5 (image-text) config: verl's actor loads it with its vision tower."""
    transformers = pytest.importorskip("transformers")
    Qwen3_5Config = getattr(transformers, "Qwen3_5Config", None)
    if Qwen3_5Config is None:  # added in transformers 5.x; pyproject allows >=4.57.6
        pytest.skip("this transformers version has no Qwen3_5Config")

    config = Qwen3_5Config(
        text_config=dict(hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                         num_key_value_heads=2, vocab_size=VOCAB, head_dim=16, linear_num_value_heads=4,
                         linear_num_key_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
                         tie_word_embeddings=True),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64),
        tie_word_embeddings=True)
    monkeypatch.setattr(me, "MODEL_STORAGE_PATH", str(tmp_path / "model_storage.csv"))
    monkeypatch.setattr(me.AutoConfig, "from_pretrained", lambda path, **kwargs: copy.deepcopy(config))
    return config


@pytest.mark.parametrize("lora_r", [8, 0])
def test_image_text_models_put_the_vision_tower_on_the_actor(vlm_config: PretrainedConfig, no_bucket: None, lora_r: int) -> None:
    """verl loads image-text configs with AutoModelForImageTextToText, so the actor holds (and
    full GRPO trains) the vision tower and all-linear LoRA adapts it; vLLM runs text-only.
    Measured on Qwen3.5-2B: 8.42 GiB actor weights = 4 bytes x (2.213B + text and vision LoRA)."""
    import torch
    from transformers import AutoModelForImageTextToText

    with torch.device("meta"):
        full = AutoModelForImageTextToText.from_config(copy.deepcopy(vlm_config))
    vision_dims = sum(m.in_features + m.out_features for n, m in full.named_modules()
                      if isinstance(m, torch.nn.Linear) and "visual" in n)

    est = grpo(model_path="vlm", lora_r=lora_r)
    assert est.actor_params == full.num_parameters() > est.num_params  # num_params: text model only
    assert est._calc_model_params() == (est.actor_params + est.lora_params) * 4
    sync = est._calc_additional("weight sync") - me.VERL_RUNTIME_OVERHEAD_BYTES
    # vLLM's text weights + the actor's fp32 copy (full GRPO's state_dict lists the tied embedding twice)
    tied_embed = 0 if lora_r else VOCAB * 64
    assert sync == est.num_params * 2 + (est.actor_params + tied_embed) * 4
    if lora_r:
        text_dims = est._cached_or_computed("lora_weight_size", est._calc_lora_weight_size)
        assert est.lora_params == (text_dims + vision_dims) * lora_r
    else:
        assert est.num_trainable_params == est.actor_params


def test_text_models_load_the_same_weights_on_the_actor(configs: None) -> None:
    est = grpo()
    assert est.actor_params == est.num_params


def test_cache_reload_keeps_the_lora_trainable_count(configs: None) -> None:
    """A cache row without max_block_params makes the multi-GPU estimate rebuild the model;
    that must not reset the trained-param count to the full model for later estimates."""
    import pandas as pd

    grpo()  # writes the CSV row for "dense"
    storage = pd.read_csv(me.MODEL_STORAGE_PATH, index_col="name")
    storage["max_block_params"] = float("nan")
    storage.to_csv(me.MODEL_STORAGE_PATH, index_label="name")

    est = grpo(num_gpus=4)
    first = est.estimate()
    assert est.estimate() == first
    assert est.num_trainable_params == est.lora_params


def test_estimate_dispatches_grpo_methods(configs: None) -> None:
    lora = me.estimate(training_method="lora_grpo", num_gpus=1, gpu_memory=GPU, model_path="dense",
                       max_seq_len=1000, lora_r=8, verbose=0)
    full = me.estimate(training_method="grpo", num_gpus=1, gpu_memory=GPU, model_path="dense",
                       max_seq_len=1000, lora_r=8, verbose=0)
    assert lora == grpo().estimate()
    assert full == grpo(lora_r=0).estimate()


def test_estimate_defaults_to_rank_32(configs: None) -> None:
    default = me.estimate(training_method="lora_grpo", num_gpus=1, gpu_memory=GPU, model_path="dense",
                          max_seq_len=1000, verbose=0)
    assert default == grpo(lora_r=32).estimate()


def test_estimate_keeps_the_lora_default_rank(configs: None) -> None:
    kwargs = {"training_method": "lora", "num_gpus": 1, "gpu_memory": GPU, "model_path": "dense",
              "batch_size": 1, "max_seq_len": 1000, "verbose": 0}
    assert me.estimate(**kwargs) == me.estimate(**kwargs, lora_r=32)


def test_lora_r_none_means_full_grpo(configs: None) -> None:
    est = grpo(lora_r=None)
    assert est.lora_r == 0 and est.num_trainable_params == est.num_params


def test_invalid_settings_raise(configs: None) -> None:
    with pytest.raises(ValueError):
        grpo(gpu_memory_utilization=1.2)
    with pytest.raises(ValueError):
        grpo(max_seq_len=None)
    with pytest.raises(ValueError):
        grpo(lora_r=-1)


# --- Deprecated GPU-hours formula -------------------------------------------------------------------------

def cost(**kwargs) -> dict:
    kwargs = {"model_path": "dense", "mean_prompt_tokens": 2536, "mean_response_tokens": 295,
              "num_prompts": 992, "num_iterations": 3, "lora_r": 16, "verbose": 0, **kwargs}
    with pytest.warns(DeprecationWarning, match="time_estimate_grpo"):
        return te.estimate_grpo_cost(**kwargs)


def test_steps_drop_the_last_partial_batch(configs: None) -> None:
    result = cost()
    assert result["num_steps"] == 27  # 3 epochs x (992 // 100)
    assert result["rollouts"] == 27 * 800


def test_gpu_hours_follow_the_fitted_formula(configs: None) -> None:
    result = cost()
    sizes = grpo(lora_r=16)
    per_token = (te.GRPO_SECONDS_PER_TOKEN_PER_PARAM * sizes.num_params
                 + te.GRPO_SECONDS_PER_TOKEN_PER_LORA_PARAM * sizes.lora_params)
    expected = 800 * (2536 + 295) * per_token * 27 / 3600
    low, mid, high = result["gpu_hours"]
    assert mid == pytest.approx(expected)
    assert low == pytest.approx(expected * te.GRPO_TIME_LOW_MULTIPLIER)
    assert high == pytest.approx(expected * te.GRPO_TIME_HIGH_MULTIPLIER)


def test_higher_rank_and_more_gpus(configs: None) -> None:
    base = cost()
    assert cost(lora_r=128)["gpu_hours"][1] > base["gpu_hours"][1]
    four = cost(n_gpus=4)
    assert four["gpu_hours"][1] == pytest.approx(base["gpu_hours"][1])
    assert four["wall_hours"][1] == pytest.approx(base["wall_hours"][1] / 4)


def test_price_and_default_response_length(configs: None) -> None:
    result = cost(gpu_hour_price=2.0)
    assert result["cost"][1] == pytest.approx(2.0 * result["gpu_hours"][1])
    default = cost(mean_response_tokens=None, max_tokens=512)
    assert default["tokens_per_step"] == 800 * (2536 + te.DEFAULT_RESPONSE_SHARE * 512)


def test_throughput_bands_follow_the_time_bands(configs: None) -> None:
    result = cost()
    low, mid, high = result["tokens_per_second_per_gpu"]
    assert low < mid < high
    # the pessimistic throughput goes with the pessimistic (high) step time
    assert low == pytest.approx(result["tokens_per_step"] / result["seconds_per_step"][2])


def test_cost_needs_steps(configs: None) -> None:
    with pytest.raises(ValueError, match="num_steps or num_prompts"):
        cost(num_prompts=None)
    with pytest.raises(ValueError, match=r"num_prompts \(50\)"):
        cost(num_prompts=50)  # fewer prompts than one batch
    with pytest.raises(ValueError, match="num_steps must be positive"):
        cost(num_prompts=None, num_steps=0)
    with pytest.raises(ValueError, match="num_iterations must be positive"):
        cost(num_iterations=0)


def test_the_deprecated_formula_is_still_exported() -> None:
    import training_hub
    assert training_hub.estimate_grpo_cost is te.estimate_grpo_cost
    assert "estimate_grpo_cost" in training_hub.__all__


# --- Time (sample run + extrapolation, like time_estimate for SFT / OSFT) ------------------

# The fields lora_grpo's default (tool-call) loader requires besides the question: without them
# it loads nothing from a local file
TOOL_CALL_FIELDS = {"tools": [], "target_tool_name": "t", "target_arguments": {}}


class FakeTokenizer:
    """One token per character of the messages' content, plus one for the generation prompt.
    Raises on a message without a role, as a chat template would."""
    def apply_chat_template(self, messages: list[dict], add_generation_prompt: bool = False,
                            tokenize: bool = False) -> list[int]:
        assert add_generation_prompt and tokenize
        return [0] * (sum(len(str(m.get("content", ""))) + (0 if m["role"] else 0) for m in messages) + 1)


@pytest.fixture
def sample_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[dict]:
    """A 400-prompt dataset and a fake lora_grpo that logs 4 steps of 10 s after 30 s of set-up."""
    import json
    import training_hub

    monkeypatch.chdir(tmp_path)
    with open("train.jsonl", "w") as f:
        for i in range(400):
            f.write(json.dumps({"question": f"q{i}", "ground_truth": "", **TOOL_CALL_FIELDS}) + "\n")
    calls = []

    def fake_lora_grpo(**kwargs: Any) -> None:
        calls.append(kwargs)
        with open(f"{kwargs['ckpt_output_dir']}/training_metrics.jsonl", "w") as f:
            for step in range(1, 5):
                f.write(json.dumps({"step": step, "wall_time_s": 10.0}) + "\n")

    clock = iter([1000.0, 1070.0])  # 70 s of wall time: 40 s of steps + 30 s of set-up
    monkeypatch.setattr(training_hub, "lora_grpo", fake_lora_grpo)
    monkeypatch.setattr(te, "_load_tokenizer", lambda path: FakeTokenizer())
    monkeypatch.setattr(te.time, "time", lambda: next(clock))
    return calls


def test_measured_estimate_trains_one_epoch_on_a_sample(sample_run: list[dict]) -> None:
    te.time_estimate_grpo("m", "train.jsonl", prompt_batch_size=10, group_size=4, sample_frac=0.1,
                          num_epochs=1, verbose=0, max_tokens=256, clean_up_artifacts=False)
    (kwargs,) = sample_run
    assert kwargs["num_iterations"] == 1 and kwargs["n_val"] == 0
    assert kwargs["n_train"] == 40  # 10% of 400 prompts
    assert (kwargs["prompt_batch_size"], kwargs["group_size"], kwargs["max_tokens"]) == (10, 4, 256)
    assert kwargs["data_path"] == os.path.join("grpo_timing_temp_ckpts", "sample_data.jsonl")
    assert sum(1 for _ in open(kwargs["data_path"])) == 40
    assert "verl_overrides" not in kwargs


def test_measured_estimate_extrapolates_like_time_report(sample_run: list[dict]) -> None:
    """As for SFT: the sample run's wall time, plus the remaining steps at the sample's time per
    step; the set-up outside the steps is paid once. The high bound is 1.1x."""
    low, high = te.time_estimate_grpo("m", "train.jsonl", prompt_batch_size=10, sample_frac=0.1,
                                      num_epochs=1, verbose=0, clean_up_artifacts=False)
    remaining_steps = 4 / 0.1 * 0.9  # 36
    assert low.total_seconds() == pytest.approx(70 + remaining_steps * 10, abs=1)
    assert high.total_seconds() == pytest.approx(int((70 + remaining_steps * 10) * 1.1), abs=1)


def test_measured_estimate_pays_the_set_up_once_per_run(sample_run: list[dict]) -> None:
    low, _ = te.time_estimate_grpo("m", "train.jsonl", prompt_batch_size=10, sample_frac=0.1,
                                   num_epochs=3, verbose=0, clean_up_artifacts=False)
    steps_per_epoch = 4 / 0.1  # 40 steps of 10 s
    assert low.total_seconds() == pytest.approx(30 + 3 * steps_per_epoch * 10, abs=1)


def test_clean_up_removes_the_sample_and_the_run(sample_run: list[dict]) -> None:
    import os

    te.time_estimate_grpo("m", "train.jsonl", prompt_batch_size=10, sample_frac=0.1, verbose=0,
                          ckpt_dir="tmp_ckpts", clean_up_artifacts=True)
    assert not os.path.exists("tmp_ckpts")
    assert os.path.exists("train.jsonl")  # the source dataset is untouched


def test_small_samples_grow_to_two_batches(sample_run: list[dict]) -> None:
    with pytest.warns(UserWarning, match="fewer than 2 prompt batches"):
        te.time_estimate_grpo("m", "train.jsonl", prompt_batch_size=50, sample_frac=0.05, verbose=0)
    assert sample_run[0]["n_train"] == 100  # 2 x 50, i.e. a 25% sample


def test_too_little_data_raises(sample_run: list[dict]) -> None:
    with pytest.raises(ValueError, match="at least 2 prompt batches"):
        te.time_estimate_grpo("m", "train.jsonl", prompt_batch_size=300, verbose=0)
    assert not os.path.exists("grpo_timing_temp_ckpts")  # the directory it created is removed again


def test_the_first_steps_excess_is_warmup(tmp_path: Path) -> None:
    """Step 1 (CUDA graphs, compilation) is slower; its excess is paid once, not every step."""
    import json

    path = tmp_path / "training_metrics.jsonl"
    path.write_text("".join(json.dumps({"step": i, "wall_time_s": t}) + "\n" for i, t in ((1, 40.0), (2, 20.0), (3, 20.0), (4, 20.0))))
    low, _ = te.time_estimate_grpo_from_file(str(path), sample_frac=0.2, num_epochs=1, verbose=0)
    assert low.total_seconds() == pytest.approx(100 + 16 * 20, abs=1)  # not 100 + 16 x 25


def test_estimate_from_a_metrics_file(tmp_path: Path) -> None:
    """Without the recorded wall time, only the steps are counted (no set-up)."""
    import json

    path = tmp_path / "training_metrics.jsonl"
    path.write_text("".join(json.dumps({"step": i, "wall_time_s": 20.0}) + "\n" for i in (1, 2)))
    low, high = te.time_estimate_grpo_from_file(str(path), sample_frac=0.5, num_epochs=1, verbose=0)
    assert low.total_seconds() == pytest.approx(40 + 2 / 0.5 * 0.5 * 20, abs=1)


def test_stale_artifacts_in_ckpt_dir_raise(sample_run: list[dict]) -> None:
    """A previous run's checkpoints make verl resume (few or no new steps) and its
    training_metrics.jsonl is appended to, so the estimate refuses an existing ckpt_dir."""
    import os

    te.time_estimate_grpo("m", "train.jsonl", prompt_batch_size=10, sample_frac=0.1, verbose=0,
                          ckpt_dir="reused", clean_up_artifacts=False)
    assert os.path.exists("reused/training_metrics.jsonl")
    with pytest.raises(ValueError, match="already exists"):
        te.time_estimate_grpo("m", "train.jsonl", prompt_batch_size=10, sample_frac=0.1, verbose=0,
                              ckpt_dir="reused", clean_up_artifacts=False)
    assert len(sample_run) == 1  # the second sample run never started


def test_from_file_uses_the_recorded_sample_fraction(sample_run: list[dict]) -> None:
    """The sample was raised from 5% to 2 batches (25%); estimating from the file afterwards
    with the requested 5% must use the 25% recorded with the run."""
    with pytest.warns(UserWarning, match="fewer than 2 prompt batches"):
        low_run, _ = te.time_estimate_grpo("m", "train.jsonl", prompt_batch_size=50, sample_frac=0.05,
                                           num_epochs=1, verbose=0, clean_up_artifacts=False)
    with pytest.warns(UserWarning, match="recorded with the run"):
        low_file, _ = te.time_estimate_grpo_from_file("grpo_timing_temp_ckpts/training_metrics.jsonl",
                                                      sample_frac=0.05, num_epochs=1, verbose=0)
    assert low_file == low_run
    assert low_run.total_seconds() == pytest.approx(70 + 4 / 0.25 * 0.75 * 10, abs=1)


@pytest.mark.parametrize("kwarg", [dict(ckpt_output_dir="existing_run"), dict(data_path="other.jsonl"),
                                   dict(num_iterations=3)])
def test_kwargs_the_sample_run_owns_raise(sample_run: list[dict], kwarg: dict) -> None:
    """A ckpt_output_dir override would skip the stale-artifact check (and be deleted by the
    clean-up); num_iterations > 1 would be read as one sampled epoch."""
    with pytest.raises(ValueError, match="can't be passed to the timing estimator"):
        te.time_estimate_grpo("m", "train.jsonl", prompt_batch_size=10, verbose=0, **kwarg)
    assert sample_run == [] and not os.path.exists("grpo_timing_temp_ckpts")


def test_the_sample_fraction_counts_whole_batches(sample_run: list[dict]) -> None:
    """400 prompts at 15 per batch: verl trains 26 batches (the partial one is dropped);
    10% of them is 3 batches, so the sample is 45 prompts and 3/26 of the steps."""
    te.time_estimate_grpo("m", "train.jsonl", prompt_batch_size=15, sample_frac=0.1, num_epochs=1, verbose=0,
                          clean_up_artifacts=False)
    assert sample_run[0]["n_train"] == 45
    with open("grpo_timing_temp_ckpts/training_metrics.jsonl.timing.json") as f:
        assert json.load(f)["sample_frac"] == pytest.approx(3 / 26)


def test_multi_turn_traces_are_counted_as_per_turn_prompts(sample_run: list[dict]) -> None:
    """The backend splits each tool-call trace into one prompt per call before n_train, so 100
    traces with 2 calls are 200 prompts: 20 batches of 10, and a 10% sample is 2 batches."""
    def call(name: str) -> dict:
        return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": "{}"}}]}
    trace = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
                          call("a"), {"role": "tool", "content": "r"}, call("b"), {"role": "tool", "content": "r"},
                          {"role": "assistant", "content": "done"}]}
    with open("traces.jsonl", "w") as f:
        f.write("".join(json.dumps(trace) + "\n" for _ in range(100)))
    te.time_estimate_grpo("m", "traces.jsonl", prompt_batch_size=10, sample_frac=0.1, num_epochs=1, verbose=0,
                          clean_up_artifacts=False)
    (kwargs,) = sample_run
    assert kwargs["n_train"] == 20
    with open(kwargs["data_path"]) as f:
        rows = [json.loads(line) for line in f]
    assert len(rows) == 20 and all("target_tool_name" in row for row in rows)  # already split, single-turn
    with open("grpo_timing_temp_ckpts/training_metrics.jsonl.timing.json") as f:
        assert json.load(f)["sample_frac"] == pytest.approx(2 / 20)


def test_the_sample_never_overwrites_the_dataset(sample_run: list[dict]) -> None:
    """The sample goes to a file inside the new ckpt_dir; an existing ckpt_dir is refused before writing."""
    os.rename("train.jsonl", "temp_data.jsonl")
    original = open("temp_data.jsonl").read()
    te.time_estimate_grpo("m", "temp_data.jsonl", prompt_batch_size=10, sample_frac=0.1, verbose=0,
                          clean_up_artifacts=True)
    assert open("temp_data.jsonl").read() == original

    os.makedirs("stale")
    open("stale/training_metrics.jsonl", "w").close()
    with pytest.raises(ValueError, match="already exists"):
        te.time_estimate_grpo("m", "temp_data.jsonl", prompt_batch_size=10, verbose=0, ckpt_dir="stale")
    assert not os.path.exists("stale/sample_data.jsonl")


def test_two_estimators_cannot_share_a_ckpt_dir(sample_run: list[dict]) -> None:
    """The second estimator would overwrite the first one's sample before either run starts."""
    first = te.GRPOTimingEstimatorExperimental("m", dataset_dir="train.jsonl", prompt_batch_size=10, sample_frac=0.1,
                                               ckpt_dir="shared", verbose=0)
    sample = open(first.sample_path).read()
    with pytest.raises(ValueError, match="already exists"):
        te.GRPOTimingEstimatorExperimental("m", dataset_dir="train.jsonl", prompt_batch_size=10, sample_frac=0.2,
                                           ckpt_dir="shared", verbose=0)
    assert open(first.sample_path).read() == sample


@pytest.mark.parametrize("link", [os.symlink, os.link])
def test_a_link_to_the_dataset_in_ckpt_dir_is_never_written_through(sample_run: list[dict], link: Callable[[str, str], None]) -> None:
    original = open("train.jsonl").read()
    os.makedirs("ckpts")
    link(os.path.abspath("train.jsonl"), "ckpts/sample_data.jsonl")
    with pytest.raises(ValueError, match="already exists"):
        te.time_estimate_grpo("m", "train.jsonl", prompt_batch_size=10, verbose=0, ckpt_dir="ckpts",
                              clean_up_artifacts=True)
    assert open("train.jsonl").read() == original and os.path.exists("ckpts/sample_data.jsonl")


def test_a_dataset_inside_ckpt_dir_is_not_deleted(sample_run: list[dict]) -> None:
    os.makedirs("ckpts")
    os.rename("train.jsonl", "ckpts/train.jsonl")
    with pytest.raises(ValueError, match="already exists"):
        te.time_estimate_grpo("m", "ckpts/train.jsonl", prompt_batch_size=10, verbose=0, ckpt_dir="ckpts",
                              clean_up_artifacts=True)
    assert os.path.exists("ckpts/train.jsonl") and sample_run == []


def test_an_empty_record_is_skipped_like_the_backend_does(sample_run: list[dict]) -> None:
    """The backend reads the JSONL with json, and the trace split skips an empty record; pandas
    made its missing messages NaN, and the split raised a TypeError."""
    def call(name: str) -> dict:
        return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": "{}"}}]}
    trace = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, call("a"),
                          {"role": "tool", "content": "r"}, {"role": "assistant", "content": "done"}]}
    with open("traces.jsonl", "w") as f:
        f.write("".join(json.dumps(trace) + "\n" for _ in range(20)) + "{}\n")
    te.time_estimate_grpo("m", "traces.jsonl", prompt_batch_size=10, sample_frac=0.1, verbose=0,
                          clean_up_artifacts=False)
    assert sample_run[0]["n_train"] == 20  # the 20 traces' calls; the empty record is skipped


def test_the_sample_keeps_string_values(sample_run: list[dict]) -> None:
    """pandas coerced "007" to 7, so the sample run trained on other data than the full run."""
    with open("gt.jsonl", "w") as f:
        f.write("".join(json.dumps({"question": f"q{i}", "ground_truth": "007", **TOOL_CALL_FIELDS}) + "\n" for i in range(40)))
    te.time_estimate_grpo("m", "gt.jsonl", prompt_batch_size=10, sample_frac=0.5, verbose=0, ckpt_dir="gt_ckpts",
                          clean_up_artifacts=False)
    with open("gt_ckpts/sample_data.jsonl") as f:
        assert {json.loads(line)["ground_truth"] for line in f} == {"007"}


@pytest.mark.parametrize("num_epochs, saves", [(1, 1), (3, 3)])
def test_checkpoint_saves_are_counted_per_full_run_save(tmp_path: Path, num_epochs: int, saves: int) -> None:
    """verl's step time includes the checkpoint save. The sample (4 of 40 steps, one 6 s save
    at its last step) must not scale that save by 10: the full run saves once per epoch."""
    path = tmp_path / "training_metrics.jsonl"
    path.write_text("".join(json.dumps({"step": i, "wall_time_s": 10.0 + (6.0 if i == 4 else 0.0),
                                        **({"save_checkpoint_s": 6.0} if i == 4 else {})}) + "\n"
                            for i in range(1, 5)))
    (tmp_path / "training_metrics.jsonl.timing.json").write_text(json.dumps(
        {"wall_time_s": 76.0, "sample_frac": 0.1, "full_prompts": 400, "prompt_batch_size": 10, "saves_per_epoch": 1}))
    low, _ = te.time_estimate_grpo_from_file(str(path), sample_frac=0.1, num_epochs=num_epochs, verbose=0)
    # 30 s set-up once + 40 steps x 10 s per epoch + one 6 s save per epoch
    assert low.total_seconds() == pytest.approx(30 + num_epochs * 40 * 10 + saves * 6, abs=1)


@pytest.mark.parametrize("num_epochs", [1, 3])
def test_adapter_exports_are_counted_per_full_run_save(tmp_path: Path, num_epochs: int) -> None:
    """lora_grpo exports an adapter per retained checkpoint after training, outside the steps.
    The sample's one 8 s export is not set-up: the full run exports once per save (per epoch)."""
    path = tmp_path / "training_metrics.jsonl"
    path.write_text("".join(json.dumps({"step": i, "wall_time_s": 10.0}) + "\n" for i in range(1, 5)))
    (tmp_path / "training_metrics.jsonl.timing.json").write_text(json.dumps(
        {"wall_time_s": 78.0, "sample_frac": 0.1, "full_prompts": 400, "prompt_batch_size": 10,
         "saves_per_epoch": 1, "adapter_exports": 1, "adapter_export_s": 8.0}))
    low, _ = te.time_estimate_grpo_from_file(str(path), sample_frac=0.1, num_epochs=num_epochs, verbose=0)
    # 30 s set-up once + 40 steps x 10 s per epoch + one 8 s export per epoch
    assert low.total_seconds() == pytest.approx(30 + num_epochs * (40 * 10 + 8), abs=1)


def test_the_sample_runs_adapter_exports_are_recorded(sample_run: list[dict], monkeypatch: pytest.MonkeyPatch) -> None:
    import training_hub

    fake = training_hub.lora_grpo

    def exporting_lora_grpo(**kwargs: Any) -> dict:
        fake(**kwargs)
        return {"adapter_checkpoints": ["a", "b"], "adapter_export_s": 6.0}

    monkeypatch.setattr(training_hub, "lora_grpo", exporting_lora_grpo)
    te.time_estimate_grpo("m", "train.jsonl", prompt_batch_size=10, sample_frac=0.1, verbose=0,
                          clean_up_artifacts=False)
    with open("grpo_timing_temp_ckpts/training_metrics.jsonl.timing.json") as f:
        timing = json.load(f)
    assert (timing["adapter_exports"], timing["adapter_export_s"]) == (2, 6.0)


def test_the_report_names_the_epoch_count(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "training_metrics.jsonl"
    path.write_text("".join(json.dumps({"step": i, "wall_time_s": 20.0}) + "\n" for i in (1, 2)))
    te.time_estimate_grpo_from_file(str(path), sample_frac=0.5, num_epochs=3, verbose=1)
    out = capsys.readouterr().out
    assert "for 3 epochs:" in out and "for 1 epoch:" not in out


def test_single_turn_records_missing_fields_are_filtered_like_the_backend(sample_run: list[dict]) -> None:
    """_load_local_dataset drops single-turn records missing a required field before n_train,
    so the estimator counts and samples only the valid ones."""
    record = {"question": "q", "tools": [], "target_tool_name": "t", "target_arguments": {}}
    with open("single.jsonl", "w") as f:
        f.write("".join(json.dumps(record) + "\n" for _ in range(200)) + "{}\n" * 200)
    te.time_estimate_grpo("m", "single.jsonl", prompt_batch_size=10, sample_frac=0.5, verbose=0,
                          clean_up_artifacts=False)
    (kwargs,) = sample_run
    assert kwargs["n_train"] == 100  # half of the 200 valid records, not of 400
    with open(kwargs["data_path"]) as f:
        assert all(json.loads(line) == record for line in f)


def test_an_unrecognized_first_record_loads_nothing_like_the_backend(sample_run: list[dict]) -> None:
    """_load_local_dataset detects the format from the first record: if that matches neither
    format it loads nothing, even when valid records follow, so there is no data to sample."""
    record = {"question": "q", "tools": [], "target_tool_name": "t", "target_arguments": {}}
    with open("bad_first.jsonl", "w") as f:
        f.write("{}\n" + "".join(json.dumps(record) + "\n" for _ in range(200)))
    with pytest.raises(ValueError, match="has 0 usable prompts"):
        te.time_estimate_grpo("m", "bad_first.jsonl", prompt_batch_size=10, verbose=0)
    assert not sample_run


def test_valid_custom_reward_records_are_all_used(sample_run: list[dict]) -> None:
    """With a custom reward the backend uses every record with a question or messages."""
    te.time_estimate_grpo("m", "train.jsonl", prompt_batch_size=10, sample_frac=0.1, verbose=0,
                          reward_type="custom", clean_up_artifacts=False)
    assert sample_run[0]["n_train"] == 40


@pytest.mark.parametrize("kwargs", [{"reward_type": "custom"}, {"reward_fn": "reward.py"}])
def test_custom_reward_records_without_a_prompt_are_skipped_like_the_backend(sample_run: list[dict], kwargs: dict) -> None:
    """_prepare_generic_data skips records with neither question nor messages. 200 valid records
    and 200 empty ones are 2 batches of 100, not 4: sampling from all 400 left some samples with
    fewer than 100 valid records, which verl turned into an empty train loader."""
    with open("custom.jsonl", "w") as f:
        f.write("".join(json.dumps({"question": f"q{i}", "ground_truth": "1"}) + "\n" for i in range(200)))
        f.write("{}\n" * 200)
    te.time_estimate_grpo("m", "custom.jsonl", prompt_batch_size=100, sample_frac=0.5, verbose=0,
                          clean_up_artifacts=False, **kwargs)
    (run,) = sample_run
    assert run["n_train"] == 200  # both valid batches (the 2-batch minimum)
    with open(run["data_path"]) as f:
        assert all("question" in json.loads(line) for line in f)
    with open("grpo_timing_temp_ckpts/training_metrics.jsonl.timing.json") as f:
        timing = json.load(f)
    assert (timing["full_prompts"], timing["sample_frac"]) == (200, 1.0)


def test_custom_reward_applies_n_train_before_skipping(sample_run: list[dict]) -> None:
    """The generic loader takes the first n_train records and then skips the invalid ones (the
    tool-call loader filters first): with 100 empty records first and n_train=200, the full run
    trains on 100 prompts, not 200."""
    with open("custom.jsonl", "w") as f:
        f.write("{}\n" * 100)
        f.write("".join(json.dumps({"question": f"q{i}"}) + "\n" for i in range(300)))
    te.time_estimate_grpo("m", "custom.jsonl", prompt_batch_size=10, sample_frac=0.2, n_train=200, verbose=0,
                          reward_type="custom", clean_up_artifacts=False)
    assert sample_run[0]["n_train"] == 20  # 20% of 100


def test_math_records_are_used_as_they_are(sample_run: list[dict]) -> None:
    """_prepare_math_data skips nothing (a record without a problem gets an empty one)."""
    with open("math.jsonl", "w") as f:
        f.write("".join(json.dumps({"problem": f"p{i}", "answer": "1"}) + "\n" for i in range(50)) + "{}\n" * 50)
    te.time_estimate_grpo("m", "math.jsonl", prompt_batch_size=10, sample_frac=0.2, verbose=0,
                          reward_type="math", clean_up_artifacts=False)
    assert sample_run[0]["n_train"] == 20


@pytest.mark.parametrize("reward_type", ["tool_call", "custom", "math"])
def test_prompts_longer_than_max_prompt_length_are_not_counted(sample_run: list[dict], reward_type: str) -> None:
    """verl (data.filter_overlong_prompts=True) drops prompts longer than max_prompt_length. 200
    short and 200 long questions are 2 batches of 100, not 4: sampling from all 400 left some
    samples with fewer than 100 short prompts, which verl turned into an empty train loader."""
    with open("mixed.jsonl", "w") as f:
        for i in range(400):
            question = "short" if i % 2 else "long " * 100
            f.write(json.dumps({"question": question, "problem": question, "ground_truth": "1",
                                **TOOL_CALL_FIELDS}) + "\n")
    te.time_estimate_grpo("m", "mixed.jsonl", prompt_batch_size=100, sample_frac=0.5, verbose=0,
                          reward_type=reward_type, max_prompt_length=200, clean_up_artifacts=False)
    (run,) = sample_run
    assert run["n_train"] == 200
    with open(run["data_path"]) as f:
        assert {json.loads(line)["question"] for line in f} == {"short"}
    with open("grpo_timing_temp_ckpts/training_metrics.jsonl.timing.json") as f:
        timing = json.load(f)
    # the backend's parquet still has all 400 rows (its save_freq comes from them); verl trains 200
    assert (timing["full_prompts"], timing["accepted_prompts"], timing["sample_frac"]) == (400, 200, 1.0)


def test_the_length_filter_keeps_the_n_train_boundary(sample_run: list[dict]) -> None:
    """verl filters the n_train prompts the backend wrote; prompts past n_train don't replace the
    dropped ones."""
    with open("mixed.jsonl", "w") as f:
        for i in range(400):
            f.write(json.dumps({"question": "long " * 100 if i < 100 else "short"}) + "\n")
    te.time_estimate_grpo("m", "mixed.jsonl", prompt_batch_size=10, sample_frac=0.2, n_train=200, verbose=0,
                          reward_type="custom", max_prompt_length=200, clean_up_artifacts=False)
    assert sample_run[0]["n_train"] == 20  # 20% of the 100 short prompts among the first 200


def test_tool_call_prompts_include_the_embedded_tools(sample_run: list[dict]) -> None:
    """The backend embeds the tools in the system prompt, so they count toward max_prompt_length."""
    record = {"question": "q", "tools": [{"name": "t", "description": "d" * 300}], "target_tool_name": "t",
              "target_arguments": {}}
    with open("tools.jsonl", "w") as f:
        f.write("".join(json.dumps(record) + "\n" for _ in range(40)))
    with pytest.raises(ValueError, match="0 usable prompts"):
        te.time_estimate_grpo("m", "tools.jsonl", prompt_batch_size=10, verbose=0, max_prompt_length=200)
    te.time_estimate_grpo("m", "tools.jsonl", prompt_batch_size=10, sample_frac=0.5, verbose=0,
                          max_prompt_length=2000, clean_up_artifacts=False)
    assert sample_run[0]["n_train"] == 20


def test_a_prompt_that_fails_to_tokenize_is_dropped(sample_run: list[dict], monkeypatch: pytest.MonkeyPatch) -> None:
    """verl counts a prompt its tokenizer rejects as too long."""
    class PickyTokenizer(FakeTokenizer):
        def apply_chat_template(self, messages: list[dict], **kwargs: Any) -> list[int]:
            if "bad" in messages[-1]["content"]:
                raise ValueError("template error")
            return super().apply_chat_template(messages, **kwargs)

    monkeypatch.setattr(te, "_load_tokenizer", lambda path: PickyTokenizer())
    with open("picky.jsonl", "w") as f:
        f.write("".join(json.dumps({"question": "bad" if i % 2 else "ok"}) + "\n" for i in range(40)))
    te.time_estimate_grpo("m", "picky.jsonl", prompt_batch_size=10, sample_frac=1.0, verbose=0,
                          reward_type="custom", clean_up_artifacts=False)
    assert sample_run[0]["n_train"] == 20  # all of the 20 "ok" prompts, not 40


def test_token_counts_match_verls_normalization() -> None:
    """transformers 4 returns a list of ids, transformers 5 a BatchEncoding, possibly batched."""
    from transformers import BatchEncoding

    assert te._num_tokens([1, 2, 3]) == 3
    assert te._num_tokens({"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]}) == 3
    assert te._num_tokens(BatchEncoding({"input_ids": [[1, 2, 3]]})) == 3


def test_saves_count_steps_after_the_length_filter() -> None:
    """save_freq comes from the backend's parquet (400 rows: 40 steps // 2 saves = every 20
    steps), but verl trains only the 200 accepted prompts: 20 steps, so 1 save, not 2."""
    assert te.GRPOTimingEstimatorExperimental._full_run_saves(400, 10, 2, 1) == 2
    assert te.GRPOTimingEstimatorExperimental._full_run_saves(400, 10, 2, 1, accepted_prompts=200) == 1


@pytest.mark.parametrize("clean_up", [True, False])
def test_a_failed_run_is_cleaned_up_so_a_retry_can_reuse_ckpt_dir(sample_run: list[dict], monkeypatch: pytest.MonkeyPatch, clean_up: bool) -> None:
    import training_hub

    def failing_lora_grpo(**kwargs: Any) -> None:
        raise ValueError("batch divisibility")

    monkeypatch.setattr(training_hub, "lora_grpo", failing_lora_grpo)
    with pytest.raises(ValueError, match="batch divisibility"):
        te.time_estimate_grpo("m", "train.jsonl", prompt_batch_size=10, sample_frac=0.1, verbose=0,
                              ckpt_dir="retry_ckpts", clean_up_artifacts=clean_up)
    # cleaned up when asked to; otherwise the sample is kept for inspection
    assert os.path.exists("retry_ckpts") is not clean_up
