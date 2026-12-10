"""Tests for the verl lora_grpo / grpo memory estimate and the sample-run time estimate.

Memory: tiny configs on the meta device (no network, GPU or weights); the calibration against the
Qwen3-4B runs needs the real config, so it lives outside the test suite; these tests check the
formulas' structure. Time: a fake lora_grpo writes the step times.
"""

import copy
import json
import os

import pytest
from transformers import Qwen2Config

from training_hub.profiling import memory_estimator as me
from training_hub.profiling import timing_estimator as te

HIDDEN, INTERMEDIATE, LAYERS, VOCAB = 64, 128, 2, 256
# LoRA weight dims (in + out) of one decoder layer, as in test_memory_estimator.py
DENSE_LAYER = 128 + 96 + 96 + 128 + 192 + 192 + 192
GPU = 80 * 1024**3


@pytest.fixture
def configs(monkeypatch, tmp_path):
    """Serve a local config instead of downloading it, and keep the CSV cache in tmp_path."""
    config = Qwen2Config(hidden_size=HIDDEN, intermediate_size=INTERMEDIATE, num_hidden_layers=LAYERS,
                         num_attention_heads=4, num_key_value_heads=2, vocab_size=VOCAB, tie_word_embeddings=True)
    monkeypatch.setattr(me, "MODEL_STORAGE_PATH", str(tmp_path / "model_storage.csv"))
    monkeypatch.setattr(me.AutoConfig, "from_pretrained", lambda path, **kwargs: copy.deepcopy(config))


def grpo(**kwargs) -> me.GRPOEstimator:
    kwargs = {"num_gpus": 1, "gpu_memory": GPU, "model_path": "dense", "max_seq_len": 1000,
              "lora_r": 8, "verbose": 0, **kwargs}
    return me.GRPOEstimator(**kwargs)


def test_components_follow_verl_precision(configs):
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


def test_logits_dont_grow_with_the_sequence(configs):
    """use_fused_kernels=True chunks the logits by 512 tokens; only activations grow."""
    short, long = grpo(max_seq_len=300), grpo(max_seq_len=30_000)
    assert short._calc_outputs() == 300 * VOCAB * 18
    assert long._calc_outputs() == 512 * VOCAB * 18
    assert long._calc_intermediate_activations() == pytest.approx(100 * short._calc_intermediate_activations())


def test_rollout_phase_is_resident_state_plus_vllm(configs):
    est = grpo(gpu_memory_utilization=0.45)
    est._calc_subtotal()
    _, _, grad, act, outputs, additional = est.phases["rollout"]
    assert (grad, act, outputs) == (0, 0, 0)
    assert additional == 0.45 * GPU + me.VERL_RUNTIME_OVERHEAD_BYTES


def test_estimate_is_the_peak_phase_with_the_multipliers(configs):
    est = grpo()
    low, mid, high = est.estimate()
    assert est.peak_phase == "rollout"
    subtotal = sum(est.phases["rollout"])
    assert (low, mid, high) == (int(0.95 * subtotal), int(subtotal), int(1.1 * subtotal))


def test_long_sequences_move_the_peak_to_training(configs):
    short, long = grpo(max_seq_len=1000), grpo(max_seq_len=1_000_000_000)
    short.estimate()
    long.estimate()
    assert short.peak_phase == "rollout" and long.peak_phase == "training"


def test_training_state_shards_across_gpus(configs):
    one, four = grpo(num_gpus=1), grpo(num_gpus=4)
    assert four._calc_model_params() == pytest.approx(one._calc_model_params() / 4)
    assert four._calc_optimizer() == pytest.approx(one._calc_optimizer() / 4)
    # FSDP's block gather only exists with more than one GPU
    assert four._calc_additional("training") > one._calc_additional("training") == me.VERL_RUNTIME_OVERHEAD_BYTES


def test_full_grpo_trains_every_weight(configs):
    est = grpo(lora_r=0)
    assert est.lora_params == 0 and est.num_trainable_params == est.num_params
    assert est._calc_gradients() + est._calc_optimizer() == est.num_params * 12


@pytest.mark.parametrize("lora_r", [8, 0])
@pytest.mark.parametrize("num_gpus", [1, 2])
@pytest.mark.parametrize("load_format", ["dummy", "safetensors"])
def test_weight_sync_holds_a_full_fp32_copy(configs, lora_r, num_gpus, load_format):
    """verl's FSDP1 sync (summon_full_params for LoRA, state_dict() for full GRPO) materializes
    the whole model in fp32 on every sync, whatever the load_format and GPU count."""
    est = grpo(lora_r=lora_r, num_gpus=num_gpus, load_format=load_format)
    vllm_weights = est.num_params * 2
    assert est._calc_additional("weight sync") == vllm_weights + est.num_params * 4 + me.VERL_RUNTIME_OVERHEAD_BYTES


def test_optimizer_step_adds_an_fp32_copy_of_the_trained_params(configs):
    for lora_r in (8, 0):
        est = grpo(lora_r=lora_r, num_gpus=2)
        est._calc_subtotal()
        par, opt, grad, act, outputs, additional = est.phases["optimizer step"]
        assert (act, outputs) == (0, 0)
        assert grad == est._calc_gradients()
        assert additional == est.num_trainable_params * 4 / 2 + me.VERL_RUNTIME_OVERHEAD_BYTES


def test_actor_peaks_match_the_measured_bytes_per_param(configs):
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
def vlm_config(monkeypatch, tmp_path):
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
def test_image_text_models_put_the_vision_tower_on_the_actor(vlm_config, lora_r):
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
    assert sync == est.num_params * 2 + est.actor_params * 4  # vLLM's text weights + the actor's fp32 copy
    if lora_r:
        text_dims = est._cached_or_computed("lora_weight_size", est._calc_lora_weight_size)
        assert est.lora_params == (text_dims + vision_dims) * lora_r
    else:
        assert est.num_trainable_params == est.actor_params


def test_text_models_load_the_same_weights_on_the_actor(configs):
    est = grpo()
    assert est.actor_params == est.num_params


def test_cache_reload_keeps_the_lora_trainable_count(configs):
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


def test_estimate_dispatches_grpo_methods(configs):
    lora = me.estimate(training_method="lora_grpo", num_gpus=1, gpu_memory=GPU, model_path="dense",
                       max_seq_len=1000, lora_r=8, verbose=0)
    full = me.estimate(training_method="grpo", num_gpus=1, gpu_memory=GPU, model_path="dense",
                       max_seq_len=1000, lora_r=8, verbose=0)
    assert lora == grpo().estimate()
    assert full == grpo(lora_r=0).estimate()


def test_estimate_defaults_to_rank_32(configs):
    default = me.estimate(training_method="lora_grpo", num_gpus=1, gpu_memory=GPU, model_path="dense",
                          max_seq_len=1000, verbose=0)
    assert default == grpo(lora_r=32).estimate()


def test_estimate_keeps_the_lora_default_rank(configs):
    kwargs = {"training_method": "lora", "num_gpus": 1, "gpu_memory": GPU, "model_path": "dense",
              "batch_size": 1, "max_seq_len": 1000, "verbose": 0}
    assert me.estimate(**kwargs) == me.estimate(**kwargs, lora_r=32)


def test_lora_r_none_means_full_grpo(configs):
    est = grpo(lora_r=None)
    assert est.lora_r == 0 and est.num_trainable_params == est.num_params


def test_invalid_settings_raise(configs):
    with pytest.raises(ValueError):
        grpo(gpu_memory_utilization=1.2)
    with pytest.raises(ValueError):
        grpo(max_seq_len=None)
    with pytest.raises(ValueError):
        grpo(lora_r=-1)


# --- Time (sample run + extrapolation, like time_estimate for SFT / OSFT) ------------------

@pytest.fixture
def sample_run(monkeypatch, tmp_path):
    """A 400-prompt dataset and a fake lora_grpo that logs 4 steps of 10 s after 30 s of set-up."""
    import json
    import training_hub

    monkeypatch.chdir(tmp_path)
    with open("train.jsonl", "w") as f:
        for i in range(400):
            f.write(json.dumps({"question": f"q{i}", "ground_truth": ""}) + "\n")
    calls = []

    def fake_lora_grpo(**kwargs):
        calls.append(kwargs)
        with open(f"{kwargs['ckpt_output_dir']}/training_metrics.jsonl", "w") as f:
            for step in range(1, 5):
                f.write(json.dumps({"step": step, "wall_time_s": 10.0}) + "\n")

    clock = iter([1000.0, 1070.0])  # 70 s of wall time: 40 s of steps + 30 s of set-up
    monkeypatch.setattr(training_hub, "lora_grpo", fake_lora_grpo)
    monkeypatch.setattr(te.time, "time", lambda: next(clock))
    return calls


def test_measured_estimate_trains_one_epoch_on_a_sample(sample_run):
    te.time_estimate_grpo("m", "train.jsonl", prompt_batch_size=10, group_size=4, sample_frac=0.1,
                          num_epochs=1, verbose=0, max_tokens=256, clean_up_artifacts=False)
    (kwargs,) = sample_run
    assert kwargs["num_iterations"] == 1 and kwargs["n_val"] == 0
    assert kwargs["n_train"] == 40  # 10% of 400 prompts
    assert (kwargs["prompt_batch_size"], kwargs["group_size"], kwargs["max_tokens"]) == (10, 4, 256)
    assert kwargs["data_path"] == os.path.join("grpo_timing_temp_ckpts", "sample_data.jsonl")
    assert sum(1 for _ in open(kwargs["data_path"])) == 40
    assert "verl_overrides" not in kwargs


def test_measured_estimate_extrapolates_like_time_report(sample_run):
    """As for SFT: the sample run's wall time, plus the remaining steps at the sample's time per
    step; the set-up outside the steps is paid once. The high bound is 1.1x."""
    low, high = te.time_estimate_grpo("m", "train.jsonl", prompt_batch_size=10, sample_frac=0.1,
                                      num_epochs=1, verbose=0, clean_up_artifacts=False)
    remaining_steps = 4 / 0.1 * 0.9  # 36
    assert low.total_seconds() == pytest.approx(70 + remaining_steps * 10, abs=1)
    assert high.total_seconds() == pytest.approx(int((70 + remaining_steps * 10) * 1.1), abs=1)


def test_measured_estimate_pays_the_set_up_once_per_run(sample_run):
    low, _ = te.time_estimate_grpo("m", "train.jsonl", prompt_batch_size=10, sample_frac=0.1,
                                   num_epochs=3, verbose=0, clean_up_artifacts=False)
    steps_per_epoch = 4 / 0.1  # 40 steps of 10 s
    assert low.total_seconds() == pytest.approx(30 + 3 * steps_per_epoch * 10, abs=1)


def test_clean_up_removes_the_sample_and_the_run(sample_run):
    import os

    te.time_estimate_grpo("m", "train.jsonl", prompt_batch_size=10, sample_frac=0.1, verbose=0,
                          ckpt_dir="tmp_ckpts", clean_up_artifacts=True)
    assert not os.path.exists("tmp_ckpts")
    assert os.path.exists("train.jsonl")  # the source dataset is untouched


def test_small_samples_grow_to_two_batches(sample_run):
    with pytest.warns(UserWarning, match="fewer than 2 prompt batches"):
        te.time_estimate_grpo("m", "train.jsonl", prompt_batch_size=50, sample_frac=0.05, verbose=0)
    assert sample_run[0]["n_train"] == 100  # 2 x 50, i.e. a 25% sample


def test_too_little_data_raises(sample_run):
    with pytest.raises(ValueError, match="at least 2 prompt batches"):
        te.time_estimate_grpo("m", "train.jsonl", prompt_batch_size=300, verbose=0)
    assert not os.path.exists("grpo_timing_temp_ckpts")  # the directory it created is removed again


def test_the_first_steps_excess_is_warmup(tmp_path):
    """Step 1 (CUDA graphs, compilation) is slower; its excess is paid once, not every step."""
    import json

    path = tmp_path / "training_metrics.jsonl"
    path.write_text("".join(json.dumps({"step": i, "wall_time_s": t}) + "\n" for i, t in ((1, 40.0), (2, 20.0), (3, 20.0), (4, 20.0))))
    low, _ = te.time_estimate_grpo_from_file(str(path), sample_frac=0.2, num_epochs=1, verbose=0)
    assert low.total_seconds() == pytest.approx(100 + 16 * 20, abs=1)  # not 100 + 16 x 25


def test_estimate_from_a_metrics_file(tmp_path):
    """Without the recorded wall time, only the steps are counted (no set-up)."""
    import json

    path = tmp_path / "training_metrics.jsonl"
    path.write_text("".join(json.dumps({"step": i, "wall_time_s": 20.0}) + "\n" for i in (1, 2)))
    low, high = te.time_estimate_grpo_from_file(str(path), sample_frac=0.5, num_epochs=1, verbose=0)
    assert low.total_seconds() == pytest.approx(40 + 2 / 0.5 * 0.5 * 20, abs=1)


def test_stale_artifacts_in_ckpt_dir_raise(sample_run):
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


def test_from_file_uses_the_recorded_sample_fraction(sample_run):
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
def test_kwargs_the_sample_run_owns_raise(sample_run, kwarg):
    """A ckpt_output_dir override would skip the stale-artifact check (and be deleted by the
    clean-up); num_iterations > 1 would be read as one sampled epoch."""
    with pytest.raises(ValueError, match="can't be passed to the timing estimator"):
        te.time_estimate_grpo("m", "train.jsonl", prompt_batch_size=10, verbose=0, **kwarg)
    assert sample_run == [] and not os.path.exists("grpo_timing_temp_ckpts")


def test_the_sample_fraction_counts_whole_batches(sample_run):
    """400 prompts at 15 per batch: verl trains 26 batches (the partial one is dropped);
    10% of them is 3 batches, so the sample is 45 prompts and 3/26 of the steps."""
    te.time_estimate_grpo("m", "train.jsonl", prompt_batch_size=15, sample_frac=0.1, num_epochs=1, verbose=0,
                          clean_up_artifacts=False)
    assert sample_run[0]["n_train"] == 45
    with open("grpo_timing_temp_ckpts/training_metrics.jsonl.timing.json") as f:
        assert json.load(f)["sample_frac"] == pytest.approx(3 / 26)


def test_multi_turn_traces_are_counted_as_per_turn_prompts(sample_run):
    """The backend splits each tool-call trace into one prompt per call before n_train, so 100
    traces with 2 calls are 200 prompts: 20 batches of 10, and a 10% sample is 2 batches."""
    def call(name):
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


def test_the_sample_never_overwrites_the_dataset(sample_run):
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


def test_two_estimators_cannot_share_a_ckpt_dir(sample_run):
    """The second estimator would overwrite the first one's sample before either run starts."""
    first = te.GRPOTimingEstimatorExperimental("m", dataset_dir="train.jsonl", prompt_batch_size=10, sample_frac=0.1,
                                               ckpt_dir="shared", verbose=0)
    sample = open(first.sample_path).read()
    with pytest.raises(ValueError, match="already exists"):
        te.GRPOTimingEstimatorExperimental("m", dataset_dir="train.jsonl", prompt_batch_size=10, sample_frac=0.2,
                                           ckpt_dir="shared", verbose=0)
    assert open(first.sample_path).read() == sample


@pytest.mark.parametrize("link", [os.symlink, os.link])
def test_a_link_to_the_dataset_in_ckpt_dir_is_never_written_through(sample_run, link):
    original = open("train.jsonl").read()
    os.makedirs("ckpts")
    link(os.path.abspath("train.jsonl"), "ckpts/sample_data.jsonl")
    with pytest.raises(ValueError, match="already exists"):
        te.time_estimate_grpo("m", "train.jsonl", prompt_batch_size=10, verbose=0, ckpt_dir="ckpts",
                              clean_up_artifacts=True)
    assert open("train.jsonl").read() == original and os.path.exists("ckpts/sample_data.jsonl")


def test_a_dataset_inside_ckpt_dir_is_not_deleted(sample_run):
    os.makedirs("ckpts")
    os.rename("train.jsonl", "ckpts/train.jsonl")
    with pytest.raises(ValueError, match="already exists"):
        te.time_estimate_grpo("m", "ckpts/train.jsonl", prompt_batch_size=10, verbose=0, ckpt_dir="ckpts",
                              clean_up_artifacts=True)
    assert os.path.exists("ckpts/train.jsonl") and sample_run == []


def test_an_empty_record_is_skipped_like_the_backend_does(sample_run):
    """The backend reads the JSONL with json, and the trace split skips an empty record; pandas
    made its missing messages NaN, and the split raised a TypeError."""
    def call(name):
        return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": "{}"}}]}
    trace = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, call("a"),
                          {"role": "tool", "content": "r"}, {"role": "assistant", "content": "done"}]}
    with open("traces.jsonl", "w") as f:
        f.write("".join(json.dumps(trace) + "\n" for _ in range(20)) + "{}\n")
    te.time_estimate_grpo("m", "traces.jsonl", prompt_batch_size=10, sample_frac=0.1, verbose=0,
                          clean_up_artifacts=False)
    assert sample_run[0]["n_train"] == 20  # the 20 traces' calls; the empty record is skipped


def test_the_sample_keeps_string_values(sample_run):
    """pandas coerced "007" to 7, so the sample run trained on other data than the full run."""
    with open("gt.jsonl", "w") as f:
        f.write("".join(json.dumps({"question": f"q{i}", "ground_truth": "007"}) + "\n" for i in range(40)))
    te.time_estimate_grpo("m", "gt.jsonl", prompt_batch_size=10, sample_frac=0.5, verbose=0, ckpt_dir="gt_ckpts",
                          clean_up_artifacts=False)
    with open("gt_ckpts/sample_data.jsonl") as f:
        assert {json.loads(line)["ground_truth"] for line in f} == {"007"}


@pytest.mark.parametrize("num_epochs, saves", [(1, 1), (3, 3)])
def test_checkpoint_saves_are_counted_per_full_run_save(tmp_path, num_epochs, saves):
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


def test_the_report_names_the_epoch_count(tmp_path, capsys):
    path = tmp_path / "training_metrics.jsonl"
    path.write_text("".join(json.dumps({"step": i, "wall_time_s": 20.0}) + "\n" for i in (1, 2)))
    te.time_estimate_grpo_from_file(str(path), sample_frac=0.5, num_epochs=3, verbose=1)
    out = capsys.readouterr().out
    assert "for 3 epochs:" in out and "for 1 epoch:" not in out
