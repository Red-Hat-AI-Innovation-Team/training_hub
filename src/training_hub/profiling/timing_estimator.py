import json
import time
import warnings
import os
import shutil
import pandas as pd
import math
import random
import numpy as np
from datetime import timedelta

from training_hub import sft, osft, lora_sft
from training_hub.profiling.memory_estimator import GRPOEstimator

# lora_grpo's default max_prompt_length (verl backend)
DEFAULT_MAX_PROMPT_LENGTH = 16384


def _load_tokenizer(model_path: str):
    """The tokenizer verl builds the prompts with (the model's own)."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_path)


def _num_tokens(tokenized) -> int:
    """
    The number of tokens apply_chat_template(tokenize=True) returned, as verl's
    normalize_token_ids counts them: transformers 4 returns a list of ids, transformers 5 a
    BatchEncoding (a mapping with input_ids), possibly batched as [[ids]].
    """
    ids = tokenized
    if isinstance(ids, dict) and "input_ids" in ids:
        ids = ids["input_ids"]
    elif hasattr(ids, "input_ids"):
        ids = ids.input_ids
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    ids = list(ids)
    if len(ids) == 1 and isinstance(ids[0], (list, tuple)):
        ids = list(ids[0])
    return len(ids)

"""
Code assisted by Cursor/Claude4
This code is based on the scripts in the examples/scripts folder. 
"""

# TODO: Make sure to adjust the scale correction by basing it on the remaining TOKENS in the dataset
# (this calculation should only take a few seconds...maybe this too can be cached?)

class TimingEstimatorExperimental:
    """
    An experimental class for estimating the runtime for a fine-tuning process.

    Args (in addition to the standard training kwargs):
        model_path (str): HuggingFace model path to the model to fine-tune
        num_gpus (int): Number of GPUs to use for training (default: 2)
        dataset_dir (str): The path to the dataset to use for the estimation
        sample_frac (float): The fraction of the dataset that will be used for the estimation
        ckpt_dir (str): The name of thedirectory to save the data to. It will be created if it doesn't exist 
        clean_up_artifacts (bool): If set to True, delete all files generated during training.
                                    **This will delete the contents of ckpt_dir!**
        verbose (int): The level of verbosity to print out. Set to 0 for no printing,
                        set to 1 to print out results to console.
    """
    def __init__(self,
                model_path: str,
                num_gpus: int=2,
                dataset_dir: str="table_ds.jsonl",
                sample_frac: float=0.05,
                ckpt_dir: str = 'timing_temp_ckpts',
                clean_up_artifacts=False,
                verbose=1,
                batch_size: int=128,
                max_seq_len: int=8192,
                max_tokens_per_gpu: int=10000,
                lr: float=1e-5,
                unfreeze_rank_ratio: float=0.2,
                use_processed_dataset=False,
                unmask_messages=False,
                ):
    
        warnings.warn("This is an experimental class for timing estimation. The proposed estimates may vary greatly from your actual time.")

        # Store the relevant parameters
        self.sample_frac = sample_frac
        self.remaining_frac = 1.0 - self.sample_frac
        self.clean_up_artifacts = clean_up_artifacts
        self.verbose = verbose

        # Create a temp jsonl that only has a certain portion of the data
        self.form_data_subset(dataset_dir)
        
        # Create a temporary directory to save checkpoints too 
        try: os.mkdir(ckpt_dir)
        except FileExistsError: pass

        # **Based on the example code from /examples/scripts**
        # Set the fine-tuning arguments: 
        self.training_kwargs = {
            # Model and data
            'model_path': model_path,
            'data_path': 'temp_data.jsonl',
            'ckpt_output_dir': ckpt_dir,
                    
            # Training parameters
            'num_epochs': 1,
            'effective_batch_size': batch_size,           # Good balance for instruct models
            'learning_rate': lr,                 # Lower LR for instruct model
            'max_seq_len': max_seq_len,       # Use provided max sequence length
            'max_tokens_per_gpu': max_tokens_per_gpu,
                    
            # Data processing
            'data_output_dir': "/dev/shm",         # Use RAM disk for speed
            'warmup_steps': 100,
            'save_samples': 0,                     # 0 disables sample-based checkpointing
                    
            # Checkpointing
            'checkpoint_at_epoch': False,
            'accelerate_full_state_at_epoch': False,  # Enable for auto-resumption
                    
            # Single-node setup
            'nproc_per_node': num_gpus,
            'nnodes': 1,
            
            # OSFT-specific parameters
            'unfreeze_rank_ratio': unfreeze_rank_ratio,  # Conservative for preservation
            
            # Data processing options
            'use_processed_dataset': use_processed_dataset,
            'unmask_messages': unmask_messages,
            
            # Optimization
            'use_liger': True,                     # Enable Liger kernels
            'seed': 0,
            
            # Learning rate scheduler
            'lr_scheduler': "cosine",              # Cosine scheduler works well with OSFT
        }
                
        # For single-GPU training, disable FSDP hybrid sharding
        # by using FULL_SHARD (2) instead of HYBRID_SHARD (default)
        if num_gpus == 1:
            self.training_kwargs['fsdp_sharding_strategy'] = 2  # FULL_SHARD


    def form_data_subset(self, dataset_dir: str):
        """
        Helper function to form the data subset that the estimation will be based on
        It's a separate function in case you want to form new data later.
        """
        data = pd.read_json(path_or_buf=dataset_dir, lines=True)
        sampled_data = data.sample(frac=self.sample_frac, axis=0)
        self.num_samples = len(sampled_data)
        sampled_data.to_json(path_or_buf='temp_data.jsonl', lines=True, orient='records')


    def estimate(self, method: str="sft", num_epochs: int=1):
        """
        Perform the timing estimation.

        Args:
            method (str): The method to use for timing estimation. (Note, Only "sft" and "osft" are supported). Defaults to sft.
            num_epochs (int): The number of epochs to use for full timing estimation (the subset training will only run for 1 epoch)

        Returns:
            low_time (timedelta): The lower bound of the estimated time.
            high_time (timedelta): The upper bound of the estimated time.        
        """
        # With the given training method, fine-tune the pretrained model on the data subset,
        # then use the logs to extrapolate a time estimate.
        if method == "osft": 
            _ = osft(**self.training_kwargs)
            low_time, high_time = self.estimate_from_file(os.path.join(self.training_kwargs['ckpt_output_dir'], 'training_log_node0.log'), method, num_epochs)
        elif method == "lora":
            raise NotImplementedError("LORA timing estimation is not implemented yet.")
        elif method == "qlora":
            raise NotImplementedError("QLORA timing estimation is not implemented yet.")
        else:
            print("Defaulting to SFT")
            _ = sft(**self.training_kwargs)
            low_time, high_time = self.estimate_from_file(os.path.join(self.training_kwargs['ckpt_output_dir'], 'training_log_node0.log'), method, num_epochs)

        # Delete all files in this training process once the estimation is complete. 
        if self.clean_up_artifacts: self._clean_artifacts()

        return low_time, high_time


    def estimate_from_file(self, file_path: str, method, num_epochs=1):
        """
        Use a fine-tuning log to estimate the time needed for a full training run. 
        Note that LoRA and QLoRA logs currently aren't supported. 

        Args:
            file_path (str): The path to the log file.
        """
        # Parse the log files
        if method == "osft": warmup_time, final_time, time_per_iter, total_steps = self._osft_log_parse(file_path)
        elif method == "lora": raise NotImplementedError("LORA timing estimation is not implemented yet.")
        elif method == "qlora": raise NotImplementedError("QLORA timing estimation is not implemented yet.")
        else: warmup_time, final_time, time_per_iter, total_steps = self._sft_log_parse(file_path)
        
        # Find the lower and upper bound times for a single epoch
        if self.verbose > 0:
            print("Time estimation for 1 epoch:")
        low_time, high_time = self.time_report(warmup_time, final_time, total_steps)

        # If the input calls for multiple epochs, find the lower and upper bounds
        # for multipl epochs too
        if num_epochs > 1:
            if self.verbose > 0:
                print("Time estimation for " + str(num_epochs) + " epochs:")
            low_time, high_time = self.time_report(warmup_time, final_time * num_epochs, total_steps * num_epochs,
                                                   num_epochs=num_epochs)

        return low_time, high_time


    def _osft_log_parse(self, file_path: str):
        # TODO: Handle the date in the timestamp?
        """
        Parse the SFT log file

        Returns:
            warmup_time (float): The time needed before training begins.
            total_time (float): The time needed for the full raining process
            avg_total_len (float): The average time needed per step.
            batch_count (int): The number of training batches that were used. 
        """
        # Iterate through the entire file
        line_list = []
        batch_time_list = []
        batch_count = 0
        diff_list = []

        with open(file_path, 'r') as f:
            for line in f:
                # Store the current step and timestamp
                if line.__contains__('timestamp'):
                    timestamp = line.split("\"")[-2].split('-')[-1].split('T')
                    day = int(timestamp[0])
                    clock_time = timestamp[1].split(':')
                    hour = int(clock_time[0])
                    minute = int(clock_time[1])
                    second = float(clock_time[2])
                    line_list.append(timedelta(days=day, hours=hour, minutes=minute, seconds=second))
                if line.__contains__("Epoch"):
                    target_str = line.split('/')[1].split('\x1b')[0]
                    batch_count = int(target_str)
                if line.__contains__("time_per_batch"):
                    batch_time_list.append(float(line.split('\x1b')[-2].split('m')[1]))

        # Find the average time that passed during each training step.
        # Specifically, take the difference between the timestamps and measure how 
        # they differ between the actual reporting training time to find the
        # additional overhead time.
        for i in range(1, len(line_list)):
            time_diff = line_list[i] - line_list[i-1]
            raw_second_float = time_diff.seconds + time_diff.microseconds / 1000000
            diff = raw_second_float - batch_time_list[i]
            diff_list.append(diff)
        avg_batch_len = np.mean(batch_time_list[:-1])
        avg_extra_len = np.mean(diff_list[:-1])
        avg_total_len = avg_batch_len + avg_extra_len

        # Get the total length of time that was needed for this fine-tuning subset
        total_timedelta = line_list[-1] - line_list[0]
        total_time = (total_timedelta.seconds + total_timedelta.microseconds / 1000000) + batch_time_list[0] + avg_extra_len

        return 0, total_time, avg_total_len, batch_count 


    def _sft_log_parse(self, file_path: str):
        """
        Parse the OSFT log file

        Returns:
            warmup_time (float): The time needed before training begins.
            total_time (float): The time needed for the full raining process
            avg_total_len (float): The average time needed per step.
            batch_count (int): The number of training batches that were used. 
        """
        # Collect all logged times needed for each batch
        line_list = []
        with open(file_path, 'r') as f:
            for line in f:
                if line[:7] == 'Epoch 0':
                    line_list.append(line)

        # The warmup step is measured as the second line, 
        # because the first line declares the start of training.
        warmup_step = line_list[1]
        final_step = line_list[-1]

        # Parse the warmup line to find the amount of time that was needed
        # for the warmup step, and the total steps for training
        split_words_warmup = warmup_step.split('<')[0].split()
        warmup_time = split_words_warmup[-1][1:]
        total_steps = int(warmup_step.split('/')[1].split()[0])

        # Do the same for the final time.
        split_words_final = final_step.split()
        time_per_iter = float(split_words_final[-1][:-5])
        final_time = split_words_final[-2].split('<')[0][1:]

        # Convert each of these times into total seconds
        def time_to_seconds(time_str: str):
            split_time = time_str.split(':')
            multiplier = 1
            total_time = 0
            for i in range(len(split_time) - 1, -1, -1):
                total_time += int(split_time[i]) * multiplier
                multiplier *= 60
            return total_time

        warmup_time_sec = time_to_seconds(warmup_time)
        final_time_sec = time_to_seconds(final_time)

        return warmup_time_sec, final_time_sec, time_per_iter, total_steps


    def _LoRATimeParse(self):
        pass


    def _clean_artifacts(self):
        """
        Clean out any files generated during training. 
        """
        shutil.rmtree(self.training_kwargs['ckpt_output_dir'])
        os.remove('temp_data.jsonl')


    def _time_strings_from_sec(self,subtotal_time: int):
        """
        Helper function to convert the time in seconds to hrs/min/sec strings
        """
        sub_hrs = str(math.floor(subtotal_time / 3600))
        sub_min = str(math.floor(subtotal_time / 60) % 60) 
        if len(sub_min) == 1: sub_min = '0' + sub_min
        sub_sec = str(subtotal_time % 60)
        if len(sub_sec) == 1: sub_sec = '0' + sub_sec
        return sub_hrs, sub_min, sub_sec

    def time_report(self, warmup_time, final_time, total_steps, num_epochs: int=1, extra_time: float=0.0):
        """
        Report the estimated time needed for the full fine-tuning process.

        Args:
            warmup_time (float): The time needed before training begins.
            final_time (float): The wall time of the sampled training process.
            total_steps (int): The number of steps in the training process.
            num_epochs (int): The number of epochs the estimate covers (only used for the label)
            extra_time (float): Time added once to the estimate (e.g. the full run's checkpoint saves)

        Returns:
            low_time (timedelta): The lower bound of the estimated time.
            high_time (timedelta): The upper bound of the estimated time.
        """
        # Find the time needed for the sampled training process, besides the warmup
        true_time_per_iter = (final_time - warmup_time) / total_steps
        remaining_steps = (total_steps / self.sample_frac) * self.remaining_frac

        # Calculate the expected time needed to do the rest of the training
        additional_time = remaining_steps * true_time_per_iter

        # Use this value to create low and high bounds for the time needed
        subtotal_time = int(final_time + additional_time + extra_time)
        total_time = int(subtotal_time * 1.1)

        # Convert each of these times into hrs/min/sec
        sub_hrs = str(math.floor(subtotal_time / 3600))
        sub_min = str(math.floor(subtotal_time / 60) % 60) 
        if len(sub_min) == 1: sub_min = '0' + sub_min
        sub_sec = str(subtotal_time % 60)
        if len(sub_sec) == 1: sub_sec = '0' + sub_sec

        tot_hrs = str(math.floor(total_time / 3600))
        tot_min = str(math.floor(total_time / 60) % 60) 
        if len(tot_min) == 1: tot_min = '0' + tot_min
        tot_sec = str(total_time % 60)
        if len(tot_sec) == 1: tot_sec = '0' + tot_sec

        epochs_label = "1 epoch" if num_epochs == 1 else f"{num_epochs} epochs"
        res_string = "Estimated Training Range In Hours:Minutes:Seconds for " + epochs_label + ": " + \
            sub_hrs + ":" + sub_min + ":" + sub_sec + " — " + \
            tot_hrs + ":" + tot_min + ":" + tot_sec

        low_time = timedelta(hours=float(sub_hrs), minutes=float(sub_min), seconds=float(sub_sec))
        high_time = timedelta(hours=float(tot_hrs), minutes=float(tot_min), seconds=float(tot_sec))

        if self.verbose > 0: print(res_string)

        return low_time, high_time


def time_estimate(method: str,
                model_path: str,
                num_gpus: int=2,
                dataset_dir: str="table_ds.jsonl",
                batch_size: int=128,
                max_seq_len: int=8192,
                max_tokens_per_gpu: int=10000,
                lr: float=1e-5,
                unfreeze_rank_ratio: float=0.2,
                sample_frac: float=0.05,
                ckpt_dir: str = 'timing_temp_ckpts',
                use_processed_dataset=False,
                unmask_messages=False,
                num_epochs: int=1,
                clean_up_artifacts: bool=True,
                verbose: int=1
                ):
    """
    Convenience function for estimating the time needed for a full fine-tuning process
    """

    estimator = TimingEstimatorExperimental(model_path=model_path,
                num_gpus=num_gpus,
                dataset_dir=dataset_dir,
                batch_size=batch_size,
                max_seq_len=max_seq_len,
                max_tokens_per_gpu=max_tokens_per_gpu,
                lr=lr,
                unfreeze_rank_ratio=unfreeze_rank_ratio,
                sample_frac=sample_frac,
                ckpt_dir=ckpt_dir,
                use_processed_dataset=use_processed_dataset,
                unmask_messages=unmask_messages,
                clean_up_artifacts=clean_up_artifacts,
                verbose=verbose)

    low_time, high_time = estimator.estimate(method=method, num_epochs=num_epochs)

    return low_time, high_time


def time_estimate_from_file(file_path: str, method: str, sample_frac: float=0.05, num_epochs: int=3, verbose: int=1):
    """
    Convenience function for estimating the time needed for a full fine-tuning process, based on a given log file
    """

    estimator = TimingEstimatorExperimental(model_path="",
                sample_frac=sample_frac,
                verbose=verbose)

    low_time, high_time = estimator.estimate_from_file(file_path=file_path, method=method, num_epochs=num_epochs)

    return low_time, high_time


class GRPOTimingEstimatorExperimental(TimingEstimatorExperimental):
    """
    An experimental class for estimating the runtime of a lora_grpo / grpo run (verl backend),
    the same way TimingEstimatorExperimental does for SFT and OSFT: it trains for 1 epoch on a
    random sample of the dataset, times the run and extrapolates to the full dataset.

    The time per step comes from the steps' wall times in training_metrics.jsonl. Everything
    else in the sample run (data preparation, model loading, vLLM start-up), and the first
    step's excess over the later steps (CUDA graph capture, compilation), counts as warmup,
    which a full run pays once. Checkpoint saves (inside verl's step time) are taken out of the
    step times and added back once per save the full run makes.

    Args (in addition to the lora_grpo kwargs, passed through):
        model_path (str): HuggingFace model path to the model to train
        num_gpus (int): Number of GPUs to use for training (lora_grpo's n_gpus, default: 1)
        dataset_dir (str | None): The path to the jsonl dataset to use for the estimation
                            (None: only estimate_from_file will be used)
        sample_frac (float): The fraction of the dataset that will be used for the estimation.
                            The sample is a whole number of prompt batches, at least 2, since verl
                            drops the last partial batch and the first step includes warmup.
        ckpt_dir (str): The directory for the sample run (lora_grpo's ckpt_output_dir) and the
                        sampled data. It must not exist yet: the estimator creates it and owns it,
                        so keep the dataset outside it.
        clean_up_artifacts (bool): If set to True, delete ckpt_dir (everything generated during
                                    training) after the estimate.
        verbose (int): The level of verbosity to print out. Set to 0 for no printing,
                        set to 1 to print out results to console.
        prompt_batch_size (int): Prompts per step
        group_size (int): Rollouts per prompt
        n_train (int): lora_grpo's n_train: the full run trains on at most this many prompts
        lora_r (int): LoRA rank, 0 for full GRPO
    """
    # Set by the estimator itself; overriding them would point the run (or the clean-up) at
    # other files, or train more than the one sampled epoch.
    RESERVED_KWARGS = ('ckpt_output_dir', 'data_path', 'num_iterations')
    SAMPLE_FILE = 'sample_data.jsonl'

    def __init__(self,
                model_path: str,
                num_gpus: int=1,
                dataset_dir: str | None="train.jsonl",
                sample_frac: float=0.05,
                ckpt_dir: str='grpo_timing_temp_ckpts',
                clean_up_artifacts=False,
                verbose=1,
                prompt_batch_size: int=100,
                group_size: int=8,
                n_train: int=5000,
                lora_r: int=16,
                **grpo_kwargs,
                ):

        warnings.warn("This is an experimental class for timing estimation. The proposed estimates may vary greatly from your actual time.")

        self.sample_frac = sample_frac
        self.remaining_frac = 1.0 - sample_frac
        self.clean_up_artifacts = clean_up_artifacts
        self.verbose = verbose
        self.prompt_batch_size = prompt_batch_size
        self.n_train = n_train
        self.model_path = model_path
        self.saves_per_epoch = grpo_kwargs.get('saves_per_epoch', 1)
        if dataset_dir is None:  # only estimate_from_file will be used
            return

        reserved = [k for k in self.RESERVED_KWARGS if k in grpo_kwargs]
        if reserved:
            raise ValueError(f"{', '.join(reserved)} can't be passed to the timing estimator: it sets them for the "
                             "sample run (use ckpt_dir, dataset_dir and num_epochs instead).")

        # The estimator owns ckpt_dir, so it must not exist yet. Creating it is atomic, so two
        # estimators can't share it; it can't hold a previous run's artifacts (verl would resume
        # from its checkpoints, and the backend appends to training_metrics.jsonl); and it can't
        # hold the dataset or a link to it, so neither the sample write nor the clean-up (which
        # deletes ckpt_dir) can touch the dataset.
        try:
            os.makedirs(ckpt_dir)
        except FileExistsError:
            raise ValueError(f"ckpt_dir {ckpt_dir!r} already exists; the estimator needs a new directory, which it "
                             "owns (and deletes if clean_up_artifacts=True). Delete it or pass a new ckpt_dir.") from None

        # Sample the data (whole prompt batches, at least 2) into a file in ckpt_dir
        self.sample_path = os.path.join(ckpt_dir, self.SAMPLE_FILE)
        try:
            self.form_data_subset(dataset_dir, grpo_kwargs)
        except BaseException:
            shutil.rmtree(ckpt_dir)  # created above, holds nothing else
            raise

        self.training_kwargs = {
            'model_path': model_path,
            'data_path': self.sample_path,
            'ckpt_output_dir': ckpt_dir,
            'num_iterations': 1,
            'n_train': self.num_samples,
            'n_val': 0,
            'prompt_batch_size': prompt_batch_size,
            'group_size': group_size,
            'lora_r': lora_r,
            'n_gpus': num_gpus,
            'backend': 'verl',
            **grpo_kwargs,
        }


    def _clean_artifacts(self):
        """
        Delete ckpt_dir, which the estimator created: the sample and everything the run wrote.
        """
        shutil.rmtree(self.training_kwargs['ckpt_output_dir'])


    @staticmethod
    def _data_mode(grpo_kwargs: dict) -> str:
        """
        The data mode the verl backend prepares the data in: a reward_fn with the default
        reward_type is custom; "math" and "custom" are used as given; anything else is tool-call.
        """
        reward_type = grpo_kwargs.get('reward_type', 'tool_call')
        if grpo_kwargs.get('reward_fn') is not None and reward_type == 'tool_call':
            return 'custom'
        return reward_type if reward_type in ('math', 'custom') else 'tool_call'


    @classmethod
    def _backend_prompts(cls, records: list[dict], grpo_kwargs: dict, n_train: int) -> list[tuple[dict, list | None]]:
        """
        The prompts lora_grpo's verl backend writes to its training parquet (the first n_train),
        each as (record, prompt messages), in the backend's order of filtering and n_train:
        - tool-call (local file, _load_local_dataset): single-turn records (detected from the first
          record) are filtered to those with every required field, and multi-turn traces are split
          into one prompt per tool call; then n_train applies.
        - custom (_prepare_generic_data): n_train applies first; then records with neither
          'question' nor 'messages' are skipped.
        - math (_prepare_math_data): the first n_train records, none skipped.
        The messages are built by the backend's own helpers, so verl's prompt-length filter can be
        applied to them (see _accepted_prompts). They are None if the record can't be built
        (verl's filter rejects such a prompt as well).
        """
        from training_hub.algorithms.lora_grpo_verl import _generic_prompt, _math_prompt, _tool_call_prompt

        mode = cls._data_mode(grpo_kwargs)
        system_prompt = grpo_kwargs.get('system_prompt')
        if mode == 'math':
            return [(r, _math_prompt(r, system_prompt)) for r in records[:n_train]]
        if mode == 'custom':
            pairs = ((r, _generic_prompt(r, system_prompt or "")) for r in records[:n_train])
            return [(r, prompt) for r, prompt in pairs if prompt is not None]

        single_turn_fields = {"question", "tools", "target_tool_name", "target_arguments"}
        if records and single_turn_fields.issubset(records[0].keys()):
            records = [r for r in records if single_turn_fields.issubset(r.keys())]
        elif records and "messages" in records[0]:
            from training_hub.algorithms.lora_grpo import _decompose_multiturn_traces
            records = _decompose_multiturn_traces(records)
        else:  # unrecognized first record: the backend loads no samples
            records = []
        pairs = []
        for r in records[:n_train]:
            try:
                pairs.append((r, _tool_call_prompt(r)))
            except (KeyError, TypeError, AttributeError):
                pairs.append((r, None))
        return pairs


    @staticmethod
    def _accepted_prompts(pairs: list[tuple[dict, list | None]], model_path: str,
                          max_prompt_length: int) -> list[dict]:
        """
        The records whose prompt passes verl's prompt-length filter: the backend sets
        data.filter_overlong_prompts=True, so RLHFDataset drops every prompt whose chat template
        (add_generation_prompt=True, no tool schema: the backend embeds the tools in the system
        prompt) is longer than max_prompt_length tokens, or fails to tokenize. Its token count is
        computed with the model's tokenizer, as verl does.
        """
        tokenizer = _load_tokenizer(model_path)
        accepted = []
        for record, prompt in pairs:
            if prompt is None:
                continue
            try:
                tokens = tokenizer.apply_chat_template(prompt, add_generation_prompt=True, tokenize=True)
            except Exception:  # verl counts a prompt it can't tokenize as too long
                continue
            if _num_tokens(tokens) <= max_prompt_length:
                accepted.append(record)
        return accepted


    def form_data_subset(self, dataset_dir: str, grpo_kwargs: dict | None=None):
        """
        Sample sample_frac of the prompts the full run trains on, as a whole number of prompt
        batches (at least 2), and record the fraction of training steps sampled.
        The prompts are the first n_train the backend writes to its training parquet (see
        _backend_prompts), minus those verl's prompt-length filter drops (see _accepted_prompts),
        so every sampled prompt is trained on and the sample has the batches it was sized for.
        The JSONL is read and written with json, as lora_grpo's _load_local_dataset reads it
        (pandas would fill missing keys with NaN and coerce values such as "007" to 7).
        """
        grpo_kwargs = grpo_kwargs or {}
        with open(dataset_dir) as f:
            records = [json.loads(line) for line in f if line.strip()]
        pairs = self._backend_prompts(records, grpo_kwargs, self.n_train)
        max_prompt_length = grpo_kwargs.get('max_prompt_length') or DEFAULT_MAX_PROMPT_LENGTH
        accepted = self._accepted_prompts(pairs, self.model_path, max_prompt_length)
        full = len(accepted)
        if full < len(pairs) and self.verbose:
            print(f"{len(pairs) - full} of the {len(pairs)} prompts the full run would load are longer than "
                  f"max_prompt_length={max_prompt_length} tokens (or can't be built); verl drops them, so the "
                  f"estimate counts the {full} it trains on.")
        full_batches = full // self.prompt_batch_size  # verl drops the last partial batch
        if full_batches < 2:
            raise ValueError(f"The dataset has {full} usable prompts (within n_train and max_prompt_length); the "
                             f"estimate needs at least 2 prompt batches ({2 * self.prompt_batch_size}). Lower "
                             "prompt_batch_size or add data.")
        sample_batches = max(round(full_batches * self.sample_frac), 2)
        if sample_batches > round(full_batches * self.sample_frac):
            warnings.warn(f"sample_frac={self.sample_frac} gives fewer than 2 prompt batches; sampling "
                          f"{sample_batches} of {full_batches} batches.")
        num = sample_batches * self.prompt_batch_size
        sampled = random.sample(accepted, num)
        self.num_samples = num
        self.full_prompts = len(pairs)  # the full run's parquet rows, from which the backend sets save_freq
        self.accepted_prompts = full
        self.sample_frac = sample_batches / full_batches
        self.remaining_frac = 1.0 - self.sample_frac
        with open(self.sample_path, 'x') as f:  # 'x': never write through an existing file or link
            f.writelines(json.dumps(record) + '\n' for record in sampled)


    def estimate(self, num_epochs: int=1):
        """
        Perform the timing estimation.

        Args:
            num_epochs (int): The number of epochs (lora_grpo's num_iterations) of the full run
                            (the sample run only trains for 1 epoch)

        Returns:
            low_time (timedelta): The lower bound of the estimated time.
            high_time (timedelta): The upper bound of the estimated time.
        """
        from training_hub import lora_grpo

        # Clean up even if the run or the estimate raises (e.g. the backend rejects the batch
        # divisibility), so a corrected retry can reuse ckpt_dir
        try:
            start = time.time()
            result = lora_grpo(**self.training_kwargs)
            wall_time = time.time() - start
            result = result if isinstance(result, dict) else {}

            # Record the sample run's wall time and shape next to its metrics, for estimate_from_file
            metrics_path = os.path.join(self.training_kwargs['ckpt_output_dir'], 'training_metrics.jsonl')
            with open(metrics_path + '.timing.json', 'w') as f:
                json.dump({'wall_time_s': wall_time, 'sample_frac': self.sample_frac,
                           'full_prompts': self.full_prompts, 'accepted_prompts': self.accepted_prompts,
                           'prompt_batch_size': self.prompt_batch_size,
                           'saves_per_epoch': self.saves_per_epoch,
                           # the post-training adapter exports, one per retained checkpoint
                           'adapter_exports': len(result.get('adapter_checkpoints') or []),
                           'adapter_export_s': float(result.get('adapter_export_s') or 0.0)}, f)

            low_time, high_time = self.estimate_from_file(metrics_path, num_epochs)
        finally:
            if self.clean_up_artifacts:
                self._clean_artifacts()

        return low_time, high_time


    @staticmethod
    def _full_run_saves(full_prompts: int, prompt_batch_size: int, saves_per_epoch: int, num_epochs: int,
                        accepted_prompts: int | None=None) -> int:
        """
        The number of checkpoint saves of the full run: lora_grpo's verl backend sets
        save_freq = max(1, ceil(prompts / batch) // saves_per_epoch) from its parquet's rows
        (full_prompts), and verl saves every save_freq steps and at the last step. The steps come
        from the prompts left after verl's prompt-length filter (accepted_prompts; full_prompts if
        not recorded).
        """
        accepted = full_prompts if accepted_prompts is None else accepted_prompts
        steps = (accepted // prompt_batch_size) * num_epochs
        save_freq = max(1, math.ceil(full_prompts / prompt_batch_size) // max(1, saves_per_epoch))
        return steps // save_freq + (1 if steps % save_freq else 0)


    def estimate_from_file(self, file_path: str, num_epochs: int=1):
        """
        Use a lora_grpo run's training_metrics.jsonl to estimate the time needed for a full run.
        If the run's wall time was recorded (training_metrics.jsonl.timing.json, written by
        estimate), the time outside the steps counts as warmup; otherwise warmup is 0. That
        file also records the fraction of training steps actually sampled, which then replaces
        the sample_frac given here, and the full run's size, used to count its checkpoint saves
        and the adapter exports that follow them (the sample's exports are not warmup).

        Args:
            file_path (str): The path to training_metrics.jsonl.
            num_epochs (int): The number of epochs of the full run
        """
        timing_path = file_path + '.timing.json'
        timing = {}
        if os.path.exists(timing_path):
            with open(timing_path) as f:
                timing = json.load(f)
            recorded_frac = timing.get('sample_frac')
            if recorded_frac is not None:
                if not math.isclose(recorded_frac, self.sample_frac):
                    warnings.warn(f"Using the sample fraction recorded with the run ({recorded_frac:.4g}) "
                                  f"instead of sample_frac={self.sample_frac}.")
                self.sample_frac = recorded_frac
                self.remaining_frac = 1.0 - recorded_frac

        warmup_time, final_time, total_steps, save_times, export_s = self._grpo_metrics_parse(file_path)

        # Checkpoint saves: the sample's are taken out of the step times; the full run's are
        # added back at the sample's mean save time. Without the full run's size, the sample's
        # saves stay in the step times (and scale with the steps).
        # Adapter exports (after training, one per retained checkpoint; verl keeps them all) are
        # taken out of the warmup likewise, and added back once per full-run save.
        extra_time = 0.0
        exports = timing.get('adapter_exports', 0)
        if 'full_prompts' in timing and (save_times or exports):
            saves = self._full_run_saves(timing['full_prompts'], timing['prompt_batch_size'],
                                         timing.get('saves_per_epoch', 1), num_epochs,
                                         timing.get('accepted_prompts'))
            if save_times:
                extra_time += saves * sum(save_times) / len(save_times)
            if exports:
                extra_time += saves * export_s / exports
        else:
            final_time += sum(save_times)
            final_time += export_s
            warmup_time += export_s

        if num_epochs == 1:
            if self.verbose > 0:
                print("Time estimation for 1 epoch:")
            return self.time_report(warmup_time, final_time, total_steps, extra_time=extra_time)

        if self.verbose > 0:
            print("Time estimation for " + str(num_epochs) + " epochs:")
        # warmup is paid once; the steps repeat every epoch
        return self.time_report(warmup_time, warmup_time + (final_time - warmup_time) * num_epochs,
                                total_steps * num_epochs, num_epochs=num_epochs, extra_time=extra_time)


    def _grpo_metrics_parse(self, file_path: str):
        """
        Parse training_metrics.jsonl (written by the verl backend, one line per step)

        Returns:
            warmup_time (float): The time spent outside the steps (0 if the wall time wasn't
                                recorded), plus the first step's excess over the later steps.
            final_time (float): The wall time of the sample run, without checkpoint saves.
            total_steps (int): The number of steps in the sample run.
            save_times (list[float]): The checkpoint saves' durations (save_checkpoint_s).
            export_s (float): The post-training adapter exports' total time (recorded with the
                                wall time; 0 if not recorded), taken out of the warmup.
        """
        step_times, save_times = {}, []
        with open(file_path, 'r') as f:
            for line in f:
                if line.strip():
                    entry = json.loads(line)
                    if entry.get('wall_time_s') is not None:
                        save = float(entry.get('save_checkpoint_s') or 0.0)
                        if save > 0:
                            save_times.append(save)
                        step_times[entry['step']] = float(entry['wall_time_s']) - save
        if not step_times:
            raise ValueError(f"No step times (wall_time_s) found in {file_path}")
        steps_time = sum(step_times.values())

        timing_path = file_path + '.timing.json'
        export_s = 0.0
        if os.path.exists(timing_path):
            with open(timing_path) as f:
                timing = json.load(f)
            outside = timing['wall_time_s'] - sum(save_times) - steps_time  # set-up and exports
            export_s = min(float(timing.get('adapter_export_s') or 0.0), max(outside, 0.0))
            final_time = max(timing['wall_time_s'] - sum(save_times) - export_s, steps_time)
        else:
            final_time = steps_time
        warmup_time = final_time - steps_time
        # The first step also captures vLLM's CUDA graphs and compiles kernels (~2x a normal
        # step): its excess over the later steps is warmup, paid once per run
        times = [step_times[step] for step in sorted(step_times)]
        if len(times) > 1:
            warmup_time += max(times[0] - sum(times[1:]) / len(times[1:]), 0.0)
        return warmup_time, final_time, len(step_times), save_times, export_s


def time_estimate_grpo(model_path: str,
                dataset_dir: str,
                num_gpus: int=1,
                prompt_batch_size: int=100,
                group_size: int=8,
                n_train: int=5000,
                lora_r: int=16,
                sample_frac: float=0.05,
                ckpt_dir: str='grpo_timing_temp_ckpts',
                num_epochs: int=15,
                clean_up_artifacts: bool=True,
                verbose: int=1,
                **grpo_kwargs,
                ):
    """
    Convenience function for estimating the time needed for a lora_grpo / grpo run (verl
    backend): trains 1 epoch on a sample of the dataset and extrapolates, like time_estimate.
    num_epochs is the full run's num_iterations; other lora_grpo kwargs (max_tokens,
    max_prompt_length, reward_fn, gpu_memory_utilization, ...) are passed through and should
    match the full run.

    The sample run's start-up counts as warmup paid once per run. The first estimate on a new
    machine also pays one-time costs that the full run then reuses (vLLM's torch.compile cache,
    the model download or page cache), so it can overstate short runs (about 2x for a
    5-minute run on verl 0.10); re-running it with warm caches removes that. Hour-long runs are
    barely affected.
    """

    estimator = GRPOTimingEstimatorExperimental(model_path=model_path,
                num_gpus=num_gpus,
                dataset_dir=dataset_dir,
                sample_frac=sample_frac,
                ckpt_dir=ckpt_dir,
                clean_up_artifacts=clean_up_artifacts,
                verbose=verbose,
                prompt_batch_size=prompt_batch_size,
                group_size=group_size,
                n_train=n_train,
                lora_r=lora_r,
                **grpo_kwargs)

    low_time, high_time = estimator.estimate(num_epochs=num_epochs)

    return low_time, high_time


def time_estimate_grpo_from_file(file_path: str, sample_frac: float=0.05, num_epochs: int=15, verbose: int=1):
    """
    Convenience function for estimating the time needed for a full lora_grpo / grpo run, based
    on the training_metrics.jsonl of a run on sample_frac of the data
    """

    estimator = GRPOTimingEstimatorExperimental(model_path="", dataset_dir=None,
                sample_frac=sample_frac,
                verbose=verbose)

    low_time, high_time = estimator.estimate_from_file(file_path=file_path, num_epochs=num_epochs)

    return low_time, high_time


# --- Deprecated: lora_grpo / grpo (verl backend) GPU-hours formula ------------------------------------------
# Fitted on 5 verl 0.9.1 runs of Qwen/Qwen3-4B on 1 x H100 80GB (lora_r 16-128,
# prompt_batch_size=100, group_size=8, max_tokens=512, mean prompt 2536 tokens): s/step and
# GPU-hours within -13% to +21%. Two runs with identical settings except the learning rate
# differ by 38%, so that's the noise floor of the data.

# GPU-seconds per token (prompt + response, padding excluded, as verl's perf/throughput counts
# them) for each model parameter and for each LoRA parameter (lora_weight_size x lora_r).
# Least-squares fit of s/step / tokens per step over the 5 Qwen3-4B runs. The LoRA term is
# what makes r=128 1.4x slower per token than r=16, although its FLOPs are tiny.
GRPO_SECONDS_PER_TOKEN_PER_PARAM: float = 1.449e-13
GRPO_SECONDS_PER_TOKEN_PER_LORA_PARAM: float = 1.147e-12

# Spread of measured / predicted step time over the 5 runs (0.87-1.21), widened slightly.
GRPO_TIME_LOW_MULTIPLIER: float = 0.85
GRPO_TIME_HIGH_MULTIPLIER: float = 1.25

# Mean response length as a share of max_tokens when it isn't given: 211-295 of 512 tokens
# in the 5 runs (responses get shorter as training goes on).
DEFAULT_RESPONSE_SHARE: float = 0.5


def estimate_grpo_cost(
        model_path: str,
        mean_prompt_tokens: float,
        mean_response_tokens: float | None = None,
        max_tokens: int = 512,
        num_steps: int | None = None,
        num_prompts: int | None = None,
        num_iterations: int = 15,
        prompt_batch_size: int = 100,
        group_size: int = 8,
        n_gpus: int = 1,
        lora_r: int | None = 16,
        gpu_hour_price: float | None = None,
        verbose: int = 1,
        trust_remote_code: bool = False,
    ) -> dict:
    """
    Estimate the GPU time (and optionally the price) of a lora_grpo / grpo run on verl.

    GPU-seconds per step = tokens per step x (GRPO_SECONDS_PER_TOKEN_PER_PARAM x params +
    GRPO_SECONDS_PER_TOKEN_PER_LORA_PARAM x LoRA params), where tokens per step =
    prompt_batch_size x group_size x (mean prompt + mean response tokens). Fitted on Qwen3-4B
    on 1 x H100 (see the constants above). The time is assumed to scale with the model size
    and to divide evenly across GPUs; neither has been measured yet.

    Args:
        model_path (str): HuggingFace model path
        mean_prompt_tokens (float): Mean prompt length in tokens (chat template included)
        mean_response_tokens (float | None): Mean response length. None means
                        DEFAULT_RESPONSE_SHARE x max_tokens.
        max_tokens (int): lora_grpo's max_tokens (max response length)
        num_steps (int | None): Training steps. If None, it is worked out from num_prompts.
        num_prompts (int | None): Prompts left after verl's length filter. verl drops the last
                        partial batch, so steps = num_iterations x (num_prompts // prompt_batch_size).
        num_iterations (int): Epochs (lora_grpo's num_iterations)
        prompt_batch_size (int): Prompts per step
        group_size (int): Rollouts per prompt
        n_gpus (int): GPUs used
        lora_r (int | None): LoRA rank, 0 or None for full GRPO
        gpu_hour_price (float | None): Price of one GPU-hour, to also return the cost
        verbose (int): 0 for no printing, 1 to print a summary
        trust_remote_code (bool): Whether to allow custom model code from the Hub

    Returns:
        dict: num_steps, rollouts, tokens_per_step, seconds_per_step, tokens_per_second_per_gpu,
              gpu_hours and wall_hours (each low / expected / high), and cost if gpu_hour_price is set

    .. deprecated::
        Use time_estimate_grpo, which measures a sample run instead of a fitted formula. On 31
        validation runs this formula's s/step error was 25% on average (-95% to +83%).
    """
    warnings.warn(
        "estimate_grpo_cost is deprecated and will be removed in a future release; use time_estimate_grpo, "
        "which measures a sample run instead of a fitted formula.",
        DeprecationWarning, stacklevel=2,
    )
    if num_steps is None:
        if num_prompts is None:
            raise ValueError("Either num_steps or num_prompts must be provided")
        if num_iterations <= 0:
            raise ValueError(f"num_iterations must be positive, got {num_iterations}")
        if num_prompts < prompt_batch_size:
            raise ValueError(f"The run has no steps: num_prompts ({num_prompts}) must be at least "
                             f"prompt_batch_size ({prompt_batch_size})")
        num_steps = num_iterations * (num_prompts // prompt_batch_size)
    elif num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}")
    if lora_r is None:
        lora_r = 0  # as in the verl backend, None means full GRPO
    if mean_response_tokens is None:
        mean_response_tokens = DEFAULT_RESPONSE_SHARE * max_tokens
    if not lora_r:
        warnings.warn("Full GRPO (lora_r=0) time is extrapolated from LoRA runs; no full GRPO run has been measured.",
                      stacklevel=2)

    sizes = GRPOEstimator(num_gpus=n_gpus, model_path=model_path, max_seq_len=1, lora_r=lora_r,
                          verbose=0, trust_remote_code=trust_remote_code)
    seconds_per_token = (GRPO_SECONDS_PER_TOKEN_PER_PARAM * sizes.num_params
                         + GRPO_SECONDS_PER_TOKEN_PER_LORA_PARAM * sizes.lora_params)
    rollouts_per_step = prompt_batch_size * group_size
    tokens_per_step = rollouts_per_step * (mean_prompt_tokens + mean_response_tokens)
    gpu_seconds = tokens_per_step * seconds_per_token
    bands = (GRPO_TIME_LOW_MULTIPLIER, 1.0, GRPO_TIME_HIGH_MULTIPLIER)

    def triple(value: float) -> tuple[float, float, float]:
        return tuple(value * band for band in bands)

    seconds_per_step = triple(gpu_seconds / n_gpus)
    gpu_hours = triple(gpu_seconds * num_steps / 3600)
    result = {
        "num_steps": num_steps,
        "rollouts": num_steps * rollouts_per_step,
        "tokens_per_step": tokens_per_step,
        "seconds_per_step": seconds_per_step,
        # Low throughput goes with the high time band, so the bands are reversed here
        "tokens_per_second_per_gpu": tuple(1 / (seconds_per_token * band) for band in reversed(bands)),
        "gpu_hours": gpu_hours,
        "wall_hours": tuple(hours / n_gpus for hours in gpu_hours),
    }
    if gpu_hour_price is not None:
        result["cost"] = tuple(hours * gpu_hour_price for hours in gpu_hours)

    if verbose > 0:
        low, mid, high = gpu_hours
        print(f"{model_path}: {num_steps} steps x {rollouts_per_step} rollouts, "
              f"~{mid:.1f} GPU-hours ({low:.1f} - {high:.1f}) on {n_gpus} GPU(s), "
              f"~{seconds_per_step[1]:.0f} s/step")
        if gpu_hour_price is not None:
            print(f"Cost: ~{result['cost'][1]:.2f} ({result['cost'][0]:.2f} - {result['cost'][2]:.2f})")
    return result
