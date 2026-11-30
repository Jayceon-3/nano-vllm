import atexit
from dataclasses import dataclass, fields
from time import perf_counter
from typing import Callable
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


@dataclass(frozen=True)
class StepTrace:
    """CPU execution boundaries and immutable snapshots for one engine step."""

    start_time: float
    end_time: float
    is_prefill: bool
    selected_seq_ids: tuple[int, ...]
    decode_waiting_seq_ids: tuple[int, ...]
    processed_tokens: int
    preempted_seq_ids: tuple[int, ...]
    prefill_tokens: int
    decode_tokens: int


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        Sequence.block_size = config.kvcache_block_size
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)
        atexit.register(self.exit)

    def exit(self):
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams) -> int:
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)
        return seq.seq_id

    def step(
        self,
        on_token: Callable[[int, float], None] | None = None,
        on_step: Callable[[StepTrace], None] | None = None,
    ):
        """Advance one batch with optional token and step observations.

        Step timing covers scheduling through completion-result collection.
        Observers run after the end timestamp has been captured.
        """
        start_time = perf_counter() if on_step is not None else 0.0
        decode_waiting_seq_ids = (
            tuple(seq.seq_id for seq in self.scheduler.running) if on_step is not None else ()
        )
        preempted_seq_ids: list[int] = []
        seqs, is_prefill = self.scheduler.schedule(
            on_preempt=preempted_seq_ids.append if on_step is not None else None,
        )
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        selected_seq_ids = tuple(seq.seq_id for seq in seqs) if on_step is not None else ()
        previous_output_counts = [seq.num_completion_tokens for seq in seqs] if on_token is not None else []
        token_ids = self.model_runner.call("run", seqs, is_prefill)
        self.scheduler.postprocess(seqs, token_ids, is_prefill)
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        end_time = perf_counter() if on_token is not None or on_step is not None else 0.0
        if on_token is not None:
            for seq, previous_count in zip(seqs, previous_output_counts):
                # Intermediate prefill chunks do not append an output token.
                if seq.num_completion_tokens > previous_count:
                    on_token(seq.seq_id, end_time)
        if on_step is not None:
            on_step(StepTrace(
                start_time=start_time,
                end_time=end_time,
                is_prefill=is_prefill,
                selected_seq_ids=selected_seq_ids,
                decode_waiting_seq_ids=decode_waiting_seq_ids,
                processed_tokens=abs(num_tokens),
                preempted_seq_ids=tuple(preempted_seq_ids),
                prefill_tokens=num_tokens if is_prefill else 0,
                decode_tokens=0 if is_prefill else len(seqs),
            ))
        return outputs, num_tokens

    def sarathi_step(
        self,
        on_token: Callable[[int, float], None] | None = None,
        on_step: Callable[[StepTrace], None] | None = None,
    ):
        """Advance one batch with optional token and step observations.

        Step timing covers scheduling through completion-result collection.
        Observers run after the end timestamp has been captured.
        """
        start_time = perf_counter() if on_step is not None else 0.0
        decode_waiting_seq_ids = (
            tuple(seq.seq_id for seq in self.scheduler.running) if on_step is not None else ()
        )
        preempted_seq_ids: list[int] = []

        prefill_seqs, decode_seqs, is_prefill = self.scheduler.sarathi_schedule(
            on_preempt=preempted_seq_ids.append if on_step is not None else None,
        )
        seqs = prefill_seqs + decode_seqs

        prefill_tokens = sum(seq.num_scheduled_tokens for seq in prefill_seqs)
        decode_tokens = len(decode_seqs)
        num_tokens = prefill_tokens + decode_tokens if is_prefill else -decode_tokens
        selected_seq_ids = tuple(seq.seq_id for seq in seqs) if on_step is not None else ()
        previous_output_counts = [seq.num_completion_tokens for seq in seqs] if on_token is not None else []
        # token_ids = self.model_runner.call("run", seqs, is_prefill)
        token_ids = self.model_runner.call("sarathi_run", prefill_seqs, decode_seqs)

        split = len(prefill_seqs)
        self.scheduler.postprocess(prefill_seqs, token_ids[:split], is_prefill=True)
        self.scheduler.postprocess(decode_seqs, token_ids[split:], is_prefill=False)
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        end_time = perf_counter() if on_token is not None or on_step is not None else 0.0
        if on_token is not None:
            for seq, previous_count in zip(seqs, previous_output_counts):
                # Intermediate prefill chunks do not append an output token.
                if seq.num_completion_tokens > previous_count:
                    on_token(seq.seq_id, end_time)
        if on_step is not None:
            on_step(StepTrace(
                start_time=start_time,
                end_time=end_time,
                is_prefill=is_prefill,
                selected_seq_ids=selected_seq_ids,
                decode_waiting_seq_ids=decode_waiting_seq_ids,
                processed_tokens=abs(num_tokens),
                preempted_seq_ids=tuple(preempted_seq_ids),
                prefill_tokens=prefill_tokens,
                decode_tokens=decode_tokens,
            ))
        return outputs, num_tokens

    def is_finished(self):
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                pbar.update(1)
        pbar.close()
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs
