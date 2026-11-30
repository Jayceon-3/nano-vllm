import argparse
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import fmean
from typing import Callable, Literal

import numpy as np

from nanovllm import LLM, SamplingParams
from nanovllm.engine.llm_engine import StepTrace
from benchmarks.trace import StepRecord, analyze_longest_itls
from benchmarks.workloads import (
    RequestSpec,
    generate_fixed_requests,
    generate_long_prefill_requests,
    generate_random_requests,
)


@dataclass
class RequestResult:
    request_id: int
    seq_id: int
    arrival_time: float
    submitted_time: float
    completed_time: float
    output_tokens: int
    token_times: list[float] = field(default_factory=list)

    @property
    def submission_delay(self) -> float:
        return self.submitted_time - self.arrival_time

    @property
    def ttft(self) -> float | None:
        if not self.token_times:
            return None
        return self.token_times[0] - self.arrival_time

    @property
    def itls(self) -> list[float]:
        return [current - previous for previous, current in zip(self.token_times, self.token_times[1:])]

    @property
    def tpot(self) -> float | None:
        if self.output_tokens <= 1:
            return None
        return (self.token_times[-1] - self.token_times[0]) / (self.output_tokens - 1)

    @property
    def end_to_end_latency(self) -> float:
        return self.completed_time - self.arrival_time


def run_benchmark(
    llm: LLM,
    request_list: list[RequestSpec],
    on_step: Callable[[StepRecord], None] | None = None,
    *,
    scheduler: Literal["baseline", "sarathi"] = "sarathi",
) -> tuple[list[RequestResult], float]:
    """Run a workload sorted by arrival time, returning results in completion order.

    All timestamps are seconds relative to the start of this call. Elapsed time
    includes idle waits and ends when the last request completes.
    Token timestamps are observed on the CPU after each batch is postprocessed.
    TTFT and end-to-end latency include the delay from planned arrival to submission.
    """
    if not request_list:
        return [], 0.0

    next_request_idx = 0
    pending_requests: dict[int, tuple[RequestSpec, float]] = {}
    token_times: dict[int, list[float]] = {}
    results = []
    step = llm.step if scheduler == "baseline" else llm.sarathi_step
    start_time = time.perf_counter()
    step_id = 0

    def record_token(seq_id: int, timestamp: float):
        token_times[seq_id].append(timestamp - start_time)

    def record_step(trace: StepTrace):
        if on_step is not None:
            on_step(StepRecord(
                step_id=step_id,
                start_time=trace.start_time - start_time,
                end_time=trace.end_time - start_time,
                phase="prefill" if trace.is_prefill else "decode",
                selected_request_ids=tuple(
                    pending_requests[seq_id][0].request_id for seq_id in trace.selected_seq_ids
                ),
                decode_waiting_request_ids=tuple(
                    pending_requests[seq_id][0].request_id for seq_id in trace.decode_waiting_seq_ids
                ),
                processed_tokens=trace.processed_tokens,
                preempted_request_ids=tuple(
                    pending_requests[seq_id][0].request_id for seq_id in trace.preempted_seq_ids
                ),
                prefill_tokens=trace.prefill_tokens,
                decode_tokens=trace.decode_tokens,
            ))

    while next_request_idx < len(request_list) or not llm.is_finished():
        while (
            next_request_idx < len(request_list)
            and request_list[next_request_idx].arrival_time <= time.perf_counter() - start_time
        ):
            request = request_list[next_request_idx]
            submitted_time = time.perf_counter() - start_time
            seq_id = llm.add_request(request.prompt_token_ids, request.sampling_params)
            pending_requests[seq_id] = (request, submitted_time)
            token_times[seq_id] = []
            next_request_idx += 1

        if llm.is_finished():
            if next_request_idx < len(request_list):
                next_arrival = request_list[next_request_idx].arrival_time
                wait_time = start_time + next_arrival - time.perf_counter()
                if wait_time > 0:
                    time.sleep(wait_time)
            continue

        outputs, _ = step(
            on_token=record_token,
            on_step=record_step if on_step is not None else None,
        )
        step_id += 1
        for seq_id, token_ids in outputs:
            request, submitted_time = pending_requests.pop(seq_id)
            request_token_times = token_times.pop(seq_id)
            if len(request_token_times) != len(token_ids):
                raise RuntimeError(f"Token timestamp count does not match output count for request {request.request_id}")
            results.append(RequestResult(
                request_id=request.request_id,
                seq_id=seq_id,
                arrival_time=request.arrival_time,
                submitted_time=submitted_time,
                completed_time=request_token_times[-1],
                output_tokens=len(token_ids),
                token_times=request_token_times,
            ))

    return results, results[-1].completed_time


def summarize_latency(values: list[float]) -> dict[str, float | int | None]:
    """Summarize seconds as milliseconds using linearly interpolated percentiles."""
    if not values:
        return {"mean": None, "p50": None, "p95": None, "p99": None, "max": None, "samples": 0}

    p50, p95, p99 = (np.percentile(values, [50, 95, 99]) * 1000).tolist()
    return {
        "mean": fmean(values) * 1000,
        "p50": p50,
        "p95": p95,
        "p99": p99,
        "max": max(values) * 1000,
        "samples": len(values),
    }


def print_latency_summary(name: str, stats: dict[str, float | int | None], *, show_max: bool = False):
    if not stats["samples"]:
        print(f"{name}: N/A (no samples)")
        return

    line = f"{name} (ms): mean={stats['mean']:.3f}, P95={stats['p95']:.3f}"
    if show_max:
        line += f", max={stats['max']:.3f}"
    print(line)


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, indent=2, allow_nan=False)
        output_file.write("\n")


def main():
    max_model_len = 4096
    parser = argparse.ArgumentParser(
        description="Benchmark online arrivals, fixed batches, or a long prefill during decode.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--arrival-pattern",
        choices=("random", "all-at-once", "long-prefill", "fixed"),
        default="random",
        help="Request arrival pattern.",
    )
    parser.add_argument("--scheduler", choices=("baseline", "sarathi"), default="sarathi")
    parser.add_argument(
        "--batch-size", type=int,
        help="Maximum requests per step and request count for fixed (default: 80 for fixed, 512 otherwise).",
    )
    parser.add_argument("--chunk-size", type=int, default=2048, help="SARATHI prefill chunk size in tokens.")
    parser.add_argument("--max-num-batched-tokens", type=int, default=16384, help="Maximum input tokens per step.")
    parser.add_argument("--input-len", type=int, help="Exact prompt length for fixed.")
    parser.add_argument("--output-len", type=int, help="Exact output length for fixed.")
    parser.add_argument("--num-seqs", type=int, default=256)
    parser.add_argument("--max-input-len", type=int, default=1024)
    parser.add_argument("--max-output-len", type=int, default=1024)
    parser.add_argument("--time-interval", type=int, default=30, help="Random-arrival window in seconds.")
    parser.add_argument(
        "--long-prefill-delay-ms", type=float, default=500.0,
        help="Planned arrival of the long prompt in milliseconds for the long-prefill pattern.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default="~/eecs442_scratch/models/Qwen3-0.6B")
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=argparse.SUPPRESS,
        help="Summary JSON path (defaults to results/<arrival-pattern>.summary.json).",
    )
    parser.add_argument("--trace-output", type=Path, help="Enable step tracing and save the observations as JSON.")
    parser.add_argument("--top-itls", type=int, default=0, help="Number of longest token intervals to analyze when tracing.")
    args = parser.parse_args()
    if args.top_itls < 0:
        parser.error("--top-itls must be >= 0")
    if args.batch_size is None:
        args.batch_size = 80 if args.arrival_pattern == "fixed" else 512
    if args.batch_size <= 0 or args.chunk_size <= 0 or args.max_num_batched_tokens <= 0:
        parser.error("--batch-size, --chunk-size, and --max-num-batched-tokens must be positive")
    if args.arrival_pattern == "fixed":
        if args.input_len is None or args.output_len is None:
            parser.error("fixed requires --input-len and --output-len")
        if args.input_len <= 0 or args.output_len <= 0:
            parser.error("--input-len and --output-len must be positive")
        if args.input_len + args.output_len > max_model_len:
            parser.error(f"--input-len + --output-len must be <= {max_model_len}")
    elif args.input_len is not None or args.output_len is not None:
        parser.error("--input-len and --output-len require --arrival-pattern fixed")

    default_summary_output = Path("results") / f"{args.arrival_pattern}.summary.json"
    summary_output = getattr(args, "summary_output", default_summary_output).expanduser()
    trace_output = args.trace_output.expanduser() if args.trace_output is not None else None
    if trace_output is not None and summary_output.resolve() == trace_output.resolve():
        parser.error("--summary-output and --trace-output must point to different files")

    if args.arrival_pattern == "fixed":
        request_list = generate_fixed_requests(args.batch_size, args.input_len, args.output_len, seed=args.seed)
        workload_configuration = {
            "num_seqs": len(request_list),
            "input_len": args.input_len,
            "output_len": args.output_len,
            "prefill_decode_ratio": args.input_len / args.output_len,
        }
    elif args.arrival_pattern == "long-prefill":
        try:
            request_list = generate_long_prefill_requests(args.long_prefill_delay_ms, seed=args.seed)
        except ValueError as error:
            parser.error(str(error))
        workload_configuration = {
            "long_prefill_delay_ms": args.long_prefill_delay_ms,
            "request_specs": [
                {
                    "request_id": request.request_id,
                    "arrival_time": request.arrival_time,
                    "input_tokens": len(request.prompt_token_ids),
                    "max_output_tokens": request.sampling_params.max_tokens,
                }
                for request in request_list
            ],
        }
    else:
        request_list = generate_random_requests(
            num_seqs=args.num_seqs,
            max_input_len=args.max_input_len,
            max_output_len=args.max_output_len,
            time_interval=args.time_interval,
            seed=args.seed,
            arrival_pattern=args.arrival_pattern,
        )
        workload_configuration = {
            "num_seqs": args.num_seqs,
            "max_input_len": args.max_input_len,
            "max_output_len": args.max_output_len,
            "time_interval": args.time_interval,
        }

    path = os.path.expanduser(args.model)
    llm = LLM(
        path,
        enforce_eager=False,
        max_model_len=max_model_len,
        max_num_seqs=args.batch_size,
        chunk_prefill_size=args.chunk_size,
        max_num_batched_tokens=args.max_num_batched_tokens,
    )
    llm.generate(["Benchmark: "], SamplingParams())
    if args.arrival_pattern == "long-prefill":
        # Warm up the two-request decode batch using unrelated prompts.
        warmup_prompts = [[request.request_id] * len(request.prompt_token_ids) for request in request_list]
        llm.generate(warmup_prompts, SamplingParams(max_tokens=2, ignore_eos=True), use_tqdm=False)
    step_records = []
    results, elapsed_time = run_benchmark(
        llm,
        request_list,
        on_step=step_records.append if trace_output is not None else None,
        scheduler=args.scheduler,
    )
    total_tokens = sum(result.output_tokens for result in results)
    throughput = total_tokens / elapsed_time if elapsed_time > 0 else 0.0
    latency_ms = {
        "ttft": summarize_latency([ttft for result in results if (ttft := result.ttft) is not None]),
        "itl": summarize_latency([interval for result in results for interval in result.itls]),
        "tpot": summarize_latency([tpot for result in results if (tpot := result.tpot) is not None]),
        "submission_delay": summarize_latency([result.submission_delay for result in results]),
        "end_to_end": summarize_latency([result.end_to_end_latency for result in results]),
    }
    summary = {
        "configuration": {
            "arrival_pattern": args.arrival_pattern,
            "scheduler": args.scheduler,
            "batch_size": args.batch_size,
            "chunk_size": args.chunk_size,
            "max_num_batched_tokens": args.max_num_batched_tokens,
            "seed": args.seed,
            "model": path,
            "summary_output": str(summary_output),
            "trace_output": str(trace_output) if trace_output is not None else None,
            "top_itls": args.top_itls,
            **workload_configuration,
        },
        "total_requests": len(request_list),
        "completed_requests": len(results),
        "elapsed_time": elapsed_time,
        "total_output_tokens": total_tokens,
        "output_tokens_per_second": throughput,
        "latency_ms": latency_ms,
    }
    write_json(summary_output, summary)
    if trace_output is not None:
        analyses = []
        if args.top_itls:
            analyses = analyze_longest_itls(
                {result.request_id: result.token_times for result in results},
                step_records,
                top_k=args.top_itls,
            )
        write_json(trace_output, {
            **summary,
            "preemption_count": sum(len(step.preempted_request_ids) for step in step_records),
            "requests": [asdict(result) for result in results],
            "steps": [asdict(step) for step in step_records],
            "longest_itls": [asdict(interval) for interval in analyses],
        })

    print(
        f"{args.arrival_pattern} ({args.scheduler}, seed={args.seed}) | Requests: {len(results)}/{len(request_list)} | "
        f"Output: {throughput:.2f} tok/s"
    )
    print_latency_summary("TTFT", latency_ms["ttft"])
    print_latency_summary("ITL", latency_ms["itl"], show_max=True)
    print_latency_summary("TPOT", latency_ms["tpot"])
    saved_paths = f"Summary: {summary_output}"
    if trace_output is not None:
        saved_paths += f" | Trace: {trace_output}"
    print(saved_paths)


if __name__ == "__main__":
    main()
