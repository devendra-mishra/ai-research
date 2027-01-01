"""Per-rank GRPO telemetry. No prompts, responses, headers or exception text."""
import collections
import contextlib
import functools
import json
import math
import os
from pathlib import Path
import sys
import threading
import time


def distribution(values):
    v = sorted(values)
    if not v:
        return {}
    return {f"p{p}": round(v[math.ceil(len(v)*p/100)-1], 4) for p in (50, 95, 99, 100)}


class Timer:
    def __init__(self, out, rank, world, torch, trace_step=0):
        self.rank, self.world, self.torch = rank, world, torch
        self.cuda = torch.cuda if torch.cuda.is_available() else None
        self.trace_step = trace_step
        self.lock = threading.Lock()
        self.active = False
        self.last = self.prof = None
        self.fetch_s = 0.0
        self.path = Path(out) / "performance" / os.getenv("SLURM_JOB_ID", "local")
        self.file = self.path / f"rank-{rank}.jsonl"
        self.path.mkdir(parents=True, exist_ok=True)

    def warn(self, what, exc):
        print(f"[grpo_perf rank={self.rank}] {what}: {type(exc).__name__}", file=sys.stderr)

    def begin(self, step):
        self.step = step
        self.wall = collections.Counter()
        self.calls = collections.Counter()
        self.events, self.stack, self.requests, self.zero = [], [], [], []
        self.count = collections.Counter()
        self.active = True
        if self.trace_step == step:
            try:
                self.prof = self.torch.profiler.profile(record_shapes=False, with_stack=False)
                self.prof.start()
            except Exception as e:
                self.warn("profiler unavailable", e)
                self.prof = None
        self.started = time.perf_counter()

    def event(self):
        if self.cuda:
            try:
                ev = self.cuda.Event(enable_timing=True)
                ev.record()
                return ev
            except Exception as e:
                self.warn("CUDA timing disabled", e)
                self.cuda = None

    @contextlib.contextmanager
    def phase(self, name, gpu=False):
        if not self.active:
            yield
            return
        start = time.perf_counter()
        self.stack.append([name, 0.0])
        first = self.event() if gpu else None
        scope = contextlib.nullcontext()
        if self.prof:
            scope = self.torch.profiler.record_function("grpo/" + name)
        try:
            with scope:
                yield
        finally:
            if first is not None:
                last = self.event()
                if last is not None:
                    self.events.append((name, first, last))
            elapsed = time.perf_counter() - start
            _, child = self.stack.pop()
            if self.stack:
                self.stack[-1][1] += elapsed
            self.wall[name] += elapsed - child
            self.calls[name] += 1

    def judge(self, fn):
        @functools.wraps(fn)
        def measured(*args, **kwargs):
            if not self.active:
                return fn(*args, **kwargs)
            start = time.perf_counter()
            result = None
            try:
                result = fn(*args, **kwargs)
                return result
            finally:
                with self.lock:
                    self.requests.append(time.perf_counter()-start)
                    self.count["judge_missing"] += int(result is None)
        return measured

    def failure(self, attempt, exc):
        if self.active:
            with self.lock:
                self.count["judge_exceptions"] += 1
                self.count["judge_retries"] += int(attempt < 3)
                self.count["judge_error_" + type(exc).__name__] += 1

    def observe(self, name, result):
        if name == "generate_other":
            for key, ids in zip(("prompt_tokens", "completion_tokens"), result[:2]):
                self.count[key] += sum(map(len, ids))
            self.count["sequences"] += len(result[1])
        elif name == "prepare_other":
            for key in ("prompt_ids", "completion_ids"):
                self.count["padded_slots"] += result[key].numel()
            self.zero.append((result["advantages"].detach() == 0).sum())

    def wrap(self, obj, attr, name, gpu=False):
        fn = getattr(obj, attr, None)
        if not callable(fn):
            print(f"[grpo_perf] unavailable: {attr}", file=sys.stderr)
            return

        @functools.wraps(fn)
        def measured(*args, **kwargs):
            if not self.active:
                return fn(*args, **kwargs)
            # The same log-prob helper runs inside the gradient-bearing loss.
            if name == "old_logprobs" and not any(x[0] == "prepare_other" for x in self.stack):
                return fn(*args, **kwargs)
            with self.phase(name, gpu):
                result = fn(*args, **kwargs)
                try:
                    self.observe(name, result)
                except Exception as e:
                    self.warn("counter " + name, e)
                return result
        setattr(obj, attr, measured)

    def finish(self):
        self.active = False
        gpu = collections.Counter()
        try:
            if self.events:
                # Resolve only at step end. No per-phase sync or cross-rank collectives.
                with_time = time.perf_counter()
                self.events[-1][2].synchronize()
                self.wall["event_wait"] += time.perf_counter()-with_time
                for name, a, b in self.events:
                    gpu[name] += a.elapsed_time(b)/1000
            self.count["zero_advantages"] = sum(int(v.item()) for v in self.zero)
        except Exception as e:
            self.warn("GPU measurements incomplete", e)
        end = time.perf_counter()
        row = dict(step=self.step, rank=self.rank, world=self.world, unix_s=time.time(),
                   step_s=end-self.started, interval_s=end-self.last if self.last else None,
                   fetch_s=self.fetch_s, trace=self.prof is not None, calls=self.calls, counters=self.count,
                   judge_requests=len(self.requests), judge_latency_s=distribution(self.requests),
                   cuda_span_s=dict(gpu))
        self.fetch_s = 0.0
        self.last = None if self.prof else end
        self.wall["other"] = row["step_s"] - sum(self.wall.values())
        row["exclusive_wall_s"] = dict(self.wall)
        try:
            if self.cuda:
                row["allocated_mib"] = self.cuda.memory_allocated()/2**20
                row["reserved_mib"] = self.cuda.memory_reserved()/2**20
                row["run_peak_allocated_mib"] = self.cuda.max_memory_allocated()/2**20
            with self.file.open("a") as f:
                f.write(json.dumps(row, allow_nan=False) + "\n")
        except Exception as e:
            self.warn("cannot write performance row", e)
        if self.prof:
            try:
                self.prof.stop()
                self.prof.export_chrome_trace(str(self.path / f"rank-{self.rank}-step-{self.step}.json.gz"))
            except Exception as e:
                self.warn("trace export failed", e)
            self.prof = None


def install(trainer, timer, callback_base):
    for method, name, gpu in [
        ("_generate_and_score_completions", "prepare_other", False),
        ("_generate_single_turn", "generate_other", False),
        ("_move_model_to_vllm", "weight_sync", True),
        ("_get_per_token_logps_and_entropies", "old_logprobs", True),
        ("_calculate_rewards", "reward_other_and_gather", False),
        ("compute_loss", "forward_loss", True),
    ]:
        timer.wrap(trainer, method, name, gpu)
    timer.wrap(getattr(trainer, "llm", None), "generate", "rollout", True)
    timer.wrap(trainer.accelerator, "backward", "backward", True)

    # HF Trainer fetches the accumulation window before on_step_begin.
    fetch = getattr(trainer, "get_batch_samples", None)
    if callable(fetch):
        @functools.wraps(fetch)
        def measured_fetch(*args, **kwargs):
            start = time.perf_counter()
            try:
                return fetch(*args, **kwargs)
            finally:
                timer.fetch_s += time.perf_counter() - start
        trainer.get_batch_samples = measured_fetch

    class StepTiming(callback_base):
        optimizer = None

        def on_step_begin(self, args, state, control, **kw):
            timer.begin(state.global_step + 1)

        def on_pre_optimizer_step(self, *args, **kw):
            self.optimizer = timer.phase("optimizer", True)
            self.optimizer.__enter__()

        def on_optimizer_step(self, *args, **kw):
            if self.optimizer is not None:
                self.optimizer.__exit__(None, None, None)
                self.optimizer = None

        def on_step_end(self, args, state, control, **kw):
            self.on_optimizer_step()
            timer.finish()

    trainer.add_callback(StepTiming())
