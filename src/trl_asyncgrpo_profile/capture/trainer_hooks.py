"""
Hooks on one trainer rank. Everything is a wrap on the trainer instance (or on objects it owns), remembered in an undo
list, so the user's trainer class is untouched and the context can put everything back on exit.

Records written to `<out>/trainer_r<rank>.jsonl`: spans (`fetch`, `wait_data`, `collate`, `forward`, `backward`, `clip`,
`optimizer`, `sync`, `sync_pause`, `sync_transfer`, `sync_resume`, `sync_gather`, `log`, `step`), one `sample` per item
pulled from the rollout queue, and the logged metrics of each step (rank 0).
"""

import os
import queue
import time

import torch
from transformers import TrainerCallback

from .compat import WEIGHT_TRANSFER_NAMES


class _State:
    def __init__(self):
        self.step_t0 = None
        self.step_open = None  # [step, t0, t1] of the step that ended last, not written yet
        self.prof = None
        self.prof_hooks = []
        self.prof_t0 = None
        self.pyspy_go = False
        self.pyspy_stop = False


class QueueProxy:
    """The trainer's view of the rollout queue: times every blocking get and records each sample's fate."""

    def __init__(self, q, trainer, log):
        self._q = q
        self._t = trainer
        self._log = log

    def __getattr__(self, name):
        return getattr(self._q, name)

    def qsize(self):
        return self._q.qsize()

    def _wait(self, t0, t1, empty=False):
        if t1 - t0 >= 0.002:
            self._log.span("wait_data", t0, t1, step=self._t.state.global_step + 1, **({"empty": True} if empty else {}))

    def get(self, *args, **kwargs):
        t = self._t
        t0 = time.time()
        try:
            item = self._q.get(*args, **kwargs)
        except queue.Empty:
            self._wait(t0, time.time(), empty=True)
            raise
        t1 = time.time()
        try:
            self._wait(t0, t1)
            if isinstance(item, int):
                self._log.rec("sample", t=t1, gid=item, dropped_group=True)
                return item
            if hasattr(item, "rows") and hasattr(item, "team_id"):
                counts = dict(tokens=item.forwarded_tokens, team_id=item.team_id, req=-1,
                              completion_tokens=sum(int(row["completion_mask"][1:].sum()) for row in item.rows))
            else:
                counts = dict(tokens=len(item.input_ids), completion_tokens=int(item.completion_mask.sum()),
                              req=item.metrics.pop("_agprof_req", -1))
            staleness = t.model_version - item.model_version
            self._log.rec(
                "sample", t=t1, gid=item.group_id, **counts, v=item.model_version, cur=t.model_version,
                stale=staleness > t.args.max_staleness,
                enq=item.enqueued_at, step=t.state.global_step + 1,
            )  # fmt: skip
        except Exception:
            self._log.errors += 1
        return item


class _Callback(TrainerCallback):
    def __init__(self, trainer, log, cfg, state, sync):
        self.t, self.log, self.cfg, self.s, self.sync = trainer, log, cfg, state, sync
        self._t_opt = None

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        self.sync()
        self._t_opt = time.time()

    def on_optimizer_step(self, args, state, control, **kwargs):
        self.sync()
        if self._t_opt is not None:
            self.log.span("optimizer", self._t_opt, time.time(), step=state.global_step + 1)

    def on_step_end(self, args, state, control, **kwargs):
        # Step boundaries come from here, once per optimizer step whatever `logging_steps` is. The span is written
        # when the next step starts (or training ends), so a `trainer.log` call that follows still falls inside it.
        try:
            s, step = self.s, state.global_step
            if s.step_t0 is not None:
                _flush_step(s, self.log)
                s.step_open = [step, s.step_t0, time.time()]
            if s.prof is not None and step >= self.cfg.kernels.last - 1:
                _stop_profiler(self.t, s, self.log, self.cfg, self.sync)
            _gpu_memory(self.log, step)
            py = self.cfg.pyspy
            if py is None or not self.t.accelerator.is_main_process:
                return
            # the sidecar starts py-spy when `pyspy_go` appears and stops it when `pyspy_stop` does
            if not s.pyspy_go and step >= py.first - 1:
                s.pyspy_go = True
                _mark(self.cfg.out, "pyspy_go", step)
            if not s.pyspy_stop and step >= py.last - 1:
                s.pyspy_stop = True
                _mark(self.cfg.out, "pyspy_stop", step)
        except Exception:
            self.log.errors += 1

    def on_train_end(self, args, state, control, **kwargs):
        _flush_step(self.s, self.log)


def _gpu_memory(log, step):
    """This rank's torch allocator numbers at the end of a step: what is in use, what is reserved, the peaks, and how
    often the allocator had to free cached blocks and retry. Peaks are read, never reset: resetting would change what
    the user's own code reads. They are peaks since the last reset by anyone (since the start if nobody resets)."""
    if not torch.cuda.is_available():
        return
    st = torch.cuda.memory_stats()
    gb = lambda k: round(st.get(k, 0) / 2**30, 3)  # noqa: E731
    log.rec("mem", t=time.time(), step=step, alloc_gb=gb("allocated_bytes.all.current"),
            reserved_gb=gb("reserved_bytes.all.current"), peak_alloc_gb=gb("allocated_bytes.all.peak"),
            peak_reserved_gb=gb("reserved_bytes.all.peak"), retries=st.get("num_alloc_retries", 0),
            total_gb=round(torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 2**30, 1))  # fmt: skip


def _flush_step(s, log):
    if s.step_open is not None:
        (step, t0, t1), s.step_open = s.step_open, None
        log.span("step", t0, t1, step=step)


def _mark(out, name, step):
    with open(os.path.join(out, name), "w") as f:
        f.write(f"{step} {time.time()}")


def attach(trainer, log, cfg, status, undo):
    """Wrap the hook points that `status` reports as present, adding what puts each one back to `undo` as it goes, so
    the caller can undo a partial attach."""
    s = _State()
    rank = trainer.accelerator.process_index
    main = trainer.accelerator.is_main_process

    def sync():
        if cfg.cuda_sync and torch.cuda.is_available():
            torch.cuda.synchronize()

    def replace(obj, attr, new):
        had = attr in vars(obj)
        old = vars(obj).get(attr)
        setattr(obj, attr, new)
        undo.append((lambda: setattr(obj, attr, old)) if had else (lambda: delattr(obj, attr)))

    def guard(fn):
        try:
            fn()
        except Exception:
            log.errors += 1

    next_step = lambda: trainer.state.global_step + 1  # noqa: E731

    # -- data ----------------------------------------------------------------------------------------------------------
    if status["fetch"] == "ok":
        orig_fetch = trainer.get_batch_samples

        def get_batch_samples(epoch_iterator, num_batches, device):
            step = next_step()
            t0 = time.time()
            guard(lambda: _flush_step(s, log))
            s.step_t0 = t0
            if rank == 0 and cfg.kernels is not None and step == cfg.kernels.first:
                guard(lambda: _start_profiler(trainer, s))
            out = orig_fetch(epoch_iterator, num_batches, device)
            guard(lambda: log.span("fetch", t0, time.time(), step=step, microbatches=len(out[0])))
            return out

        replace(trainer, "get_batch_samples", get_batch_samples)

    if main and status["queue"] == "ok" and trainer.rollout_queue is not None:
        # `get_train_dataloader` (called inside `train()`) hands this attribute to the dataset that reads it
        real_queue = trainer.rollout_queue
        trainer.rollout_queue = QueueProxy(real_queue, trainer, log)
        undo.append(lambda: setattr(trainer, "rollout_queue", real_queue))

    from trl.trainer import async_grpo_trainer as agt

    collator_cls = agt.DataCollatorForRollout
    orig_collate = collator_cls.torch_call

    def torch_call(self, examples):
        t0 = time.time()
        out = orig_collate(self, examples)

        def record():
            (rows,) = examples
            log.span(
                "collate", t0, time.time(), step=next_step(),
                samples=sum(len(r.samples) for r in rows), row_tokens=[len(r.tokens) for r in rows],
            )  # fmt: skip

        guard(record)
        return out

    collator_cls.torch_call = torch_call
    undo.append(lambda: setattr(collator_cls, "torch_call", orig_collate))

    # -- compute -------------------------------------------------------------------------------------------------------
    if status["forward"] == "ok":
        orig_loss = trainer.compute_loss

        def compute_loss(model, inputs, *args, **kwargs):
            t0 = time.time()
            out = orig_loss(model, inputs, *args, **kwargs)

            def record():
                sync()
                log.span("forward", t0, time.time(), step=next_step(), tokens=int(inputs["attention_mask"].sum()))

            guard(record)
            return out

        replace(trainer, "compute_loss", compute_loss)

    def timed(obj, attr, name, step_of, do_sync):
        orig = getattr(obj, attr)

        def wrapper(*args, **kwargs):
            t0 = time.time()
            out = orig(*args, **kwargs)

            def record():
                if do_sync:
                    sync()
                log.span(name, t0, time.time(), step=step_of())

            guard(record)
            return out

        replace(obj, attr, wrapper)

    if status["backward"] == "ok":
        timed(trainer.accelerator, "backward", "backward", next_step, True)
    if status["clip"] == "ok":
        timed(trainer, "_clip_grad_norm", "clip", next_step, True)

    # -- weight sync ---------------------------------------------------------------------------------------------------
    this_step = lambda: trainer.state.global_step  # noqa: E731
    wt = getattr(trainer, "weight_transfer", None)
    if wt is not None:
        for name, method in WEIGHT_TRANSFER_NAMES.items():
            if status.get(name) == "ok":
                timed(wt, method, name, this_step, False)

    if status["sync"] == "ok":
        orig_sync = trainer._sync_weight

        def _sync_weight(*args, **kwargs):
            guard(sync)
            t0 = time.time()
            out = orig_sync(*args, **kwargs)
            guard(lambda: log.span("sync", t0, time.time(), step=this_step()))
            return out

        replace(trainer, "_sync_weight", _sync_weight)
        # TRL registers the per-step sync as a callback holding the bound method it read at construction, so
        # replacing the attribute alone only catches the sync at the start of training. Point those callbacks at the
        # wrapper too.
        for cb in list(getattr(getattr(trainer, "callback_handler", None), "callbacks", [])):
            fn = vars(cb).get("fn") if hasattr(cb, "__dict__") else None
            if fn is not None and getattr(fn, "__self__", None) is trainer and getattr(fn, "__func__", None) is getattr(orig_sync, "__func__", object()):
                replace(cb, "fn", _sync_weight)

    if status["sync_stream"] == "ok":
        orig_iter = trainer._streaming_iter

        def _streaming_iter(*args, **kwargs):
            t0 = time.time()
            n = 0
            nbytes = 0
            for name, tensor in orig_iter(*args, **kwargs):
                n += 1
                nbytes += tensor.numel() * tensor.element_size()
                yield name, tensor
            # On rank 0 this runs inside `send_weights` (already a span); on the other ranks it is the whole transfer.
            span = "sync_gather" if rank == 0 else "sync_transfer"
            guard(lambda: log.span(span, t0, time.time(), step=this_step(), tensors=n, bytes=nbytes))

        replace(trainer, "_streaming_iter", _streaming_iter)

    # -- logging and step boundaries -----------------------------------------------------------------------------------
    if status["log"] == "ok":
        orig_log = trainer.log

        def log_fn(logs, *args, **kwargs):
            t0 = time.time()
            out = orig_log(logs, *args, **kwargs)
            t1 = time.time()

            def record():
                step = this_step()
                log.span("log", t0, t1, step=step)
                if rank == 0:
                    log.rec("log", t=t1, step=step, logs=dict(logs))
                if "loss" in logs and s.step_open is not None and s.step_open[0] == step:
                    s.step_open[2] = t1  # the step's own log call is part of the step (not an eval or end-of-training one)

            guard(record)
            return out

        replace(trainer, "log", log_fn)

    cb = _Callback(trainer, log, cfg, s, sync)
    trainer.add_callback(cb)
    undo.append(lambda: trainer.remove_callback(cb))

    def stop_open_profiler():
        if s.prof is not None:
            guard(lambda: _stop_profiler(trainer, s, log, cfg, sync))

    undo.append(stop_open_profiler)
    undo.append(lambda: _flush_step(s, log))  # an interrupted run: the last finished step is still written


# -- torch.profiler ----------------------------------------------------------------------------------------------------


def _start_profiler(trainer, s):
    from torch.profiler import ProfilerActivity, profile, record_function

    open_ranges = {}  # id(module) -> its open record_function contexts (one stack per module, not a shared one)

    def pre(module, args, _name=None):
        rf = record_function(f"mod::{_name}")
        rf.__enter__()
        open_ranges.setdefault(id(module), []).append(rf)

    def post(module, args, output, _name=None):
        stack = open_ranges.get(id(module))
        if stack:
            stack.pop().__exit__(None, None, None)

    for name, module in trainer.model.named_modules():
        if not name:
            name = "model"
        s.prof_hooks.append(module.register_forward_pre_hook(lambda m, a, _n=name: pre(m, a, _n)))
        s.prof_hooks.append(module.register_forward_hook(lambda m, a, o, _n=name: post(m, a, o, _n)))
    s.prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False, with_stack=False)
    s.prof.__enter__()
    s.prof_t0 = time.time()
    with record_function(f"pm_anchor::{time.time():.6f}"):
        pass


def _stop_profiler(trainer, s, log, cfg, sync):
    from torch.profiler import record_function

    prof, s.prof = s.prof, None
    sync()
    with record_function(f"pm_anchor::{time.time():.6f}"):
        pass
    t1 = time.time()
    prof.__exit__(None, None, None)
    for h in s.prof_hooks:
        h.remove()
    s.prof_hooks = []
    t2 = time.time()
    prof.export_chrome_trace(os.path.join(cfg.out, "torch_trace_r0.json.gz"))
    t3 = time.time()
    log.span("profiler_window", s.prof_t0, t1, step=cfg.kernels.first, last=cfg.kernels.last)
    log.span("profiler_export", t1, t3, step=cfg.kernels.last, stop_s=t2 - t1)
