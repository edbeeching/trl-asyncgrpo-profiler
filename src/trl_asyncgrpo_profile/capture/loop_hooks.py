"""
Hooks on the rollout loop. They run in the spawned rollout child, as a mixin placed in front of the user's loop class.

Records written to `<out>/rollout.jsonl`: `req0` / `req` per generation request, a `score` span and a `group` record per
scored group, `backpressure` and `score_block` spans, and gauges (`q`) every 0.5 s.
"""

import functools
import inspect
import itertools
import time
import threading

from .compat import LOOP_ATTRS, LOOP_METHODS, probe
from .ptrace import allow_ptrace
from .spanlog import SpanLog
from . import auto, tools
from .tools import group_of as _group_of
from .tools import rollout_of as _rollout_of
from .tools import turn_reqs as _turn_reqs

import contextvars

_in_turn: contextvars.ContextVar = contextvars.ContextVar("agprof_in_turn", default=False)


def profiled_class(base_cls, cfg):
    """The user's loop class with the hooks in front. The methods the hooks override are probed on `base_cls` here:
    a hook whose method TRL renamed is never called, and its status must say so."""
    return type("Profiled" + base_cls.__name__, (LoopHooks, base_cls), {"_agprof_cfg": cfg, "_agprof_methods": probe(base_cls, LOOP_METHODS)})


def build_profiled_loop(base_cls, cfg, **loop_kwargs):
    """What the child calls in place of `loop_cls`. Module-level, so the spawned child can import it by name."""
    return profiled_class(base_cls, cfg)(**loop_kwargs)


def _finite(x):
    x = float(x)
    return x if x == x and abs(x) != float("inf") else None


class LoopHooks:
    def __init__(self, *args, **kwargs):
        cfg = self._agprof_cfg
        layers = cfg.auto
        if layers:
            # before the loop builds its own semaphores and sessions, so they are seen from their creation
            auto.install(layers, cfg.vllm_url)
        try:
            super().__init__(*args, **kwargs)
        except BaseException:
            auto.restore()  # the loop was never built: leave nothing patched behind
            raise
        allow_ptrace()
        self._ag = SpanLog(self._agprof_cfg.out, "rollout")
        self._ag_ids = itertools.count()
        self._ag_by_completion = {}  # id(rollout.completion_ids) -> request ids of that rollout
        self._ag_rollouts = itertools.count()
        tools._activate(self._ag)
        self._ag_status = {**self._agprof_methods, **probe(self, LOOP_ATTRS)}
        if layers:
            st = auto.state()
            for layer, state in (st.status if st else {}).items():
                self._ag_status[f"auto.{layer}"] = state
            if "wrap" in layers:
                for what, state in auto.wrap_loop_objects(self).items():
                    self._ag_status[f"auto.wrap.{what}"] = state
        self._ag.rec("hooks", status=self._ag_status)
        if self._ag_status["gauges"] == "ok":
            threading.Thread(target=self._ag_gauges, daemon=True, name="agprof-gauges").start()
        if self._ag_status["stop"] == "ok":
            threading.Thread(target=self._ag_close_at_stop, daemon=True, name="agprof-close").start()
        if layers:
            threading.Thread(target=self._ag_auto_counts, daemon=True, name="agprof-auto").start()

    def _ag_auto_counts(self):
        # The counters of the automatic capture (records, drops, hook errors), every 2 s: the builder keeps the last
        # one, so they are in the profile also when the child is killed before it can close its log
        while auto.state() is not None:
            time.sleep(2.0)
            summ = auto.summary()
            if summ is not None:
                self._ag.rec("auto", **summ)

    def _ag_close_at_stop(self):
        while not self._stop_event.is_set():
            time.sleep(0.5)
        summ = auto.summary()
        if summ is not None:
            self._ag.rec("auto", **summ)
            auto.restore()
        self._ag.close()
        open(f"{self._ag.out}/rollout.done", "w").close()

    def _ag_gauges(self):
        while True:
            try:
                self._ag.rec(
                    "q",
                    t=time.time(),
                    depth=self.rollout_buffer.qsize(),
                    in_flight=self._concurrency,
                    score_q=self._groups_to_score.qsize(),
                    kv_cap=self._kv_cap,
                    unqueued=self._rollouts_unqueued,
                    produced_tokens=self._produced_tokens,
                    allowance=self._token_allowance.value,
                    tokens_per_rollout=self._tokens_per_rollout,
                    version=self.model_version,
                )
            except Exception as e:  # never kill the child over a gauge
                self._ag.rec("q_err", t=time.time(), err=repr(e))
            time.sleep(0.5)

    async def setup(self):
        await super().setup()
        st = auto.state()
        if st is not None and "lag" in st.layers:
            import asyncio

            self._ag_heartbeat = asyncio.ensure_future(auto.heartbeat())

    async def close(self):
        hb = self.__dict__.get("_ag_heartbeat")
        if hb is not None:
            import asyncio

            hb.cancel()
            await asyncio.gather(hb, return_exceptions=True)
        await super().close()

    async def generate_one(self, *args, **kwargs):
        group_id = kwargs.get("group_id", args[2] if len(args) > 2 else 0)
        reqs = []
        ro = next(self._ag_rollouts)
        token_r = _turn_reqs.set(reqs)
        token_g = _group_of.set(group_id)
        token_o = _rollout_of.set(ro)
        t0 = time.time()
        ok = False
        try:
            rollout = await super().generate_one(*args, **kwargs)
            ok = True
        finally:
            _turn_reqs.reset(token_r)
            _group_of.reset(token_g)
            _rollout_of.reset(token_o)
            self._ag.rec("rollout", id=ro, g=group_id, t0=t0, t1=time.time(), reqs=reqs, ok=ok)
        self._ag_by_completion[id(rollout.completion_ids)] = reqs
        return rollout

    async def _post(self, path, payload, *args, **kwargs):
        # A custom `generate_one` may sample through `_post` without `generate_one_turn`: record those requests here
        if _in_turn.get() or not path.endswith("/completions"):
            return await super()._post(path, payload, *args, **kwargs)
        rid = next(self._ag_ids)
        version = self.model_version
        t0 = time.time()
        prompt = payload.get("prompt") if isinstance(payload, dict) else None
        p = len(prompt) if isinstance(prompt, list) else None
        self._ag.rec("req0", id=rid, t0=t0, p=p, v=version, g=_group_of.get())
        try:
            out = await super()._post(path, payload, *args, **kwargs)
        except BaseException as e:
            self._ag.rec("req_err", id=rid, t1=time.time(), err=type(e).__name__)
            raise
        t1 = time.time()
        try:
            c = (out.get("usage") or {}).get("completion_tokens")
            if c is None:
                c = len(out["choices"][0].get("token_ids") or [])
            if p is None:
                p = (out.get("usage") or {}).get("prompt_tokens")
            self._ag.rec("req", id=rid, t0=t0, t1=t1, p=p, c=c, v=version, v_end=self.model_version, g=_group_of.get())
            reqs = _turn_reqs.get()
            if reqs is not None:
                reqs.append(rid)
        except Exception as e:
            self._ag.errors += 1
            self._ag.rec("hook_err", hook="post", err=repr(e))
        return out

    async def _retry(self, coro_factory, *args, **kwargs):
        # TRL retries transport errors inside this helper, so a dropped connection never reaches the request hooks:
        # record every failed attempt here, with its time, so the profile can show them
        label = args[0] if args else kwargs.get("label")

        async def attempt():
            try:
                return await coro_factory()
            except Exception as e:
                try:
                    self._ag.rec("http_err", t=time.time(), label=label, err=type(e).__name__, ro=_rollout_of.get(), g=_group_of.get())
                except Exception:
                    self._ag.errors += 1
                raise

        return await super()._retry(attempt, *args, **kwargs)

    async def _execute_tool_calls(self, tool_calls, tool_dict, *args, **kwargs):
        # Stock tool calling: time every tool by wrapping the callables. Calls of one turn run one after the other,
        # so a call counts as waiting from the end of the previous one (or from now) until its function starts.
        # The wrapper always writes the call's record. Records made while the tool ran are tied to it through the
        # cover marker: automatic ones (a thread-pool call) are marked as details of it, and a manual tool_span
        # takes its place in the totals (the tool's time outside the span is then not in them), so no time is
        # counted twice.
        clock = {"free": time.time()}

        def wrap(name, tool):
            if inspect.iscoroutinefunction(tool):
                @functools.wraps(tool)
                async def timed(*a, **kw):
                    t0 = time.time()
                    ok = False
                    marker = tools.new_cover(name)
                    outer = tools.cover.get()
                    tools.cover.set(marker)
                    try:
                        out = await tool(*a, **kw)
                        ok = True
                        return out
                    finally:
                        tools.cover.set(outer)
                        t1 = time.time()
                        tools._write(name, min(clock["free"], t0), t0, t1, ok, tools.cover_attrs(marker, {"src": "tool"}), False)
                        clock["free"] = t1
            else:
                ctx = contextvars.copy_context()  # TRL's run_in_executor does not carry the rollout's context

                @functools.wraps(tool)
                def timed(*a, **kw):
                    t0 = time.time()
                    ok = False
                    marker = tools.new_cover(name)

                    def call():
                        tools.cover.set(marker)
                        return tool(*a, **kw)

                    try:
                        out = ctx.copy().run(call)
                        ok = True
                        return out
                    finally:
                        t1 = time.time()
                        ctx.copy().run(tools._write, name, min(clock["free"], t0), t0, t1, ok, tools.cover_attrs(marker, {"src": "tool"}), False)
                        clock["free"] = t1

                timed._ag_tool = True
            return timed

        try:
            wrapped = {name: wrap(name, tool) for name, tool in tool_dict.items()}
        except Exception:
            self._ag.errors += 1
            wrapped = tool_dict
        return await super()._execute_tool_calls(tool_calls, wrapped, *args, **kwargs)

    async def generate_one_turn(self, prompt_ids, *args, **kwargs):
        rid = next(self._ag_ids)
        version = self.model_version
        t0 = time.time()
        self._ag.rec("req0", id=rid, t0=t0, p=len(prompt_ids), v=version, g=_group_of.get())
        token_t = _in_turn.set(True)
        try:
            turn = await super().generate_one_turn(prompt_ids, *args, **kwargs)
        except BaseException as e:
            self._ag.rec("req_err", id=rid, t1=time.time(), err=type(e).__name__)
            raise
        finally:
            _in_turn.reset(token_t)
        t1 = time.time()
        self._ag.rec(
            "req", id=rid, t0=t0, t1=t1, p=len(prompt_ids), c=len(turn.output_ids), v=version,
            v_end=self.model_version, g=_group_of.get(),
        )  # fmt: skip
        reqs = _turn_reqs.get()
        if reqs is not None:
            reqs.append(rid)
        return turn

    async def _score_group(self, group, *args, **kwargs):
        t0 = time.time()
        samples = await super()._score_group(group, *args, **kwargs)
        t1 = time.time()
        try:
            req_lists = [self._ag_by_completion.pop(id(ids), []) for ids in group.completions_ids]
            # One training sample per sequence, in rollout order (`_score_group` zips the group's lists in order)
            if samples and not hasattr(samples[0], "team_id"):
                i = 0
                for reqs, sequences in zip(req_lists, group.completions_sequences, strict=True):
                    for _ in sequences:
                        samples[i].metrics["_agprof_req"] = reqs[-1] if reqs else -1
                        i += 1
            values = group.rewards if group.rewards is not None else getattr(group, "rollout_rewards", [])
            rewards = [_finite(r) if r is not None else None for r in values]
            self._ag.span(
                "score", t0, t1, group_id=group.group_id, n=len(group.completions), kept=bool(samples),
                model_version=group.model_version, queued_s=time.monotonic() - group.queued_at - (t1 - t0),
            )  # fmt: skip
            self._ag.rec("group", gid=group.group_id, reqs=req_lists, kept=bool(samples), rewards=rewards,
                         v=group.model_version, t=t1)  # fmt: skip
        except Exception as e:
            self._ag.errors += 1
            self._ag.rec("hook_err", hook="score", err=repr(e))
        return samples

    def _push_metrics(self, values, *args, **kwargs):
        try:
            now = time.time()
            if "rollout/backpressure_s" in values:
                self._ag.span("backpressure", now - values["rollout/backpressure_s"], now)
            if "rollout/score_block_s" in values:
                self._ag.span("score_block", now - values["rollout/score_block_s"], now)
        except Exception:
            self._ag.errors += 1
        return super()._push_metrics(values, *args, **kwargs)
