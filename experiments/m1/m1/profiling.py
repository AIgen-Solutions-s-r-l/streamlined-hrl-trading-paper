"""Compute accounting: XLA cost analysis (FLOPs) and wall-clock latency of single decisions."""
from __future__ import annotations

import time

import jax
import numpy as np


def policy_forward_flops(params) -> int:
    """Analytic FLOPs of one forward decision of an MLP or GRU actor-critic: 2 per weight of
    every dense matrix (element-wise operations ignored). Actor and critic are both counted,
    as both are evaluated during a rollout."""
    leaves = jax.tree_util.tree_leaves_with_path(params)
    return int(sum(2 * x.size for path, x in leaves if str(path[-1]) == "['w']"))


def eltra_forward_flops(window: int, d: int, h: int, layers: int, n_out: int) -> int:
    """Analytic FLOPs (2 per MAC) of one ELTRA window as implemented in eltra.forward: LSTM
    gates (both bias vectors are additions, ignored), keys and values for all T steps and the
    query of the last step, scores, weighted sum, output projection, head."""
    lstm = window * 4 * h * ((d + h) + (layers - 1) * 2 * h)
    attn = 2 * window * h * h + h * h + 2 * window * h + h * h
    head = n_out * h
    return 2 * (lstm + attn + head)


# Note: XLA's cost_analysis() counts the body of a while loop (lax.scan) once, so it is not used
# for these scan-based programs; the counts below are analytic estimates.


def timed(fn, *args):
    """(result, seconds) of a call, blocking on the result."""
    t = time.perf_counter()
    out = fn(*args)
    jax.block_until_ready(out)
    return out, time.perf_counter() - t


def latency(fn, args, reps: int) -> dict:
    """Wall-clock percentiles (microseconds) of a jitted single-decision call, after warm-up."""
    f = jax.jit(fn)
    jax.block_until_ready(f(*args))
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        jax.block_until_ready(f(*args))
        ts.append((time.perf_counter() - t) * 1e6)
    ts = np.array(ts)
    return dict(p50_us=float(np.percentile(ts, 50)), p95_us=float(np.percentile(ts, 95)),
                p99_us=float(np.percentile(ts, 99)), reps=reps, batch=1)


def device_info() -> dict:
    devs = jax.devices()
    return dict(backend=jax.default_backend(), n_devices=len(devs),
                devices=[str(d) for d in devs],
                device_kinds=sorted({getattr(d, "device_kind", "?") for d in devs}),
                jax_version=jax.__version__)
