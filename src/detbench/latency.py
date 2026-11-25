"""Wall-clock latency of a callable, with warm-up and percentiles."""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile, q in [0, 100]."""
    if not values:
        raise ValueError("no values")
    s = sorted(values)
    pos = (len(s) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def measure(
    fn: Callable[[], object],
    warmup: int = 10,
    runs: int = 100,
    sync: Callable[[], None] | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, float]:
    """Time ``fn`` ``runs`` times after ``warmup`` untimed calls.

    Pass ``sync=torch.cuda.synchronize`` for GPU models, otherwise you only
    measure how long it takes to queue the kernels.
    """
    for _ in range(warmup):
        fn()
    if sync:
        sync()
    times_ms = []
    for _ in range(runs):
        t0 = clock()
        fn()
        if sync:
            sync()
        times_ms.append((clock() - t0) * 1000)
    p50 = percentile(times_ms, 50)
    return {
        "runs": runs,
        "mean_ms": round(statistics.fmean(times_ms), 3),
        "p50_ms": round(p50, 3),
        "p95_ms": round(percentile(times_ms, 95), 3),
        "fps_p50": round(1000 / p50, 2) if p50 > 0 else float("inf"),
    }
