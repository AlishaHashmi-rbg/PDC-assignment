"""Q3 Part A: serial vs. parallel Monte-Carlo estimation of pi (Option 3).

Run everything end-to-end with ONE command:   python src/main.py
(quick smoke test with tiny sizes:            python src/main.py --quick)

Pipeline: time serial + parallel runs -> results/raw_timings.csv
          -> metrics.py -> results/metrics.csv + terminal table
          -> plot.py    -> figures/*.png
"""
import argparse
import csv
import multiprocessing as mp
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
SERIAL_NAME = "montecarlo_serial"
PARALLEL_NAME = "montecarlo_parallel"
CHUNK = 2_000_000          # samples per vectorised batch: keeps buffers cache/RAM friendly


def count_hits(n, seed):
    """Count points of n random samples in the unit square that fall inside the quarter circle.
    Vectorised NumPy with pre-allocated buffers and in-place ops (no per-sample Python loop)."""
    rng = np.random.default_rng(seed)
    m = min(n, CHUNK)
    x = np.empty(m)
    y = np.empty(m)
    hits, remaining = 0, n
    while remaining > 0:
        k = min(remaining, m)
        xs, ys = x[:k], y[:k]
        rng.random(out=xs)
        rng.random(out=ys)
        np.multiply(xs, xs, out=xs)
        np.multiply(ys, ys, out=ys)
        np.add(xs, ys, out=xs)
        hits += int(np.count_nonzero(xs <= 1.0))
        remaining -= k
    return hits


def serial_pi(n, seed=12345):
    """Serial reference implementation: this is T_S."""
    return 4.0 * count_hits(n, seed) / n


def _worker(args):
    return count_hits(*args)


def _noop(_):
    return 0


def parallel_pi(n, p, seed=12345, warm_pool=False):
    """Parallel version: n samples split over p worker processes, each with an independent
    random stream (SeedSequence.spawn). Pool start-up/teardown is INSIDE the timed region by
    default, so process-creation overhead shows up in T_o, as it would in a real run.
    Returns (pi_estimate, elapsed_seconds)."""
    base, extra = divmod(n, p)
    sizes = [base + (1 if i < extra else 0) for i in range(p)]
    seeds = np.random.SeedSequence(seed).spawn(p)
    jobs = [(sz, s) for sz, s in zip(sizes, seeds)]
    ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
    if warm_pool:                                   # optional: exclude start-up from timing
        with ctx.Pool(p) as pool:
            pool.map(_noop, range(p))
            t0 = time.perf_counter()
            hits = sum(pool.map(_worker, jobs))
            return 4.0 * hits / n, time.perf_counter() - t0
    t0 = time.perf_counter()
    with ctx.Pool(p) as pool:
        hits = sum(pool.map(_worker, jobs))
    return 4.0 * hits / n, time.perf_counter() - t0


def run_experiments(sizes, procs, repeats, warm_pool, out_csv):
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["workload", "n", "p", "run", "time_sec"])
        for n in sizes:
            serial_times = []
            for r in range(1, repeats + 1):
                t0 = time.perf_counter()
                est = serial_pi(n)
                dt = time.perf_counter() - t0
                serial_times.append(dt)
                w.writerow([SERIAL_NAME, n, 1, r, f"{dt:.6f}"])
                f.flush()
            print(f"n={n:>11,}  serial   median={statistics.median(serial_times):8.4f}s  pi~{est:.5f}")
            for p in procs:
                times = []
                for r in range(1, repeats + 1):
                    est, dt = parallel_pi(n, p, warm_pool=warm_pool)
                    times.append(dt)
                    w.writerow([PARALLEL_NAME, n, p, r, f"{dt:.6f}"])
                    f.flush()
                print(f"n={n:>11,}  p={p:<2d}     median={statistics.median(times):8.4f}s  pi~{est:.5f}")
    print(f"\nSaved raw timings -> {out_csv}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="tiny sizes / 2 repeats for a smoke test")
    ap.add_argument("--sizes", type=int, nargs="+", default=[10**6, 10**7, 10**8])
    ap.add_argument("--procs", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warm-pool", action="store_true", help="exclude pool start-up from parallel timings")
    ap.add_argument("--skip-run", action="store_true", help="reuse existing raw_timings.csv")
    args = ap.parse_args()
    if args.quick:
        args.sizes, args.repeats = [10**5, 10**6, 10**7], 2

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import metrics, plot                            # local modules

    raw = RESULTS / "raw_timings.csv"
    if not args.skip_run:
        print(f"CPU cores visible: {os.cpu_count()}")
        run_experiments(args.sizes, args.procs, args.repeats, args.warm_pool, raw)
    metrics.main()
    plot.main()


if __name__ == "__main__":
    main()
