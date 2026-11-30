"""Q3 Part B: metrics engine. Reads results/raw_timings.csv, writes results/metrics.csv
and prints a formatted table.  Run alone with:  python src/metrics.py"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw_timings.csv"
OUT = ROOT / "results" / "metrics.csv"
SERIAL_NAME = "montecarlo_serial"
PARALLEL_NAME = "montecarlo_parallel"


def speedup(t_s, t_p):
    """S = T_S / T_P"""
    return t_s / t_p


def efficiency(s, p):
    """E = S / p"""
    return s / p


def cost(p, t_p):
    """C = p * T_P"""
    return p * t_p


def total_overhead(p, t_p, t_s):
    """T_o = p * T_P - T_S"""
    return p * t_p - t_s


def serial_fraction(s, p):
    """Karp-Flatt / Amdahl serial fraction f = (1/S - 1/p) / (1 - 1/p). Undefined for p = 1."""
    p = np.asarray(p, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = (1.0 / s - 1.0 / p) / (1.0 - 1.0 / p)
    return np.where(p > 1, f, np.nan)


def compute_metrics(raw: pd.DataFrame) -> pd.DataFrame:
    ser = raw[raw.workload == SERIAL_NAME].groupby("n").time_sec.median().rename("T_S")
    par = (raw[raw.workload == PARALLEL_NAME].groupby(["n", "p"]).time_sec.median()
           .rename("T_P").reset_index())
    df = par.merge(ser, on="n")
    df["S"] = speedup(df.T_S, df.T_P)
    df["E"] = efficiency(df.S, df.p)
    df["C"] = cost(df.p, df.T_P)
    df["T_o"] = total_overhead(df.p, df.T_P, df.T_S)
    df["f"] = serial_fraction(df.S.values, df.p.values)
    return df.sort_values(["n", "p"]).reset_index(drop=True)


def print_table(df):
    show = df.rename(columns={"T_S": "T_S(s)", "T_P": "T_P(s)", "C": "Cost(s)", "T_o": "T_o(s)",
                              "S": "Speedup", "E": "Effic.", "f": "SerialFrac"})
    print("\n" + show.to_string(index=False, float_format=lambda v: f"{v:.4f}", na_rep="n/a"))


def isoefficiency_estimate(df, target=0.6):
    """Bonus: estimate n needed for E >= target for each p.
    Model: T_S = g*n (least-squares through origin); T_o(n) = a + b*n per p (linear fit).
    E = T_S / (T_S + T_o) >= target  <=>  a + b*n <= g*n*(1-target)/target."""
    g = float((df.n * df.T_S).sum() / (df.n ** 2).sum())   # df repeats T_S per p: weights fine
    k = g * (1 - target) / target
    print(f"\nBonus - problem size needed to keep E >= {target} (linear overhead model, estimate):")
    prev = None
    for p in sorted(df.p.unique()):
        if p == 1:
            continue
        sub = df[df.p == p]
        if len(sub) < 2:
            continue
        b, a = np.polyfit(sub.n.values.astype(float), sub.T_o.values, 1)
        if a <= 0 and k - b > 0:
            need, txt = float(sub.n.min()), f"<= {int(sub.n.min()):,} (already met at smallest n)"
        elif k - b <= 0:
            need, txt = None, "not reachable with this model (overhead grows ~ as fast as the work)"
        else:
            need = a / (k - b)
            txt = f"~ {need:,.0f}"
        growth = f"  (x{need / prev:.2f} vs previous p)" if need and prev else ""
        print(f"  p = {p:<2d}: n {txt}{growth}")
        prev = need or prev


def main():
    if not RAW.exists():
        raise SystemExit(f"{RAW} not found - run python src/main.py first")
    df = compute_metrics(pd.read_csv(RAW))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print_table(df)
    print(f"\nSaved metrics -> {OUT}")
    isoefficiency_estimate(df)


if __name__ == "__main__":
    main()
