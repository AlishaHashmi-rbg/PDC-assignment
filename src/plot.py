"""Q3 Part C: automated visualisation. Reads results/metrics.csv, writes figures/*.png.
Run alone with:  python src/plot.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # headless backend: no display needed
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
METRICS = ROOT / "results" / "metrics.csv"
FIGS = ROOT / "figures"


def _lines(ax, df, ycol, title, ylabel, logy=False):
    for n, sub in df.groupby("n"):
        ax.plot(sub.p, sub[ycol], marker="o", label=f"n = {int(n):,}")
    ax.set_title(title)
    ax.set_xlabel("Number of processes, p (count)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(sorted(df.p.unique()))
    if logy:
        ax.set_yscale("log")
    ax.grid(True, alpha=0.3)


def plot_time(ax, df):
    _lines(ax, df, "T_P", "Execution time vs. p", "Parallel time T_P (seconds)", logy=True)
    ax.legend(title="Problem size")


def plot_speedup(ax, df):
    _lines(ax, df, "S", "Speedup vs. p", "Speedup S = T_S / T_P (unitless)")
    ps = sorted(df.p.unique())
    ax.plot(ps, ps, "k--", label="Ideal linear speedup S = p")
    ax.legend(title="Problem size")


def plot_eff(ax, df):
    _lines(ax, df, "E", "Efficiency vs. p", "Efficiency E = S / p (unitless)")
    ax.axhline(1.0, color="gray", ls=":", label="Ideal E = 1")
    ax.legend(title="Problem size")


def plot_overhead(ax, df):
    _lines(ax, df, "T_o", "Total overhead vs. p", "Total overhead T_o = p*T_P - T_S (seconds)")
    ax.axhline(0, color="gray", ls=":", label="T_o = 0")
    ax.legend(title="Problem size")


def main():
    if not METRICS.exists():
        raise SystemExit(f"{METRICS} not found - run python src/metrics.py first")
    df = pd.read_csv(METRICS)
    FIGS.mkdir(parents=True, exist_ok=True)
    plots = [("1_time_vs_p.png", plot_time), ("2_speedup_vs_p.png", plot_speedup),
             ("3_efficiency_vs_p.png", plot_eff), ("4_overhead_vs_p.png", plot_overhead)]
    for name, fn in plots:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        fn(ax, df)
        fig.tight_layout()
        fig.savefig(FIGS / name, dpi=150)
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (_, fn) in zip(axes.ravel(), plots):
        fn(ax, df)
    fig.suptitle("Monte-Carlo pi: parallel performance dashboard", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIGS / "5_dashboard.png", dpi=150)
    plt.close(fig)
    print(f"Saved 5 figures -> {FIGS}")


if __name__ == "__main__":
    main()
