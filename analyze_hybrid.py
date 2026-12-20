#!/usr/bin/env python3
"""Analyze hybrid MPI+OpenMP logs and emit LaTeX tables and PNG plots."""

from __future__ import annotations

import argparse
import os
import re
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HYBRID_RE = re.compile(
    r"^hybrid_L(?P<L>1|pi)_procs_(?P<np>\d+)_threads_(?P<nt>\d+)\.(?P<job>.+)\.out$"
)
SEQ_RE = re.compile(r"^seq_starl_L(?P<L>1|pi)\.(?P<job>.+)\.out$")
RECORD_RE = re.compile(
    r"Grid intervals N\s*:\s*(?P<N>\d+)"
    r".*?Execution time\s*:\s*(?P<time>[0-9.eE+-]+)\s*seconds"
    r".*?Maximum error\s*:\s*(?P<error>[0-9.eE+-]+)",
    re.S,
)

N_VALUES = (128, 256, 512)
WORKERS_COMPARISON_N = 512


def parse_log(path: Path) -> dict[int, tuple[float, str]]:
    """Return {N: (execution_time, maximum_error)} for one solver log."""
    text = path.read_text(errors="replace")
    records: dict[int, tuple[float, str]] = {}
    for match in RECORD_RE.finditer(text):
        n = int(match.group("N"))
        if n in records:
            raise ValueError(f"{path}: duplicate record for N={n}")
        records[n] = (float(match.group("time")), match.group("error"))

    if len(records) != len(N_VALUES):
        raise ValueError(
            f"{path}: expected {len(N_VALUES)} records (N=128,256,512), "
            f"found {len(records)}"
        )
    missing = set(N_VALUES) - set(records)
    if missing:
        raise ValueError(f"{path}: missing records for N={sorted(missing)}")
    return records


def collect_data(directory: Path):
    hybrid_times: dict[tuple[int, int, int], list[float]] = defaultdict(list)
    seq_times: dict[int, list[float]] = defaultdict(list)
    errors: dict[tuple[str, int], set[str]] = defaultdict(set)

    matched_hybrid = 0
    matched_seq = 0

    for path in sorted(directory.glob("*.out")):
        hybrid_match = HYBRID_RE.match(path.name)
        seq_match = SEQ_RE.match(path.name)

        if hybrid_match:
            matched_hybrid += 1
            L = hybrid_match.group("L")
            np = int(hybrid_match.group("np"))
            nt = int(hybrid_match.group("nt"))
            try:
                records = parse_log(path)
            except (OSError, ValueError) as exc:
                raise SystemExit(str(exc)) from exc
            for n, (time_s, error) in records.items():
                hybrid_times[(n, np, nt)].append(time_s)
                errors[(L, n)].add(error)

        elif seq_match:
            matched_seq += 1
            L = seq_match.group("L")
            try:
                records = parse_log(path)
            except (OSError, ValueError) as exc:
                raise SystemExit(str(exc)) from exc
            for n, (time_s, error) in records.items():
                seq_times[n].append(time_s)
                errors[(L, n)].add(error)

    if matched_hybrid == 0:
        raise SystemExit(f"No hybrid_*.out logs found in {directory}")
    if matched_seq == 0:
        raise SystemExit(f"No seq_starl_*.out logs found in {directory}")

    return hybrid_times, seq_times, errors, matched_hybrid, matched_seq


def check_errors(errors: dict[tuple[str, int], set[str]]) -> dict[tuple[str, int], str]:
    """Check that max error is identical for every configuration of each (L, N)."""
    result: dict[tuple[str, int], str] = {}
    problems: list[str] = []

    for L in ("1", "pi"):
        for n in N_VALUES:
            values = errors.get((L, n), set())
            if not values:
                problems.append(f"L={L}, N={n}: no error records")
                continue
            if len(values) != 1:
                problems.append(
                    f"L={L}, N={n}: max_error differs between runs/configurations: "
                    f"{sorted(values)}"
                )
                continue
            result[(L, n)] = next(iter(values))

    if problems:
        raise SystemExit(
            "Maximum error is not deterministic:\n  " + "\n  ".join(problems)
        )

    print("Проверка максимальной ошибки (одинакова для всех конфигураций и запусков):")
    for L in ("1", "pi"):
        label = "1" if L == "1" else "π"
        print(f"  L={label}:")
        for n in N_VALUES:
            print(f"    N={n}: {result[(L, n)]}")
    print()
    return result


def aggregate(hybrid_times, seq_times):
    """Average times across L=1 and L=pi (six runs) and compute speedup."""
    seq_mean = {n: statistics.fmean(seq_times[n]) for n in N_VALUES}
    hybrid_mean: dict[tuple[int, int, int], float] = {
        key: statistics.fmean(times) for key, times in hybrid_times.items()
    }

    speedup: dict[tuple[int, int, int], float] = {}
    efficiency: dict[tuple[int, int, int], float] = {}
    for (n, np, nt), mean_time in hybrid_mean.items():
        s = seq_mean[n] / mean_time
        speedup[(n, np, nt)] = s
        efficiency[(n, np, nt)] = s / (np * nt)

    print("Среднее время последовательной версии (шесть запусков, L=1 и L=π):")
    for n in N_VALUES:
        print(f"  N={n}: {seq_mean[n]:.6f} s")
    print()

    return seq_mean, hybrid_mean, speedup, efficiency


def latex_workers_table(
    hybrid_mean: dict[tuple[int, int, int], float],
    speedup: dict[tuple[int, int, int], float],
    efficiency: dict[tuple[int, int, int], float],
    n: int,
    seq_time: float,
) -> str:
    groups: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for nn, np, nt in hybrid_mean:
        if nn == n:
            groups[np * nt].append((np, nt))

    lines = [
        r"\begin{table}[!ht]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{0.9}",
        rf"\caption{{Сравнение конфигураций при фиксированном общем числе работников "
        rf"$K=np\cdot nt$ для сетки $N={n}$.}}",
        rf"\label{{tab:hybrid_workers_{n}}}",
        r"\vspace{2mm}",
        r"\begin{tabular}{r r r r r}",
        r"\hline",
        r"$K$ & $np \times nt$ & Время, с & Ускорение $S$ & Эффективность $E$ \\",
        r"\hline",
        rf"\multicolumn{{2}}{{c}}{{Последовательно}} & {seq_time:.3f} & 1.000 & --- \\",
        r"\hline",
    ]

    for k in sorted(groups):
        configs = sorted(groups[k], key=lambda p: (p[1], p[0]))
        best = max(speedup[(n, *p)] for p in configs)
        for idx, (np, nt) in enumerate(configs):
            t = hybrid_mean[(n, np, nt)]
            s = speedup[(n, np, nt)]
            e = efficiency[(n, np, nt)]
            is_best = abs(s - best) < 1e-12
            t_str = f"{t:.3f}"
            s_str = f"{s:.3f}"
            e_str = f"{e:.3f}"
            if is_best:
                t_str = rf"\textbf{{{t_str}}}"
                s_str = rf"\textbf{{{s_str}}}"
                e_str = rf"\textbf{{{e_str}}}"
            lines.append(
                f"{k} & ${np} \\times {nt}$ & {t_str} & {s_str} & {e_str} \\\\"
            )
        lines.append(r"\hline")

    lines.extend([
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])
    return "\n".join(lines)


def plot_workers_comparison(
    values: dict[tuple[int, int, int], float],
    out_path: Path,
    *,
    ylabel: str,
    title: str,
) -> None:
    n = WORKERS_COMPARISON_N
    groups: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for nn, np, nt in values:
        if nn == n:
            groups[np * nt].append((np, nt))

    all_nts = sorted({nt for p in groups for _, nt in groups[p]})
    cmap = plt.get_cmap("tab10")
    colors = {nt: cmap(i % 10) for i, nt in enumerate(all_nts)}

    fig, ax = plt.subplots(figsize=(8, 5))
    x_positions: list[float] = []
    x_labels: list[str] = []
    bar_values: list[float] = []
    bar_colors: list = []
    group_centers: list[tuple[float, int]] = []

    x = 0.0
    for k in sorted(groups):
        configs = sorted(groups[k], key=lambda p: (p[1], p[0]))
        start = x
        for np, nt in configs:
            x_positions.append(x)
            x_labels.append(f"{np}×{nt}")
            bar_values.append(values[(n, np, nt)])
            bar_colors.append(colors[nt])
            x += 1.0
        group_centers.append(((start + x - 1.0) / 2.0, k))
        x += 0.8

    ax.bar(x_positions, bar_values, color=bar_colors, width=0.82, edgecolor="black", linewidth=0.3)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Конфигурация $np \\times nt$")
    ax.set_title(title)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(bar_values) * 1.12)

    for center, k in group_centers:
        ax.text(
            center,
            -0.20,
            f"$K={k}$",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=9,
        )

    handles = [
        Patch(facecolor=colors[nt], edgecolor="black", linewidth=0.3, label=f"$nt={nt}$")
        for nt in all_nts
    ]
    ax.legend(
        handles=handles,
        title="Число нитей, $nt$",
        ncol=3,
        fontsize=7,
        title_fontsize=8,
        loc="upper left",
        frameon=True,
    )

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.30)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

def plot_speedup_vs_workers(
    speedup: dict[tuple[int, int, int], float],
    out_path: Path,
) -> None:
    by_n_k: dict[int, dict[int, float]] = {
        n: defaultdict(float) for n in N_VALUES
    }
    for (n, np, nt), s in speedup.items():
        k = np * nt
        by_n_k[n][k] = max(by_n_k[n][k], s)

    k_values = sorted({k for per_n in by_n_k.values() for k in per_n})

    fig, ax = plt.subplots(figsize=(6, 4.5))
    markers = {128: "o", 256: "s", 512: "^"}
    colors = {128: "tab:blue", 256: "tab:orange", 512: "tab:green"}

    for n in N_VALUES:
        ks = sorted(by_n_k[n])
        ss = [by_n_k[n][k] for k in ks]
        ax.plot(
            ks,
            ss,
            marker=markers[n],
            color=colors[n],
            linewidth=1.8,
            label=f"$N={n}$",
        )

    ax.plot(
        k_values,
        k_values,
        linestyle="--",
        color="black",
        linewidth=1.5,
        label="Идеальное ускорение ($S=K$)",
    )

    ax.set_xscale("log", base=2)
    ax.set_xticks(k_values)
    ax.set_xticklabels([str(k) for k in k_values])
    ax.minorticks_off()
    ax.set_xlabel("Общее число работников $K = np \\cdot nt$")
    ax.set_ylabel("Максимальное ускорение $S$")
    ax.set_title(
        "Максимальное ускорение"
    )
    ax.set_ylim(bottom=0, top=max(k_values) * 1.08)
    ax.grid(True, which="major", linestyle=":", alpha=0.5)
    ax.legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_efficiency_vs_workers(
    efficiency: dict[tuple[int, int, int], float],
    out_path: Path,
) -> None:
    by_n_k: dict[int, dict[int, float]] = {
        n: defaultdict(float) for n in N_VALUES
    }
    for (n, np, nt), e in efficiency.items():
        k = np * nt
        by_n_k[n][k] = max(by_n_k[n][k], e)

    k_values = sorted({k for per_n in by_n_k.values() for k in per_n})

    fig, ax = plt.subplots(figsize=(6, 4.5))
    markers = {128: "o", 256: "s", 512: "^"}
    colors = {128: "tab:blue", 256: "tab:orange", 512: "tab:green"}

    for n in N_VALUES:
        ks = sorted(by_n_k[n])
        es = [by_n_k[n][k] for k in ks]
        ax.plot(
            ks,
            es,
            marker=markers[n],
            color=colors[n],
            linewidth=1.8,
            label=f"$N={n}$",
        )

    ax.axhline(
        1.0,
        linestyle="--",
        color="black",
        linewidth=1.5,
        label="Идеальная эффективность ($E=1$)",
    )

    ax.set_xscale("log", base=2)
    ax.set_xticks(k_values)
    ax.set_xticklabels([str(k) for k in k_values])
    ax.minorticks_off()
    ax.set_xlabel("Общее число работников $K = np \\cdot nt$")
    ax.set_ylabel("Максимальная эффективность $E$")
    ax.set_title(
        "Максимальная эффективность"
    )
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, which="major", linestyle=":", alpha=0.5)
    ax.legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def figure_tex(
    workers_png: Path,
    speedup_png: Path,
    efficiency_png: Path,
) -> str:
    return "\n".join([
        r"\begin{figure}[!ht]",
        r"\centering",
        rf"\includegraphics[width=0.48\linewidth]{{{speedup_png.name}}}\hfill",
        rf"\includegraphics[width=0.48\linewidth]{{{efficiency_png.name}}}",
        r"\caption{Гибридная MPI/OpenMP-версия: зависимость максимального ускорения и максимальной эффективности от общего числа работников.}"
        r"\label{fig:hybrid_speedup_efficiency}",
        r"\end{figure}",
        "",
        r"\begin{figure}[!ht]",
        r"\centering",
        rf"\includegraphics[width=\linewidth]{{{workers_png.name}}}",
        r"\caption{Сравнение ускорений конфигураций гибридной MPI/OpenMP-версии "
        r"при фиксированном общем числе работников $K=np\cdot nt$ для сетки $N=512$.}",
        r"\label{fig:hybrid_workers}",
        r"\end{figure}",
        "",
    ])

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze hybrid MPI+OpenMP logs and generate LaTeX tables and plots."
    )
    parser.add_argument(
        "directory",
        nargs="?",
        type=Path,
        default=Path("logs"),
        help="directory containing solver logs (default: logs)",
    )
    parser.add_argument(
        "--tex-output",
        "-o",
        type=Path,
        default=Path("resources/tex/hybrid.tex"),
        help="output LaTeX file (default: resources/tex/hybrid.tex)",
    )
    parser.add_argument(
        "--plot-dir",
        type=Path,
        default=Path("resources/plots"),
        help="directory for PNG plots (default: resources/plots)",
    )
    args = parser.parse_args()

    hybrid_times, seq_times, errors, matched_hybrid, matched_seq = collect_data(
        args.directory
    )
    check_errors(errors)
    seq_mean, hybrid_mean, speedup, efficiency = aggregate(
        hybrid_times, seq_times
    )

    unique_configs = {(np, nt) for _, np, nt in hybrid_mean}
    print(f"Обработано файлов: гибридных {matched_hybrid}, последовательных {matched_seq}")
    print(f"Конфигураций (np×nt): {len(unique_configs)}")
    print()

    workers_png = args.plot_dir / f"hybrid_workers_N{WORKERS_COMPARISON_N}.png"
    speedup_png = args.plot_dir / "hybrid_speedup_vs_workers.png"
    efficiency_png = args.plot_dir / "hybrid_efficiency_vs_workers.png"

    plot_workers_comparison(
        speedup,
        workers_png,
        ylabel="Ускорение $S$",
        title=(
            "Сравнение конфигураций при фиксированном общем числе работников "
            f"($N={WORKERS_COMPARISON_N}$)"
        ),
    )
    plot_speedup_vs_workers(speedup, speedup_png)
    plot_efficiency_vs_workers(efficiency, efficiency_png)

    tables = [
        latex_workers_table(hybrid_mean, speedup, efficiency, n, seq_mean[n])
        for n in N_VALUES
    ]
    args.tex_output.parent.mkdir(parents=True, exist_ok=True)
    args.tex_output.write_text(
        "\n".join(tables)
        + "\n"
        + figure_tex(workers_png, speedup_png, efficiency_png)
    )

    print(f"Таблицы записаны в {args.tex_output}")
    print(
        "Графики записаны в "
        f"{workers_png}, {speedup_png} и {efficiency_png}"
    )


if __name__ == "__main__":
    main()
