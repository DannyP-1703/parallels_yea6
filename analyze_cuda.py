#!/usr/bin/env python3
"""Analyze MPI+CUDA logs and emit LaTeX tables and PNG plots."""

from __future__ import annotations

import argparse
import re
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CUDA_RE = re.compile(
    r"^cuda_L(?P<L>1|pi)_gpus_(?P<gpus>\d+)\.(?P<job>.+)\.out$"
)
SEQ_RE = re.compile(r"^seq_L(?P<L>1|pi)\.(?P<job>.+)\.out$")
N_RE = re.compile(r"Grid intervals N\s*:\s*(?P<N>\d+)")
TIME_RE = re.compile(r"Execution time\s*:\s*(?P<time>[0-9.eE+-]+)\s*seconds")
ERROR_RE = re.compile(r"Maximum error\s*:\s*(?P<error>[0-9.eE+-]+)")

BREAKDOWN_METRICS = (
    "Setup (alloc/events)",
    "Initialization (u^0)",
    "Halo pack",
    "Device to host copies",
    "Interior compute",
    "Host to device copies",
    "Unpack + boundary",
    "MPI exchange (Waitall)",
    "Error check (compute)",
    "Error check (copy)",
    "GPU idle while waiting",
    "Finalization",
)

BREAKDOWN_LABELS = {
    "Setup (alloc/events)": r"Настройка (аллокация)",
    "Initialization (u^0)": r"Инициализация $u^0$",
    "Halo pack": r"Упаковка граней",
    "Device to host copies": r"Копирование GPU$\to$CPU",
    "Interior compute": r"Расчёт внутренних узлов",
    "Host to device copies": r"Копирование CPU$\to$GPU",
    "Unpack + boundary": r"Распаковка + границы",
    "MPI exchange (Waitall)": r"MPI-обмен (\texttt{Waitall})",
    "Error check (compute)": r"Ошибка: расчёт",
    "Error check (copy)": r"Ошибка: копирование",
    "GPU idle while waiting": r"Простой GPU (ожидание MPI)",
    "Finalization": r"Завершение работы",
}

# Non-overlapping wall-clock stages used for the stacked bar plot.
# MPI Waitall overlaps with interior computation, so only the exposed GPU idle
# time is included in "Обмены"; the full Waitall time is shown in the table.
STAGE_COMPONENTS = (
    (
        "Инициализация",
        ("Setup (alloc/events)", "Initialization (u^0)"),
    ),
    (
        "Расчёт сетки",
        ("Interior compute", "Unpack + boundary", "Error check (compute)"),
    ),
    (
        "Копирование данных",
        (
            "Device to host copies",
            "Host to device copies",
            "Error check (copy)",
        ),
    ),
    (
        "Обмены",
        ("Halo pack", "GPU idle while waiting"),
    ),
    (
        "Завершение работы",
        ("Finalization",),
    ),
)

STAGE_COLORS = (
    "tab:blue",
    "tab:orange",
    "tab:green",
    "tab:red",
    "tab:purple",
)

# Sequential times for the larger grids that were not measured directly.
SEQUENTIAL_ESTIMATES = {
    ("1", 768): 1558.697,
    ("1", 960): 3476.331,
    ("pi", 768): 1564.644,
    ("pi", 960): 3489.595,
}

BREAKDOWN_LINE_RE = re.compile(
    r"^\s*(?P<name>[^\n:]+?)\s*:\s*(?P<value>[0-9.eE+-]+)\s*s\s*$",
    re.M,
)


def parse_log(
    path: Path, require_breakdown: bool = False
) -> dict[int, tuple[float, str, dict[str, float] | None]]:
    """Parse all solver runs in a log file keyed by grid size N."""
    text = path.read_text(errors="replace")
    chunks = text.split("Starting calculations.")[1:]
    records: dict[int, tuple[float, str, dict[str, float] | None]] = {}

    for chunk in chunks:
        n_match = N_RE.search(chunk)
        if not n_match:
            raise ValueError(f"{path}: run without 'Grid intervals N'")
        time_match = TIME_RE.search(chunk)
        error_match = ERROR_RE.search(chunk)
        if not time_match or not error_match:
            raise ValueError(f"{path}: run without execution time or maximum error")

        n = int(n_match.group("N"))
        if n in records:
            raise ValueError(f"{path}: duplicate record for N={n}")

        breakdown: dict[str, float] | None = None
        if require_breakdown:
            section = re.search(
                r"Timing breakdown \(rank 0\):(?P<body>.*?)(?:\nNote:|\Z)",
                chunk,
                re.S,
            )
            if not section:
                raise ValueError(f"{path}: N={n}: missing timing breakdown")
            values = {
                match.group("name").strip(): float(match.group("value"))
                for match in BREAKDOWN_LINE_RE.finditer(section.group("body"))
            }
            missing = [key for key in BREAKDOWN_METRICS if key not in values]
            if missing:
                raise ValueError(
                    f"{path}: N={n}: missing timing fields: {missing}"
                )
            breakdown = {key: values[key] for key in BREAKDOWN_METRICS}

        records[n] = (
            float(time_match.group("time")),
            error_match.group("error"),
            breakdown,
        )

    if not records:
        raise ValueError(f"{path}: no solver runs found")
    return records


def collect_data(directory: Path):
    cuda_times: dict[tuple[str, int, int], list[float]] = defaultdict(list)
    cuda_breakdown: dict[tuple[str, int, int], dict[str, list[float]]] = (
        defaultdict(lambda: defaultdict(list))
    )
    seq_times: dict[tuple[str, int], list[float]] = defaultdict(list)
    errors: dict[tuple[str, int], set[str]] = defaultdict(set)

    matched_cuda = 0
    matched_seq = 0

    for path in sorted(directory.glob("*.out")):
        cuda_match = CUDA_RE.match(path.name)
        seq_match = SEQ_RE.match(path.name)

        if cuda_match:
            matched_cuda += 1
            L = cuda_match.group("L")
            gpus = int(cuda_match.group("gpus"))
            try:
                records = parse_log(path, require_breakdown=True)
            except (OSError, ValueError) as exc:
                raise SystemExit(str(exc)) from exc
            for n, (time_s, error, breakdown) in records.items():
                cuda_times[(L, gpus, n)].append(time_s)
                errors[(L, n)].add(error)
                assert breakdown is not None
                for metric, value in breakdown.items():
                    cuda_breakdown[(L, gpus, n)][metric].append(value)

        elif seq_match:
            matched_seq += 1
            L = seq_match.group("L")
            try:
                records = parse_log(path)
            except (OSError, ValueError) as exc:
                raise SystemExit(str(exc)) from exc
            for n, (time_s, error, _) in records.items():
                seq_times[(L, n)].append(time_s)
                errors[(L, n)].add(error)

    if matched_cuda == 0:
        raise SystemExit(f"No cuda_L*_gpus_*.out logs found in {directory}")
    if matched_seq == 0:
        raise SystemExit(f"No seq_L*.out logs found in {directory}")

    return (
        cuda_times,
        cuda_breakdown,
        seq_times,
        errors,
        matched_cuda,
        matched_seq,
    )


def check_errors(errors: dict[tuple[str, int], set[str]]) -> None:
    problems: list[str] = []
    for (L, n), values in sorted(errors.items()):
        if len(values) != 1:
            problems.append(
                f"L={L}, N={n}: max_error differs between runs/configurations: "
                f"{sorted(values)}"
            )
    if problems:
        raise SystemExit(
            "Maximum error is not deterministic:\n  " + "\n  ".join(problems)
        )

    print("Проверка максимальной ошибки (одинакова для всех конфигураций и запусков):")
    for L in ("1", "pi"):
        entries = sorted(
            (n, next(iter(values)))
            for (ll, n), values in errors.items()
            if ll == L and values
        )
        if not entries:
            continue
        label = "1" if L == "1" else "π"
        print(f"  L={label}:")
        for n, error in entries:
            print(f"    N={n}: {error}")
    print()


def fmt_time(value: float | None) -> str:
    if value is None:
        return "---"
    return f"{value:.4f}"


def fmt_seq_time(value: float | None) -> str:
    if value is None:
        return "---"
    return f"{value:.3f}"


def fmt_speedup(value: float | None) -> str:
    if value is None:
        return "---"
    return f"{value:.3f}"


def fmt_error(value: str | None) -> str:
    if value is None or value == "---":
        return "---"
    return f"{float(value):.3e}"


def latex_L(L: str) -> str:
    return "1" if L == "1" else r"\pi"


def latex_summary_table(
    L: str,
    cuda_times: dict[tuple[str, int, int], list[float]],
    seq_times: dict[tuple[str, int], list[float]],
    errors: dict[tuple[str, int], set[str]],
) -> str:
    ns = sorted({n for ll, _, n in cuda_times if ll == L})
    gpus_values = sorted({g for ll, g, _ in cuda_times if ll == L})

    seq_mean = {
        n: statistics.fmean(seq_times[(L, n)])
        for n in ns
        if (L, n) in seq_times
    }
    seq_estimated: set[int] = set()
    for n in ns:
        if n not in seq_mean and (L, n) in SEQUENTIAL_ESTIMATES:
            seq_mean[n] = SEQUENTIAL_ESTIMATES[(L, n)]
            seq_estimated.add(n)

    cuda_mean = {
        (n, g): statistics.fmean(
            cuda_times[(L, g, n)]
        )
        for n in ns
        for g in gpus_values
        if (L, g, n) in cuda_times
    }

    lines = [
        r"\begin{table}[!ht]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{0.9}",
        rf"\caption{{Результаты MPI/CUDA-версии ($L={latex_L(L)}$).}}",
        rf"\label{{tab:cuda_summary_L{L}}}",
        r"\vspace{2mm}",
        r"\begin{tabular}{r l r r c}",
        r"\hline",
        r"$N$ & Конфигурация & Время, с & Ускорение $S$ & Ошибка $\delta$ \\",
        r"\hline",
    ]

    for n in ns:
        seq_t = seq_mean.get(n)
        err = fmt_error(next(iter(errors.get((L, n), {"---"}))))
        seq_err = "---" if n in seq_estimated else err
        seq_s = "1.000" if seq_t is not None else "---"
        seq_time_cell = fmt_seq_time(seq_t)
        if n in seq_estimated:
            seq_time_cell = rf"\textit{{{seq_time_cell}}}"
        lines.append(
            f"{n} & Последовательно & {seq_time_cell} & {seq_s} & {seq_err} \\\\"
        )
        for g in gpus_values:
            avg_t = cuda_mean.get((n, g))
            speedup = (
                seq_t / avg_t
                if seq_t is not None and avg_t is not None and avg_t > 0
                else None
            )
            err_cell = err if avg_t is not None else "---"
            config = "1 карта" if g == 1 else f"{g} карты"
            lines.append(
                f" & {config} & {fmt_time(avg_t)} & "
                f"{fmt_speedup(speedup)} & {err_cell} \\\\"
            )
        lines.append(r"\hline")

    lines.extend([
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])
    return "\n".join(lines)


def latex_breakdown_table(
    L: str,
    cuda_times: dict[tuple[str, int, int], list[float]],
    cuda_breakdown: dict[tuple[str, int, int], dict[str, list[float]]],
) -> str:
    ns = sorted({n for ll, _, n in cuda_times if ll == L})
    columns = [
        (n, g)
        for n in ns
        for g in sorted(
            {gg for ll, gg, nn in cuda_times if ll == L and nn == n}
        )
    ]

    lines = [
        r"\begin{table}[!ht]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2pt}",
        r"\renewcommand{\arraystretch}{0.9}",
        rf"\caption{{Время выполнения по этапам ($L={latex_L(L)}$, мс).}}",
        rf"\label{{tab:cuda_breakdown_L{L}}}",
        r"\vspace{2mm}",
        rf"\begin{{tabular}}{{l {'r ' * len(columns)}}}",
        r"\hline",
    ]

    header_top = [""]
    header_bottom = ["Этап"]
    i = 0
    while i < len(columns):
        n = columns[i][0]
        j = i
        while j < len(columns) and columns[j][0] == n:
            j += 1
        count = j - i
        header_top.append(
            rf"\multicolumn{{{count}}}{{c}}{{$N={n}$}}"
        )
        for _, g in columns[i:j]:
            header_bottom.append(str(g))
        i = j

    lines.append(" & ".join(header_top) + r" \\")
    clines = []
    col = 2
    i = 0
    while i < len(columns):
        n = columns[i][0]
        j = i
        while j < len(columns) and columns[j][0] == n:
            j += 1
        count = j - i
        clines.append(rf"\cline{{{col}-{col + count - 1}}}")
        col += count
        i = j
    lines.extend(clines)
    lines.append(" & ".join(header_bottom) + r" \\")
    lines.append(r"\hline")

    for stage, metrics in STAGE_COMPONENTS:
        row = [stage]
        for n, g in columns:
            breakdown = cuda_breakdown[(L, g, n)]
            stage_time = sum(
                statistics.fmean(breakdown[metric])
                for metric in metrics
            )
            # Convert seconds to milliseconds for readability.
            row.append(f"{stage_time * 1e3:.3f}")
        lines.append(" & ".join(row) + r" \\")

    lines.append(r"\hline")
    total_row = [r"Время выполнения"]
    for n, g in columns:
        avg_time = statistics.fmean(cuda_times[(L, g, n)]) * 1e3
        total_row.append(f"{avg_time:.3f}")
    lines.append(" & ".join(total_row) + r" \\")

    lines.extend([
        r"\hline",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])
    return "\n".join(lines)


def aggregate_stages(
    breakdown: dict[str, list[float]],
) -> dict[str, float]:
    return {
        stage: sum(
            statistics.fmean(breakdown[metric])
            for metric in metrics
        )
        for stage, metrics in STAGE_COMPONENTS
    }


def plot_breakdown(
    L: str,
    cuda_times: dict[tuple[str, int, int], list[float]],
    cuda_breakdown: dict[tuple[str, int, int], dict[str, list[float]]],
    out_path: Path,
) -> None:
    ns = sorted({n for ll, _, n in cuda_times if ll == L})
    configs = [
        (n, g)
        for n in ns
        for g in sorted(
            {gg for ll, gg, nn in cuda_times if ll == L and nn == n}
        )
    ]
    stage_names = [name for name, _ in STAGE_COMPONENTS]
    stage_values = {
        cfg: aggregate_stages(cuda_breakdown[(L, cfg[1], cfg[0])])
        for cfg in configs
    }

    abs_configs = [
        (n, g)
        for n in (512, 768)
        for g in (1, 2)
        if (L, g, n) in cuda_times
    ]

    fig, (ax_abs, ax_rel) = plt.subplots(
        1, 2, figsize=(14, 6.2), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    y_abs = list(range(len(abs_configs)))
    lefts_abs = [0.0] * len(abs_configs)
    for stage, color in zip(stage_names, STAGE_COLORS):
        abs_values = [
            stage_values[cfg][stage] * 1e3 for cfg in abs_configs
        ]
        ax_abs.barh(
            y_abs,
            abs_values,
            left=lefts_abs,
            color=color,
            edgecolor="black",
            linewidth=0.3,
            label=stage,
            height=0.62,
        )
        lefts_abs = [b + v for b, v in zip(lefts_abs, abs_values)]

    abs_labels = [
        f"{n}, {g} карта" if g == 1 else f"{n}, {g} карты"
        for n, g in abs_configs
    ]
    ax_abs.set_title("Абсолютное время по этапам ($N=512, 768$)")
    ax_abs.set_xlabel("Время, мс")
    ax_abs.set_yticks(y_abs)
    ax_abs.set_yticklabels(abs_labels, fontsize=8)
    ax_abs.invert_yaxis()
    ax_abs.grid(axis="x", linestyle=":", alpha=0.5)
    ax_abs.set_axisbelow(True)

    x = list(range(len(configs)))
    bottoms_rel = [0.0] * len(configs)
    for stage, color in zip(stage_names, STAGE_COLORS):
        totals = [sum(stage_values[cfg].values()) for cfg in configs]
        rel_values = [
            stage_values[cfg][stage] / total * 100.0 if total > 0 else 0.0
            for cfg, total in zip(configs, totals)
        ]
        ax_rel.bar(
            x,
            rel_values,
            bottom=bottoms_rel,
            color=color,
            edgecolor="black",
            linewidth=0.3,
            label=stage,
            width=0.72,
        )
        bottoms_rel = [b + v for b, v in zip(bottoms_rel, rel_values)]

    x_labels = [f"{n}\n{g} карта" if g == 1 else f"{n}\n{g} карты"
                for n, g in configs]
    ax_rel.set_title("Относительный вклад этапов")
    ax_rel.set_ylabel("Доля времени, %")
    ax_rel.set_ylim(0, 100)
    ax_rel.set_xticks(x)
    ax_rel.set_xticklabels(x_labels, fontsize=8)
    ax_rel.grid(axis="y", linestyle=":", alpha=0.5)
    ax_rel.set_axisbelow(True)

    handles, labels = ax_rel.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        fontsize=9,
        frameon=True,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(
        f"Вклад этапов MPI/CUDA-версии ($L={latex_L(L)}$)", fontsize=13
    )
    fig.tight_layout(rect=(0, 0.09, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def figure_tex(L: str, png_name: str) -> str:
    return "\n".join([
        r"\begin{figure}[!ht]",
        r"\centering",
        rf"\includegraphics[width=\linewidth]{{{png_name}}}",
        rf"\caption{{Вклад этапов MPI/CUDA-версии ($L={latex_L(L)}$).}}",
        rf"\label{{fig:cuda_breakdown_L{L}}}",
        r"\end{figure}",
        "",
    ])


def plot_time_vs_n(
    L: str,
    cuda_times: dict[tuple[str, int, int], list[float]],
    out_path: Path,
) -> None:
    ns = sorted({n for ll, _, n in cuda_times if ll == L})
    gpus_values = sorted({g for ll, g, _ in cuda_times if ll == L})
    styles = {
        1: ("tab:blue", "o", "1 карта"),
        2: ("tab:orange", "s", "2 карты"),
    }

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for g in gpus_values:
        xs = []
        ys = []
        for n in ns:
            values = cuda_times.get((L, g, n))
            if values:
                xs.append(n)
                ys.append(statistics.fmean(values))
        color, marker, label = styles.get(g, ("tab:green", "^", f"{g} карт"))
        ax.plot(
            xs,
            ys,
            marker=marker,
            color=color,
            linewidth=1.8,
            markersize=6,
            label=label,
        )

    ax.set_yscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel("Размер сетки $N$")
    ax.set_ylabel("Время, с (логарифмическая шкала)")
    ax.set_title(
        f"Зависимость времени MPI/CUDA-версии от $N$ ($L={latex_L(L)}$)"
    )
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.set_axisbelow(True)
    ax.legend(fontsize=9, frameon=True)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def time_figure_tex(L: str, png_name: str) -> str:
    return "\n".join([
        r"\begin{figure}[!ht]",
        r"\centering",
        rf"\includegraphics[width=0.8\linewidth]{{{png_name}}}",
        rf"\caption{{Зависимость времени MPI/CUDA-версии от размера сетки $N$ ($L={latex_L(L)}$).}}",
        rf"\label{{fig:cuda_time_L{L}}}",
        r"\end{figure}",
        "",
    ])


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze MPI+CUDA logs and generate LaTeX tables and plots."
        )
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
        default=Path("resources/tex/cuda.tex"),
        help="output LaTeX file (default: resources/tex/cuda.tex)",
    )
    parser.add_argument(
        "--plot-dir",
        type=Path,
        default=Path("resources/plots"),
        help="directory for PNG plots (default: resources/plots)",
    )
    parser.add_argument(
        "--breakdown-L",
        choices=("1", "pi"),
        default="1",
        help="domain length for the detailed breakdown table and plot "
             "(default: 1)",
    )
    args = parser.parse_args()

    (
        cuda_times,
        cuda_breakdown,
        seq_times,
        errors,
        matched_cuda,
        matched_seq,
    ) = collect_data(args.directory)

    check_errors(errors)

    print(f"Обработано файлов: CUDA {matched_cuda}, последовательных {matched_seq}")
    for L in ("1", "pi"):
        ns = sorted({n for ll, _, n in cuda_times if ll == L})
        gpus = sorted({g for ll, g, _ in cuda_times if ll == L})
        print(f"  L={L}: N={ns}, карт={gpus}")
    print()

    tables = [
        latex_summary_table("1", cuda_times, seq_times, errors),
        latex_summary_table("pi", cuda_times, seq_times, errors),
        latex_breakdown_table(args.breakdown_L, cuda_times, cuda_breakdown),
    ]

    L_suffix = args.breakdown_L
    plot_path = args.plot_dir / f"cuda_breakdown_L{L_suffix}.png"
    plot_breakdown(
        args.breakdown_L, cuda_times, cuda_breakdown, plot_path
    )
    time_plot_path = args.plot_dir / f"cuda_time_L{L_suffix}.png"
    plot_time_vs_n(args.breakdown_L, cuda_times, time_plot_path)

    args.tex_output.parent.mkdir(parents=True, exist_ok=True)
    args.tex_output.write_text(
        "\n".join(tables)
        + "\n"
        + time_figure_tex(args.breakdown_L, time_plot_path.name)
        + "\n"
        + figure_tex(args.breakdown_L, plot_path.name)
    )

    print("Соответствие этапов на графике строкам лога:")
    for stage, metrics in STAGE_COMPONENTS:
        print(f"  {stage}: {', '.join(metrics)}")
    print()
    print(f"Таблицы записаны в {args.tex_output}")
    print(f"График записан в {plot_path}")
    print(f"График времени записан в {time_plot_path}")


if __name__ == "__main__":
    main()
