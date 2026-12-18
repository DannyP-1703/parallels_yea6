#!/usr/bin/env python3
"""Build the L=1 comparison table and vertical speedup chart."""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze_cuda import collect_data as collect_cuda_data

N_VALUES = (128, 256, 512, 768, 960)
SEQUENTIAL_L1 = {
    128: 7.050,
    256: 52.893,
    512: 400.967,
    768: 1558.697,  # extrapolated
    960: 3476.331,  # extrapolated
}
ROW_LABELS = {
    "omp": "OpenMP (160 нитей)",
    "mpi": "MPI (20 процессов)",
    "hybrid": "Гибрид MPI/OpenMP (20×8)",
}
ROW_KEYS = ("omp", "mpi", "hybrid")


def parse_times(path: Path) -> dict[str, dict[int, float]]:
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    header = lines[0].split()
    ns = [int(item) for item in header]
    data: dict[str, dict[int, float]] = {}

    for line in lines[1:]:
        parts = line.split()
        key = parts[0]
        values = [float(item.replace(",", ".")) for item in parts[1:]]
        if len(values) != len(ns):
            raise SystemExit(
                f"{path}: row {key!r} has {len(values)} values, expected {len(ns)}"
            )
        data[key] = dict(zip(ns, values))
    return data


def cuda_l1_means(log_dir: Path) -> dict[int, dict[int, float]]:
    cuda_times, *_ = collect_cuda_data(log_dir)
    result: dict[int, dict[int, float]] = {1: {}, 2: {}}
    for gpus in (1, 2):
        for n in N_VALUES:
            values = cuda_times.get(("1", gpus, n))
            if values:
                result[gpus][n] = statistics.fmean(values)
    return result


def build_rows(comparison_dir: Path, log_dir: Path):
    times = parse_times(comparison_dir)
    cuda = cuda_l1_means(log_dir)

    rows = []
    for key in ROW_KEYS:
        rows.append((ROW_LABELS[key], times[key]))

    for gpus in (1, 2):
        label = "CUDA (1 карта)" if gpus == 1 else "CUDA (2 карты)"
        rows.append((label, cuda[gpus]))

    return rows


def fmt_time(value: float | None) -> str:
    return "---" if value is None else f"{value:.3f}"


def fmt_speedup(seq: float, value: float | None) -> str:
    if value is None:
        return "---"
    return f"{seq / value:.1f}"


def latex_table(rows) -> str:
    lines = [
        r"\begin{table}[!ht]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\renewcommand{\arraystretch}{0.9}",
        r"\caption{Сравнение реализаций для $L=1$ "
        r"(время, с; в скобках~--- ускорение $S$).}",
        r"\label{tab:comparison_L1}",
        r"\vspace{2mm}",
        r"\begin{tabular}{l r r r r r}",
        r"\hline",
        r"Реализация & $N=128$ & $N=256$ & $N=512$ & $N=768$ & $N=960$ \\",
        r"\hline",
    ]

    seq_cells = [
        fmt_time(SEQUENTIAL_L1.get(n))
        for n in N_VALUES
    ]
    lines.append("Последовательно & " + " & ".join(seq_cells) + r" \\")
    lines.append(r"\hline")

    for label, values in rows:
        cells = []
        for n in N_VALUES:
            value = values.get(n)
            seq = SEQUENTIAL_L1.get(n)
            if value is None or seq is None:
                cells.append("---")
            else:
                cells.append(f"{fmt_time(value)} ({fmt_speedup(seq, value)})")
        latex_label = label.replace("20×8", r"$20\times8$")
        lines.append(f"{latex_label} & " + " & ".join(cells) + r" \\")

    lines.extend([
        r"\hline",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])
    return "\n".join(lines)


def plot_comparison(rows, out_path: Path) -> None:
    colors = {
        "OpenMP (160 нитей)": "tab:blue",
        "MPI (20 процессов)": "tab:orange",
        "Гибрид MPI/OpenMP (20×8)": "tab:green",
        "CUDA (1 карта)": "tab:red",
        "CUDA (2 карты)": "tab:purple",
    }

    fig, ax = plt.subplots(figsize=(13, 6.5))
    x = list(range(len(N_VALUES)))
    count = len(rows)
    width = 0.78 / count

    for idx, (label, values) in enumerate(rows):
        offsets = [
            pos + (idx - (count - 1) / 2.0) * width
            for pos in x
        ]
        heights = []
        for n in N_VALUES:
            value = values.get(n)
            seq = SEQUENTIAL_L1.get(n)
            if value is None or seq is None:
                heights.append(0.0)
            else:
                heights.append(seq / value - 1.0)

        ax.bar(
            offsets,
            heights,
            bottom=1.0,
            width=width * 0.9,
            color=colors[label],
            edgecolor="black",
            linewidth=0.3,
            label=label,
        )

    ax.set_yscale("log")
    ax.set_ylim(1, 4000)
    ax.set_xticks(x)
    ax.set_xticklabels([f"$N={n}$" for n in N_VALUES])
    ax.set_xlabel("Размер сетки $N$")
    ax.set_ylabel("Ускорение $S$ (логарифмическая шкала)")
    ax.set_title("Сравнение ускорений параллельных реализаций ($L=1$)")
    ax.grid(axis="y", which="both", linestyle=":", alpha=0.5)
    ax.set_axisbelow(True)
    ax.legend(ncol=3, fontsize=9, loc="upper left", frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def figure_tex(png_name: str) -> str:
    return "\n".join([
        r"\begin{figure}[!ht]",
        r"\centering",
        rf"\includegraphics[width=\linewidth]{{{png_name}}}",
        r"\caption{Сравнение ускорений параллельных реализаций ($L=1$).}",
        r"\label{fig:comparison_L1}",
        r"\end{figure}",
        "",
    ])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build comparison table and chart for L=1."
    )
    parser.add_argument(
        "--times",
        type=Path,
        default=Path("t.txt"),
        help="file with comparison times (default: t.txt)",
    )
    parser.add_argument(
        "--logs",
        type=Path,
        default=Path("logs"),
        help="directory with solver logs (default: logs)",
    )
    parser.add_argument(
        "--tex-output",
        "-o",
        type=Path,
        default=Path("resources/tex/comparison.tex"),
        help="output LaTeX file (default: resources/tex/comparison.tex)",
    )
    parser.add_argument(
        "--plot-dir",
        type=Path,
        default=Path("resources/plots"),
        help="directory for PNG plot (default: resources/plots)",
    )
    args = parser.parse_args()

    rows = build_rows(args.times, args.logs)

    plot_path = args.plot_dir / "comparison_L1.png"
    plot_comparison(rows, plot_path)

    args.tex_output.parent.mkdir(parents=True, exist_ok=True)
    args.tex_output.write_text(
        latex_table(rows) + "\n" + figure_tex(plot_path.name)
    )

    print(f"Таблица и рисунок записаны в {args.tex_output}")
    print(f"График записан в {plot_path}")


if __name__ == "__main__":
    main()
