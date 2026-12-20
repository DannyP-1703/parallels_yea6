#!/usr/bin/env python3
"""Analyze MPI logs relative to sequential Starling runs and generate LaTeX + plots."""

from __future__ import annotations

import argparse
import re
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MPI_RE = re.compile(
    r"^mpi_L(?P<L>1|pi)_procs_(?P<procs>\d+)\.(?P<job>.+)\.out$"
)
SEQ_RE = re.compile(r"^seq_starl_L(?P<L>1|pi)\.(?P<job>.+)\.out$")
RECORD_RE = re.compile(
    r"Grid intervals N\s*:\s*(?P<N>\d+)"
    r".*?Execution time\s*:\s*(?P<time>[0-9.eE+-]+)\s*seconds"
    r".*?Maximum error\s*:\s*(?P<error>[0-9.eE+-]+)",
    re.S,
)
N_VALUES = (128, 256, 512)


def parse_log(path: Path) -> dict[int, tuple[float, str]]:
    text = path.read_text(errors="replace")
    records: dict[int, tuple[float, str]] = {}
    for match in RECORD_RE.finditer(text):
        n = int(match.group("N"))
        if n in records:
            raise ValueError(f"{path}: duplicate record for N={n}")
        records[n] = (float(match.group("time")), match.group("error"))

    if set(records) != set(N_VALUES):
        raise ValueError(
            f"{path}: expected records for N={list(N_VALUES)}, "
            f"found N={sorted(records)}"
        )
    return records


def collect_data(directory: Path):
    mpi_times: dict[tuple[str, int, int], list[float]] = defaultdict(list)
    seq_times: dict[tuple[str, int], list[float]] = defaultdict(list)
    errors: dict[tuple[str, int], set[str]] = defaultdict(set)

    matched_mpi = 0
    matched_seq = 0

    for path in sorted(directory.glob("*.out")):
        mpi_match = MPI_RE.match(path.name)
        seq_match = SEQ_RE.match(path.name)

        if mpi_match:
            matched_mpi += 1
            L = mpi_match.group("L")
            procs = int(mpi_match.group("procs"))
            try:
                records = parse_log(path)
            except (OSError, ValueError) as exc:
                raise SystemExit(str(exc)) from exc
            for n, (time_s, error) in records.items():
                mpi_times[(L, procs, n)].append(time_s)
                errors[(L, n)].add(error)

        elif seq_match:
            matched_seq += 1
            L = seq_match.group("L")
            try:
                records = parse_log(path)
            except (OSError, ValueError) as exc:
                raise SystemExit(str(exc)) from exc
            for n, (time_s, error) in records.items():
                seq_times[(L, n)].append(time_s)
                errors[(L, n)].add(error)

    if matched_mpi == 0:
        raise SystemExit(f"No mpi_L*_procs_*.out logs found in {directory}")
    if matched_seq == 0:
        raise SystemExit(f"No seq_starl_L*.out logs found in {directory}")

    return mpi_times, seq_times, errors, matched_mpi, matched_seq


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
        label = "1" if L == "1" else "π"
        print(f"  L={label}:")
        for n in N_VALUES:
            values = errors.get((L, n), set())
            if values:
                print(f"    N={n}: {next(iter(values))}")
    print()


def fmt_error(value: str) -> str:
    return f"{float(value):.3e}"


def latex_L(L: str) -> str:
    return "1" if L == "1" else r"\pi"


def latex_table(
    L: str,
    n: int,
    seq_time: float,
    mpi_mean: dict[tuple[str, int, int], float],
    error: str,
) -> str:
    procs_values = sorted(
        procs
        for l, procs, nn in mpi_mean
        if l == L and nn == n
    )
    lines = [
        r"\begin{table}[!ht]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{0.9}",
        rf"\caption{{Результаты MPI-версии ($N={n}$, $L={latex_L(L)}$).}}",
        rf"\label{{tab:mpi_L{L}_N{n}}}",
        r"\vspace{2mm}",
        r"\begin{tabular}{r r r r r}",
        r"\hline",
        r"Число процессов & Время, с & Ускорение $S$ & Эффективность $E$ & Ошибка $\delta$ \\",
        r"\hline",
        rf"Последовательно & {seq_time:.3f} & 1.000 & --- & {fmt_error(error)} \\",
    ]

    for procs in procs_values:
        avg_time = mpi_mean[(L, procs, n)]
        speedup = seq_time / avg_time if avg_time > 0 else float("inf")
        efficiency = speedup / procs
        lines.append(
            f"{procs} & {avg_time:.3f} & {speedup:.3f} & "
            f"{efficiency:.3f} & {fmt_error(error)} \\\\"
        )

    lines.extend([
        r"\hline",
        r"\end{tabular}",
        r"\end{table}",
        r"\vspace{3mm}",
        "",
    ])
    return "\n".join(lines)


def plot_speedup(
    L: str,
    seq_mean: dict[int, float],
    mpi_mean: dict[tuple[str, int, int], float],
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.5))
    all_procs: set[int] = set()

    for n in N_VALUES:
        procs_values = sorted(
            procs
            for l, procs, nn in mpi_mean
            if l == L and nn == n
        )
        if not procs_values:
            continue
        speedups = [
            seq_mean[n] / mpi_mean[(L, procs, n)]
            for procs in procs_values
        ]
        ax.plot(
            procs_values,
            speedups,
            marker="o",
            linewidth=1.8,
            label=f"N={n}",
        )
        all_procs.update(procs_values)

    if all_procs:
        ideal_procs = sorted(all_procs)
        ax.plot(
            ideal_procs,
            ideal_procs,
            linestyle="--",
            color="black",
            linewidth=1.5,
            label="Идеальное ускорение ($S=K$)",
        )
        ax.set_xscale("log", base=2)
        ax.set_xticks(ideal_procs)
        ax.set_xticklabels([str(k) for k in ideal_procs])
        ax.minorticks_off()
        ax.set_xlim(left=min(ideal_procs) * 0.9, right=max(ideal_procs) * 1.1)

    ax.set_xlabel("Количество процессов (логарифмическая шкала)")
    ax.set_ylabel("Ускорение")
    ax.set_title(rf"Ускорение MPI-версии ($L={latex_L(L)}$)")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_efficiency(
    L: str,
    seq_mean: dict[int, float],
    mpi_mean: dict[tuple[str, int, int], float],
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.5))
    all_procs: set[int] = set()

    for n in N_VALUES:
        procs_values = sorted(
            procs
            for l, procs, nn in mpi_mean
            if l == L and nn == n
        )
        if not procs_values:
            continue
        efficiencies = [
            seq_mean[n] / mpi_mean[(L, procs, n)] / procs
            for procs in procs_values
        ]
        ax.plot(
            procs_values,
            efficiencies,
            marker="o",
            linewidth=1.8,
            label=f"N={n}",
        )
        all_procs.update(procs_values)

    if all_procs:
        ideal_procs = sorted(all_procs)
        ax.axhline(
            1.0,
            linestyle="--",
            color="black",
            linewidth=1.5,
            label="Идеальная эффективность ($E=1$)",
        )
        ax.set_xscale("log", base=2)
        ax.set_xticks(ideal_procs)
        ax.set_xticklabels([str(k) for k in ideal_procs])
        ax.minorticks_off()
        ax.set_xlim(left=min(ideal_procs) * 0.9, right=max(ideal_procs) * 1.1)

    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Количество процессов (логарифмическая шкала)")
    ax.set_ylabel("Эффективность")
    ax.set_title(rf"Эффективность MPI-версии ($L={latex_L(L)}$)")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze MPI logs relative to sequential Starling runs."
    )
    parser.add_argument(
        "directory",
        nargs="?",
        type=Path,
        default=Path("logs"),
        help="directory containing solver logs (default: logs)",
    )
    parser.add_argument(
        "--tex-dir",
        type=Path,
        default=Path("resources/tex"),
        help="directory for generated LaTeX table files (default: resources/tex)",
    )
    parser.add_argument(
        "--plot-dir",
        type=Path,
        default=Path("resources/plots"),
        help="directory for generated PNG plots (default: resources/plots)",
    )
    args = parser.parse_args()

    mpi_times, seq_times, errors, matched_mpi, matched_seq = collect_data(
        args.directory
    )
    check_errors(errors)

    seq_mean = {
        (L, n): statistics.fmean(seq_times[(L, n)])
        for L in ("1", "pi")
        for n in N_VALUES
        if (L, n) in seq_times
    }
    mpi_mean = {
        key: statistics.fmean(times)
        for key, times in mpi_times.items()
    }

    print(f"Обработано файлов: MPI {matched_mpi}, последовательных {matched_seq}")
    print("Среднее время последовательной версии на Starling:")
    for (L, n), value in sorted(seq_mean.items()):
        print(f"  L={L}, N={n}: {value:.6f} с")
    print()

    args.tex_dir.mkdir(parents=True, exist_ok=True)
    args.plot_dir.mkdir(parents=True, exist_ok=True)

    for L in ("1", "pi"):
        tables = []
        seq_by_n = {}
        for n in N_VALUES:
            if (L, n) not in seq_mean:
                continue
            error = next(iter(errors.get((L, n), {"---"})))
            tables.append(
                latex_table(L, n, seq_mean[(L, n)], mpi_mean, error)
            )
            seq_by_n[n] = seq_mean[(L, n)]

        tex_path = args.tex_dir / f"mpi_L{L}.tex"
        tex_path.write_text("\n".join(tables))
        print(f"Таблицы записаны в {tex_path}")

        plot_path = args.plot_dir / f"speedup_mpi_L{L}.png"
        plot_speedup(L, seq_by_n, mpi_mean, plot_path)
        print(f"График записан в {plot_path}")

        efficiency_path = args.plot_dir / f"efficiency_mpi_L{L}.png"
        plot_efficiency(L, seq_by_n, mpi_mean, efficiency_path)
        print(f"График эффективности записан в {efficiency_path}")


if __name__ == "__main__":
    main()
