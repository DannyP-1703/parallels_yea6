#!/usr/bin/env python3
"""Aggregate wave-solver LSF logs and print LaTeX tables by grid size."""

from __future__ import annotations

import argparse
import re
import statistics
from collections import defaultdict
from pathlib import Path

TIME_RE = re.compile(r"Execution time\s*:\s*([0-9.eE+-]+)\s*seconds")
ERROR_RE = re.compile(r"Maximum error\s*:\s*([0-9.eE+-]+)")



def parse_log(path: Path) -> list[tuple[float, float]]:
    """Return (execution_time, maximum_error) records in log order."""
    text = path.read_text(errors="replace")
    times = [float(x) for x in TIME_RE.findall(text)]
    errors = [float(x) for x in ERROR_RE.findall(text)]

    if len(times) != 3 or len(errors) != 3:
        raise ValueError(
            f"{path}: expected exactly 3 time and 3 error lines, "
            f"found {len(times)} time and {len(errors)} error lines"
        )

    return list(zip(times, errors))


def latex_escape(text: str) -> str:
    return text.replace("_", r"\_")


def fmt_time(value: float) -> str:
    return f"{value:.3f}"


def fmt_error(value: float) -> str:
    return f"{value:.3e}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Average sequential/OpenMP solver logs and print LaTeX tables."
    )
    parser.add_argument(
        "directory", nargs="?", default=".",
        help="directory containing log files (default: current directory)",
    )
    parser.add_argument(
        "--output", "-o", type=Path,
        help="write the LaTeX tables to this file instead of stdout",
    )
    parser.add_argument(
        "--L",
        default="1",
        help="filename suffix after L (e.g. 1 for L1, pi for Lpi; default: 1)",
    )
    parser.add_argument(
        "--plot-dir",
        type=Path,
        help="directory for PNG plots (default: input directory)",
    )
    args = parser.parse_args()
    directory = Path(args.directory)
    L_value = args.L
    plot_dir = args.plot_dir if args.plot_dir is not None else Path(args.directory)


    seq_re = re.compile(
        rf"^seq_L{re.escape(L_value)}\.(?P<job>.+)\.out$"
    )
    omp_re = re.compile(
        rf"^openmp_L{re.escape(L_value)}_threads_(?P<threads>\d+)\."
        rf"(?P<job>.+)\.out$"
    )
    # Results: config -> N -> list[(time, error)].
    # config is None for sequential, otherwise the OpenMP thread count.
    results: dict[int, dict[int | None, list[tuple[float, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    problems: list[str] = []
    matched = 0

    for path in sorted(directory.glob("*.out")):
        seq_match = seq_re.match(path.name)
        omp_match = omp_re.match(path.name)

        if seq_match:
            config: int | None = None
        elif omp_match:
            config = int(omp_match.group("threads"))
        else:
            continue

        matched += 1
        try:
            records = parse_log(path)
        except (OSError, ValueError) as exc:
            problems.append(str(exc))
            continue

        # The three records are assumed to correspond, in order, to N=128,256,512.
        for n, record in zip((128, 256, 512), records):
            results[n][config].append(record)

    if matched == 0:
        parser.error(
            f"no matching seq_L{L_value}.*.out or "
            f"openmp_L{L_value}_threads_*.out files in {directory}"
        )
    if problems:
        raise SystemExit("Could not process some logs:\n  " + "\n  ".join(problems))

    # Check deterministic errors across all repetitions/configurations.
    error_warnings = []
    for n, configs in results.items():
        all_errors = [err for rows in configs.values() for _, err in rows]
        if all_errors and not all(
            err == all_errors[0] for err in all_errors[1:]
        ):
            error_warnings.append(
                f"N={n}: errors differ across runs/configurations "
                f"(min={min(all_errors):.9e}, max={max(all_errors):.9e})"
            )

    latex_L = "1" if L_value == "1" else r"\pi"
    speedups_by_n: dict[int, list[tuple[int, float]]] = {}
    efficiencies_by_n: dict[int, list[tuple[int, float]]] = {}

    output: list[str] = []
    for n in (128, 256, 512):
        configs = results.get(n, {})
        seq_rows = configs.get(None, []) or results.get(n, {}).get(1, [])
        if not seq_rows:
            output.append(f"% N={n}: no sequential baseline; table omitted.")
            output.append("")
            continue

        seq_time = statistics.mean(t for t, _ in seq_rows)
        output.extend([
            r"\begin{table}[!ht]",
            r"\centering",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{4pt}",
            r"\renewcommand{\arraystretch}{0.9}",
            rf"\caption{{Результаты расчётов для сетки $N={n}$ ($L={latex_L}$).}}",
            r"\vspace{2mm}",
            r"\begin{tabular}{r r r r r}",
            r"\hline",
            r"Число нитей & Время, с & Ускорение $S$ & Эффективность $E$ & Ошибка $\delta$ \\",
            r"\hline",
            rf"Последовательно & {fmt_time(seq_time)} & 1.000 & --- & {fmt_error(statistics.mean(e for _, e in seq_rows))} \\",
        ])

        thread_counts = sorted(k for k in configs if k is not None)
        speedup_points: list[tuple[int, float]] = []
        efficiency_points: list[tuple[int, float]] = []
        for k in thread_counts:
            rows = configs[k]
            avg_time = statistics.mean(t for t, _ in rows)
            avg_error = statistics.mean(e for _, e in rows)
            speedup = seq_time / avg_time if avg_time else float("inf")
            efficiency = speedup / k
            speedup_points.append((k, speedup))
            efficiency_points.append((k, efficiency))
            output.append(
                f"{k} & {fmt_time(avg_time)} & {speedup:.3f} & "
                f"{efficiency:.3f} & {fmt_error(avg_error)} \\\\"
            )
        speedups_by_n[n] = speedup_points
        efficiencies_by_n[n] = efficiency_points

        output.extend([
            r"\hline",
            r"\end{tabular}",
            r"\end{table}",
            r"\vspace{3mm}",
            "",
        ])

    if error_warnings:
        output.append("% WARNING: maximum error was not deterministic:")
        output.extend(f"% {msg}" for msg in error_warnings)
        output.append("")

    rendered = "\n".join(output)
    if args.output:
        args.output.write_text(rendered + "\n")
    else:
        print(rendered)


    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir.mkdir(parents=True, exist_ok=True)

    metrics = {
        "speedup": {
            "values": speedups_by_n,
            "ylabel": "Ускорение",
            "title": rf"Ускорение OpenMP-версии ($L={latex_L}$)",
            "filename": f"speedup_omp_L{L_value}.png",
        },
        "efficiency": {
            "values": efficiencies_by_n,
            "ylabel": "Эффективность",
            "title": rf"Эффективность OpenMP-версии ($L={latex_L}$)",
            "filename": f"efficiency_omp_L{L_value}.png",
        },
    }

    for metric, cfg in metrics.items():
        fig, ax = plt.subplots(figsize=(6, 4.5))
        plotted = False
        max_threads = 0

        for n in (128, 256, 512):
            values = cfg["values"].get(n)
            if not values:
                continue
            thread_counts, metric_values = zip(*values)
            ax.plot(
                thread_counts,
                metric_values,
                marker="o",
                linewidth=1.8,
                label=f"N={n}",
            )
            max_threads = max(max_threads, max(thread_counts))
            plotted = True

        if not plotted:
            plt.close(fig)
            print(f"No {metric} graph was created for L={L_value}.")
            continue

        thread_ticks = sorted({
            k
            for per_n in cfg["values"].values()
            for k, _ in per_n
        })

        if metric == "speedup":
            ideal_threads = [k for k in (1, 4, 8, 12, 16, 20)]
            ax.plot(
                ideal_threads,
                ideal_threads,
                linestyle="--",
                color="black",
                linewidth=1.5,
                label="Идеальное ускорение ($S=K$)",
            )
        else:
            ax.axhline(
                1.0,
                linestyle="--",
                color="black",
                linewidth=1.5,
                label="Идеальная эффективность ($E=1$)",
            )
            ax.set_ylim(0.0, 1.05)

        ax.set_xscale("log", base=2)
        ax.set_xticks(thread_ticks)
        ax.set_xticklabels([str(k) for k in thread_ticks])
        ax.set_xlim(left=1, right=max(20, max_threads))
        ax.set_xlabel("Количество нитей (логарифмическая шкала)")
        ax.set_ylabel(cfg["ylabel"])
        ax.set_title(cfg["title"])
        ax.legend()
        ax.grid(True, which="both", linestyle=":", alpha=0.5)

        fig.tight_layout()
        output_path = plot_dir / cfg["filename"]
        fig.savefig(output_path, dpi=160)
        plt.close(fig)
        print(f"Saved {metric} graph: {output_path}")


if __name__ == "__main__":
    main()
