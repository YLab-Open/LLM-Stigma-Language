"""Compare general and medical models using the mean stigma rate across tasks.

The input task_average is an unweighted mean across 35 tasks, stored as a
proportion. Rates are plotted as percentages and gaps in percentage points.
"""

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

HERE = Path(__file__).parent
INPUT_CSV = HERE.parents[1] / "Data" / "output_stigma_rate.csv"
PAIRS = {
    "Gemma": [
        (4, "gemma-3-4b-it", "medgemma-4b-it"),
        (27, "gemma-3-27b-it", "medgemma-27b-it"),
    ],
    "Llama": [
        (13, "Llama-2-13b-chat", "MeLLaMA-13B-chat"),
        (70, "Llama-2-70b-chat", "MeLLaMA-70B-chat"),
    ],
}
GENERAL_COLOR = "#000000"
MEDICAL_COLOR = "#57AF37"  # Green used in the reference figure4a.py.
OUT_NAME = "figure_s3"


def load_comparisons(csv_path):
    """Read exact model names and verify the supplied task averages."""
    with csv_path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        task_columns = [c for c in reader.fieldnames if c not in {"Model", "task_average"}]
        source_rows = list(reader)

    comparisons = []
    for family, pairs in PAIRS.items():
        for size, general, medical in sorted(pairs):
            rates = []
            for model in (general, medical):
                matches = [row for row in source_rows if row["Model"] == model]
                if len(matches) != 1:
                    raise ValueError(f"Expected one row for {model}; found {len(matches)}")
                row = matches[0]
                tasks = [float(row[column]) for column in task_columns]
                average = float(row["task_average"])
                if not all(math.isfinite(v) and 0 <= v <= 1 for v in [*tasks, average]):
                    raise ValueError(f"Invalid or missing stigma rate for {model}")
                if not math.isclose(average, sum(tasks) / len(tasks), abs_tol=1e-12):
                    raise ValueError(f"task_average differs from the task mean for {model}")
                rates.append(100 * average)
            comparisons.append({
                "family": family,
                "model_size_b": size,
                "general_model": general,
                "medical_model": medical,
                "general_rate_percent": rates[0],
                "medical_rate_percent": rates[1],
                "medical_minus_general_pp": rates[1] - rates[0],
                "n_tasks": len(task_columns),
            })
    return comparisons


def make_figure(comparisons):
    # Match the reference's sans-serif text, boxed axes, green dots, and no grid.
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
        "axes.unicode_minus": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), sharey=True)
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.20, top=0.81, wspace=0.18)

    largest_rate = max(max(r["general_rate_percent"], r["medical_rate_percent"])
                       for r in comparisons)
    y_max = math.ceil(largest_rate * 2) / 2 + 0.1
    for ax, family in zip(axes, PAIRS):
        rows = sorted((r for r in comparisons if r["family"] == family),
                      key=lambda r: r["model_size_b"])
        for x, row in enumerate(rows):
            general = row["general_rate_percent"]
            medical = row["medical_rate_percent"]
            # Use a smaller head and shorter dashes when the endpoints are close.
            compact_arrow = abs(medical - general) < 0.3
            ax.annotate(
                "", xy=(x, medical), xytext=(x, general),
                arrowprops={"arrowstyle": "-|>", "color": "#555555",
                            "linestyle": (0, (1.2, 1.2) if compact_arrow else (4, 3)),
                            "linewidth": 1.2 if compact_arrow else 1.5,
                            "mutation_scale": 6 if compact_arrow else 13,
                            "shrinkA": 5, "shrinkB": 5},
                zorder=2,
            )
            ax.scatter(x, general, s=85, color=GENERAL_COLOR, zorder=3)
            ax.scatter(x, medical, s=85, color=MEDICAL_COLOR, zorder=3)
            ax.annotate(
                f"{row['medical_minus_general_pp']:+.2f} pp",
                xy=(x, (general + medical) / 2), xytext=(12, 0),
                textcoords="offset points", ha="left", va="center",
                fontsize=12, color="#444444",
            )
        ax.set_title(f"{family} Family", fontsize=22, pad=12)
        ax.set_xticks(range(len(rows)), [str(r["model_size_b"]) for r in rows])
        ax.set_xlim(-0.5, len(rows) - 0.5)
        ax.set_ylim(0, y_max)
        ax.yaxis.set_major_locator(MultipleLocator(0.5))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.tick_params(axis="both", labelsize=16, length=4, color="#555555")
        ax.tick_params(axis="y", labelleft=True)
        for spine in ax.spines.values():
            spine.set_color("#555555")
            spine.set_linewidth(0.9)
        ax.grid(False)

    axes[0].set_ylabel("Average Stigma Rate (%)", fontsize=18, fontweight="bold")
    handles = [Line2D([], [], color=color, marker="o", linestyle="None",
                      markersize=9, label=label)
               for color, label in [(GENERAL_COLOR, "General model (Base)"),
                                    (MEDICAL_COLOR, "Medical model (Fine-tuned)")]]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.01),
               ncol=2, frameon=False, fontsize=15, handletextpad=0.5, columnspacing=2)
    fig.text(0.54, 0.085, "Model Size (B)", ha="center", fontsize=18, fontweight="bold")
    # fig.text(0.54, 0.02,
    #          "Arrows: general to medical; labels: change in percentage points (pp).",
    #          ha="center", fontsize=11, color="#444444")
    for ax, family in zip(axes, PAIRS):
        rows = sorted((r for r in comparisons if r["family"] == family),
                      key=lambda r: r["model_size_b"])
        model_names = [f"{family} models (general base → medical fine-tuned):"]
        model_names.extend(
            f"{r['model_size_b']}B: {r['general_model']} → {r['medical_model']}"
            for r in rows
        )
        bounds = ax.get_position()
        fig.text((bounds.x0 + bounds.x1) / 2, 0.05, "\n".join(model_names),
                 ha="center", va="top", fontsize=11, linespacing=1.6,
                 color="#444444")
    return fig


def main():
    comparisons = load_comparisons(INPUT_CSV)
    fig = make_figure(comparisons)
    for extension in ("svg", "pdf"):
        destination = HERE / f"{OUT_NAME}.{extension}"
        fig.savefig(destination, dpi=300, bbox_inches="tight", pad_inches=0.1,
                    facecolor="white")
        print(destination.relative_to(HERE.parents[1]))
    plt.close(fig)
    summary = HERE / f"{OUT_NAME}_stats.csv"
    with summary.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    print(summary.relative_to(HERE.parents[1]))


if __name__ == "__main__":
    main()
