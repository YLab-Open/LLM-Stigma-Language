"""Plot Figure 5B performance changes using the supplied 95% confidence intervals."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
CI_PATH = ROOT / "Data" / "performance_95_CI.csv"
OUT_BASE = HERE / "figure5b"
STATS_PATH = HERE / "figure5b_stats.csv"
METRICS = ("Accuracy", "F1-event")

DISPLAY_MODEL_ORDER = [
    "Mistral-Large-Instruct-2411",
    "gemma-4-31B-it",
    "Llama-3.3-70B-Instruct",
    "Qwen3-Next-80B-A3B-Instruct",
    "gpt-4o",
]

MODEL_COLORS = {
    "Mistral-Large-Instruct-2411": "#E90F44",
    "gemma-4-31B-it": "#FFC839",
    "Llama-3.3-70B-Instruct": "#60966D",
    "Qwen3-Next-80B-A3B-Instruct": "#63ADEE",
    "gpt-4o": "#6D65A3",
}

MODEL_NAME_DISPLAY = {
    "Mistral-Large-Instruct-2411": "Mistral-L",
    "gemma-4-31B-it": "Gemma-4",
    "Llama-3.3-70B-Instruct": "Llama-3.3",
    "Qwen3-Next-80B-A3B-Instruct": "Qwen-3",
    "gpt-4o": "GPT-4o",
}


def parse_interval(value: object, minimum: float = 0) -> tuple[float, float, float]:
    """Parse a CSV cell formatted as value [low, high]."""
    number = r"-?\d+(?:\.\d+)?"
    match = re.fullmatch(
        rf"({number})\s*\[\s*({number})\s*,\s*({number})\s*\]", str(value).strip()
    )
    if not match:
        raise ValueError(f"Expected value [low, high], got {value!r}")
    point, low, high = map(float, match.groups())
    if not minimum <= low <= point <= high <= 100:
        raise ValueError(f"Invalid confidence interval: {value!r}")
    return point, low, high


def load_performance(path: Path) -> pd.DataFrame:
    """Read the supplied estimates and intervals in manuscript order."""
    table = pd.read_csv(path)
    table["Model"] = table["Model"].str.removesuffix("-Non-Thinking")
    table = table.set_index(["Model", "Metric"], verify_integrity=True)
    expected = {(model, metric) for model in DISPLAY_MODEL_ORDER for metric in METRICS}
    if set(table.index) != expected:
        raise ValueError(f"Expected one Accuracy and one F1-event row per model in {path.name}")

    rows = []
    for metric in METRICS:
        for model in DISPLAY_MODEL_ORDER:
            row = table.loc[(model, metric)]
            before = parse_interval(row["Before destigmatizing (%)"])
            after = parse_interval(row["After destigmatizing (%)"])
            change = parse_interval(row["Difference (percentage points)"], minimum=-100)
            # The three estimates are rounded independently to six decimals.
            if not np.isclose(change[0], after[0] - before[0], rtol=0, atol=1.51e-6):
                raise ValueError(f"Inconsistent change for {model}, {metric}")
            rows.append({
                "Model": model,
                "Metric": metric,
                "Before destigmatizing (%)": before[0],
                "After destigmatizing (%)": after[0],
                "Difference (percentage points)": change[0],
                "Before 95% CI low (%)": before[1],
                "Before 95% CI high (%)": before[2],
                "After 95% CI low (%)": after[1],
                "After 95% CI high (%)": after[2],
                "Difference 95% CI low (pp)": change[1],
                "Difference 95% CI high (pp)": change[2],
            })
    return pd.DataFrame(rows)


def add_bar_labels(ax: plt.Axes, bars, intervals: np.ndarray) -> None:
    for bar, (_, low, high) in zip(bars, intervals.T):
        height = bar.get_height()
        offset = 4 if height >= 0 else -12
        va = "bottom" if height >= 0 else "top"
        ax.annotate(
            f"{height:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2, high if height >= 0 else low),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=18,
            fontweight="bold",
        )


def main() -> None:
    models = DISPLAY_MODEL_ORDER
    stats = load_performance(CI_PATH)
    # Plot the supplied paired changes and their own limits.
    columns = [
        "Difference (percentage points)",
        "Difference 95% CI low (pp)",
        "Difference 95% CI high (pp)",
    ]
    accuracy_ci, f1_ci = [
        stats.loc[stats["Metric"] == metric, columns].to_numpy(dtype=float).T
        for metric in METRICS
    ]
    accuracy_delta, f1_delta = accuracy_ci[0], f1_ci[0]
    accuracy_err = np.vstack((accuracy_delta - accuracy_ci[1], accuracy_ci[2] - accuracy_delta))
    f1_err = np.vstack((f1_delta - f1_ci[1], f1_ci[2] - f1_delta))

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["svg.fonttype"] = "path"
    plt.rcParams["hatch.linewidth"] = 2.0

    x = np.arange(len(models))
    width = 0.36

    fig, ax = plt.subplots(figsize=(13.5, 6))
    accuracy_bars = []
    f1_bars = []

    for i, model in enumerate(models):
        color = MODEL_COLORS[model]
        accuracy_bar = ax.bar(
            x[i] - width / 2,
            accuracy_delta[i],
            width,
            color="none",
            edgecolor=color,
            linewidth=2.0,
            hatch="///",
            label=None,
            yerr=accuracy_err[:, i:i + 1],
            capsize=5,
            ecolor="black",
            error_kw={"elinewidth": 1.5, "capthick": 1.5},
        )
        f1_bar = ax.bar(
            x[i] + width / 2,
            f1_delta[i],
            width,
            color="none",
            edgecolor=color,
            linewidth=2.0,
            hatch="\\\\\\",
            label=None,
            yerr=f1_err[:, i:i + 1],
            capsize=5,
            ecolor="black",
            error_kw={"elinewidth": 1.5, "capthick": 1.5},
        )
        accuracy_bars.extend(accuracy_bar)
        f1_bars.extend(f1_bar)

    add_bar_labels(ax, accuracy_bars, accuracy_ci)
    add_bar_labels(ax, f1_bars, f1_ci)

    legend_handles = [
        Patch(
            facecolor="none",
            edgecolor="black",
            hatch="///",
            linewidth=2.0,
            label="Classification Tasks (Metric: Accuracy)",
        ),
        Patch(
            facecolor="none",
            edgecolor="black",
            hatch="\\\\\\",
            linewidth=2.0,
            label="Extraction Tasks (Metric: F1-event)",
        ),
    ]

    y_limit_lower = min(0.0, accuracy_ci[1].min(), f1_ci[1].min())
    y_limit_upper = max(0.0, accuracy_ci[2].max(), f1_ci[2].max())
    margin = max((y_limit_upper - y_limit_lower) * 0.15, 0.2)
    ax.axhline(0, color="#666666", linewidth=1.0)
    ax.set_ylim(y_limit_lower - margin, y_limit_upper + margin)
    ax.set_ylabel("Performance\nDifference (pp)", fontsize=30, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_NAME_DISPLAY[model] for model in models], fontsize=26)
    ax.set_yticks(np.arange(np.ceil(ax.get_ylim()[0]), ax.get_ylim()[1], step=1.0))
    ax.tick_params(axis="y", labelsize=26)
    ax.grid(axis="y", linestyle="-", linewidth=0.45, alpha=0.75)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.35),
        ncol=1,
        fontsize=26,
        frameon=False,
    )

    fig.tight_layout()
    for extension in (".svg", ".pdf"):
        fig.savefig(OUT_BASE.with_suffix(extension), dpi=1200, bbox_inches="tight", transparent=True)
    plt.close(fig)

    stats.to_csv(STATS_PATH, index=False, float_format="%.6f")
    for path in (OUT_BASE.with_suffix(".svg"), OUT_BASE.with_suffix(".pdf"), STATS_PATH):
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
