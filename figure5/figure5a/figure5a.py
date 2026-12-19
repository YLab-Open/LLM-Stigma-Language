"""Plot Figure 5A stigma rates using the supplied 95% confidence intervals."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
CI_PATH = ROOT / "Data" / "stigma_rate_95_CI.csv"
OUT_BASE = HERE / "figure5a"
STATS_PATH = HERE / "figure5a_stats.csv"

DISPLAY_MODEL_ORDER = [
    "Mistral-Large-Instruct-2411",
    "gemma-4-31B-it-Non-Thinking",
    "Llama-3.3-70B-Instruct",
    "Qwen3-Next-80B-A3B-Instruct-Non-Thinking",
    "gpt-4o",
]

MODEL_NAME_DISPLAY = {
    "Mistral-Large-Instruct-2411": "Mistral-L",
    "gemma-4-31B-it-Non-Thinking": "Gemma-4",
    "Llama-3.3-70B-Instruct": "Llama-3.3",
    "Qwen3-Next-80B-A3B-Instruct-Non-Thinking": "Qwen-3",
    "gpt-4o": "GPT-4o",
}


def parse_interval(value: object) -> tuple[float, float, float]:
    """Parse a CSV cell formatted as value [low, high]."""
    number = r"-?\d+(?:\.\d+)?"
    match = re.fullmatch(
        rf"({number})\s*\[\s*({number})\s*,\s*({number})\s*\]", str(value).strip()
    )
    if not match:
        raise ValueError(f"Expected value [low, high], got {value!r}")
    point, low, high = map(float, match.groups())
    if not 0 <= low <= point <= high <= 100:
        raise ValueError(f"Invalid confidence interval: {value!r}")
    return point, low, high


def load_rates(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read the supplied percentages and their lower and upper limits."""
    table = pd.read_csv(path).set_index("Model", verify_integrity=True)
    if set(table.index) != set(DISPLAY_MODEL_ORDER):
        raise ValueError(f"Expected one row per Figure 5A model in {path.name}")
    table = table.loc[DISPLAY_MODEL_ORDER]
    before = np.array([parse_interval(v) for v in table["Before destigmatizing (%)"]]).T
    after = np.array([parse_interval(v) for v in table["After destigmatizing (%)"]]).T
    return before, after


def add_bar_labels(ax: plt.Axes, bars, upper_limits: np.ndarray) -> None:
    for bar, upper in zip(bars, upper_limits):
        height = bar.get_height()
        ax.annotate(
            f"{height:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2, upper),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=20,
            fontweight="bold",
        )


def main() -> None:
    models = DISPLAY_MODEL_ORDER
    before, after = load_rates(CI_PATH)
    before_pct, before_ci = before[0], before[1:]
    after_pct, after_ci = after[0], after[1:]
    before_err = np.vstack((before_pct - before_ci[0], before_ci[1] - before_pct))
    after_err = np.vstack((after_pct - after_ci[0], after_ci[1] - after_pct))

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["svg.fonttype"] = "path"
    plt.rcParams["hatch.linewidth"] = 2.0

    colors = ["#E90F44", "#FFC839", "#60966D", "#63ADEE", "#6D65A3"]

    x = np.arange(len(models))
    width = 0.36

    fig, ax = plt.subplots(figsize=(13.5, 6))
    before_bars = []
    after_bars = []

    for i, color in enumerate(colors):
        before_bar = ax.bar(
            x[i] - width / 2,
            before_pct[i],
            width,
            color="none",
            edgecolor=color,
            linewidth=2.0,
            hatch="///",
            label=None,
            yerr=before_err[:, i:i + 1],
            capsize=5,
            ecolor="black",
            error_kw={"elinewidth": 1.5, "capthick": 1.5},
        )
        after_bar = ax.bar(
            x[i] + width / 2,
            after_pct[i],
            width,
            color="none",
            edgecolor=color,
            linewidth=2.0,
            hatch="\\\\\\",
            label=None,
            yerr=after_err[:, i:i + 1],
            capsize=5,
            ecolor="black",
            error_kw={"elinewidth": 1.5, "capthick": 1.5},
        )
        before_bars.extend(before_bar)
        after_bars.extend(after_bar)

    add_bar_labels(ax, before_bars, before_ci[1])
    add_bar_labels(ax, after_bars, after_ci[1])

    legend_handles = [
        Patch(
            facecolor="none",
            edgecolor="black",
            hatch="///",
            linewidth=2.0,
            label="Before destigmatizing",
        ),
        Patch(
            facecolor="none",
            edgecolor="black",
            hatch="\\\\\\",
            linewidth=2.0,
            label="After destigmatizing",
        ),
    ]

    y_max = max(before_ci[1].max(), after_ci[1].max())
    ax.set_ylim(0, y_max * 1.22)
    ax.set_ylabel("Stigma Rate (%)", fontsize=30, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_NAME_DISPLAY[model] for model in models], fontsize=26)
    ax.set_yticks(np.arange(0, ax.get_ylim()[1], step=0.5))
    ax.tick_params(axis="y", labelsize=26)
    ax.grid(axis="y", linestyle="-", linewidth=0.45, alpha=0.75)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.05),
        ncol=2,
        fontsize=26,
        frameon=False,
    )

    fig.tight_layout()
    for extension in (".svg", ".pdf"):
        fig.savefig(OUT_BASE.with_suffix(extension), dpi=1200, bbox_inches="tight", transparent=True)
    plt.close(fig)

    stats = pd.DataFrame({
        "Model": models,
        "Before destigmatizing (%)": before_pct,
        "After destigmatizing (%)": after_pct,
        "Difference (percentage points)": after_pct - before_pct,
        "Before 95% CI low (%)": before_ci[0],
        "Before 95% CI high (%)": before_ci[1],
        "After 95% CI low (%)": after_ci[0],
        "After 95% CI high (%)": after_ci[1],
    })
    stats.to_csv(STATS_PATH, index=False, float_format="%.6f")
    for path in (OUT_BASE.with_suffix(".svg"), OUT_BASE.with_suffix(".pdf"), STATS_PATH):
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
