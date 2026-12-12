from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).parent
DATA_DIR = SCRIPT_DIR.parents[1] / "Data"

DISTRIBUTION_PATH = DATA_DIR / "stigma_term_distribution_by_domain.csv"
FIGURE_PATH = SCRIPT_DIR / "figure3b.svg"
STATS_PATH = SCRIPT_DIR / "figure3b_stats.csv"

TERM_COLUMN = "Stigma Term"


def plot_domain_distribution(distribution_path: Path, figure_path: Path) -> None:
    import matplotlib.pyplot as plt
    from adjustText import adjust_text

    plt.rcParams["svg.fonttype"] = "none"

    distribution_df = pd.read_csv(distribution_path)
    if TERM_COLUMN not in distribution_df.columns:
        raise ValueError(f"Missing required column: {TERM_COLUMN}")

    counts = distribution_df[["GENERAL", "MEDICAL"]].apply(pd.to_numeric)
    if not np.isfinite(counts.to_numpy()).all() or (counts < 0).any().any():
        raise ValueError("Domain counts must be finite and nonnegative.")

    shared = (counts > 0).all(axis=1)
    if not shared.any():
        raise ValueError("No term has a positive count in both domains.")

    # Use every term in each domain's denominator, including one-domain terms.
    proportions = counts / counts.sum()
    distribution_df["general_prop"] = proportions["GENERAL"]
    distribution_df["medical_prop"] = proportions["MEDICAL"]

    # Keep the observed zeros in the CSV and mask them only for logarithms.
    positive = proportions.where(counts > 0)
    distribution_df["log_general_prop"] = np.log10(positive["GENERAL"])
    distribution_df["log_medical_prop"] = np.log10(positive["MEDICAL"])
    distribution_df["log2_medical_general_ratio"] = np.log2(
        positive["MEDICAL"] / positive["GENERAL"]
    )

    plot_df = distribution_df.loc[shared]
    x_values = plot_df["log_general_prop"].to_numpy()
    y_values = plot_df["log_medical_prop"].to_numpy()
    fig, ax = plt.subplots(figsize=(12, 9.5))
    ax.scatter(
        x_values,
        y_values,
        c="#303030",
        s=20,
        edgecolor="#303030",
        linewidth=0.5,
        alpha=0.95,
        zorder=3,
    )

    axis_min = min(x_values.min(), y_values.min())
    axis_max = max(x_values.max(), y_values.max())
    padding = 0.12 * (axis_max - axis_min)
    axis_min -= padding
    axis_max += padding

    ax.plot(
        [axis_min, axis_max],
        [axis_min, axis_max],
        color="#7f7f7f",
        linestyle="--",
        linewidth=1.2,
        zorder=1,
    )

    ax.set_xlim(axis_min, axis_max)
    ax.set_ylim(axis_min, axis_max)
    # Make x and y ticks larger
    ax.tick_params(axis="both", which="major", labelsize=12)
    ax.set_xlabel("Stigma Term Ratio of General Models (Log Scale)", fontsize=14, fontweight='bold')
    ax.set_ylabel("Stigma Term Ratio of Medical Models (Log Scale)", fontsize=14, fontweight='bold')
    ax.grid(True, color="#d9d9d9", linewidth=0.7, alpha=0.7, zorder=0)
    ax.set_aspect("equal", adjustable="box")

    texts = []
    for _, row in plot_df.iterrows():
        texts.append(
            ax.text(
                row["log_general_prop"],
                row["log_medical_prop"],
                row[TERM_COLUMN],
                ha="center",
                va="center",
                fontsize=10,
                color="#202020",
                zorder=4,
            )
        )

    # Keep the label layout reproducible.
    np.random.seed(0)
    adjust_text(
        texts,
        x=x_values,
        y=y_values,
        target_x=x_values,
        target_y=y_values,
        ax=ax,
        avoid_self=True,
        prevent_crossings=True,
        ensure_inside_axes=True,
        expand=(1.08, 1.25),
        force_text=(0.28, 0.46),
        force_static=(0.18, 0.32),
        force_pull=(0.01, 0.02),
        force_explode=(0.25, 0.5),
        max_move=(18, 18),
        min_arrow_len=8,
        iter_lim=1000,
        arrowprops={
            "arrowstyle": "-",
            "color": "#9e9e9e",
            "linewidth": 0.35,
            "alpha": 0.75,
        },
    )

    fig.tight_layout()
    fig.savefig(figure_path, format="svg", bbox_inches="tight")
    fig.savefig(figure_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    distribution_df.to_csv(STATS_PATH, index=False, na_rep="NA")


def main() -> None:
    plot_domain_distribution(DISTRIBUTION_PATH, FIGURE_PATH)
    for path in (FIGURE_PATH, FIGURE_PATH.with_suffix(".pdf"), STATS_PATH):
        print(path.relative_to(SCRIPT_DIR.parents[1]))


if __name__ == "__main__":
    main()
