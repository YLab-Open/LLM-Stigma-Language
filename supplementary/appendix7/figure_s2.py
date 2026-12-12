"""Plot CoT model-level stigma densities in the rate figure's style.

Use categories from figure3a.xlsx and CoT densities for all 107 models.
Each observation is the unweighted mean across 35 tasks, in terms per word.

Compare domain, license, and reasoning capability using two-sided Welch t-tests
with Holm adjustment across the three displayed comparisons.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).parent
DATA = HERE.parents[1] / "Data"
IN_XLSX = DATA / "figure3a.xlsx"
IN_DENSITY = DATA / "output_stigma_density.csv"
OUT_SVG = HERE / "figure_s2.svg"
OUT_PDF = HERE / "figure_s2.pdf"
OUT_STATS = HERE / "figure_s2_stats.csv"


def read_density(path, expected_models):
    """Validate complete model/task coverage and return per-model mean densities."""
    density = pd.read_csv(path)
    if not {"Model", "task_average"}.issubset(density.columns):
        raise ValueError(f"Missing Model or task_average column: {path}")
    if density["Model"].isna().any():
        raise ValueError(f"Missing model names: {path}")
    density["Model"] = density["Model"].astype(str).str.strip()
    density = density.loc[density["Model"].ne("model_average")].copy()
    if not density["Model"].is_unique:
        raise ValueError(f"Model names must be unique: {path}")
    missing = expected_models - set(density["Model"])
    extra = set(density["Model"]) - expected_models
    if missing or extra:
        raise ValueError(f"Density/metadata model mismatch in {path}: missing={missing}, extra={extra}")
    tasks = [column for column in density if column not in {"Model", "task_average"}]
    if len(tasks) != 35:
        raise ValueError(f"Expected 35 density tasks in {path}; found {len(tasks)}")
    values = density[tasks + ["task_average"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"Density table contains missing, nonfinite, or negative values: {path}")
    np.testing.assert_allclose(density["task_average"], values[:, :-1].mean(axis=1),
                               rtol=1e-10, atol=1e-15,
                               err_msg=f"task_average is not the unweighted task mean: {path}")
    return density[["Model", "task_average"]]


def load_model_density() -> pd.DataFrame:
    """Join the 107 model-level CoT densities to their workbook categories."""
    metadata = pd.read_excel(IN_XLSX, sheet_name="Model_Level")
    required = ["Model", "Domain", "License", "Reasoning"]
    missing = set(required) - set(metadata.columns)
    if missing:
        raise ValueError(f"Missing metadata columns: {sorted(missing)}")
    metadata = metadata[required].copy()
    if metadata.isna().any().any():
        raise ValueError("Missing model metadata in figure3a.xlsx")
    for column in required:
        metadata[column] = metadata[column].astype(str).str.strip()
        if metadata[column].eq("").any():
            raise ValueError(f"Empty metadata values in {column}")
    metadata["Model"] = metadata["Model"].replace({
        "gpt-oss-120b": "gpt-oss-120b-high",
        "gpt-oss-20b": "gpt-oss-20b-high",
    })
    if len(metadata) != 107 or not metadata["Model"].is_unique:
        raise ValueError("Expected 107 unique models in figure3a.xlsx")
    for column, allowed in (("Domain", {"Medical", "General"}),
                            ("Reasoning", {"Yes", "No"})):
        if not metadata[column].isin(allowed).all():
            raise ValueError(f"Unexpected workbook categories in {column}")
    n_reasoning = metadata["Reasoning"].eq("Yes").sum()
    if n_reasoning != 40:
        raise ValueError(f"Expected 40 reasoning models; found {n_reasoning}")
    cot = read_density(IN_DENSITY, set(metadata["Model"]))
    return metadata.merge(cot, on="Model", validate="one_to_one")


def build_groups(df):
    """Group CoT densities by domain, license, and reasoning capability."""
    cot = df.set_index("Model").sort_index()
    groups = {
        "medical": cot.loc[cot["Domain"].eq("Medical"), "task_average"],
        "general": cot.loc[cot["Domain"].eq("General"), "task_average"],
        # This matches the input classification; custom licenses are not all open source.
        "nonproprietary": cot.loc[cot["License"].ne("Proprietary"), "task_average"],
        "proprietary": cot.loc[cot["License"].eq("Proprietary"), "task_average"],
        "reasoning_cot": cot.loc[cot["Reasoning"].eq("Yes"), "task_average"],
        "nonreasoning": cot.loc[cot["Reasoning"].eq("No"), "task_average"],
    }
    if any(len(values) < 2 for values in groups.values()):
        raise ValueError("Each comparison group must contain at least two models.")
    return groups


def calculate_statistics(groups):
    comparisons = [
        ("Medical vs General", "medical", "general"),
        ("Non-proprietary vs Proprietary", "nonproprietary", "proprietary"),
        ("Reasoning CoT vs Non-reasoning CoT", "reasoning_cot", "nonreasoning"),
    ]
    rows = []
    for label, first, second in comparisons:
        a, b = groups[first], groups[second]
        if not a.index.intersection(b.index).empty:
            raise ValueError(f"Independent groups overlap: {label}")
        result = stats.ttest_ind(a, b, equal_var=False, alternative="two-sided", nan_policy="raise")
        if not np.isfinite(result.pvalue):
            raise ValueError(f"Test unavailable for {label}; do not label an undefined p-value as ns.")
        ci = result.confidence_interval(confidence_level=0.95)
        rows.append({
            "comparison": label,
            "test": "Welch t-test",
            "alternative": "two-sided",
            "unit": "model",
            "value_unit": "terms/word",
            "n_a": len(a), "n_b": len(b),
            "mean_a_terms_per_word": a.mean(),
            "mean_b_terms_per_word": b.mean(),
            "mean_difference_terms_per_word": a.mean() - b.mean(),
            "ci95_low_terms_per_word_unadjusted": ci.low,
            "ci95_high_terms_per_word_unadjusted": ci.high,
            "t_statistic": result.statistic,
            "degrees_of_freedom": result.df,
            "p_raw": result.pvalue,
        })
    results = pd.DataFrame(rows)
    results["p_holm"] = multipletests(results["p_raw"], method="holm")[1]
    results["significant_holm_0.05"] = results["p_holm"] < 0.05
    return results


def format_p(p):
    """Conventional significance symbols for the Holm-adjusted p-values."""
    if not np.isfinite(p):
        return "NA"
    for threshold, label in [(1e-4, "****"), (1e-3, "***"), (1e-2, "**"), (0.05, "*")]:
        if p < threshold:
            return label
    return "ns"


def add_pairwise_bracket(ax, x1, x2, y, p, span):
    height = span * 0.018
    ax.plot([x1, x1, x2, x2], [y, y + height, y + height, y],
            color="#454545", linewidth=1.0, clip_on=False)
    ax.text((x1 + x2) / 2, y + height + span * 0.012, format_p(p),
            ha="center", va="bottom", fontsize=12, fontweight="bold")


def draw_figure(groups, results):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "font.size": 11, "axes.labelsize": 16, "axes.titlesize": 13,
        "xtick.labelsize": 14, "ytick.labelsize": 14,
        "axes.unicode_minus": False, "svg.fonttype": "path", "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(13.5, 6.2))
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.22, top=0.88)
    panels = [
        ("Domain", ["medical", "general"], ["Medical Model", "General Model"], ["#fddbc7", "#f4a582"]),
        ("License", ["nonproprietary", "proprietary"], ["Non-proprietary Model", "Proprietary Model"], ["#d9f0d3", "#a6d96a"]),
        ("Reasoning capability", ["reasoning_cot", "nonreasoning"],
         ["Reasoning Model", "Non-reasoning Model"], ["#92c5de", "#fa9fb5"]),
    ]
    # Leave room above the highest observation for one row of comparison brackets.
    ymax = max(values.max() for values in groups.values())
    span = ymax if ymax > 0 else 1e-4
    ytop = span * 1.24
    offset = 0
    tick_positions, tick_labels = [], []
    for title, keys, names, colors in panels:
        values = [groups[key].to_numpy(float) for key in keys]
        positions = np.arange(1, len(keys) + 1) + offset
        bp = ax.boxplot(values, positions=positions, patch_artist=True, widths=0.54,
                        showfliers=True, showmeans=True, whis=1.5,
                        flierprops={"marker": "o", "markersize": 3.5,
                                    "markerfacecolor": "#666666", "markeredgecolor": "#666666",
                                    "markeredgewidth": 0.5, "alpha": 0.5},
                        boxprops={"edgecolor": "#414141", "linewidth": 1.1},
                        whiskerprops={"color": "#414141", "linewidth": 1.0},
                        capprops={"color": "#414141", "linewidth": 1.0},
                        medianprops={"color": "#252525", "linewidth": 1.5},
                        meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "#222222",
                                   "markersize": 5.5, "markeredgewidth": 1.0, "zorder": 5})
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.85)
        tick_positions.extend(positions)
        tick_labels.extend(f"{name}\n(n = {len(groups[key])})" for name, key in zip(names, keys))
        ax.text(positions.mean(), 1.035, title, transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=13, fontweight="bold")
        offset += len(keys)
    ax.set_xticks(tick_positions, tick_labels)
    ax.set_xlim(0.45, offset + 0.55)
    ax.set_ylim(0, ytop)
    # Separate category groups while keeping one continuous horizontal axis.
    for boundary in [2.5, 4.5]:
        ax.axvline(boundary, color="#666666", linestyle="--", linewidth=1.0, alpha=0.8)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    formatter = ScalarFormatter(useMathText=True, useOffset=False)
    formatter.set_powerlimits((-4, -4))
    ax.yaxis.set_major_formatter(formatter)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.65)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0, pad=10)
    ax.tick_params(axis="y", length=3, color="#777777")
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#999999")
    ax.spines["left"].set_color("#999999")
    ax.set_ylabel("Stigma density", labelpad=10, fontweight="bold")
    fig.supxlabel("Model Category", x=0.525, y=0.025, fontsize=16, fontweight="bold")
    p = results["p_holm"].to_numpy()
    add_pairwise_bracket(ax, 1, 2, span * 1.11, p[0], span)
    add_pairwise_bracket(ax, 3, 4, span * 1.11, p[1], span)
    add_pairwise_bracket(ax, 5, 6, span * 1.11, p[2], span)
    return fig


def main():
    groups = build_groups(load_model_density())
    results = calculate_statistics(groups)
    fig = draw_figure(groups, results)
    for path in [OUT_SVG, OUT_PDF]:
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    results.to_csv(OUT_STATS, index=False)
    print(results[["comparison", "test", "n_a", "n_b", "p_raw", "p_holm"]].to_string(index=False))
    for path in [OUT_SVG, OUT_PDF, OUT_STATS]:
        print(path.relative_to(HERE.parents[1]))


if __name__ == "__main__":
    main()
