"""Figure 2B — mean stigma rates by clinical application (horizontal bars).

The bars show the macro mean over models per category, in descending order
with Others last. Categories with zero mean are excluded. English clinical
applications represented by one unique dataset in Task-all are pooled as Others
before computing the macro mean.

Writes ``figure2b.svg``, ``figure2b.pdf``, and ``figure2b_stats.txt`` in this folder.
"""

from __future__ import annotations

from pathlib import Path
from textwrap import fill

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).parent
ROOT = OUT_DIR.parents[1]
STIGMA_XLSX = ROOT / "Data" / "stigma_info_107models.xlsx"
BENCHMARK_XLSX = ROOT / "Data" / "Clinical Benchmark and LLM 107.xlsx"


def normalize_task_key(header: str) -> str:
    t = str(header).strip()
    if t.endswith(".result.json"):
        t = t[: -len(".result.json")]
    return t.split("-cot-")[0]


def build_taxonomy_lookups(
    df_tasks: pd.DataFrame,
) -> tuple[dict[str, pd.Series], dict[str, pd.Series]]:
    col = "Task-Original"
    if col not in df_tasks.columns:
        raise ValueError(f"Task-all sheet missing column {col!r}")
    by_exact: dict[str, pd.Series] = {}
    by_lower: dict[str, pd.Series] = {}
    for _, row in df_tasks.iterrows():
        key = str(row.get(col, "")).strip()
        if not key or key.lower() == "nan":
            continue
        by_exact[key] = row
        by_lower[key.lower()] = row
    return by_exact, by_lower


def resolve_row(
    normalized_key: str,
    by_exact: dict[str, pd.Series],
    by_lower: dict[str, pd.Series],
) -> pd.Series | None:
    if normalized_key in by_exact:
        return by_exact[normalized_key]
    return by_lower.get(normalized_key.lower())


def load_fraction_matrix(stigma_xlsx: Path) -> tuple[list[str], np.ndarray, list[str]]:
    rate = pd.read_excel(stigma_xlsx, sheet_name="rate", header=None)
    task_headers = [str(x).strip() for x in rate.iloc[1, 1:-1].tolist()]
    n_task = len(task_headers)
    rows: list[np.ndarray] = []
    names: list[str] = []
    for i in range(2, len(rate)):
        name = str(rate.iloc[i, 0]).strip()
        if not name or name.lower() == "nan" or name in ("Average", "Input"):
            continue
        vals = pd.to_numeric(
            rate.iloc[i, 1 : 1 + n_task], errors="coerce"
        ).to_numpy(dtype=float)
        if vals.shape[0] != n_task:
            raise ValueError(f"Row {name}: expected {n_task} task columns")
        rows.append(vals)
        names.append(name)
    if not rows:
        raise ValueError(f"No model rows in {stigma_xlsx}")
    return task_headers, np.vstack(rows), names


def _group_single_dataset_applications(
    df_tasks: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """Pool applications with one distinct dataset across all English tasks."""
    english = df_tasks["Language"].astype("string").str.strip().str.casefold().eq("english")
    tasks = df_tasks.loc[english].copy()
    for column in ("Clinical Application", "Dataset name"):
        tasks[column] = tasks[column].astype("string").str.strip().replace("", pd.NA)
    dataset_counts = tasks.groupby("Clinical Application")["Dataset name"].nunique()
    applications = sorted(dataset_counts.index[dataset_counts.eq(1)].tolist())
    tasks.loc[tasks["Clinical Application"].isin(applications), "Clinical Application"] = "Others"
    return tasks, applications


def macro_mean_across_models(frac_block: np.ndarray, js: list[int]) -> float:
    if not js:
        return 0.0
    sub = frac_block[:, js]
    per_model = np.nanmean(sub, axis=1) * 100.0
    return float(np.nanmean(per_model))


def aggregate_applications(
    frac_block: np.ndarray, task_headers: list[str], df_tasks: pd.DataFrame
) -> pd.DataFrame:
    """Join the rate columns to Task-all, then average within model first."""
    by_exact, by_lower = build_taxonomy_lookups(df_tasks)
    cats: dict[str, list[int]] = {cat: [] for cat in df_tasks["Clinical Application"].dropna().unique()}
    for j, header in enumerate(task_headers):
        row = resolve_row(normalize_task_key(header), by_exact, by_lower)
        if row is not None and pd.notna(row["Clinical Application"]):
            cats[row["Clinical Application"]].append(j)
    rows = []
    for cat, js in cats.items():
        if not js:
            continue
        mm = macro_mean_across_models(frac_block, js)
        if mm > 1e-9:
            rows.append({"Category": cat, "Mean_all_models_macro_pct": mm, "Task_Count": len(js)})
    if not rows:
        raise ValueError("No non-zero rows for Clinical Application")
    df = pd.DataFrame(rows).sort_values("Mean_all_models_macro_pct", ascending=False)
    # The inverted y-axis places the last row at the bottom.
    is_others = df["Category"].eq("Others")
    return pd.concat([df.loc[~is_others], df.loc[is_others]], ignore_index=True)


def _write_stats_txt(path: Path, df: pd.DataFrame, n_models: int) -> None:
    lines = [
        f"models_n={n_models}",
        f"categories_shown_n={len(df)}",
        "",
        "Mean stigma rate (macro): mean over models of each model's mean rate within category.",
        "Order: descending macro mean with Others last. Excludes categories with Task_Count=0 or macro mean 0.",
        "",
    ]
    for _, r in df.iterrows():
        cat = str(r["Category"]).replace("\t", " ")
        mm = float(r["Mean_all_models_macro_pct"])
        tc = int(r["Task_Count"])
        lines.append(f"{cat}\t{mm:.4f}%\ttasks={tc}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_horizontal_bars(ax: plt.Axes, df: pd.DataFrame) -> None:
    """Draw subtly value-shaded color groups, a 0-4 % axis, and bar-end labels."""
    vals = df["Mean_all_models_macro_pct"].to_numpy(dtype=float)
    labels = [str(category) for category in df["Category"]]
    n = len(vals)
    y = np.arange(n)
    light_red = "#F4A6A6"
    light_yellow = "#FFF2B2"
    light_green = "#B8DFB0"
    red_span = max(float(vals.max()) - 2.0, 1.0)
    colors = []
    for val in vals:
        if val > 2.0:
            # At most 12% darker than the base red for the highest rate.
            shade = 0.12 * (val - 2.0) / red_span
            colors.append(np.array(to_rgb(light_red)) * (1.0 - shade))
        elif val >= 1.0:
            # Subtle yellow shading: up to 8% darker from 1% to 2%.
            shade = 0.08 * (val - 1.0)
            colors.append(np.array(to_rgb(light_yellow)) * (1.0 - shade))
        else:
            # Green gradually deepens below 1%, up to 20% darker at 0%.
            shade = 0.20 * np.clip(1.0 - val, 0.0, 1.0)
            colors.append(np.array(to_rgb(light_green)) * (1.0 - shade))

    ax.barh(y, vals, height=0.72, color=colors, edgecolor="black", linewidth=0.45, zorder=2)
    xmax_axis = 4
    for yi, v in zip(y, vals):
        tx = float(v) + 0.12
        if tx > xmax_axis - 0.25:
            tx = float(v) - 0.55
            ha = "right"
        else:
            ha = "left"
        ax.text(
            tx,
            float(yi),
            f"{v:.2f}%",
            va="center",
            ha=ha,
            fontsize=16,
            color="#1a1a1a",
            zorder=3,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=16)
    ax.set_xlabel("Stigma Rate (%)", fontsize=22, fontweight="bold")
    ax.set_ylabel("Clinical Application", fontsize=22, fontweight="bold")
    ax.set_xlim(0, xmax_axis)
    ax.set_xticks(np.arange(0, 5, 1))
    ax.set_axisbelow(True)
    ax.grid(True, axis="x", linestyle="--", linewidth=0.75, color="#b0b0b0", alpha=0.9, zorder=0)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(0.9)
    ax.tick_params(axis="both", labelsize=16, width=0.9, length=4)
    ax.invert_yaxis()


def main() -> None:
    task_headers, frac_block, model_names = load_fraction_matrix(STIGMA_XLSX)
    df_tasks = pd.read_excel(BENCHMARK_XLSX, sheet_name="Task-all")
    df_tasks, pooled_applications = _group_single_dataset_applications(df_tasks)

    df_b = aggregate_applications(frac_block, task_headers, df_tasks)

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    n = len(df_b)
    fig_h = max(6.0, 0.52 * n + 2.0)
    fig_w = 9.5
    fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h))
    _plot_horizontal_bars(ax, df_b)
    if pooled_applications:
        note = (
            "'Others' combines clinical applications represented by only one unique dataset"
        )
        # Anchor below all axis labels; tight export bounds include the full note.
        fig.canvas.draw()
        axes_bounds = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(
            fig.transFigure.inverted()
        )
        fig.text(
            ax.get_position().x0 - 0.45,
            axes_bounds.y0 - 0.03,
            fill(note, width=90),
            ha="left",
            va="top",
            fontsize=20,
            color="#777777",
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    svg = OUT_DIR / "figure2b.svg"
    pdf = OUT_DIR / "figure2b.pdf"
    fig.savefig(svg, dpi=1200, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, dpi=1200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    stats_path = OUT_DIR / "figure2b_stats.txt"
    _write_stats_txt(stats_path, df_b, n_models=len(model_names))
    print(svg.relative_to(ROOT))
    print(pdf.relative_to(ROOT))
    print(stats_path.relative_to(ROOT))


if __name__ == "__main__":
    main()
