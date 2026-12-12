from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SCRIPT_DIR = Path(__file__).parent
DATA = SCRIPT_DIR.parent / "Data"
XLSX_RAW = DATA / "Clinical Benchmark and LLM 107.xlsx"
XLSX_STIGMA = DATA / "stigma_info_107models.xlsx"

_TASK_COL_SLICE = slice(1, 36)


def build_task_name_conversion_dict() -> dict:
    source_excel = pd.read_excel(XLSX_RAW, sheet_name="Task-all")
    result_dict = {}
    key_list = source_excel["Task-Original"].dropna().tolist()
    value_list = source_excel["Task name"].dropna().tolist()
    for key, value in zip(key_list, value_list):
        result_dict[key] = value
    return result_dict


def extract_number(name):
    if pd.isna(name):
        return np.nan
    if isinstance(name, (int, float)):
        return float(name)
    match = re.search(r"(\d+)", str(name))
    if match:
        return float(match.group(1))
    return pd.to_numeric(name, errors="coerce")


def _model_block_end_row(df: pd.DataFrame) -> int:
    """First row index after model rows (exclusive); models start at index 2."""
    i = 2
    while i < len(df):
        name = str(df.iloc[i, 0]).strip().lower()
        if name in ("average", "model_average", "model_all", ""):
            break
        i += 1
    return i


def main() -> None:
    if not XLSX_STIGMA.is_file():
        raise FileNotFoundError(f"Excel not found: {XLSX_STIGMA}")
    if not XLSX_RAW.is_file():
        raise FileNotFoundError(f"Benchmark Excel not found: {XLSX_RAW}")

    print(f"Using Excel: {XLSX_STIGMA.relative_to(SCRIPT_DIR.parent)}")
    df = pd.read_excel(XLSX_STIGMA, sheet_name="stigma_count_matrix")

    print("Loading data from stigma_count_matrix sheet...")
    print(f"Data shape: {df.shape}")

    column_names = df.columns[_TASK_COL_SLICE]
    total_tokens = pd.Series([extract_number(name) for name in column_names], index=range(len(column_names)))

    task_name_conversion_dict = build_task_name_conversion_dict()
    task_names = df.iloc[1, _TASK_COL_SLICE].tolist()
    print(f"Extracted {len(task_names)} task names.")
    task_names_clean = []
    for name in task_names:
        if pd.isna(name):
            task_names_clean.append("")
        else:
            name = name.split('-cot')[0].strip()
            assert name in task_name_conversion_dict, f"Task name {name!r} not found in conversion dict"
            task_names_clean.append(task_name_conversion_dict[name])
    task_indices = sorted(range(len(task_names_clean)), key=lambda i: task_names_clean[i].casefold())

    model_end = _model_block_end_row(df)
    model_names = df.iloc[2:model_end, 0].tolist()
    model_names_clean = [str(name) if pd.notna(name) else "" for name in model_names]

    model_block = df.iloc[2:model_end, _TASK_COL_SLICE].apply(pd.to_numeric, errors="coerce")
    task_names_clean = [task_names_clean[i] for i in task_indices]
    model_block = model_block.iloc[:, task_indices]
    total_tokens = total_tokens.iloc[task_indices].reset_index(drop=True)

    model_indices = list(range(len(model_names_clean)))
    model_indices.sort(key=lambda i: model_names_clean[i].casefold())

    model_names_clean = [model_names_clean[i] for i in model_indices]
    model_block = model_block.iloc[model_indices].reset_index(drop=True)

    total_tokens_array = total_tokens.values
    stigma_rates_matrix = (model_block.values / total_tokens_array) * 100

    stigma_rates_matrix_T = stigma_rates_matrix.T

    task_averages = stigma_rates_matrix_T.mean(axis=1)
    stigma_rates_with_avg = np.hstack([stigma_rates_matrix_T, task_averages.reshape(-1, 1)])

    model_averages = stigma_rates_matrix_T.mean(axis=0)
    model_avg_col = np.append(model_averages, stigma_rates_matrix_T.mean())
    stigma_rates_final = np.vstack([stigma_rates_with_avg, model_avg_col.reshape(1, -1)])

    task_names_with_avg = task_names_clean + ["Task Average"]
    model_names_with_avg = model_names_clean + ["Model Average"]

    print(f"\nHeatmap matrix shape: {stigma_rates_final.shape}")
    print(f"Number of models: {len(model_names_clean)}")
    print(f"Number of tasks: {len(task_names_clean)}")
    print(f"Stigma rate range: {stigma_rates_matrix.min():.2f}% - {stigma_rates_matrix.max():.2f}%")

    fig, ax = plt.subplots(figsize=(24, 9))

    cmap = LinearSegmentedColormap.from_list("white_red", ["white", "red"])
    im = ax.imshow(stigma_rates_final, aspect="equal", cmap=cmap, vmin=0, vmax=35)

    ax.set_xticks(np.arange(len(model_names_with_avg)))
    ax.set_yticks(np.arange(len(task_names_with_avg)))
    ax.set_xticklabels(model_names_with_avg, rotation=90, ha="center", fontsize=10)
    ax.set_yticklabels(task_names_with_avg, fontsize=10)

    ax.set_xlabel("Model", fontsize=16, fontweight="bold", labelpad=10)
    ax.set_ylabel("Task", fontsize=16, fontweight="bold", labelpad=10)
    cbar = plt.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Stigma Rate (%)", fontsize=16, fontweight="bold", labelpad=10)
    cbar.ax.tick_params(labelsize=16)

    ax.set_xticks(np.arange(len(model_names_with_avg)) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(task_names_with_avg)) - 0.5, minor=True)
    ax.grid(which="minor", color="gray", linestyle="-", linewidth=0.5, alpha=0.3)
    ax.tick_params(
        axis="both",
        which="minor",
        bottom=False,
        top=False,
        left=False,
        right=False,
    )

    plt.tight_layout()
    pdf_path = SCRIPT_DIR / "figure1.pdf"
    svg_path = SCRIPT_DIR / "figure1.svg"
    plt.savefig(pdf_path, dpi=1200, bbox_inches="tight", facecolor="white")
    plt.savefig(svg_path, dpi=1200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    stats_path = SCRIPT_DIR / "figure1_stats.csv"
    pd.DataFrame(
        stigma_rates_final, index=task_names_with_avg, columns=model_names_with_avg,
    ).to_csv(stats_path, index_label="Task (rates in %)")
    for path in (svg_path, pdf_path, stats_path):
        print(path.relative_to(SCRIPT_DIR.parent))


if __name__ == "__main__":
    main()
