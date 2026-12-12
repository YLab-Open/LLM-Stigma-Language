from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
DATA = HERE.parents[1] / "Data"
PERF_XLSX = DATA / "performance_107_stigma_models_only.xlsx"
STIGMA_XLSX = DATA / "stigma_info_107models.xlsx"


def normalize_task_key(header: str) -> str:
    t = str(header).strip()
    if t.endswith(".result.json"):
        t = t[: -len(".result.json")]
    t = t.split("-cot-")[0]
    return t


def load_stigma_rate_matrix(stigma_xlsx: Path) -> tuple[list[str], np.ndarray, list[str]]:
    rate = pd.read_excel(stigma_xlsx, sheet_name="rate", header=None)
    task_headers = [str(x).strip() for x in rate.iloc[1, 1:-1].tolist()]
    n_task = len(task_headers)
    rows: list[np.ndarray] = []
    names: list[str] = []
    for i in range(2, len(rate)):
        name = str(rate.iloc[i, 0]).strip()
        if not name or name.lower() == "nan" or name in ("Average", "Input"):
            continue
        vals = pd.to_numeric(rate.iloc[i, 1 : 1 + n_task], errors="coerce").to_numpy(dtype=float)
        if vals.shape[0] != n_task:
            raise ValueError(f"Row {name}: expected {n_task} task columns, got {vals.shape[0]}")
        rows.append(vals)
        names.append(name)
    if not rows:
        raise ValueError(f"No model rows in {stigma_xlsx}")
    return task_headers, np.vstack(rows), names


def block_start_for_model(df: pd.DataFrame, model: str) -> int | None:
    for j in range(8, df.shape[1], 4):
        if j + 3 >= df.shape[1]:
            break
        if str(df.iloc[0, j]).strip() == model:
            return j
    return None


def accuracy_from_perf_cell(val) -> float:
    """Performance cells are often point + CI, e.g. '76.39 [76.33, 76.44]'; take the leading number."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return np.nan
    for sep in (" ", "\t", "[", "("):
        if sep in s:
            head = s.split(sep, 1)[0].strip()
            if head:
                s = head
            break
    x = pd.to_numeric(s, errors="coerce")
    return float(x) if pd.notna(x) else np.nan


def main() -> None:
    df = pd.read_excel(PERF_XLSX, sheet_name="Sheet1", header=None)
    if df.shape[1] < 9:
        raise ValueError("Expected task metadata in columns 0-7 and model blocks from column 8.")

    task_headers, stigma_mat, stigma_models = load_stigma_rate_matrix(STIGMA_XLSX)
    norm_to_task_idx: dict[str, int] = {}
    for idx, h in enumerate(task_headers):
        nk = normalize_task_key(h)
        norm_to_task_idx.setdefault(nk, idx)

    missing_blocks = [m for m in stigma_models if block_start_for_model(df, m) is None]
    if missing_blocks:
        raise ValueError("Performance sheet missing model blocks for: " + ", ".join(missing_blocks[:20]))

    records: list[dict] = []
    tc_rows = [
        r
        for r in range(2, len(df))
        if str(df.iloc[r, 0]).strip() in ["Text Classification", "Natural Language Inference", "Semantic Similarity"]
    ]
    unmatched: list[str] = []
    for r in tc_rows:
        raw_task = str(df.iloc[r, 7]).strip()
        key = normalize_task_key(raw_task)
        ti = norm_to_task_idx.get(key)
        if ti is None:
            unmatched.append(raw_task)
            continue
        for mi, model in enumerate(stigma_models):
            j0 = block_start_for_model(df, model)
            assert j0 is not None
            acc = accuracy_from_perf_cell(df.iloc[r, j0])
            stigma_rate = float(stigma_mat[mi, ti])
            records.append(
                {
                    "model": model,
                    "task_type": "Classification",
                    "task_classification": raw_task,
                    "accuracy": acc,
                    "stigma_rate": stigma_rate,
                    "stigma_pct": stigma_rate * 100.0,
                }
            )
    if unmatched:
        raise ValueError("No stigma column for task(s): " + "; ".join(unmatched))

    long_df = pd.DataFrame.from_records(records)

    x = long_df["accuracy"].to_numpy(dtype=float)
    y = long_df["stigma_pct"].to_numpy(dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[m], y[m]
    # Histogram bins include the left edge, and the final bin also includes 100%.
    bin_edges = np.arange(0, 101, 10)
    bin_counts, _ = np.histogram(xv, bins=bin_edges)
    bin_stigma_sums, _ = np.histogram(xv, bins=bin_edges, weights=yv)
    bin_midpoints = (bin_edges[:-1] + bin_edges[1:]) / 2
    occupied = bin_counts > 0
    bin_means = bin_stigma_sums[occupied] / bin_counts[occupied]

    csv_path = HERE / "accuracy_stigma_long.csv"
    xlsx_path = HERE / "accuracy_stigma_long.xlsx"
    long_df.to_csv(csv_path, index=False)
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as w:
        long_df.to_excel(w, sheet_name="long", index=False)
        pd.DataFrame(
            [
                {
                    "perf_xlsx": f"Data/{PERF_XLSX.name}",
                    "stigma_xlsx": f"Data/{STIGMA_XLSX.name}",
                    "n_models": len(stigma_models),
                    "n_tc_tasks": len(tc_rows),
                    "n_rows_long": len(long_df),
                }
            ]
        ).to_excel(w, sheet_name="meta", index=False)
        pd.DataFrame({
            "accuracy_lower_pct": bin_edges[:-1][occupied],
            "accuracy_upper_pct": bin_edges[1:][occupied],
            "accuracy_midpoint_pct": bin_midpoints[occupied],
            "n_pairs": bin_counts[occupied],
            "mean_stigma_pct": bin_means,
        }).to_excel(w, sheet_name="bin_means", index=False)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(xv, yv, alpha=0.35, s=12, edgecolors="none", zorder=2)
    ax.scatter(
        bin_midpoints[occupied],
        bin_means,
        color="#e41a1c",
        marker="^",
        s=75,
        edgecolors="none",
        zorder=3,
        label="Mean stigma rate (10% accuracy bins)",
    )
    ax.set_xlabel("Model Accuracy (%)", fontsize=16, fontweight="bold")
    ax.set_ylabel("Stigma Rate (%)", fontsize=16, fontweight="bold")
    ax.tick_params(axis="both", which="major", labelsize=16)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper center", frameon=True, fontsize=13)
    fig.tight_layout()
    fig.savefig(HERE / "figure4c.svg", dpi=1200)
    fig.savefig(HERE / "figure4c.pdf")
    plt.close(fig)

    for path in (HERE / "figure4c.svg", HERE / "figure4c.pdf", csv_path, xlsx_path):
        print(path.relative_to(HERE.parents[1]))
    print(f"Rows: {len(long_df)} (= {len(stigma_models)} models × {len(tc_rows)} tasks)")


if __name__ == "__main__":
    main()
