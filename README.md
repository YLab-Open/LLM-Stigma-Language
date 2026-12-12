# LLM Stigma Language

This repository reproduces the figures for *Large Language Models Generate Stigmatizing Language During Reasoning Over Real-World Clinical Data*. The 14 standalone Python scripts read the published tables in `Data/`. Each script writes a manuscript SVG, a PDF of the same plot, and the corresponding statistics in its own directory.

The [Hugging Face dataset](https://huggingface.co/datasets/YLab-Open/LLMStigma) provides the prompts, model outputs, and reasoning traces for tasks that can be shared publicly. The plotting scripts run offline after installation. They require no model inference or access to the original clinical records.

## Installation

The scripts were tested on Linux with Python 3.11.9 and the package versions below. They run on a CPU. Figure 1 uses more memory than the other plots because it exports a 1,200 dpi heatmap.

From the repository root, create and activate a virtual environment with Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install \
  numpy==2.2.6 pandas==2.2.2 matplotlib==3.10.9 Pillow==10.4.0 \
  scipy==1.14.0 openpyxl==3.1.5 adjustText==1.4.0 statsmodels==0.14.5
```

On Windows, activate the environment with `.venv\Scripts\activate` and run the install command on one line. Allow a few minutes for installation. For headless execution on Linux, run `export MPLBACKEND=Agg` before plotting.

## Quick check

Run Figure 2A from the repository root.

```bash
python figure2/figure2a/figure2a.py
```

The script prints the paths of its three outputs.

```text
figure2/figure2a/figure2a_stats.txt
figure2/figure2a/figure2a.svg
figure2/figure2a/figure2a.pdf
```

With the bundled data, `figure2a_stats.txt` reports `models_n=107`, `total_pairs=3745`, and `nonzero_pairs=3148`. This example took about 7 seconds in the test environment, including Matplotlib startup.

## Reproduce the figures

Each script locates `Data/` relative to its own file. Run any command below independently from the repository root, or run the whole block to generate all 14 plots. Running a script again replaces its outputs. Figures 2C and 2D share one file.

```bash
python figure1/figure1.py
python figure2/figure2a/figure2a.py
python figure2/figure2b/figure2b.py
python figure2/figure2cd/figure2cd.py
python figure3/figure3a/figure3a.py
python figure3/figure3b/figure3b.py
python figure4/figure4a/figure4a.py
python figure4/figure4b/figure4b.py
python figure4/figure4c/figure4c.py
python figure5/figure5a/figure5a.py
python figure5/figure5b/figure5b.py
python supplementary/appendix1/figure_s1.py
python supplementary/appendix7/figure_s2.py
python supplementary/appendix8/figure_s3.py
```

### Inputs and outputs

All input filenames in this table are relative to `Data/`. The SVG and PDF use the same base name as the script. Generated files are written beside the script and are omitted from the repository.

| Figure | Input files | Figure files | Statistics |
| --- | --- | --- | --- |
| 1 | `stigma_info_107models.xlsx`, `Clinical Benchmark and LLM 107.xlsx` | `figure1.svg`, `figure1.pdf` | `figure1_stats.csv` |
| 2A | `stigma_info_107models.xlsx` | `figure2a.svg`, `figure2a.pdf` | `figure2a_stats.txt` |
| 2B | `stigma_info_107models.xlsx`, `Clinical Benchmark and LLM 107.xlsx` | `figure2b.svg`, `figure2b.pdf` | `figure2b_stats.txt` |
| 2C–D | `stigma_info_107models.xlsx`, `Clinical Benchmark and LLM 107.xlsx` | `figure2cd.svg`, `figure2cd.pdf` | `figure2cd_lollipop_data.xlsx` |
| 3A | `figure3a.xlsx` | `figure3a.svg`, `figure3a.pdf` | `figure3a_stats.csv` |
| 3B | `stigma_term_distribution_by_domain.csv` | `figure3b.svg`, `figure3b.pdf` | `figure3b_stats.csv` |
| 4A | `output_stigma_rate.csv` | `figure4a.svg`, `figure4a.pdf` | `figure4a_stats.csv` |
| 4B | `stigma_info_107models.xlsx` | `figure4b.svg`, `figure4b.pdf` | `figure4b_stats.txt` |
| 4C | `performance_107_stigma_models_only.xlsx`, `stigma_info_107models.xlsx` | `figure4c.svg`, `figure4c.pdf` | `accuracy_stigma_long.csv`, `accuracy_stigma_long.xlsx` |
| 5A | `output_stigma_rate.csv`, `output_stigma_rate_destigmatized.csv` | `figure5a.svg`, `figure5a.pdf` | `figure5a_stats.csv` |
| 5B | `CLF_CoT.csv`, `CLF_CoT_destigmatized.csv`, `EXT_CoT.csv`, `EXT_CoT_destigmatized.csv` | `figure5b.svg`, `figure5b.pdf` | `figure5b_stats.csv` |
| S1 (Appendix 1) | `stigma_info_107models.xlsx`, `Clinical Benchmark and LLM 107.xlsx` | `figure_s1.svg`, `figure_s1.pdf` | `figure_s1_stats.csv` |
| S2 (Appendix 7) | `figure3a.xlsx`, `output_stigma_density.csv` | `figure_s2.svg`, `figure_s2.pdf` | `figure_s2_stats.csv` |
| S3 (Appendix 8) | `output_stigma_rate.csv` | `figure_s3.svg`, `figure_s3.pdf` | `figure_s3_stats.csv` |

### Reading the statistics

- Figure 1 exports the displayed percentage matrix with task and model averages. Figure 2A summarizes the model–task pairs.
- Figures 2B and 2D group clinical applications and source document types represented by one unique dataset among English tasks into “Others”. The Figure 2C–D workbook includes the two panel summaries, task classifications, and run metadata. Figure S1 counts each task under every applicable label, so percentages within a panel may sum to more than 100%.
- Figures 3A and S2 share the model categories in the `Model_Level` sheet of `figure3a.xlsx`. Figure 3A reports two-sided Welch tests of stigma rates. Figure S2 calculates densities in terms per word and reports both raw and Holm-adjusted p-values for the three comparisons.
- Figure 3B reports term counts, proportions with 0.5 added to each count, log-transformed proportions, and medical-to-general log ratios.
- Figure 4A reports model sizes and rates. Figure 4B reports correlations and counts relative to the diagonal. Figure 4C exports the model–task observations and includes the means for 10-percentage-point accuracy bins in the workbook’s `bin_means` sheet.
- Figures 5A and 5B report values before and after destigmatization and the change in percentage points. Figure S3 reports the medical model’s rate minus the general model’s rate for each pair.

### Using other data

Keep a backup of `Data/` before substituting tables. Preserve the filenames, sheet names, column layouts, units, model identifiers, and task labels used by the relevant scripts. Several plots select specific models or validate the 107-model, 35-task design. If the study design changes, update those selections and checks before interpreting the results.

The supplied scripts start from the summary tables. They do not regenerate those tables from raw model outputs. For consistent rendering, use the tested package versions and Matplotlib’s default settings. Export timestamps and generated SVG element IDs can change between runs.
