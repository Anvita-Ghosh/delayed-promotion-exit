# Delayed Promotion, Up-or-Out Culture and Employee Exit

Personnel Economics course project by Anvita Ghosh and Twisha Agrawal.

**Question.** Is a delayed promotion followed by more exit in firms with a stronger up-or-out culture?

**Report:** [`report/report.pdf`](report/report.pdf) (LaTeX source alongside).

## Findings

- Delayed employees who are still at the firm leave *less* often than peers already promoted: 2.9 to 4.8 percentage points less over 24 months.
- We find no robust evidence that delay is followed by more exit in firms with a higher Up-or-Out Index (UOI). The interaction is positive in the original sample and negative in the larger rebuilt one. Neither is robust, and both depend on two very large firms.
- The index is calibrated on past exit and mostly reflects perceived job security. It has not been validated as a measure of up-or-out practice.

These are associations, not causal effects. Firm-level figures are estimates from online job histories and employee reviews, not official company statistics.

## Contents

| Path | What it is |
|---|---|
| `report/` | Final report, figures and generated tables |
| `v13/code/` | Final analysis: rebuilt sample, comparison with promoted peers, robustness checks, index checks |
| `v13/outputs/` | Results workbook (every estimate) and figures |
| `v12/code/` | Sample rebuild by threshold date; its results feed two tables and one figure panel |
| `src/` | Data build, index and regression code (v3 to v11) |

Used by the final report: `v3_stage1*`, `v3_stage2_spells`, `v3_stage3_uoi`, `v4_*`, `v5_common`, `v5_data`, `v5_reg`, `v5_stage0*`, `v5_stage1_uoi`, `v6_common`, all `v7_*`, `v8_common`, `v8_stage2_index` and `v8_stage7_export`. The other scripts in `src/` are earlier versions and side checks, kept for reference.

## Data

The data are not included. They are individual job histories and employee reviews that we cannot redistribute, so the code cannot be run from this repository alone. With access, place the files here:

- `data/raw/data for PE Course - IT/`: `06c_it_positions.parquet`, `06c_it_users.parquet`, `06c_it_company_ref.parquet`
- `data/raw/Dataset for PE - Employee reviews/`: `All_rev_combined.csv`
- `data/raw/data for PE - Firm Financials/`: `Companies_Identity.xlsx`

## Run order

From the repository root, with Python 3.9 and `pip install -r requirements.txt`:

1. Firm links and spells: `src/v3_stage1_crosswalk.py`, `v3_stage1b_longtail.py`, `v3_stage1c_finalize.py`, `v3_stage2_spells.py`, `v3_stage3_uoi.py`
2. Job families, promotion benchmarks and the index: `src/v5_run_all.py` (runs the v4 code)
3. Corrected exit coding, spell and hazard designs: `src/v7_run_all.py`
4. Index from 2017-18 reviews, used in one robustness row: `src/v8_run_all.py`
5. `mkdir -p v12/report/generated v13/report/generated`, then `v12/code/v12_analysis.py`, `v12/code/v12_tables.py`, `v13/code/v13_analysis.py`, `v13/code/deck_report_tables.py`, `v13/code/v13_tables.py`
6. `v13/code/final_report_table.py`
7. `cd report && tectonic -X compile report.tex` (the generated tables and figures are already in `report/`)
