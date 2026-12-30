"""v3 Stage 5 (tables): outputs/summary_tables_v3/*.csv"""
import duckdb
import pandas as pd
import numpy as np

OUT_DIR = "data/processed"
TBL_DIR = "outputs/summary_tables_v3"
IT_DIR = "data/raw/data for PE Course - IT"
REV_DIR = "data/raw/Dataset for PE - Employee Reviews"

con = duckdb.connect()

# ---- dataset_overview.csv ----
overview_rows = []
r = con.sql(f"""
    SELECT COUNT(*) AS n_rows, COUNT(DISTINCT rcid) firms, COUNT(DISTINCT user_id) people,
           MIN(TRY_CAST(startdate AS DATE)) min_date, MAX(TRY_CAST(startdate AS DATE)) max_date
    FROM '{IT_DIR}/06c_it_positions.parquet'
""").df().iloc[0]
overview_rows.append(["06c_it_positions.parquet", r["n_rows"], r["firms"], r["people"], str(r["min_date"]), str(r["max_date"])])

r = con.sql(f"SELECT COUNT(*) AS n_rows, COUNT(DISTINCT rcid) firms FROM '{IT_DIR}/06c_it_company_ref.parquet'").df().iloc[0]
overview_rows.append(["06c_it_company_ref.parquet", r["n_rows"], r["firms"], None, None, None])

r = con.sql(f"SELECT COUNT(*) AS n_rows, COUNT(DISTINCT user_id) people FROM '{IT_DIR}/06c_it_users.parquet'").df().iloc[0]
overview_rows.append(["06c_it_users.parquet", r["n_rows"], None, r["people"], None, None])

r = con.sql(f"""
    SELECT COUNT(*) AS n_rows, COUNT(DISTINCT company_id) firms, MIN(review_date) min_date, MAX(review_date) max_date
    FROM read_csv_auto('{REV_DIR}/All_rev_combined.csv')
""").df().iloc[0]
overview_rows.append(["All_rev_combined.csv", r["n_rows"], r["firms"], None, str(r["min_date"]), str(r["max_date"])])

crosswalk = pd.read_csv(f"{OUT_DIR}/crosswalk_v3.csv")
overview_rows.append(["crosswalk_v3.csv (analysis-set firms)", len(crosswalk), crosswalk.firm_key.nunique(), None, None, None])

spells = pd.read_parquet(f"{OUT_DIR}/spells_v3.parquet")
overview_rows.append(["spells_v3.parquet (scored spells)", len(spells), spells.firm_key.nunique(),
                       spells.user_id.nunique(), str(spells.startdate.min()), str(spells.startdate.max())])

mid = pd.read_parquet(f"{OUT_DIR}/analysis_sample_v3.parquet")
overview_rows.append(["analysis_sample_v3.parquet (mid-career)", len(mid), mid.firm_key.nunique(),
                       mid.user_id.nunique(), str(mid.startdate.min()), str(mid.startdate.max())])

overview_df = pd.DataFrame(overview_rows, columns=["source", "rows", "firms", "people", "min_date", "max_date"])
overview_df.to_csv(f"{TBL_DIR}/dataset_overview.csv", index=False)
print("dataset_overview.csv:")
print(overview_df.to_string(index=False))

# ---- feature_definitions.csv ----
features = [
    ("firm_key", "Firm identifier (brand- or fuzzy-matched name), NOT rcid or ultimate_parent_rcid", "crosswalk_v3.csv"),
    ("spell_category", "promoted / lateral_or_demotion / open / ended_no_promotion, from comparing a spell's seniority to the next spell at the same firm_key", "spells_v3.parquet"),
    ("time_in_grade_months", "Months from startdate to COALESCE(next same-firm startdate, enddate, 2026-05-01)", "spells_v3.parquet"),
    ("velocity_z", "(LOG(time_in_grade_months+1) - cell_mean_log) / cell_sd_log; cell = firm_key x seniority, falling back to NAICS2 x seniority, then seniority-only, then full sample when n<30", "spells_v3.parquet"),
    ("delayed", "1 if velocity_z > 1", "spells_v3.parquet"),
    ("delayed_1p5", "1 if velocity_z > 1.5 (robustness threshold)", "spells_v3.parquet"),
    ("experience_at_spell_years", "months(career_start -> this spell's startdate) / 12; career_start = MIN(startdate>=1990) per user over all employers", "spells_v3.parquet"),
    ("career_stage / mid_career", "early (<6y) / mid_career (6-15y) / senior (>15y) at the time of this spell", "spells_v3.parquet"),
    ("exit", "1 if next spell (any employer) is at a different firm_key, or no next spell and enddate is not null", "spells_v3.parquet"),
    ("exit_24m", "1 if exit=1 AND the resolution date (next spell's startdate, or this spell's enddate) falls within 24 months of the delay-threshold date (startdate + exp(cell_mean_log+cell_sd_log)-1 months)", "spells_v3.parquet"),
    ("UOI", "Equal-weight mean of 4 standardized (z-scored across 127 firms) components: -mean(rating_promotions, excl. 0), -mean(rating_job_security, excl. 0), share of dislikes_text hitting the keyword list, non-promoted exit rate", "uoi_v3.csv"),
    ("uoi_tercile", "Low/Mid/High tercile of UOI across the 127 analysis-set firms", "uoi_v3.csv"),
    ("nonpromoted_exit_rate", "Among lateral_or_demotion + ended_no_promotion spells at a firm, the share with exit=1", "nonpromoted_exit_rate_by_firm_v3.csv"),
    ("naics2", "2-digit NAICS sector code (LEFT(naics_code, 2))", "spells_v3.parquet, from 06c_it_positions.parquet"),
    ("benchmark_level", "Which fallback level supplied a spell's benchmark cell: firm_seniority / naics2_seniority / seniority_only / full_sample", "spells_v3.parquet"),
]
feat_df = pd.DataFrame(features, columns=["feature", "definition", "source_table"])
feat_df.to_csv(f"{TBL_DIR}/feature_definitions.csv", index=False)
print(f"\nfeature_definitions.csv: {len(feat_df)} rows")

# ---- firm_table.csv ----
firm_totals = crosswalk.groupby(["firm_key", "review_name", "review_count"], as_index=False).n_users.sum()
firm_spells = spells.groupby("firm_key").agg(n_spells=("spell_category", "size"), delayed_share=("delayed", "mean")).reset_index()
uoi = pd.read_csv(f"{OUT_DIR}/uoi_v3.csv")[["firm_key", "UOI", "uoi_tercile"]]

firm_table = firm_totals.merge(firm_spells, on="firm_key", how="left").merge(uoi, on="firm_key", how="left")
firm_table = firm_table.rename(columns={"n_users": "users", "review_count": "reviews"})
firm_table = firm_table[["firm_key", "users", "n_spells", "reviews", "delayed_share", "UOI", "uoi_tercile"]]
firm_table = firm_table.sort_values("users", ascending=False)
firm_table.to_csv(f"{TBL_DIR}/firm_table.csv", index=False)
print(f"\nfirm_table.csv: {len(firm_table)} rows")
print(firm_table.head(10).to_string(index=False))

# ---- descriptives.csv: means/SDs of every feature for mid-career sample, split by delayed ----
desc_cols = ["seniority", "time_in_grade_months", "velocity_z", "experience_at_spell_years",
             "exit", "exit_24m"]
desc_rows = []
for col in desc_cols:
    for d in [0, 1]:
        sub = mid.loc[mid.delayed == d, col]
        desc_rows.append([col, d, sub.mean(), sub.std(), sub.count()])
desc_df = pd.DataFrame(desc_rows, columns=["feature", "delayed", "mean", "sd", "n"])
desc_df.to_csv(f"{TBL_DIR}/descriptives.csv", index=False)
print(f"\ndescriptives.csv: {len(desc_df)} rows")
print(desc_df.to_string(index=False))
