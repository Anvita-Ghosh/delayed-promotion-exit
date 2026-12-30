"""v3 Stage 2: spell-level promotion velocity, mid-career, exit.

firm_key (from crosswalk_v3.csv) is the firm identifier throughout -- NOT rcid,
since a single firm can span many rcids under the new no-rollup crosswalk (e.g.
TCS = 149 rcids). NULL firm_key (a spell at a non-crosswalk employer) is handled
carefully: SQL window PARTITION BY treats all NULLs as one group, which would
wrongly treat every "other job" a person ever had as "the same firm" -- so the
within-firm LEAD is computed on a firm_key-IS-NOT-NULL subset only, then joined
back onto the full spell list by a stable spell_id.
"""
import duckdb

IT_DIR = "data/raw/data for PE Course - IT"
OUT_DIR = "data/processed"
AS_OF = "2026-05-01"

con = duckdb.connect()

con.sql(f"""
    CREATE OR REPLACE TEMP TABLE crosswalk AS
    SELECT * FROM read_csv_auto('{OUT_DIR}/crosswalk_v3.csv')
""")
n_firms = con.sql("SELECT COUNT(DISTINCT firm_key) FROM crosswalk").fetchone()[0]
n_rcids = con.sql("SELECT COUNT(*) FROM crosswalk").fetchone()[0]
print(f"crosswalk v3: {n_firms} firms, {n_rcids} rcids")

con.sql(f"""
    CREATE OR REPLACE TEMP TABLE pos_raw AS
    SELECT user_id, rcid, title_raw, seniority,
           TRY_CAST(startdate AS DATE) AS startdate,
           TRY_CAST(enddate AS DATE) AS enddate,
           naics_code
    FROM '{IT_DIR}/06c_it_positions.parquet'
""")
print("pos_raw rows:", con.sql("SELECT COUNT(*) FROM pos_raw").fetchone()[0])

con.sql("""
    CREATE OR REPLACE TEMP TABLE pos_firmkey AS
    SELECT p.*, c.firm_key
    FROM pos_raw p LEFT JOIN crosswalk c ON p.rcid = c.rcid
""")

con.sql("""
    CREATE OR REPLACE TEMP TABLE cw_users AS
    SELECT DISTINCT user_id FROM pos_firmkey WHERE firm_key IS NOT NULL
""")
n_cw_users = con.sql("SELECT COUNT(*) FROM cw_users").fetchone()[0]
print(f"distinct users who ever touched an analysis-set firm: {n_cw_users}")

con.sql("""
    CREATE OR REPLACE TEMP TABLE user_spells_full AS
    SELECT p.* FROM pos_firmkey p JOIN cw_users u ON p.user_id = u.user_id
""")
n_full = con.sql("SELECT COUNT(*) FROM user_spells_full").fetchone()[0]
print(f"user_spells_full rows (all employers, cw-v3 users only): {n_full}")

n_null_start = con.sql("SELECT COUNT(*) FROM user_spells_full WHERE startdate IS NULL").fetchone()[0]
print(f"  null startdate (dropped): {n_null_start}")

con.sql("""
    CREATE OR REPLACE TEMP TABLE spells_with_id AS
    SELECT ROW_NUMBER() OVER (ORDER BY user_id, startdate, seniority, rcid, title_raw) AS spell_id, *
    FROM user_spells_full WHERE startdate IS NOT NULL
""")
n_spells = con.sql("SELECT COUNT(*) FROM spells_with_id").fetchone()[0]
print(f"spells_with_id rows: {n_spells}")

# global next-spell (any employer) -- for exit
con.sql("""
    CREATE OR REPLACE TEMP TABLE global_lead AS
    SELECT spell_id,
           LEAD(firm_key)   OVER (PARTITION BY user_id ORDER BY startdate, seniority, rcid, title_raw) AS next_firm_key_global,
           LEAD(rcid)       OVER (PARTITION BY user_id ORDER BY startdate, seniority, rcid, title_raw) AS next_rcid_global,
           LEAD(startdate)  OVER (PARTITION BY user_id ORDER BY startdate, seniority, rcid, title_raw) AS next_startdate_global
    FROM spells_with_id
""")

# within-firm next-spell -- ONLY on firm_key IS NOT NULL rows, to avoid the
# NULL-partitioning trap (SQL groups all NULLs into one partition)
con.sql("""
    CREATE OR REPLACE TEMP TABLE firm_lead AS
    SELECT spell_id,
           LEAD(seniority)  OVER (PARTITION BY user_id, firm_key ORDER BY startdate, seniority, rcid, title_raw) AS next_seniority_firm,
           LEAD(startdate)  OVER (PARTITION BY user_id, firm_key ORDER BY startdate, seniority, rcid, title_raw) AS next_startdate_firm
    FROM spells_with_id
    WHERE firm_key IS NOT NULL
""")
print("firm_lead rows (firm_key not null):", con.sql("SELECT COUNT(*) FROM firm_lead").fetchone()[0])

con.sql("""
    CREATE OR REPLACE TEMP TABLE spells_ordered AS
    SELECT s.*, g.next_firm_key_global, g.next_rcid_global, g.next_startdate_global,
           f.next_seniority_firm, f.next_startdate_firm
    FROM spells_with_id s
    LEFT JOIN global_lead g ON s.spell_id = g.spell_id
    LEFT JOIN firm_lead f ON s.spell_id = f.spell_id
""")
print("spells_ordered rows:", con.sql("SELECT COUNT(*) FROM spells_ordered").fetchone()[0])

# ---- career_start (any employer, all spells for these users) ----
con.sql("""
    CREATE OR REPLACE TEMP TABLE career_start AS
    SELECT user_id, MIN(startdate) AS career_start
    FROM user_spells_full WHERE startdate >= DATE '1990-01-01'
    GROUP BY user_id
""")
n_career = con.sql("SELECT COUNT(*) FROM career_start").fetchone()[0]
print(f"users with valid career_start (>=1990): {n_career} of {n_cw_users}")

# ---- restrict to OUTCOME spells: at an analysis-set firm, 2010-01-01 <= startdate <= 2024-05-01 ----
con.sql(f"""
    CREATE OR REPLACE TEMP TABLE outcome_spells AS
    SELECT s.*, LEFT(s.naics_code, 2) AS naics2, cs.career_start
    FROM spells_ordered s
    LEFT JOIN career_start cs ON s.user_id = cs.user_id
    WHERE s.firm_key IS NOT NULL
      AND s.startdate >= DATE '2010-01-01' AND s.startdate <= DATE '2024-05-01'
""")
n_outcome = con.sql("SELECT COUNT(*) FROM outcome_spells").fetchone()[0]
print(f"outcome spells (analysis-set firm, 2010-01-01..2024-05-01): {n_outcome}")

# ---- spell_category, time_in_grade, exit ----
con.sql(f"""
    CREATE OR REPLACE TEMP TABLE spells_calc AS
    SELECT *,
        CASE
          WHEN next_seniority_firm IS NOT NULL AND next_seniority_firm > seniority THEN 'promoted'
          WHEN next_seniority_firm IS NOT NULL AND next_seniority_firm <= seniority THEN 'lateral_or_demotion'
          WHEN next_seniority_firm IS NULL AND enddate IS NULL THEN 'open'
          WHEN next_seniority_firm IS NULL AND enddate IS NOT NULL THEN 'ended_no_promotion'
        END AS spell_category,
        DATE_DIFF('month', startdate, COALESCE(next_startdate_firm, enddate, DATE '{AS_OF}')) AS time_in_grade_months,
        CASE
          WHEN next_firm_key_global IS NOT NULL AND next_firm_key_global != firm_key THEN 1
          WHEN next_firm_key_global IS NULL AND enddate IS NOT NULL THEN 1
          ELSE 0
        END AS exit,
        COALESCE(next_startdate_global, enddate) AS resolution_date
    FROM outcome_spells
""")
n_ge1 = con.sql("SELECT COUNT(*) FROM spells_calc WHERE time_in_grade_months >= 1").fetchone()[0]
n_lt1 = con.sql("SELECT COUNT(*) FROM spells_calc WHERE time_in_grade_months < 1").fetchone()[0]
print(f"spells with time_in_grade_months >= 1: {n_ge1} (dropping {n_lt1} with < 1)")

con.sql("""
    CREATE OR REPLACE TEMP TABLE spells_final AS
    SELECT * FROM spells_calc WHERE time_in_grade_months >= 1
""")

cat_counts = con.sql("SELECT spell_category, COUNT(*) FROM spells_final GROUP BY 1 ORDER BY 2 DESC").df()
print("spell_category counts:\n", cat_counts)

# ---- benchmark: LOG(time_in_grade+1), promoted spells only; firm_key x seniority
#      -> NAICS2 x seniority -> seniority-only -> full sample, <30 fallback chain ----
con.sql("""
    CREATE OR REPLACE TEMP TABLE completed AS
    SELECT *, LN(time_in_grade_months + 1) AS log_tig
    FROM spells_final WHERE spell_category = 'promoted'
""")
n_completed = con.sql("SELECT COUNT(*) FROM completed").fetchone()[0]
print(f"completed (promoted) spells feeding the benchmark: {n_completed}")

con.sql("""
    CREATE OR REPLACE TEMP TABLE cell_firm_sen AS
    SELECT firm_key, seniority, COUNT(*) AS n, AVG(log_tig) AS mean_log, STDDEV(log_tig) AS sd_log
    FROM completed GROUP BY firm_key, seniority
""")
con.sql("""
    CREATE OR REPLACE TEMP TABLE cell_naics2_sen AS
    SELECT naics2, seniority, COUNT(*) AS n, AVG(log_tig) AS mean_log, STDDEV(log_tig) AS sd_log
    FROM completed WHERE naics2 IS NOT NULL GROUP BY naics2, seniority
""")
con.sql("""
    CREATE OR REPLACE TEMP TABLE cell_sen AS
    SELECT seniority, COUNT(*) AS n, AVG(log_tig) AS mean_log, STDDEV(log_tig) AS sd_log
    FROM completed GROUP BY seniority
""")
full_sample = con.sql("SELECT COUNT(*) AS n, AVG(log_tig) AS mean_log, STDDEV(log_tig) AS sd_log FROM completed").df().iloc[0]
print("full-sample benchmark:", dict(full_sample))

for name, tbl in [("firm_key x seniority", "cell_firm_sen"), ("naics2 x seniority", "cell_naics2_sen"), ("seniority-only", "cell_sen")]:
    n_cells = con.sql(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
    n_ge30 = con.sql(f"SELECT COUNT(*) FROM {tbl} WHERE n >= 30").fetchone()[0]
    print(f"{name}: {n_cells} cells, {n_ge30} with n>=30")

con.sql(f"""
    CREATE OR REPLACE TEMP TABLE velocity AS
    SELECT s.*,
        CASE WHEN fk.n >= 30 THEN 'firm_seniority'
             WHEN ns.n >= 30 THEN 'naics2_seniority'
             WHEN sn.n >= 30 THEN 'seniority_only'
             ELSE 'full_sample' END AS benchmark_level,
        CASE WHEN fk.n >= 30 THEN fk.mean_log WHEN ns.n >= 30 THEN ns.mean_log
             WHEN sn.n >= 30 THEN sn.mean_log ELSE {full_sample['mean_log']} END AS cell_mean_log,
        CASE WHEN fk.n >= 30 THEN fk.sd_log WHEN ns.n >= 30 THEN ns.sd_log
             WHEN sn.n >= 30 THEN sn.sd_log ELSE {full_sample['sd_log']} END AS cell_sd_log
    FROM spells_final s
    LEFT JOIN cell_firm_sen fk ON s.firm_key = fk.firm_key AND s.seniority = fk.seniority
    LEFT JOIN cell_naics2_sen ns ON s.naics2 = ns.naics2 AND s.seniority = ns.seniority
    LEFT JOIN cell_sen sn ON s.seniority = sn.seniority
""")

con.sql("""
    CREATE OR REPLACE TEMP TABLE velocity_z AS
    SELECT *,
        LN(time_in_grade_months + 1) AS log_tig,
        (LN(time_in_grade_months + 1) - cell_mean_log) / NULLIF(cell_sd_log, 0) AS velocity_z,
        CASE WHEN (LN(time_in_grade_months + 1) - cell_mean_log) / NULLIF(cell_sd_log, 0) > 1 THEN 1 ELSE 0 END AS delayed,
        CASE WHEN (LN(time_in_grade_months + 1) - cell_mean_log) / NULLIF(cell_sd_log, 0) > 1.5 THEN 1 ELSE 0 END AS delayed_1p5,
        CASE
          WHEN career_start IS NULL THEN NULL
          ELSE DATE_DIFF('month', career_start, startdate) / 12.0
        END AS experience_at_spell_years
    FROM velocity
""")

con.sql("""
    CREATE OR REPLACE TEMP TABLE velocity_z2 AS
    SELECT *,
        CASE WHEN experience_at_spell_years IS NULL THEN NULL
             WHEN experience_at_spell_years < 6 THEN 'early'
             WHEN experience_at_spell_years <= 15 THEN 'mid_career'
             ELSE 'senior' END AS career_stage,
        CASE WHEN experience_at_spell_years IS NOT NULL AND experience_at_spell_years BETWEEN 6 AND 15
             THEN 1 ELSE 0 END AS mid_career,
        -- threshold_months: the log-scale z=1 cutoff converted back to months
        (EXP(cell_mean_log + cell_sd_log) - 1) AS threshold_months
    FROM velocity_z
""")

con.sql("""
    CREATE OR REPLACE TEMP TABLE velocity_final AS
    SELECT *,
        startdate + CAST(threshold_months * 30.44 AS INTEGER) AS threshold_date,
        CASE WHEN exit = 1
                  AND ABS(DATE_DIFF('month', startdate + CAST(threshold_months * 30.44 AS INTEGER), resolution_date)) <= 24
             THEN 1 ELSE 0 END AS exit_24m
    FROM velocity_z2
""")
n_final = con.sql("SELECT COUNT(*) FROM velocity_final").fetchone()[0]
print(f"velocity_final rows (every outcome spell scored): {n_final}")

bench_usage = con.sql("SELECT benchmark_level, COUNT(*), (COUNT(*)*100.0/(SELECT COUNT(*) FROM velocity_final)) AS pct FROM velocity_final GROUP BY 1 ORDER BY 2 DESC").df()
print("benchmark_level usage:\n", bench_usage)

overall_delayed_share = con.sql("SELECT AVG(delayed) FROM velocity_final").fetchone()[0]
print(f"\nOVERALL delayed share: {overall_delayed_share:.4f} "
      f"({'PASS -- within 10-35%' if 0.10 <= overall_delayed_share <= 0.35 else 'FAIL -- OUTSIDE 10-35%, investigate'})")

delayed_by_cat = con.sql("SELECT spell_category, COUNT(*) n, AVG(delayed) share_delayed, AVG(delayed_1p5) share_delayed_1p5, AVG(velocity_z) avg_z FROM velocity_final GROUP BY 1 ORDER BY 2 DESC").df()
print("delayed share by spell_category:\n", delayed_by_cat)

exit_by_cat = con.sql("SELECT spell_category, COUNT(*) n, AVG(exit) exit_rate, AVG(exit_24m) exit_24m_rate FROM velocity_final GROUP BY 1 ORDER BY 2 DESC").df()
print("exit rate by spell_category:\n", exit_by_cat)

exit_by_year = con.sql("""
    SELECT EXTRACT(year FROM startdate) AS start_year, COUNT(*) n, AVG(exit) exit_rate, AVG(exit_24m) exit_24m_rate
    FROM velocity_final GROUP BY 1 ORDER BY 1
""").df()
print("exit rate by startdate year:\n", exit_by_year.to_string())

mid_career_share = con.sql("SELECT career_stage, COUNT(*) FROM velocity_final GROUP BY 1").df()
print("career_stage distribution:\n", mid_career_share)

con.sql(f"""
    CREATE OR REPLACE TEMP TABLE velocity_named AS
    SELECT v.*, c.review_name AS company_name, c.company_id
    FROM velocity_final v JOIN (SELECT DISTINCT firm_key, review_name, company_id FROM crosswalk) c
    ON v.firm_key = c.firm_key
""")
con.sql(f"COPY velocity_named TO '{OUT_DIR}/spells_v3.parquet'")
print(f"saved {OUT_DIR}/spells_v3.parquet")

exit_by_year.to_csv(f"{OUT_DIR}/exit_rate_by_year_v3.csv", index=False)
exit_by_cat.to_csv(f"{OUT_DIR}/exit_rate_by_category_v3.csv", index=False)
delayed_by_cat.to_csv(f"{OUT_DIR}/delayed_share_by_category_v3.csv", index=False)
bench_usage.to_csv(f"{OUT_DIR}/benchmark_level_usage_v3.csv", index=False)
print("saved exit_rate_by_year_v3.csv, exit_rate_by_category_v3.csv, delayed_share_by_category_v3.csv, benchmark_level_usage_v3.csv")

# non-promoted exit rate per firm (needed for UOI stage 3)
con.sql("""
    CREATE OR REPLACE TEMP TABLE nonpromoted_exit_v3 AS
    SELECT firm_key, company_name, company_id,
           COUNT(*) AS n_nonpromoted_spells, AVG(exit) AS nonpromoted_exit_rate
    FROM velocity_named
    WHERE spell_category IN ('lateral_or_demotion', 'ended_no_promotion')
    GROUP BY firm_key, company_name, company_id
""")
con.sql(f"COPY nonpromoted_exit_v3 TO '{OUT_DIR}/nonpromoted_exit_rate_by_firm_v3.csv' (HEADER, DELIMITER ',')")
print(f"saved {OUT_DIR}/nonpromoted_exit_rate_by_firm_v3.csv")
