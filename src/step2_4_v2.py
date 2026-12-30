"""Steps 2-4 v2: delay on ALL spells (log-scale benchmark), time-varying
mid-career, and exit reported by spell_category and by startdate year.

Uses crosswalk_v2.csv (26 firms) built by step1_crosswalk_v2.py.
"""
import duckdb

IT_DIR = "data/raw/data for PE Course - IT"
OUT_DIR = "data/processed"
AS_OF = "2026-05-01"

con = duckdb.connect()

con.sql(f"""
    CREATE OR REPLACE TEMP TABLE rcid_parent AS
    SELECT rcid, COALESCE(ultimate_parent_rcid, rcid) AS parent_rcid
    FROM '{IT_DIR}/06c_it_company_ref.parquet'
""")

con.sql(f"""
    CREATE OR REPLACE TEMP TABLE crosswalk AS
    SELECT * FROM read_csv_auto('{OUT_DIR}/crosswalk_v2.csv')
""")
n_cw = con.sql("SELECT COUNT(*) FROM crosswalk").fetchone()[0]
print(f"crosswalk v2 firms loaded: {n_cw}")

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
    CREATE OR REPLACE TEMP TABLE pos_parent AS
    SELECT p.*, rp.parent_rcid FROM pos_raw p LEFT JOIN rcid_parent rp ON p.rcid = rp.rcid
""")

con.sql("""
    CREATE OR REPLACE TEMP TABLE cw_users AS
    SELECT DISTINCT p.user_id FROM pos_parent p JOIN crosswalk c ON p.parent_rcid = c.parent_rcid
""")
n_cw_users = con.sql("SELECT COUNT(*) FROM cw_users").fetchone()[0]
print(f"distinct users who ever touched a crosswalk v2 firm: {n_cw_users}")

con.sql("""
    CREATE OR REPLACE TEMP TABLE user_spells_full AS
    SELECT p.* FROM pos_parent p JOIN cw_users u ON p.user_id = u.user_id
""")
n_full = con.sql("SELECT COUNT(*) FROM user_spells_full").fetchone()[0]
print(f"user_spells_full rows (all employers, cw v2 users only): {n_full}")
n_null_start = con.sql("SELECT COUNT(*) FROM user_spells_full WHERE startdate IS NULL").fetchone()[0]
print(f"  of which null startdate (dropped from ordering): {n_null_start}")

con.sql("""
    CREATE OR REPLACE TEMP TABLE spells_ordered AS
    SELECT *,
           LEAD(parent_rcid) OVER (PARTITION BY user_id ORDER BY startdate, seniority, rcid, title_raw) AS next_parent_rcid_global,
           LEAD(seniority)   OVER (PARTITION BY user_id, parent_rcid ORDER BY startdate, seniority, rcid, title_raw) AS next_seniority_firm,
           LEAD(startdate)   OVER (PARTITION BY user_id, parent_rcid ORDER BY startdate, seniority, rcid, title_raw) AS next_startdate_firm
    FROM user_spells_full
    WHERE startdate IS NOT NULL
""")
print("spells_ordered rows:", con.sql("SELECT COUNT(*) FROM spells_ordered").fetchone()[0])

# ---------- Step 3 v2: career_start per user (time-varying mid-career uses this) ----------
con.sql("""
    CREATE OR REPLACE TEMP TABLE career_start AS
    SELECT user_id, MIN(startdate) AS career_start
    FROM user_spells_full
    WHERE startdate >= DATE '1990-01-01'
    GROUP BY user_id
""")
n_career = con.sql("SELECT COUNT(*) FROM career_start").fetchone()[0]
print(f"users with a valid career_start (>=1990): {n_career} of {n_cw_users}")

# ---------- Steps 2 & 4 v2: spell category, time_in_grade, exit ----------
con.sql(f"""
    CREATE OR REPLACE TEMP TABLE spells_full_calc AS
    SELECT ROW_NUMBER() OVER (ORDER BY s.user_id, s.startdate, s.seniority, s.rcid, s.title_raw) AS spell_id,
           s.user_id, s.parent_rcid, s.rcid, s.title_raw, s.seniority, s.startdate, s.enddate, s.naics_code,
           LEFT(s.naics_code, 2) AS naics2,
           cs.career_start,
           CASE
             WHEN cs.career_start IS NULL THEN NULL
             ELSE DATE_DIFF('month', cs.career_start, s.startdate) / 12.0
           END AS experience_at_spell_years,
           CASE
             WHEN s.next_seniority_firm IS NOT NULL AND s.next_seniority_firm > s.seniority THEN 'promoted'
             WHEN s.next_seniority_firm IS NOT NULL AND s.next_seniority_firm <= s.seniority THEN 'lateral_or_demotion'
             WHEN s.next_seniority_firm IS NULL AND s.enddate IS NULL THEN 'open'
             WHEN s.next_seniority_firm IS NULL AND s.enddate IS NOT NULL THEN 'ended_no_promotion'
           END AS spell_category,
           DATE_DIFF('month', s.startdate,
                     COALESCE(s.next_startdate_firm, s.enddate, DATE '{AS_OF}')) AS time_in_grade_months,
           CASE
             WHEN s.next_parent_rcid_global IS NOT NULL AND s.next_parent_rcid_global != s.parent_rcid THEN 1
             WHEN s.next_parent_rcid_global IS NULL AND s.enddate IS NOT NULL THEN 1
             ELSE 0
           END AS exit
    FROM spells_ordered s
    LEFT JOIN career_start cs ON s.user_id = cs.user_id
""")
n_calc = con.sql("SELECT COUNT(*) FROM spells_full_calc").fetchone()[0]
print(f"spells_full_calc rows (all cw-v2-user spells, any employer): {n_calc}")

con.sql("""
    CREATE OR REPLACE TEMP TABLE spells_cw_v2 AS
    SELECT s.* FROM spells_full_calc s JOIN crosswalk c ON s.parent_rcid = c.parent_rcid
""")
n_cw_spells = con.sql("SELECT COUNT(*) FROM spells_cw_v2").fetchone()[0]
print(f"spells at crosswalk v2 firms (any startdate): {n_cw_spells}")

con.sql("""
    CREATE OR REPLACE TEMP TABLE spells_cw_v2_2010 AS
    SELECT * FROM spells_cw_v2 WHERE startdate >= DATE '2010-01-01'
""")
n_2010 = con.sql("SELECT COUNT(*) FROM spells_cw_v2_2010").fetchone()[0]
print(f"spells at crosswalk v2 firms with startdate >= 2010-01-01: {n_2010} "
      f"(dropped {n_cw_spells - n_2010} pre-2010 spells)")

cat_counts = con.sql("SELECT spell_category, COUNT(*) FROM spells_cw_v2_2010 GROUP BY 1 ORDER BY 2 DESC").df()
print("spell_category counts (2010+ crosswalk-v2 spells):\n", cat_counts)

null_naics2 = con.sql("SELECT COUNT(*) FROM spells_cw_v2_2010 WHERE naics2 IS NULL").fetchone()[0]
print(f"null naics2: {null_naics2}")

# ---- benchmark: LOG(time_in_grade_months + 1), promoted spells only ----
con.sql("SELECT MIN(time_in_grade_months), MAX(time_in_grade_months) FROM spells_cw_v2_2010").df()
con.sql("""
    CREATE OR REPLACE TEMP TABLE completed AS
    SELECT *, LN(GREATEST(time_in_grade_months, 0) + 1) AS log_tig
    FROM spells_cw_v2_2010 WHERE spell_category = 'promoted'
""")
n_completed = con.sql("SELECT COUNT(*) FROM completed").fetchone()[0]
print(f"completed (promoted) spells feeding the log-scale benchmark: {n_completed}")

con.sql("""
    CREATE OR REPLACE TEMP TABLE cell_naics2_sen AS
    SELECT naics2, seniority, COUNT(*) AS n, AVG(log_tig) AS mean_log, STDDEV(log_tig) AS sd_log
    FROM completed WHERE naics2 IS NOT NULL GROUP BY naics2, seniority
""")
con.sql("""
    CREATE OR REPLACE TEMP TABLE cell_naics2 AS
    SELECT naics2, COUNT(*) AS n, AVG(log_tig) AS mean_log, STDDEV(log_tig) AS sd_log
    FROM completed WHERE naics2 IS NOT NULL GROUP BY naics2
""")
full_sample = con.sql("SELECT COUNT(*) AS n, AVG(log_tig) AS mean_log, STDDEV(log_tig) AS sd_log FROM completed").df().iloc[0]
print("full-sample log-scale benchmark:", dict(full_sample))

n_fine = con.sql("SELECT COUNT(*) FROM cell_naics2_sen").fetchone()[0]
n_fine_ge30 = con.sql("SELECT COUNT(*) FROM cell_naics2_sen WHERE n >= 30").fetchone()[0]
n_mid = con.sql("SELECT COUNT(*) FROM cell_naics2").fetchone()[0]
n_mid_ge30 = con.sql("SELECT COUNT(*) FROM cell_naics2 WHERE n >= 30").fetchone()[0]
print(f"naics2 x seniority cells: {n_fine} ({n_fine_ge30} >=30); naics2-only cells: {n_mid} ({n_mid_ge30} >=30)")

# ---- apply benchmark (with fallback) to EVERY spell (all categories) ----
con.sql(f"""
    CREATE OR REPLACE TEMP TABLE velocity AS
    SELECT s.*, LN(GREATEST(s.time_in_grade_months, 0) + 1) AS log_tig,
        CASE WHEN fine.n >= 30 THEN 'naics2_seniority'
             WHEN mid.n >= 30 THEN 'naics2_only'
             ELSE 'full_sample' END AS benchmark_level,
        CASE WHEN fine.n >= 30 THEN fine.mean_log WHEN mid.n >= 30 THEN mid.mean_log
             ELSE {full_sample['mean_log']} END AS cell_mean_log,
        CASE WHEN fine.n >= 30 THEN fine.sd_log WHEN mid.n >= 30 THEN mid.sd_log
             ELSE {full_sample['sd_log']} END AS cell_sd_log
    FROM spells_cw_v2_2010 s
    LEFT JOIN cell_naics2_sen fine ON s.naics2 = fine.naics2 AND s.seniority = fine.seniority
    LEFT JOIN cell_naics2 mid ON s.naics2 = mid.naics2
""")
con.sql("""
    CREATE OR REPLACE TEMP TABLE velocity_z AS
    SELECT *,
        (log_tig - cell_mean_log) / NULLIF(cell_sd_log, 0) AS velocity_z,
        CASE WHEN (log_tig - cell_mean_log) / NULLIF(cell_sd_log, 0) > 1 THEN 1 ELSE 0 END AS delayed,
        CASE WHEN experience_at_spell_years IS NOT NULL
                  AND experience_at_spell_years BETWEEN 6 AND 15 THEN 1 ELSE 0 END AS mid_career
    FROM velocity
""")
n_vel = con.sql("SELECT COUNT(*) FROM velocity_z").fetchone()[0]
print(f"velocity_z rows (ALL spell categories now scored): {n_vel}")

bench_usage = con.sql("SELECT benchmark_level, COUNT(*) FROM velocity_z GROUP BY 1").df()
print("benchmark_level usage:\n", bench_usage)

delayed_by_cat = con.sql("""
    SELECT spell_category, COUNT(*) n, AVG(delayed) share_delayed, AVG(velocity_z) avg_z
    FROM velocity_z GROUP BY 1 ORDER BY 2 DESC
""").df()
print("delayed share BY spell_category (all spells now scored):\n", delayed_by_cat)

mid_career_share = con.sql("SELECT AVG(mid_career), COUNT(*) FROM velocity_z WHERE experience_at_spell_years IS NOT NULL").df()
print("mid-career share (time-of-spell, among spells with a valid career_start):\n", mid_career_share)
n_no_career_start = con.sql("SELECT COUNT(*) FROM velocity_z WHERE experience_at_spell_years IS NULL").fetchone()[0]
print(f"spells with no valid career_start (mid_career left at 0/undefined): {n_no_career_start}")

# ---- exit rate by spell_category and by startdate year ----
exit_by_cat = con.sql("SELECT spell_category, COUNT(*) n, AVG(exit) exit_rate FROM velocity_z GROUP BY 1 ORDER BY 2 DESC").df()
print("exit rate by spell_category:\n", exit_by_cat)

exit_by_year = con.sql("""
    SELECT EXTRACT(year FROM startdate) AS start_year, COUNT(*) n, AVG(exit) exit_rate
    FROM velocity_z GROUP BY 1 ORDER BY 1
""").df()
print("exit rate by startdate year:\n", exit_by_year.to_string())
exit_by_year.to_csv(f"{OUT_DIR}/exit_rate_by_year_v2.csv", index=False)
exit_by_cat.to_csv(f"{OUT_DIR}/exit_rate_by_category_v2.csv", index=False)

con.sql("""
    CREATE OR REPLACE TEMP TABLE velocity_z_named AS
    SELECT v.*, c.company_id, c.review_name AS company_name
    FROM velocity_z v JOIN crosswalk c ON v.parent_rcid = c.parent_rcid
""")
con.sql(f"COPY velocity_z_named TO '{OUT_DIR}/promotion_velocity_v2.parquet'")
print(f"saved {OUT_DIR}/promotion_velocity_v2.parquet")

con.sql(f"COPY cell_naics2_sen TO '{OUT_DIR}/benchmark_cells_naics2_seniority_v2.csv' (HEADER, DELIMITER ',')")
con.sql(f"COPY cell_naics2 TO '{OUT_DIR}/benchmark_cells_naics2_v2.csv' (HEADER, DELIMITER ',')")
print("saved v2 benchmark cell tables")

# non-promoted exit rate per firm (still needed for UOI v2 component 4)
con.sql("""
    CREATE OR REPLACE TEMP TABLE nonpromoted_exit_v2 AS
    SELECT c.company_id, c.review_name AS company_name, c.parent_rcid,
           COUNT(*) AS n_nonpromoted_spells, AVG(v.exit) AS nonpromoted_exit_rate
    FROM velocity_z v JOIN crosswalk c ON v.parent_rcid = c.parent_rcid
    WHERE v.spell_category IN ('lateral_or_demotion', 'ended_no_promotion')
    GROUP BY c.company_id, c.review_name, c.parent_rcid
""")
print(con.sql("SELECT * FROM nonpromoted_exit_v2 ORDER BY nonpromoted_exit_rate DESC").df().to_string())
con.sql(f"COPY nonpromoted_exit_v2 TO '{OUT_DIR}/nonpromoted_exit_rate_by_firm_v2.csv' (HEADER, DELIMITER ',')")
print(f"saved {OUT_DIR}/nonpromoted_exit_rate_by_firm_v2.csv")
