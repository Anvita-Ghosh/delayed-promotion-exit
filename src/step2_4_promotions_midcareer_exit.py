"""Steps 2-4: promotion velocity/delayed, mid-career flag, exit indicator.

All three need each affected user's FULL job history (not just their spells at a
crosswalk firm), since career-start and "did they leave for a different firm" both
depend on employment outside the 14 tracked firms too. So we:
  1. rebuild rcid->parent_rcid (all 1.49M firms, not just crosswalk ones)
  2. find the set of users who have >=1 spell at a crosswalk firm
  3. pull ALL spells for those users, attach parent_rcid, and compute everything
     from that shared base table.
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
    SELECT * FROM read_csv_auto('{OUT_DIR}/crosswalk.csv')
""")
n_cw = con.sql("SELECT COUNT(*) FROM crosswalk").fetchone()[0]
print(f"crosswalk firms loaded: {n_cw}")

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
    SELECT p.*, rp.parent_rcid
    FROM pos_raw p
    LEFT JOIN rcid_parent rp ON p.rcid = rp.rcid
""")

# users who ever touched a crosswalk firm
con.sql("""
    CREATE OR REPLACE TEMP TABLE cw_users AS
    SELECT DISTINCT p.user_id
    FROM pos_parent p
    JOIN crosswalk c ON p.parent_rcid = c.parent_rcid
""")
n_cw_users = con.sql("SELECT COUNT(*) FROM cw_users").fetchone()[0]
print(f"distinct users who ever touched a crosswalk firm: {n_cw_users}")

# full spell history (any employer) for exactly those users
con.sql("""
    CREATE OR REPLACE TEMP TABLE user_spells_full AS
    SELECT p.*
    FROM pos_parent p
    JOIN cw_users u ON p.user_id = u.user_id
""")
n_full = con.sql("SELECT COUNT(*) FROM user_spells_full").fetchone()[0]
print(f"user_spells_full rows (all employers, cw users only): {n_full}")

n_null_start = con.sql("SELECT COUNT(*) FROM user_spells_full WHERE startdate IS NULL").fetchone()[0]
print(f"  of which null startdate (dropped from ordering): {n_null_start}")

con.sql("""
    CREATE OR REPLACE TEMP TABLE spells_ordered AS
    SELECT *,
           LEAD(parent_rcid) OVER (PARTITION BY user_id ORDER BY startdate, seniority, rcid, title_raw) AS next_parent_rcid_global,
           LEAD(startdate)   OVER (PARTITION BY user_id ORDER BY startdate, seniority, rcid, title_raw) AS next_startdate_global,
           LEAD(seniority)   OVER (PARTITION BY user_id, parent_rcid ORDER BY startdate, seniority, rcid, title_raw) AS next_seniority_firm,
           LEAD(startdate)   OVER (PARTITION BY user_id, parent_rcid ORDER BY startdate, seniority, rcid, title_raw) AS next_startdate_firm
    FROM user_spells_full
    WHERE startdate IS NOT NULL
""")
print("spells_ordered rows:", con.sql("SELECT COUNT(*) FROM spells_ordered").fetchone()[0])

# ---------- Step 3: mid-career ----------
con.sql("""
    CREATE OR REPLACE TEMP TABLE career_start AS
    SELECT user_id, MIN(startdate) AS career_start
    FROM user_spells_full
    WHERE startdate >= DATE '1990-01-01'
    GROUP BY user_id
""")
n_career = con.sql("SELECT COUNT(*) FROM career_start").fetchone()[0]
n_no_career = n_cw_users - n_career
print(f"users with a valid career_start (>=1990): {n_career} (dropped/no valid spell: {n_no_career})")

con.sql(f"""
    CREATE OR REPLACE TEMP TABLE midcareer AS
    SELECT user_id, career_start,
           DATE_DIFF('month', career_start, DATE '{AS_OF}') / 12.0 AS experience_years,
           CASE WHEN DATE_DIFF('month', career_start, DATE '{AS_OF}') / 12.0 BETWEEN 6 AND 15
                THEN 1 ELSE 0 END AS mid_career
    FROM career_start
""")
mc_counts = con.sql("SELECT mid_career, COUNT(*) FROM midcareer GROUP BY 1 ORDER BY 1").df()
print("mid_career counts:\n", mc_counts)
con.sql(f"COPY midcareer TO '{OUT_DIR}/midcareer.csv' (HEADER, DELIMITER ',')")
print(f"saved {OUT_DIR}/midcareer.csv")

# ---------- Step 2: promotion velocity (+ exit, from the same spell rows) ----------
con.sql("""
    CREATE OR REPLACE TEMP TABLE promo_calc AS
    SELECT ROW_NUMBER() OVER (ORDER BY user_id, startdate, seniority, rcid, title_raw) AS spell_id,
           user_id, parent_rcid, rcid, title_raw, seniority, startdate, enddate, naics_code,
           LEFT(naics_code, 2) AS naics2,
           next_seniority_firm, next_startdate_firm,
           next_parent_rcid_global,
           CASE
             WHEN next_seniority_firm IS NOT NULL AND next_seniority_firm > seniority THEN 'promoted'
             WHEN next_seniority_firm IS NOT NULL AND next_seniority_firm <= seniority THEN 'lateral_or_demotion'
             WHEN next_seniority_firm IS NULL AND enddate IS NULL THEN 'open'
             WHEN next_seniority_firm IS NULL AND enddate IS NOT NULL THEN 'ended_no_promotion'
           END AS spell_category,
           CASE
             WHEN next_seniority_firm IS NOT NULL AND next_seniority_firm > seniority
               THEN DATE_DIFF('month', startdate, next_startdate_firm)
             WHEN next_seniority_firm IS NULL AND enddate IS NULL
               THEN DATE_DIFF('month', startdate, DATE '2026-05-01')
             ELSE NULL
           END AS time_to_promotion_months,
           CASE
             WHEN next_parent_rcid_global IS NOT NULL AND next_parent_rcid_global != parent_rcid THEN 1
             WHEN next_parent_rcid_global IS NULL AND enddate IS NOT NULL THEN 1
             ELSE 0
           END AS exit
    FROM spells_ordered
""")
cat_counts = con.sql("SELECT spell_category, COUNT(*) FROM promo_calc GROUP BY 1 ORDER BY 2 DESC").df()
print("spell_category counts (all cw-user spells):\n", cat_counts)

# restrict to spells at crosswalk firms for the promotion-velocity population
con.sql("""
    CREATE OR REPLACE TEMP TABLE promo_cw AS
    SELECT p.* FROM promo_calc p JOIN crosswalk c ON p.parent_rcid = c.parent_rcid
""")
n_promo_cw = con.sql("SELECT COUNT(*) FROM promo_cw").fetchone()[0]
print(f"promo_cw rows (spells at crosswalk firms): {n_promo_cw}")
cat_counts_cw = con.sql("SELECT spell_category, COUNT(*) FROM promo_cw GROUP BY 1 ORDER BY 2 DESC").df()
print("spell_category counts (crosswalk-firm spells only):\n", cat_counts_cw)

null_naics2 = con.sql("SELECT COUNT(*) FROM promo_cw WHERE naics2 IS NULL").fetchone()[0]
print(f"crosswalk-firm spells with null naics2: {null_naics2}")

con.sql(f"COPY promo_calc TO '{OUT_DIR}/exit_all_spells.parquet'")
con.sql(f"COPY promo_cw TO '{OUT_DIR}/exit_crosswalk_firms.parquet'")
print(f"saved {OUT_DIR}/exit_all_spells.parquet and {OUT_DIR}/exit_crosswalk_firms.parquet (exit lives alongside promotion category on the same spell rows)")

exit_dist_cw = con.sql("SELECT exit, COUNT(*) FROM promo_cw GROUP BY 1").df()
print("exit distribution (crosswalk-firm spells only):\n", exit_dist_cw)

# non-promoted exit rate per firm: among completed-but-not-promoted spells
# (lateral_or_demotion or ended_no_promotion — i.e. the spell resolved without an
# internal promotion), what share ended in exit?
con.sql("""
    CREATE OR REPLACE TEMP TABLE nonpromoted_exit AS
    SELECT c.company_id, c.company_name, c.parent_rcid,
           COUNT(*) AS n_nonpromoted_spells,
           AVG(p.exit) AS nonpromoted_exit_rate
    FROM promo_cw p
    JOIN crosswalk c ON p.parent_rcid = c.parent_rcid
    WHERE p.spell_category IN ('lateral_or_demotion', 'ended_no_promotion')
    GROUP BY c.company_id, c.company_name, c.parent_rcid
""")
print("non-promoted exit rate per firm:\n", con.sql("SELECT * FROM nonpromoted_exit ORDER BY nonpromoted_exit_rate DESC").df().to_string())
con.sql(f"COPY nonpromoted_exit TO '{OUT_DIR}/nonpromoted_exit_rate_by_firm.csv' (HEADER, DELIMITER ',')")
print(f"saved {OUT_DIR}/nonpromoted_exit_rate_by_firm.csv")

# ---- benchmark cells from 'promoted' (completed) spells only ----
con.sql("""
    CREATE OR REPLACE TEMP TABLE completed AS
    SELECT * FROM promo_cw WHERE spell_category = 'promoted'
""")
n_completed = con.sql("SELECT COUNT(*) FROM completed").fetchone()[0]
print(f"completed (promoted) spells feeding the benchmark: {n_completed}")

con.sql("""
    CREATE OR REPLACE TEMP TABLE cell_naics2_sen AS
    SELECT naics2, seniority, COUNT(*) AS n, AVG(time_to_promotion_months) AS mean_ttp,
           MEDIAN(time_to_promotion_months) AS median_ttp, STDDEV(time_to_promotion_months) AS sd_ttp
    FROM completed
    WHERE naics2 IS NOT NULL
    GROUP BY naics2, seniority
""")
con.sql("""
    CREATE OR REPLACE TEMP TABLE cell_naics2 AS
    SELECT naics2, COUNT(*) AS n, AVG(time_to_promotion_months) AS mean_ttp,
           MEDIAN(time_to_promotion_months) AS median_ttp, STDDEV(time_to_promotion_months) AS sd_ttp
    FROM completed
    WHERE naics2 IS NOT NULL
    GROUP BY naics2
""")
full_sample = con.sql("""
    SELECT COUNT(*) AS n, AVG(time_to_promotion_months) AS mean_ttp,
           MEDIAN(time_to_promotion_months) AS median_ttp, STDDEV(time_to_promotion_months) AS sd_ttp
    FROM completed
""").df().iloc[0]
print("full-sample benchmark:", dict(full_sample))

n_cells_naics2_sen = con.sql("SELECT COUNT(*) FROM cell_naics2_sen").fetchone()[0]
n_cells_ge30 = con.sql("SELECT COUNT(*) FROM cell_naics2_sen WHERE n >= 30").fetchone()[0]
print(f"naics2 x seniority cells: {n_cells_naics2_sen}, of which >=30 completed spells: {n_cells_ge30}")
n_cells_naics2 = con.sql("SELECT COUNT(*) FROM cell_naics2").fetchone()[0]
n_cells_naics2_ge30 = con.sql("SELECT COUNT(*) FROM cell_naics2 WHERE n >= 30").fetchone()[0]
print(f"naics2-only cells: {n_cells_naics2}, of which >=30 completed spells: {n_cells_naics2_ge30}")

print(con.sql("SELECT naics2, seniority, n, mean_ttp, median_ttp, sd_ttp FROM cell_naics2_sen ORDER BY naics2, seniority").df().to_string())

# ---- attach benchmark (with fallback) to every promo_cw row (promoted + open) ----
con.sql(f"""
    CREATE OR REPLACE TEMP TABLE velocity AS
    SELECT p.*,
        COALESCE(fine.n, 0) AS cell_n_naics2_sen,
        CASE WHEN fine.n >= 30 THEN 'naics2_seniority'
             WHEN mid.n >= 30 THEN 'naics2_only'
             ELSE 'full_sample' END AS benchmark_level,
        CASE WHEN fine.n >= 30 THEN fine.mean_ttp
             WHEN mid.n >= 30 THEN mid.mean_ttp
             ELSE {full_sample['mean_ttp']} END AS cell_mean,
        CASE WHEN fine.n >= 30 THEN fine.sd_ttp
             WHEN mid.n >= 30 THEN mid.sd_ttp
             ELSE {full_sample['sd_ttp']} END AS cell_sd
    FROM promo_cw p
    LEFT JOIN cell_naics2_sen fine ON p.naics2 = fine.naics2 AND p.seniority = fine.seniority
    LEFT JOIN cell_naics2 mid ON p.naics2 = mid.naics2
    WHERE p.spell_category IN ('promoted', 'open')
""")
n_velocity = con.sql("SELECT COUNT(*) FROM velocity").fetchone()[0]
print(f"velocity rows (promoted + open spells with a benchmark): {n_velocity}")

con.sql("""
    CREATE OR REPLACE TEMP TABLE velocity_z AS
    SELECT *,
        (time_to_promotion_months - cell_mean) / NULLIF(cell_sd, 0) AS velocity_z,
        CASE WHEN (time_to_promotion_months - cell_mean) / NULLIF(cell_sd, 0) > 1 THEN 1 ELSE 0 END AS delayed
    FROM velocity
""")
bench_level_counts = con.sql("SELECT benchmark_level, COUNT(*) FROM velocity_z GROUP BY 1").df()
print("benchmark_level usage:\n", bench_level_counts)
delayed_counts = con.sql("SELECT delayed, COUNT(*) FROM velocity_z GROUP BY 1").df()
print("delayed counts:\n", delayed_counts)
delayed_by_cat = con.sql("""
    SELECT spell_category, delayed, COUNT(*) n, AVG(velocity_z) avg_z
    FROM velocity_z GROUP BY 1, 2 ORDER BY 1, 2
""").df()
print("delayed by spell_category (open spells are censored -> inflated delayed share):\n", delayed_by_cat)

con.sql("""
    CREATE OR REPLACE TEMP TABLE velocity_z_named AS
    SELECT v.*, c.company_id, c.company_name
    FROM velocity_z v JOIN crosswalk c ON v.parent_rcid = c.parent_rcid
""")
con.sql(f"COPY velocity_z_named TO '{OUT_DIR}/promotion_velocity.parquet'")
print(f"saved {OUT_DIR}/promotion_velocity.parquet")

con.sql(f"COPY cell_naics2_sen TO '{OUT_DIR}/benchmark_cells_naics2_seniority.csv' (HEADER, DELIMITER ',')")
con.sql(f"COPY cell_naics2 TO '{OUT_DIR}/benchmark_cells_naics2.csv' (HEADER, DELIMITER ',')")
print("saved benchmark cell tables")
