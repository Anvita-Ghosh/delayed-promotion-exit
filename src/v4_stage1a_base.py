"""v4: rebuild v3's all-employer spell base (users who ever touched a crosswalk_v3 firm)
with IDENTICAL ordering/spell_id logic to src/v3_stage2_spells.py, plus stays.
Output: data/processed/spell_base_v4.parquet (one row per spell, any employer)."""
import duckdb, time
t0 = time.time()
IT = "data/raw/data for PE Course - IT/06c_it_positions.parquet"; P = "data/processed"
con = duckdb.connect(f"{P}/../tmp_v4.duckdb") if False else duckdb.connect()
con.sql("SET memory_limit='5GB'; SET threads=6; SET preserve_insertion_order=false")
con.sql(f"CREATE TEMP TABLE cw AS SELECT rcid, firm_key FROM read_csv_auto('{P}/crosswalk_v3.csv')")
print("crosswalk firms:", con.sql("SELECT COUNT(DISTINCT firm_key), COUNT(*) FROM cw").fetchone())
con.sql(f"""CREATE TEMP TABLE cw_users AS SELECT DISTINCT p.user_id FROM '{IT}' p JOIN cw USING (rcid)""")
print("users touching a crosswalk firm:", con.sql("SELECT COUNT(*) FROM cw_users").fetchone()[0])
con.sql(f"""
CREATE TEMP TABLE base AS
SELECT p.user_id, p.rcid, c.firm_key, p.title_raw, p.seniority,
       TRY_CAST(p.startdate AS DATE) startdate, TRY_CAST(p.enddate AS DATE) enddate,
       LEFT(p.naics_code, 2) naics2
FROM '{IT}' p JOIN cw_users u USING (user_id) LEFT JOIN cw c USING (rcid)""")
n_all = con.sql("SELECT COUNT(*), SUM(CASE WHEN startdate IS NULL THEN 1 ELSE 0 END) FROM base").fetchone()
print(f"base rows (all employers): {n_all[0]:,}; null startdate dropped: {n_all[1]:,}")
con.sql("""
CREATE TEMP TABLE ord AS
SELECT ROW_NUMBER() OVER (ORDER BY user_id, startdate, seniority, rcid, title_raw) AS spell_id, *
FROM base WHERE startdate IS NOT NULL""")
con.sql("DROP TABLE base")
# global ordering (v3 window order)
W = "PARTITION BY user_id ORDER BY startdate, seniority, rcid, title_raw"
con.sql(f"""
CREATE TEMP TABLE g AS
SELECT *,
  ROW_NUMBER() OVER ({W}) AS ord_in_user,
  LEAD(firm_key) OVER ({W}) AS next_firm_key_global,
  LEAD(rcid) OVER ({W}) AS next_rcid_global,
  LEAD(startdate) OVER ({W}) AS next_startdate_global,
  CASE WHEN firm_key IS NOT DISTINCT FROM LAG(firm_key) OVER ({W}) AND firm_key IS NOT NULL THEN 0 ELSE 1 END AS new_stay
FROM ord""")
con.sql("DROP TABLE ord")
con.sql("""
CREATE TEMP TABLE g2 AS
SELECT *, SUM(new_stay) OVER (PARTITION BY user_id ORDER BY ord_in_user ROWS UNBOUNDED PRECEDING) AS stay_no
FROM g""")
con.sql("DROP TABLE g")
# within-firm lead (crosswalk spells only, as in v3)
con.sql("""
CREATE TEMP TABLE fl AS
SELECT spell_id,
  LEAD(seniority) OVER (PARTITION BY user_id, firm_key ORDER BY startdate, seniority, rcid, title_raw) next_seniority_firm,
  LEAD(startdate) OVER (PARTITION BY user_id, firm_key ORDER BY startdate, seniority, rcid, title_raw) next_startdate_firm
FROM g2 WHERE firm_key IS NOT NULL""")
# stay-level summary (only stays at crosswalk firms matter)
con.sql("""
CREATE TEMP TABLE stays AS
SELECT user_id, stay_no,
  ARG_MAX(enddate, ord_in_user) AS stay_end,          -- enddate of the stay's LAST spell (NULL if ongoing)
  ARG_MAX(next_firm_key_global, ord_in_user) AS stay_next_firm_key,
  ARG_MAX(next_startdate_global, ord_in_user) AS stay_next_startdate,
  MAX(ord_in_user) AS stay_last_ord, MIN(startdate) AS stay_start, COUNT(*) AS stay_n_spells
FROM g2 WHERE firm_key IS NOT NULL GROUP BY user_id, stay_no""")
con.sql(f"""
CREATE TEMP TABLE cs AS SELECT user_id, MIN(startdate) career_start FROM g2
WHERE startdate >= DATE '1990-01-01' GROUP BY user_id""")
con.sql(f"""
COPY (
 SELECT g2.spell_id, g2.user_id, g2.rcid, g2.firm_key, g2.title_raw, g2.seniority, g2.startdate, g2.enddate,
        g2.naics2, g2.ord_in_user, g2.stay_no, g2.next_firm_key_global, g2.next_rcid_global, g2.next_startdate_global,
        fl.next_seniority_firm, fl.next_startdate_firm,
        s.stay_end, s.stay_start, s.stay_n_spells, s.stay_last_ord,
        (s.stay_last_ord < (SELECT 0) OR s.stay_next_startdate IS NOT NULL) AS stay_has_next,
        s.stay_next_firm_key, s.stay_next_startdate, cs.career_start
 FROM g2 LEFT JOIN fl USING (spell_id)
 LEFT JOIN stays s ON g2.user_id = s.user_id AND g2.stay_no = s.stay_no AND g2.firm_key IS NOT NULL
 LEFT JOIN cs ON g2.user_id = cs.user_id
) TO '{P}/spell_base_v4.parquet' (FORMAT PARQUET)""")
n = con.sql(f"SELECT COUNT(*), COUNT(firm_key) FROM '{P}/spell_base_v4.parquet'").fetchone()
print(f"saved spell_base_v4.parquet: {n[0]:,} spells, {n[1]:,} at crosswalk firms  ({time.time()-t0:.0f}s)")
