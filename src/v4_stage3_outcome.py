"""v4 Stage 3: stay-based firm exit; KM-threshold delayed / in_sample / exit_H; wide spell panel."""
import duckdb, numpy as np, pandas as pd
P = "data/processed"; B = f"{P}/spell_base_v4.parquet"; AS_OF = "DATE '2026-05-01'"
con = duckdb.connect(); con.sql("SET memory_limit='5GB'; SET threads=6")
DEFS, QS, HS = ["A", "B", "C", "D"], [50, 75, 90], [12, 24]

# ---- stay diagnostics (all stays at crosswalk firms) ----
con.sql(f"""CREATE TEMP TABLE st AS SELECT DISTINCT user_id, stay_no, firm_key, stay_start, stay_end, stay_has_next,
              stay_next_firm_key, stay_next_startdate FROM '{B}' WHERE firm_key IS NOT NULL""")
print(con.sql("""SELECT COUNT(*) stays,
   AVG(CASE WHEN stay_end IS NOT NULL OR stay_has_next THEN 1 ELSE 0 END) firm_exit_rate,
   SUM(CASE WHEN stay_end IS NULL AND stay_has_next THEN 1 ELSE 0 END) open_end_but_followed,
   SUM(CASE WHEN stay_has_next AND stay_next_startdate < stay_end THEN 1 ELSE 0 END) next_starts_before_stay_end
 FROM st""").df().to_string(index=False))
# boomerang check: does the same firm_key reappear later for the same user, and how soon?
print(con.sql("""WITH s AS (SELECT *, LEAD(stay_start) OVER (PARTITION BY user_id, firm_key ORDER BY stay_no) next_same_firm_stay_start FROM st)
 SELECT COUNT(*) exits,
   AVG(CASE WHEN next_same_firm_stay_start IS NOT NULL THEN 1 ELSE 0 END) share_return_ever,
   AVG(CASE WHEN next_same_firm_stay_start IS NOT NULL AND (stay_end IS NULL OR next_same_firm_stay_start <= stay_end + INTERVAL 1 MONTH) THEN 1 ELSE 0 END) share_return_overlapping
 FROM s WHERE stay_end IS NOT NULL OR stay_has_next""").df().to_string(index=False))

# ---- base spell table ----
con.sql(f"""
CREATE TEMP TABLE s AS
SELECT b.spell_id, b.user_id, b.firm_key, b.naics2, b.seniority, b.title_raw, b.startdate, b.enddate, b.career_start,
  k.job_family, k.spell_category, k.time_in_grade_months,
  COALESCE(b.next_startdate_firm, b.enddate, {AS_OF}) spell_end,
  b.stay_end,
  CASE WHEN b.stay_end IS NOT NULL OR b.stay_has_next THEN 1 ELSE 0 END firm_exit,
  CASE WHEN b.stay_end IS NOT NULL OR b.stay_has_next THEN COALESCE(b.stay_end, b.stay_next_startdate) END firm_exit_date,
  DATE_DIFF('month', b.career_start, b.startdate) / 12.0 experience_at_spell
FROM '{B}' b JOIN '{P}/km_spells_v4.parquet' k USING (spell_id)""")
con.sql(f"CREATE TEMP TABLE th AS SELECT * FROM '{P}/km_thresholds_v4.parquet'")
cols = ["s.*", "v.velocity_z AS velocity_z_v3", "v.delayed AS delayed_v3", "v.exit_24m AS exit_24m_v3", "v.exit AS exit_v3"]
for d in DEFS:
    for q in QS:
        tq, td = f"th.tq_{d}_q{q}", f"(s.startdate + TO_MONTHS(CAST(th.tq_{d}_q{q} AS INTEGER)))"
        cols += [f"CAST({tq} AS SMALLINT) tq_{d}_q{q}", f"th.lvl_{d}_q{q}",
                 f"CAST(CASE WHEN {tq} IS NULL THEN NULL WHEN s.spell_end > {td} THEN 1 ELSE 0 END AS TINYINT) delayed_{d}_q{q}"]
        for H in HS:
            ins = f"(({tq}) IS NOT NULL AND (s.firm_exit_date IS NULL OR s.firm_exit_date > {td}) AND {td} + TO_MONTHS({H}) <= {AS_OF})"
            cols += [f"CAST({ins} AS TINYINT) in_{d}_q{q}_h{H}",
                     f"CAST(CASE WHEN NOT {ins} THEN NULL WHEN s.firm_exit = 1 AND s.firm_exit_date <= {td} + TO_MONTHS({H}) THEN 1 ELSE 0 END AS TINYINT) exit_{d}_q{q}_h{H}"]
cols += ["CAST(s.startdate BETWEEN DATE '2010-01-01' AND DATE '2016-12-31' AS TINYINT) calibration",
         "CAST(s.startdate BETWEEN DATE '2017-01-01' AND DATE '2024-05-01' AS TINYINT) estimation",
         "CAST(s.experience_at_spell BETWEEN 6 AND 15 AS TINYINT) mid_career",
         "CAST(s.experience_at_spell BETWEEN 8 AND 12 AS TINYINT) mid_career_8_12",
         "CAST(s.experience_at_spell BETWEEN 5 AND 15 AS TINYINT) mid_career_5_15"]
con.sql(f"""CREATE TEMP TABLE panel AS SELECT {', '.join(cols)}
 FROM s JOIN th USING (spell_id) LEFT JOIN '{P}/spells_v3.parquet' v
   ON s.spell_id = v.spell_id AND s.user_id = v.user_id AND s.startdate = v.startdate""")
for c in ["experience_at_spell", "firm_exit"]: pass
con.sql(f"COPY panel TO '{P}/spell_panel_v4.parquet' (FORMAT PARQUET)")
n, nv3 = con.sql("SELECT COUNT(*), COUNT(velocity_z_v3) FROM panel").fetchone()
print(f"saved spell_panel_v4.parquet: {n:,} spells; v3 velocity_z matched for {nv3:,}")
