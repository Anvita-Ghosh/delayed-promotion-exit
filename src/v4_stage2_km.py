"""v4 Stage 2: Kaplan-Meier time-to-promotion benchmarks (event = promoted; all else censored)."""
import duckdb, numpy as np, pandas as pd
P = "data/processed"; B = f"{P}/spell_base_v4.parquet"; AS_OF = "2026-05-01"
con = duckdb.connect(); con.sql("SET memory_limit='5GB'; SET threads=6")
con.sql(f"CREATE TEMP TABLE jfm AS SELECT title_raw, job_family FROM read_csv_auto('{P}/job_family_map_v4.csv', all_varchar=true)")
# identical spell_category / time_in_grade definitions to v3
con.sql(f"""
CREATE TEMP TABLE km AS
SELECT b.spell_id, b.user_id, b.firm_key, b.naics2, b.seniority, COALESCE(j.job_family,'admin_legal_other') job_family,
  b.startdate, b.enddate, b.next_startdate_firm, b.next_seniority_firm,
  CASE WHEN b.next_seniority_firm IS NOT NULL AND b.next_seniority_firm > b.seniority THEN 'promoted'
       WHEN b.next_seniority_firm IS NOT NULL THEN 'lateral_or_demotion'
       WHEN b.enddate IS NULL THEN 'open' ELSE 'ended_no_promotion' END spell_category,
  DATE_DIFF('month', b.startdate, COALESCE(b.next_startdate_firm, b.enddate, DATE '{AS_OF}')) time_in_grade_months
FROM '{B}' b LEFT JOIN jfm j ON b.title_raw = j.title_raw
WHERE b.firm_key IS NOT NULL AND b.startdate BETWEEN DATE '2010-01-01' AND DATE '2024-05-01'""")
n0 = con.sql("SELECT COUNT(*) FROM km").fetchone()[0]
con.sql("DELETE FROM km WHERE time_in_grade_months < 1")
n1 = con.sql("SELECT COUNT(*) FROM km").fetchone()[0]
print(f"KM sample: {n0:,} window spells at 127 firms -> {n1:,} with time_in_grade>=1 (v3 scored spells: 4,364,618)")
v3 = con.sql(f"""SELECT COUNT(*) FROM km k JOIN '{P}/spells_v3.parquet' v USING (spell_id)
   WHERE k.user_id=v.user_id AND k.startdate=v.startdate AND k.seniority=v.seniority AND k.spell_category=v.spell_category
     AND k.time_in_grade_months=v.time_in_grade_months""").fetchone()[0]
print(f"spell_id + key + category + tig agreement with spells_v3: {v3:,} of {n1:,}")
print(con.sql("SELECT spell_category, COUNT(*) n FROM km GROUP BY 1 ORDER BY 2 DESC").df().to_string(index=False))
con.sql(f"COPY (SELECT spell_id, job_family, spell_category, time_in_grade_months FROM km) TO '{P}/km_spells_v4.parquet' (FORMAT PARQUET)")

agg = con.sql("""SELECT firm_key, COALESCE(naics2,'NA') naics2, seniority, job_family, time_in_grade_months t,
                   COUNT(*) n, SUM(CASE WHEN spell_category='promoted' THEN 1 ELSE 0 END) d
                 FROM km GROUP BY ALL""").df()
QS = [50, 75, 90]
LEVELS = {  # name -> grouping keys
 "firm_sen_fam": ["firm_key", "seniority", "job_family"], "firm_sen": ["firm_key", "seniority"],
 "naics2_sen": ["naics2", "seniority"], "sen": ["seniority"], "firm_fam": ["firm_key", "job_family"],
 "firm": ["firm_key"], "fam": ["job_family"], "fam_sen": ["job_family", "seniority"], "full": []}

def km_table(keys):
    a = agg.assign(_all=1).groupby((keys or ["_all"]) + ["t"], as_index=False)[["n", "d"]].sum()
    gk = keys or ["_all"]
    a = a.sort_values(gk + ["t"])
    a["at_risk"] = a.groupby(gk).n.transform(lambda s: s[::-1].cumsum()[::-1])
    a["S"] = (1 - a.d / a.at_risk).groupby([a[k] for k in gk]).cumprod()
    a["F"] = 1 - a.S
    cells = a.groupby(gk).agg(n_spells=("n", "sum"), n_events=("d", "sum")).reset_index()
    for q in QS:
        tq = a[a.F >= q / 100 - 1e-12].groupby(gk).t.min().rename(f"t{q}")
        cells = cells.merge(tq, left_on=gk, right_index=True, how="left")
    cells["usable"] = (cells.n_events >= 30) & (cells.n_spells >= 100)
    return cells, a

tabs = {}
for lv, keys in LEVELS.items():
    c, curve = km_table(keys); tabs[lv] = c
    print(f"{lv:13s}: {len(c):6,} cells, usable {c.usable.sum():6,}; usable with t50/t75/t90: "
          f"{(c.usable & c.t50.notna()).sum()}/{(c.usable & c.t75.notna()).sum()}/{(c.usable & c.t90.notna()).sum()}")
    if lv == "sen": curve.to_csv(f"{P}/km_curves_seniority_v4.csv", index=False)
pd.concat([c.assign(level=lv) for lv, c in tabs.items()]).to_csv(f"{P}/km_benchmarks_v4.csv", index=False)

# ---- per-spell assignment: first level in chain that is usable AND has t_q defined ----
CHAINS = {"A": ["firm_sen_fam", "firm_sen", "fam_sen", "sen"], "B": ["firm_sen", "naics2_sen", "sen"],
          "C": ["firm_fam", "firm", "fam"], "D": ["fam_sen", "fam", "full"]}
sp = con.sql("SELECT spell_id, firm_key, COALESCE(naics2,'NA') naics2, seniority, job_family FROM km").df()
sp["_all"] = 1; tabs["full"]["_all"] = 1
out = sp[["spell_id"]].copy(); lvl_rows = []
for d, chain in CHAINS.items():
    for q in QS:
        tq = pd.Series(np.nan, index=sp.index); lvl = pd.Series("none", index=sp.index, dtype=object)
        for lv in chain:
            keys = LEVELS[lv] or ["_all"]
            c = tabs[lv][tabs[lv].usable & tabs[lv][f"t{q}"].notna()][keys + [f"t{q}"]]
            v = sp[keys].merge(c, on=keys, how="left")[f"t{q}"].values
            fill = tq.isna().values & ~np.isnan(v)
            tq[fill] = v[fill]; lvl[fill] = lv
        out[f"tq_{d}_q{q}"] = tq.astype("float32"); out[f"lvl_{d}_q{q}"] = lvl
        vc = lvl.value_counts(normalize=True)
        lvl_rows += [{"definition": d, "q": q, "level": k, "share": v} for k, v in vc.items()]
out.to_parquet(f"{P}/km_thresholds_v4.parquet", index=False)
lv = pd.DataFrame(lvl_rows); lv.to_csv(f"{P}/km_level_used_v4.csv", index=False)
print("\nbenchmark level used (share of spells) per definition x q:")
print(lv.pivot_table(index=["definition", "level"], columns="q", values="share").round(4).fillna(0).to_string())

# ---- promoted-only percentiles (v3-style) for definition B, compare with KM ----
pro = agg[agg.d > 0].groupby(["firm_key", "seniority", "t"], as_index=False).d.sum().sort_values(["firm_key", "seniority", "t"])
pro["cdf"] = pro.groupby(["firm_key", "seniority"]).d.cumsum() / pro.groupby(["firm_key", "seniority"]).d.transform("sum")
po = pro.groupby(["firm_key", "seniority"]).d.sum().rename("n_promoted").reset_index()
for q in [50, 75]:
    po = po.merge(pro[pro.cdf >= q / 100 - 1e-12].groupby(["firm_key", "seniority"]).t.min().rename(f"po_t{q}").reset_index(), how="left")
cmp = tabs["firm_sen"].merge(po, on=["firm_key", "seniority"], how="left")
cmp.to_csv(f"{P}/km_vs_promoted_only_B_v4.csv", index=False)
u = cmp[cmp.usable]
both = u[u.t75.notna() & u.po_t75.notna()]
share_ok = (both.t75 >= both.po_t75).mean()
km_nan75 = u.t75.isna().sum()
summ = u.groupby("seniority").agg(cells=("t50", "size"), km_p50_med=("t50", "median"), po_p50_med=("po_t50", "median"),
                                  km_p75_med=("t75", "median"), po_p75_med=("po_t75", "median"),
                                  km_p75_nan=("t75", lambda s: s.isna().sum()))
# pooled seniority-level comparison too
pos = agg[agg.d > 0].groupby(["seniority", "t"], as_index=False).d.sum().sort_values(["seniority", "t"])
pos["cdf"] = pos.groupby("seniority").d.cumsum() / pos.groupby("seniority").d.transform("sum")
for q in [50, 75]:
    summ[f"pooled_po_p{q}"] = pos[pos.cdf >= q / 100 - 1e-12].groupby("seniority").t.min()
    summ[f"pooled_km_p{q}"] = tabs["sen"].set_index("seniority")[f"t{q}"]
summ.to_csv(f"{P}/km_vs_promoted_only_by_seniority_v4.csv")
print("\nKM vs promoted-only (usable B cells; medians across cells, months) + pooled by seniority:")
print(summ.to_string())
print(f"\nCHECK KM P75 >= promoted-only P75 in >= 90% of usable B cells: {share_ok:.4f} "
      f"({len(both)} cells with both defined; {km_nan75} usable cells where KM never reaches 75%) -> "
      f"{'PASS' if share_ok >= 0.90 else 'FAIL'}")
