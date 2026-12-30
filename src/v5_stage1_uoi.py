"""v5 Stage 1: Up-or-Out Index construction (UOI-4, UOI-2, UOI-hat, UOI-3 no-exit), leak fix, shrinkage,
PSU flag, firm-level export, scatter / ranking / UOI-vs-delay figures, split-half reliability, group-level UOI.
Indices: j = firm, k = industry (naics2 of firm). Seed 42."""
import os, re, sys
sys.path.insert(0, "src")
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from v5_common import *
from v4_jobfamily_rules import normalise, map_titles

Tee("stage1_uoi")
plt.rcParams.update(STYLE)
c = con()
print("spell panel used:", PANEL)

# ------------------------------------------------------------------------------------------------ firms
hdr("A0. Firms (crosswalk_v3) and review extract")
cw = pd.read_csv(f"{P}/crosswalk_v3.csv")
firms = (cw.groupby("firm_key").agg(company_id=("company_id", "first"), company_name=("review_name", "first"),
                                     n_users_cw=("n_users", "sum"), n_rcids=("rcid", "nunique")).reset_index())
assert cw.groupby("firm_key").company_id.nunique().max() == 1
check("127 firms in crosswalk", len(firms) == 127, f"n={len(firms)}")
c.register("firms_df", firms[["firm_key", "company_id"]])

REV = f"{P}/reviews_127_v5.parquet"
KEYWORDS = ["no growth", "no career growth", "lack of growth", "no career progression", "no promotion", "not promoted",
            "never promoted", "forced to resign", "forced to leave", "forced resignation", "asked to resign",
            "asked to leave", "laid off", "layoffs", "layoff", "fired", "terminated", "performance improvement plan", " pip "]
kw_or = " OR ".join([f"lower(dislikes_text) LIKE '%{k}%'" for k in KEYWORDS])
if not os.path.exists(REV):
    c.sql(f"""COPY (SELECT r.review_id, f.firm_key, r.company_id, r.review_date, r.rating_promotions, r.rating_job_security,
              CAST(r.dislikes_text IS NOT NULL AS TINYINT) has_dislike,
              CASE WHEN r.dislikes_text IS NULL THEN NULL WHEN ({kw_or}) THEN 1 ELSE 0 END AS complaint_hit,
              r.job_title
           FROM read_csv_auto('{RAW_REV}') r JOIN firms_df f USING (company_id)) TO '{REV}' (FORMAT PARQUET)""")
rv = c.sql(f"SELECT * FROM '{REV}'").df()
print(f"reviews at 127 firms: {len(rv):,} (v3: 990,317); firms with reviews: {rv.firm_key.nunique()}; "
      f"review_date {rv.review_date.min()} .. {rv.review_date.max()}")
print(f"rating_promotions==0 excluded: {(rv.rating_promotions == 0).sum():,}; rating_job_security==0 excluded: "
      f"{(rv.rating_job_security == 0).sum():,}; complaint hits: {rv.complaint_hit.sum():,.0f} of "
      f"{rv.has_dislike.sum():,} reviews with dislikes text")
rv["promo"] = rv.rating_promotions.where(rv.rating_promotions > 0)
rv["sec"] = rv.rating_job_security.where(rv.rating_job_security > 0)

def review_signals(d):
    g = d.groupby("firm_key")
    return pd.DataFrame({"n_reviews": g.size(), "mean_rating_promotions": g.promo.mean(), "n_promo": g.promo.count(),
                         "var_promo": g.promo.var(), "mean_rating_job_security": g.sec.mean(), "n_sec": g.sec.count(),
                         "var_sec": g.sec.var(), "complaint_share": g.complaint_hit.mean(),
                         "n_compl": g.complaint_hit.count(), "var_compl": g.complaint_hit.var()})
sig = review_signals(rv)
f = firms.merge(sig, left_on="firm_key", right_index=True, how="left")
check("all 127 firms have reviews", f.n_reviews.notna().all() and len(f) == 127)

# ------------------------------------------------------------------------------------------------ panel firm stats
hdr("A0b. Spell-panel firm statistics")
assert PANEL is not None, "no spell panel (v4 or regenerated v5) available"
nai = c.sql(f"""SELECT firm_key, naics2 FROM (SELECT firm_key, naics2, ROW_NUMBER() OVER (PARTITION BY firm_key ORDER BY COUNT(*) DESC, naics2) r
              FROM '{PANEL}' WHERE naics2 IS NOT NULL GROUP BY 1, 2) WHERE r = 1""").df()
ps = c.sql(f"""SELECT firm_key, COUNT(*) n_spells, COUNT(DISTINCT user_id) n_users_panel,
   SUM(estimation * mid_career) n_spells_est_mid,
   AVG(CASE WHEN estimation=1 AND mid_career=1 THEN delayed_A_q75 END) share_delayed_P75_a,
   AVG(CASE WHEN estimation=1 AND mid_career=1 THEN delayed_B_q75 END) share_delayed_P75_b,
   AVG(CASE WHEN estimation=1 AND mid_career=1 THEN delayed_C_q75 END) share_delayed_P75_c,
   AVG(CASE WHEN estimation=1 AND mid_career=1 THEN delayed_D_q75 END) share_delayed_P75_d,
   AVG(CASE WHEN estimation=1 AND mid_career=1 THEN time_in_grade_months END) mean_time_in_grade
 FROM '{PANEL}' GROUP BY 1""").df()
f = f.merge(nai, on="firm_key", how="left").merge(ps, on="firm_key", how="left")
lab = pd.read_csv(f"{P}/naics2_labels.csv"); lab.columns = [x.lower() for x in lab.columns]
print("naics2 labels file columns:", lab.columns.tolist())
print("firm naics2 (modal over the firm's spells):"); print(f.naics2.value_counts(dropna=False).to_string())
check("127 firms in spell panel", f.n_spells.notna().sum() == 127, f"{f.n_spells.notna().sum()}")
f["naics2"] = f.naics2.fillna("NA").astype(str)

# ------------------------------------------------------------------------------------------------ A3 leak
hdr("A3. Non-promoted exit-rate leak (v3) and calibration-only rebuild")
v3src = open("src/v3_stage2_spells.py").read()
blk = v3src[v3src.index("CREATE OR REPLACE TEMP TABLE nonpromoted_exit_v3"):]
blk = blk[:blk.index('""")')]
print("v3 code (src/v3_stage2_spells.py, nonpromoted_exit_v3):\n" + blk)
no_year = not re.search(r"20(1[0-9]|2[0-9])|year|startdate|enddate", blk)
v3yrs = c.sql(f"""SELECT MIN(YEAR(startdate)), MAX(YEAR(startdate)), MAX(YEAR(enddate)), COUNT(*)
   FROM '{P}/spells_v3.parquet' WHERE spell_category IN ('lateral_or_demotion','ended_no_promotion')""").fetchone()
print(f"spells_v3 non-promoted spells feeding v3 rate: start years {v3yrs[0]}-{v3yrs[1]}, max end year {v3yrs[2]}, n={v3yrs[3]:,}")
check("v3 non-promoted exit rate pooled ALL 2010-2024 spells (no year filter in its query)", no_year and v3yrs[1] >= 2024,
      f"start years {v3yrs[0]}-{v3yrs[1]}")
# leak-free: calibration spells (start 2010-16) that were RESOLVED without promotion by 2016-12-31; exit counted only if <= 2016-12-31
c.sql(f"""CREATE TEMP TABLE npc AS
  SELECT spell_id, firm_key, seniority, startdate, spell_end, spell_category, firm_exit, firm_exit_date,
         CAST(firm_exit = 1 AND firm_exit_date <= DATE '2016-12-31' AS INTEGER) exit_calib
  FROM '{PANEL}' WHERE calibration = 1 AND spell_category IN ('lateral_or_demotion','ended_no_promotion')
    AND spell_end <= DATE '2016-12-31'""")
yr = c.sql("""SELECT MIN(YEAR(startdate)), MAX(YEAR(startdate)), MIN(YEAR(firm_exit_date)) FILTER (WHERE exit_calib=1),
              MAX(YEAR(firm_exit_date)) FILTER (WHERE exit_calib=1), MAX(spell_end), COUNT(*), SUM(exit_calib),
              SUM(CASE WHEN exit_calib=1 AND firm_exit_date > DATE '2016-12-31' THEN 1 ELSE 0 END) FROM npc""").fetchone()
print(f"calibration non-promoted spells: n={yr[5]:,}, exits counted={yr[6]:,}; start years used {yr[0]}-{yr[1]}; "
      f"exit years used {yr[2]}-{yr[3]}; latest spell resolution {yr[4]}")
assert yr[7] == 0 and yr[3] <= 2016 and yr[1] <= 2016
check("no calibration exit falls in 2017-2024", yr[7] == 0 and yr[3] <= 2016, f"max exit year {yr[3]}")
npr = c.sql("SELECT firm_key, COUNT(*) n_np_calib, AVG(exit_calib) nonpromoted_exit_rate_calib FROM npc GROUP BY 1").df()
f = f.merge(npr, on="firm_key", how="left")
print(f"firms with >=1 calibration non-promoted spell: {f.n_np_calib.notna().sum()} / 127; "
      f"n_np_calib min/median/max: {f.n_np_calib.min()}, {f.n_np_calib.median()}, {f.n_np_calib.max()}")
v3np = pd.read_csv(f"{P}/nonpromoted_exit_rate_by_firm_v3.csv")[["firm_key", "nonpromoted_exit_rate"]]
f = f.merge(v3np.rename(columns={"nonpromoted_exit_rate": "nonpromoted_exit_rate_v3"}), on="firm_key", how="left")
print(f"corr(v3 pooled rate, v5 calibration rate) across firms: {f[['nonpromoted_exit_rate_v3','nonpromoted_exit_rate_calib']].corr().iloc[0,1]:.3f}")
pd.DataFrame([{"v3_start_year_min": v3yrs[0], "v3_start_year_max": v3yrs[1], "v3_end_year_max": v3yrs[2], "v3_n_spells": v3yrs[3],
               "v5_start_year_min": yr[0], "v5_start_year_max": yr[1], "v5_exit_year_min": yr[2], "v5_exit_year_max": yr[3],
               "v5_latest_resolution": str(yr[4]), "v5_n_spells": yr[5], "v5_n_exits": yr[6], "v5_exits_after_2016": yr[7],
               "firms_with_calib_spells": int(f.n_np_calib.notna().sum()),
               "corr_v3_vs_v5_rate": f[["nonpromoted_exit_rate_v3", "nonpromoted_exit_rate_calib"]].corr().iloc[0, 1]}]).to_csv(f"{TAB}/leak_fix.csv", index=False)
f["nonpromoted_exit_rate_calib"] = f.nonpromoted_exit_rate_calib.fillna(f.nonpromoted_exit_rate_calib.mean())
f["n_np_calib"] = f.n_np_calib.fillna(0)

# ------------------------------------------------------------------------------------------------ shrinkage
hdr("A2b. Empirical-Bayes shrinkage of review signals toward sector mean")
# TRBC_Sector lives in Company_List_with_BSE_Code.csv, which is NOT on disk -> sector = firm naics2 (k), groups <3 firms pooled
f["trbc_sector"] = np.nan
cnt = f.naics2.value_counts()
f["shrink_sector"] = np.where(f.naics2.map(cnt) >= 3, f.naics2, "pooled_small")
print("TRBC_Sector unavailable (Company_List_with_BSE_Code.csv missing) -> shrink target = naics2 sector mean;"
      " sectors with <3 firms pooled:"); print(f.shrink_sector.value_counts().to_string())
shr_rows = []
for col, ncol, vcol in [("mean_rating_promotions", "n_promo", "var_promo"), ("mean_rating_job_security", "n_sec", "var_sec"),
                        ("complaint_share", "n_compl", "var_compl")]:
    k = 0.3 / 0.7 * f[ncol].median()             # median firm reliability n/(n+k) = 0.70
    lam = f[ncol] / (f[ncol] + k)
    sect = f.groupby("shrink_sector")[col].transform("mean")
    f[col + "_shr"] = lam * f[col] + (1 - lam) * sect
    # method-of-moments reference: k_MM = sigma2_within / tau2_between
    s2w = (f[vcol] * (f[ncol] - 1)).sum() / (f[ncol] - 1).sum()
    tau2 = max(f[col].var() - (s2w / f[ncol]).mean(), 1e-12); kmm = s2w / tau2
    shr_rows.append({"signal": col, "k_used": k, "median_n": f[ncol].median(), "reliability_min": lam.min(),
                     "reliability_median": lam.median(), "reliability_mean": lam.mean(), "k_method_of_moments": kmm,
                     "reliability_median_under_kMM": (f[ncol] / (f[ncol] + kmm)).median(),
                     "corr_raw_vs_shrunk": f[[col, col + "_shr"]].corr().iloc[0, 1]})
shr = pd.DataFrame(shr_rows); print(shr.round(4).to_string(index=False)); shr.to_csv(f"{TAB}/uoi_shrinkage.csv", index=False)

# ------------------------------------------------------------------------------------------------ A1/A2 indices
hdr("A1/A2. Index parts, direction, and the three index versions")
assert 'z(-uoi_raw["mean_rating_promotions"])' in open("src/v3_stage3_uoi.py").read()
assert 'z(-uoi_raw["mean_rating_job_security"])' in open("src/v3_stage3_uoi.py").read()
print("CONFIRMED from src/v3_stage3_uoi.py: z_neg_promo_rating = z(-mean_rating_promotions), "
      "z_neg_job_security = z(-mean_rating_job_security)  -> both ratings reverse-coded; kept in v5.")
f["zp"] = z(-f.mean_rating_promotions_shr); f["zs"] = z(-f.mean_rating_job_security_shr)
f["zc"] = z(f.complaint_share_shr); f["ze"] = z(f.nonpromoted_exit_rate_calib)
f["UOI4"] = z(f[["zp", "zs", "zc", "ze"]].mean(1))
f["UOI3_noexit"] = z(f[["zp", "zs", "zc"]].mean(1))
f["UOI2"] = z(f[["zp", "zs"]].mean(1))

# UOI-hat step 1: calibration-window excess non-promoted exit on the three review signals (WLS)
cell = c.sql("SELECT firm_key, seniority, COUNT(*) n, AVG(exit_calib) rate FROM npc GROUP BY 1, 2").df()
cell = cell.merge(f[["firm_key", "naics2"]], on="firm_key")
Xc = pd.get_dummies(cell[["seniority", "naics2"]].astype(str), drop_first=True, dtype=float); Xc = sm.add_constant(Xc)
pm = sm.WLS(cell.rate, Xc, weights=cell.n).fit()   # == spell-level LPM of exit on seniority + naics2 dummies
cell["pred"] = pm.fittedvalues
ex = cell.assign(d=cell.n * (cell.rate - cell.pred)).groupby("firm_key").agg(d=("d", "sum"), n=("n", "sum"))
ex["excess_np_exit_calib"] = ex.d / ex.n
f = f.merge(ex[["excess_np_exit_calib"]], left_on="firm_key", right_index=True, how="left")
s1 = f[f.n_np_calib > 0]
X1 = sm.add_constant(s1[["zp", "zs", "zc"]].rename(columns={"zp": "z_neg_promotions", "zs": "z_neg_job_security", "zc": "z_complaint_share"}))
step1 = sm.WLS(s1.excess_np_exit_calib, X1, weights=s1.n_np_calib).fit()
print("UOI-hat STEP 1 (firm level, WLS, weights = # calibration non-promoted spells, calibration data only):")
print(step1.summary2().tables[1].round(5).to_string())
print(f"step-1 R2 = {step1.rsquared:.4f}, adj R2 = {step1.rsquared_adj:.4f}, N firms = {int(step1.nobs)}, "
      f"spells = {int(s1.n_np_calib.sum()):,}")
check("UOI-hat step 1 uses only calibration data (spell start & resolution & exit <= 2016-12-31)", yr[3] <= 2016 and str(yr[4]) <= "2016-12-31")
st1 = step1.summary2().tables[1].reset_index().rename(columns={"index": "term"})
st1["R2"] = step1.rsquared; st1["N_firms"] = int(step1.nobs); st1["N_spells"] = int(s1.n_np_calib.sum())
st1.to_csv(f"{TAB}/uoi_hat_step1.csv", index=False)
Xall = sm.add_constant(f[["zp", "zs", "zc"]].rename(columns={"zp": "z_neg_promotions", "zs": "z_neg_job_security", "zc": "z_complaint_share"}))
f["UOI_hat_raw"] = step1.predict(Xall); f["UOI_hat"] = z(f.UOI_hat_raw)

v3u = pd.read_csv(f"{P}/uoi_v3.csv")[["firm_key", "UOI"]].rename(columns={"UOI": "UOI_v3"})
f = f.merge(v3u, on="firm_key", how="left")
check("127 firms in index table", len(f) == 127 and f[["UOI4", "UOI_hat", "UOI2", "UOI_v3"]].notna().all().all())

dirn = pd.DataFrame([
    ["promotions rating", "mean_rating_promotions (1-5, zeros excluded)", "-", "a HIGH promotions rating means employees report good promotion prospects -> LESS up-or-out; reverse-coded as in v3 z(-rating)"],
    ["job-security rating", "mean_rating_job_security (1-5, zeros excluded)", "-", "HIGH job security means people are not pushed out -> LESS up-or-out; reverse-coded as in v3"],
    ["complaint-language share", "share of reviews with dislikes text hitting >=1 of 19 v3 keywords", "+", "more complaints about no growth / forced exits -> MORE up-or-out"],
    ["non-promoted exit rate", "exit rate of non-promoted calibration spells (start & exit <= 2016-12-31)", "+", "firms that actually lose non-promoted people -> MORE up-or-out"]],
    columns=["part", "raw_variable", "sign_in_UOI", "why"])
raw_of = {"promotions rating": "mean_rating_promotions", "job-security rating": "mean_rating_job_security",
          "complaint-language share": "complaint_share", "non-promoted exit rate": "nonpromoted_exit_rate_calib"}
for idx in ["UOI4", "UOI_hat", "UOI2", "UOI3_noexit"]:
    dirn[f"r_raw_vs_{idx}"] = [f[[raw_of[p], idx]].corr().iloc[0, 1] for p in dirn.part]
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
print(dirn.round(3).to_string(index=False)); dirn.to_csv(f"{TAB}/uoi_part_directions.csv", index=False)
print("\ncorrelation of the four signed parts:"); print(f[["zp", "zs", "zc", "ze"]].corr().round(3).to_string())

# correlations
idx4 = ["UOI4", "UOI_hat", "UOI2", "UOI_v3", "UOI3_noexit"]
cp, cs = f[idx4].corr(), f[idx4].corr(method="spearman")
print("\nPearson:"); print(cp.round(3).to_string()); print("Spearman:"); print(cs.round(3).to_string())
pd.concat([cp.assign(method="pearson"), cs.assign(method="spearman")]).rename_axis("index").to_csv(f"{TAB}/uoi_correlations.csv")

# UOI-4 vs UOI-3
r43 = f[["UOI4", "UOI3_noexit"]].corr().iloc[0, 1]
f["rank_UOI4"] = f.UOI4.rank(ascending=False, method="first").astype(int)
f["rank_UOI3"] = f.UOI3_noexit.rank(ascending=False, method="first").astype(int)
rk = f.sort_values("rank_UOI4")[["firm_key", "UOI4", "UOI3_noexit", "rank_UOI4", "rank_UOI3"]]
rk["rank_change"] = rk.rank_UOI3 - rk.rank_UOI4
tb = pd.concat([rk.head(15).assign(group="top15_UOI4"), rk.tail(15).assign(group="bottom15_UOI4")])
print(f"\nUOI-4 vs UOI-3 (no exit part): r = {r43:.3f}, Spearman = {f[['UOI4','UOI3_noexit']].corr('spearman').iloc[0,1]:.3f}")
print(f"top-15 by UOI4 still in UOI3 top-15: {(tb[tb.group=='top15_UOI4'].rank_UOI3 <= 15).sum()}; bottom-15 still bottom-15: "
      f"{(tb[tb.group=='bottom15_UOI4'].rank_UOI3 > 112).sum()}; mean |rank change| top/bottom: "
      f"{tb[tb.group=='top15_UOI4'].rank_change.abs().mean():.1f} / {tb[tb.group=='bottom15_UOI4'].rank_change.abs().mean():.1f}")
print(tb.round(3).to_string(index=False)); tb.to_csv(f"{TAB}/uoi4_vs_uoi3_rank_changes.csv", index=False)

# ------------------------------------------------------------------------------------------------ reliability / sector
hdr("Index diagnostics: split-half reliability of UOI-2, variance explained by sector")
rng = np.random.default_rng(SEED); half = rng.integers(0, 2, len(rv))
hz = []
for h in (0, 1):
    s = review_signals(rv[half == h]).reindex(f.firm_key)
    hz.append(z(z(-s.mean_rating_promotions.values) + z(-s.mean_rating_job_security.values)))
r_half = np.corrcoef(hz[0], hz[1])[0, 1]; sb = 2 * r_half / (1 + r_half)
print(f"UOI-2 split-half (random review halves, seed 42, unshrunk): r = {r_half:.4f}; Spearman-Brown = {sb:.4f}")
sec_rows = []
for idx in ["UOI4", "UOI_hat", "UOI2", "UOI3_noexit", "UOI_v3"]:
    m = sm.OLS(f[idx], pd.get_dummies(f.naics2, dtype=float)).fit()
    sec_rows.append({"index": idx, "R2_naics2": m.rsquared, "adjR2_naics2": m.rsquared_adj, "n_sectors": f.naics2.nunique()})
sec = pd.DataFrame(sec_rows); print(sec.round(4).to_string(index=False))
diag = pd.DataFrame([{"metric": "UOI2_split_half_r", "value": r_half}, {"metric": "UOI2_split_half_spearman_brown", "value": sb},
                     {"metric": "UOI_hat_step1_R2", "value": step1.rsquared}, {"metric": "UOI_hat_step1_N_firms", "value": step1.nobs}]
                    + [{"metric": f"{r['index']}_share_var_explained_by_naics2", "value": r["R2_naics2"]} for r in sec_rows])
diag.to_csv(f"{TAB}/uoi_diagnostics.csv", index=False)

# ------------------------------------------------------------------------------------------------ PSU
hdr("A6. Public-sector (PSU) flag")
ci = pd.read_excel(RAW_ID, usecols=["co_code", "company_name", "owner_gp_name", "co_industry_name"])
print(f"Companies_Identity: {len(ci):,} rows; ownership field 'owner_gp_name' present. Govt values: "
      f"{ci.owner_gp_name[ci.owner_gp_name.str.contains('Govt', na=False)].value_counts().to_dict()}")
print("Company_List_with_BSE_Code.csv (ISIN/BSE bridge) exists:", os.path.exists(RAW_BSE),
      "-> joining 127 firms to Companies_Identity on normalised company NAME (exact, then initials-collapsed, then unique prefix)")
STOP = r"\b(ltd|limited|pvt|private|the|inc|corp|corporation|corpn|co|company|india|of|and|indust|industries|inds)\b"
def norm(s):
    s = str(s).lower().replace("&", " and ").replace("é", "e")
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    s = re.sub(r"\b([a-z]) (?=[a-z]\b)", r"\1", s)        # 'i c i c i' -> 'icici'
    s = re.sub(STOP, " ", s); return re.sub(r"\s+", " ", s).strip()
ci["n"] = ci.company_name.map(norm); ci = ci[ci.n != ""]
fn = f[["firm_key", "company_name"]].copy(); fn["n"] = fn.company_name.map(norm)
fn["n_alt"] = fn.firm_key.map(norm)
rows = []
for _, r in fn.iterrows():
    hit, how = None, None
    for key in (r.n, r.n_alt):
        m = ci[ci.n == key]
        if len(m) == 1: hit, how = m.iloc[0], "exact_normalised_name"; break
    if hit is None:
        for key in (r.n, r.n_alt):
            m = ci[ci.n.str.startswith(key + " ")]
            if len(key) >= 4 and len(m) == 1: hit, how = m.iloc[0], "unique_prefix"; break
    rows.append({"firm_key": r.firm_key, "company_name": r.company_name, "id_co_code": None if hit is None else hit.co_code,
                 "id_company_name": None if hit is None else hit.company_name, "owner_gp_name": None if hit is None else hit.owner_gp_name,
                 "id_match": how})
idm = pd.DataFrame(rows)
print(f"matched to Companies_Identity: {idm.id_match.notna().sum()} / 127  ({idm.id_match.value_counts().to_dict()})")
print(idm[idm.id_match.notna()][["firm_key", "id_company_name", "owner_gp_name", "id_match"]].to_string(index=False))
PSU_PATTERNS = {
 "State Bank of India": r"\bstate bank of india\b|^sbi\b", "Punjab National Bank": r"punjab national bank|^pnb\b", "Bank of Baroda": r"bank of baroda",
 "Canara Bank": r"\bcanara bank\b", "Union Bank": r"\bunion bank\b", "Indian Bank": r"^indian bank\b", "Bank of India": r"^bank of india\b",
 "Central Bank": r"central bank of india", "UCO Bank": r"\buco bank\b", "Indian Overseas Bank": r"indian overseas bank",
 "NTPC": r"\bntpc\b", "ONGC": r"\bongc\b|oil (and|&) natural gas", "Indian Oil": r"\bindian oil\b", "BPCL": r"\bbpcl\b|bharat petroleum",
 "HPCL": r"\bhpcl\b|hindustan petroleum", "GAIL": r"\bgail\b", "Coal India": r"coal india", "BHEL": r"\bbhel\b|bharat heavy electricals",
 "BEL": r"^bel$|bharat electronics", "HAL": r"^hal$|hindustan aeronautics", "SAIL": r"^sail$|steel authority", "NMDC": r"\bnmdc\b",
 "Power Grid": r"power grid", "LIC": r"life insurance corporation|^lic$", "New India Assurance": r"new india assurance",
 "GIC": r"general insurance corporation|\bgic re\b", "IRCTC": r"\birctc\b|indian railway catering", "Container Corp": r"container corp|\bconcor\b",
 "Oil India": r"^oil india", "NHPC": r"\bnhpc\b", "MTNL": r"\bmtnl\b|mahanagar telephone", "BSNL": r"\bbsnl\b|bharat sanchar",
 "NLC": r"^nlc\b|neyveli lignite", "RITES": r"^rites\b", "IRCON": r"\bircon\b", "Hindustan Copper": r"hindustan copper",
 "NALCO": r"\bnalco\b|national aluminium", "Hindustan Aeronautics": r"hindustan aeronautics", "Mazagon Dock": r"mazagon dock",
 "Bharat Dynamics": r"bharat dynamics", "Cochin Shipyard": r"cochin shipyard", "IRFC": r"\birfc\b", "REC": r"^rec ltd|rural electrification",
 "PFC": r"power finance corporation", "Engineers India": r"engineers india", "Shipping Corp": r"shipping corporation of india"}
psu = []
for _, r in idm.iterrows():
    nm = f"{r.firm_key} | {r.company_name}".lower(); rules = []
    if isinstance(r.owner_gp_name, str) and re.search(r"(central|state) govt\. - commercial enterprises", r.owner_gp_name.lower()):
        rules.append(f"Companies_Identity.owner_gp_name = '{r.owner_gp_name}'")
    for lbl, pat in PSU_PATTERNS.items():
        if any(re.search(pat, s.strip()) for s in nm.split("|")): rules.append(f"name pattern: {lbl}")
    psu.append({"firm_key": r.firm_key, "company_name": r.company_name, "psu_flag": int(bool(rules)), "rule": "; ".join(rules),
                "owner_gp_name": r.owner_gp_name, "id_match": r.id_match})
psu = pd.DataFrame(psu)
f = f.merge(psu[["firm_key", "psu_flag"]], on="firm_key")
print(f"\nPSU firms: {f.psu_flag.sum()} -- every match, for manual checking:")
print(psu[psu.psu_flag == 1][["firm_key", "company_name", "rule"]].to_string(index=False))
psu[psu.psu_flag == 1].to_csv(f"{DAT}/psu_list_used.csv", index=False)
idm.to_csv(f"{DAT}/companies_identity_name_match.csv", index=False)
f["uoi_rank"] = f.UOI_hat.rank(ascending=False, method="first").astype(int)
cmp_rows = []
for v in ["UOI4", "UOI_hat", "UOI2", "complaint_share"]:
    a, b = f.loc[f.psu_flag == 1, v], f.loc[f.psu_flag == 0, v]
    t = stats.ttest_ind(a, b, equal_var=False); mw = stats.mannwhitneyu(a, b, alternative="two-sided")
    cmp_rows.append({"variable": v, "n_psu": len(a), "n_private": len(b), "mean_psu": a.mean(), "mean_private": b.mean(),
                     "diff_psu_minus_private": a.mean() - b.mean(), "welch_t": t.statistic, "welch_p": t.pvalue,
                     "mannwhitney_U": mw.statistic, "mannwhitney_p": mw.pvalue})
pc = pd.DataFrame(cmp_rows); print(pc.round(4).to_string(index=False))
pr = f[f.psu_flag == 1][["firm_key", "UOI_hat", "uoi_rank", "UOI4", "UOI2"]].sort_values("uoi_rank")
pr["in_top15_UOI_hat"] = pr.uoi_rank <= 15; pr["in_bottom15_UOI_hat"] = pr.uoi_rank > 112
print("PSU ranks among 127 (by UOI-hat):"); print(pr.round(3).to_string(index=False))
pc.to_csv(f"{TAB}/psu_comparison.csv", index=False); pr.to_csv(f"{TAB}/psu_ranks.csv", index=False)

# ------------------------------------------------------------------------------------------------ export
hdr("A5. Firm-level export")
f["log_firm_size"] = np.log(f.n_users_cw); f["log_review_volume"] = np.log(f.n_reviews)
cols = ["firm_key", "company_name", "naics2", "trbc_sector", "psu_flag", "n_reviews", "n_spells", "mean_rating_promotions",
        "mean_rating_job_security", "complaint_share", "nonpromoted_exit_rate_calib", "UOI4", "UOI_hat", "UOI2", "UOI3_noexit",
        "share_delayed_P75_a", "share_delayed_P75_b", "share_delayed_P75_c", "share_delayed_P75_d", "mean_time_in_grade", "uoi_rank"]
extra = ["UOI_v3", "UOI_hat_raw", "excess_np_exit_calib", "n_np_calib", "nonpromoted_exit_rate_v3", "mean_rating_promotions_shr",
         "mean_rating_job_security_shr", "complaint_share_shr", "shrink_sector", "n_users_cw", "n_users_panel", "n_spells_est_mid",
         "log_firm_size", "log_review_volume", "company_id"]
out = f[cols + extra].sort_values("uoi_rank")
check("firm_level_v5.csv has 127 rows", len(out) == 127 and out.firm_key.is_unique)
out[cols].to_csv(f"{DAT}/firm_level_v5.csv", index=False)
out.to_csv(f"{P}/uoi_v5.csv", index=False)
print(f"saved {DAT}/firm_level_v5.csv and {P}/uoi_v5.csv (with extra columns)")
print(out[["firm_key", "naics2", "psu_flag", "UOI_hat", "UOI4", "UOI2", "share_delayed_P75_a", "uoi_rank"]].head(10).round(3).to_string(index=False))

# ------------------------------------------------------------------------------------------------ scatter
hdr("A4. Promotions vs job-security rating, top/bottom 15")
def scatter(idx, csvname, pngname):
    s = f.sort_values(idx, ascending=False)
    t = pd.concat([s.head(15).assign(group="high"), s.tail(15).assign(group="low")])
    t[["firm_key", "group", "mean_rating_promotions", "mean_rating_job_security", idx]].rename(columns={
        "firm_key": "firm", "mean_rating_promotions": "promotions_rating", "mean_rating_job_security": "job_security_rating",
        idx: "UOI"}).to_csv(f"{DAT}/{csvname}", index=False)
    r30 = t[["mean_rating_promotions", "mean_rating_job_security"]].corr().iloc[0, 1]
    r127 = f[["mean_rating_promotions", "mean_rating_job_security"]].corr().iloc[0, 1]
    print(f"[{idx}] corr(promotions, job security): 30 firms r={r30:.3f}; all 127 r={r127:.3f}")
    for g in ("high", "low"):
        print(f"[{idx}] {g}-15 mean promotions rating {t[t.group==g].mean_rating_promotions.mean():.3f}, "
              f"job security {t[t.group==g].mean_rating_job_security.mean():.3f}")
    print(f"[{idx}] all-127 mean promotions {f.mean_rating_promotions.mean():.3f}, job security {f.mean_rating_job_security.mean():.3f}")
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    ax.scatter(f.mean_rating_promotions, f.mean_rating_job_security, s=14, color="#d0d0d0", label="other 97 firms", zorder=1)
    for g, colr in (("high", RED), ("low", BLUE)):
        d = t[t.group == g]
        ax.scatter(d.mean_rating_promotions, d.mean_rating_job_security, s=50, color=colr, label=f"{g}est 15 by {idx}", zorder=3)
        for _, r in d.iterrows():
            ax.annotate(r.firm_key[:22], (r.mean_rating_promotions, r.mean_rating_job_security), fontsize=8, xytext=(3, 3),
                        textcoords="offset points", color=colr)
    ax.set_xlabel("Mean promotions rating (1-5)"); ax.set_ylabel("Mean job-security rating (1-5)")
    ax.set_title(f"Promotions vs job-security rating: 15 highest and 15 lowest firms on {idx}\n"
                 f"N = 127 firms ({int(f.n_reviews.sum()):,} reviews); r(30 firms) = {r30:.2f}, r(127) = {r127:.2f}", loc="left")
    ax.legend(frameon=False); savefig(fig, pngname); plt.close(fig)
scatter("UOI_hat", "scatter_top_bottom15.csv", "scatter_promo_vs_security_top_bottom15.png")
scatter("UOI4", "scatter_top_bottom15_uoi4.csv", "scatter_promo_vs_security_top_bottom15_uoi4.png")

# ------------------------------------------------------------------------------------------------ UOI vs delay
hdr("A8. UOI vs delayed promotion (firm level)")
rows = []
for idx in ["UOI4", "UOI_hat", "UOI2"]:
    for v in ["share_delayed_P75_a", "share_delayed_P75_b", "share_delayed_P75_c", "share_delayed_P75_d", "mean_time_in_grade"]:
        d = f[[idx, v]].dropna(); pr_, pp = stats.pearsonr(d[idx], d[v]); sr, sp = stats.spearmanr(d[idx], d[v])
        rows.append({"index": idx, "variable": v, "n_firms": len(d), "pearson_r": pr_, "pearson_p": pp, "spearman_rho": sr,
                     "spearman_p": sp, "flag_abs_r_gt_0.5": abs(pr_) > 0.5})
uvd = pd.DataFrame(rows); print(uvd.round(4).to_string(index=False)); uvd.to_csv(f"{TAB}/uoi_vs_delay.csv", index=False)
print("FLAG |r|>0.5:", uvd[uvd["flag_abs_r_gt_0.5"]][["index", "variable", "pearson_r"]].to_string(index=False) if uvd["flag_abs_r_gt_0.5"].any() else "none")
d = f[["UOI_hat", "share_delayed_P75_a", "firm_key", "n_spells_est_mid"]].dropna()
b = np.polyfit(d.UOI_hat, d.share_delayed_P75_a * 100, 1); r0 = uvd.query("index=='UOI_hat' and variable=='share_delayed_P75_a'").iloc[0]
fig, ax = plt.subplots(figsize=(12.8, 7.2))
ax.scatter(d.UOI_hat, d.share_delayed_P75_a * 100, s=10 + 60 * np.sqrt(d.n_spells_est_mid / d.n_spells_est_mid.max()), color=BLUE, alpha=.7)
xx = np.linspace(d.UOI_hat.min(), d.UOI_hat.max(), 50); ax.plot(xx, np.polyval(b, xx), color=RED, lw=2,
                                                               label=f"OLS fit: slope {b[0]:.2f} pp per SD")
ax.set_xlabel("UOI-hat (standardised across 127 firms)"); ax.set_ylabel("Share delayed, cell (a) P75 (%)")
ax.set_title(f"Firms with higher UOI-hat vs their share of delayed spells (cell (a), P75)\nN = {len(d)} firms; estimation-window "
             f"mid-career spells; Pearson r = {r0.pearson_r:.2f} (p = {r0.pearson_p:.3f}), Spearman = {r0.spearman_rho:.2f}; "
             "marker size ~ sqrt(spells)", loc="left")
ax.legend(frameon=False); savefig(fig, "uoi_vs_share_delayed.png"); plt.close(fig)

# ------------------------------------------------------------------------------------------------ ranking figure
hdr("Fig. 5. UOI-hat ranking, top/bottom 15, PSU hatched")
s = f.sort_values("UOI_hat", ascending=False); t = pd.concat([s.head(15), s.tail(15)]).iloc[::-1]
fig, ax = plt.subplots(figsize=(12.8, 9))
ypos = np.r_[np.arange(15), np.arange(16, 31)]
bars = ax.barh(ypos, t.UOI_hat, color=[RED if v > 0 else BLUE for v in t.UOI_hat], height=.7,
               hatch=None, edgecolor="white")
for bar, p_ in zip(bars, t.psu_flag):
    if p_: bar.set_hatch("///"); bar.set_edgecolor("black")
ax.set_yticks(ypos); ax.set_yticklabels([f"{k[:30]} (#{r})" for k, r in zip(t.firm_key, t.uoi_rank)], fontsize=9)
ax.axhline(15, color=GREY, ls=":", lw=1); ax.axvline(0, color="black", lw=.8)
ax.set_xlabel("UOI-hat (SD units across 127 firms)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor="white", edgecolor="black", hatch="///", label=f"PSU (public sector), {int(f.psu_flag.sum())} of 127 firms")],
          frameon=False, loc="lower right")
ax.set_title(f"Up-or-Out Index (UOI-hat): 15 highest and 15 lowest firms\nN = 127 firms, {int(f.n_reviews.sum()):,} reviews; "
             "PSU bars hatched; (#rank)", loc="left")
savefig(fig, "uoi_ranking_top_bottom15.png"); plt.close(fig)
t[["firm_key", "UOI_hat", "uoi_rank", "psu_flag"]].iloc[::-1].to_csv(f"{DAT}/uoi_ranking_top_bottom15.csv", index=False)

# ------------------------------------------------------------------------------------------------ group-level
hdr("A7. Group-level UOI (firm x job family), optional check")
tt = pd.DataFrame({"job_title": rv.job_title.dropna().unique()})
tt["norm"] = normalise(tt.job_title); tt["job_family"], _ = map_titles(tt.norm)
rv2 = rv.merge(tt[["job_title", "job_family"]], on="job_title", how="left")
rv2["job_family"] = rv2.job_family.fillna("admin_legal_other")
print("review job-family shares:"); print(rv2.job_family.value_counts(normalize=True).round(4).to_string())
g = rv2.groupby(["firm_key", "job_family"]).agg(n=("review_id", "size"), promo=("promo", "mean"), sec=("sec", "mean")).reset_index()
gq = g[g.n >= 100].copy()
gq["UOI2_g"] = z(z(-gq.promo) + z(-gq.sec))
gq = gq.merge(f[["firm_key", "UOI2", "UOI_hat"]], on="firm_key")
cov = c.sql(f"""SELECT firm_key, job_family, COUNT(*) n, SUM(mid_career) n_mid FROM '{PANEL}' WHERE estimation = 1 GROUP BY 1, 2""").df()
cov = cov.merge(gq[["firm_key", "job_family", "UOI2_g"]], how="left")
sh_all = cov.loc[cov.UOI2_g.notna(), "n"].sum() / cov.n.sum(); sh_mid = cov.loc[cov.UOI2_g.notna(), "n_mid"].sum() / cov.n_mid.sum()
within = np.sqrt(gq.groupby("firm_key").UOI2_g.var(ddof=0).mean()) if len(gq) else np.nan
between = gq.groupby("firm_key").UOI2_g.mean().std() if len(gq) else np.nan
print(f"groups (firm x family) with >=100 reviews: {len(gq)} of {len(g)} (firms: {gq.firm_key.nunique()})")
print(f"share of estimation spells covered: all {sh_all:.3f}; mid-career {sh_mid:.3f}")
print(f"corr(UOI2_g, firm UOI2_j) = {gq[['UOI2_g','UOI2']].corr().iloc[0,1]:.3f}; corr(UOI2_g, UOI_hat_j) = {gq[['UOI2_g','UOI_hat']].corr().iloc[0,1]:.3f}")
print(f"within-firm SD of UOI2_g = {within:.3f}; between-firm SD (of firm means) = {between:.3f}; ratio = {within/between:.3f}")
print("DECISION:", "coverage < 50% -> firm-level UOI stays the main index" if sh_mid < 0.5 else
      "coverage >= 50%, but firm-level UOI kept as the main index (pre-specified); UOI_g used only in the B9 robustness column")
gq.to_csv(f"{P}/uoi_group_v5.csv", index=False)
pd.DataFrame([{"n_groups": len(gq), "n_groups_total": len(g), "n_firms": gq.firm_key.nunique(), "share_est_spells": sh_all,
               "share_est_midcareer_spells": sh_mid, "corr_UOI2g_UOI2j": gq[["UOI2_g", "UOI2"]].corr().iloc[0, 1],
               "within_firm_sd": within, "between_firm_sd": between}]).to_csv(f"{TAB}/uoi_group_level_summary.csv", index=False)
save_checks("stage1")
print("\nstage 1 done")
