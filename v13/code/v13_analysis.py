"""v13: checks requested in the review of v12. Run from the project root: python v13/code/v13_analysis.py
Reads data/processed, outputs/v7, outputs_v8 (index UOI-8 only) and v12/outputs; writes only to v13/.
All variants were fixed before running and every one is reported, whatever its sign.
Main v13 specification: rebuilt sample (t in 2017-01..2024-05), delayed vs promoted by t (highest level reached at the
firm by t), column 5 (individual + job controls, firm FE) + year-of-t effects, firm clusters, wild bootstrap (two-sided)."""
import os, sys, time, warnings
sys.path.insert(0, "src")
import numpy as np, pandas as pd, duckdb, statsmodels.api as sm
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from v7_common import load_full, FIRM_VARS
from v5_data import make_sample
from v5_reg import design, _drop_collinear, wild_bootstrap, Fit
from v5_common import BLUE, ORANGE, RED, GREY, STYLE
warnings.filterwarnings("ignore")
V = "v13"; OUT = f"{V}/outputs"; FIG = f"{OUT}/figures"; TAB = f"{OUT}/tables"
for d in (FIG, TAB, f"{OUT}/logs"): os.makedirs(d, exist_ok=True)
plt.rcParams.update(STYLE)
LOG = open(f"{OUT}/logs/v13_analysis.log", "w")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
SEED, REPS = 42, 9999
T0, CUT = pd.Timestamp("2017-01-01"), pd.Timestamp("2026-05-01")
P = "data/processed"; BASE = f"{P}/spell_base_v5.parquet"; PANEL = f"{P}/spell_panel_v5cond.parquet"; FIX = f"{P}/v7_stay_exit_corrected.parquet"
CELLS = {"A": "a", "B": "b", "C": "c", "D": "d"}
z = lambda x: (x - x.mean()) / x.std()
con = duckdb.connect(); con.sql("SET memory_limit='10GB'; SET threads=8")
t00 = time.time(); S = {}

# ------------------------------------------------------------------------------------------------ estimation
def fit(d, terms, w=None, y="exit"):
    """OLS/WLS with the project's CRV1 firm-clustered SE; same fields as v5_reg.ols so wild_bootstrap applies."""
    X, names = design(d, terms); yv = d[y].to_numpy(float)
    if w is not None:
        r = np.sqrt(np.asarray(w, float)); X = X * r[:, None]; yv = yv * r
    X, names, _ = _drop_collinear(X, names)
    XtXi = np.linalg.inv(X.T @ X); b = XtXi @ (X.T @ yv); e = yv - X @ b
    g = pd.factorize(d.firm_key)[0]; G = g.max() + 1; n, K = X.shape
    Sg = np.zeros((G, K)); np.add.at(Sg, g, X * e[:, None])
    ssc = G / (G - 1) * (n - 1) / (n - K); VV = ssc * XtXi @ (Sg.T @ Sg) @ XtXi
    f = Fit(); f.b = pd.Series(b, names); f.V = pd.DataFrame(VV, names, names); f.se = pd.Series(np.sqrt(np.diag(VV)), names)
    f.t = f.b / f.se; f.df = G - 1; f.p = pd.Series(2 * stats.t.sf(np.abs(f.t), G - 1), names); f.n, f.K, f.G = n, K, G; f.names = names
    f._X, f._y, f._g, f._XtXi, f._ssc = X, yv, g, XtXi, ssc
    return f
def two(f, k): return f.b[k], f.se[k], f.p[k], wild_bootstrap(f, k, REPS, SEED, "two")
IND = ["experience_at_spell", "experience_sq", "C(seniority)", "C(job_family)"]
C5 = ["delayed", "delayed_x_uoi"] + IND + ["C(firm_key)"]
C4 = ["delayed", "delayed_x_uoi", "uoi"] + IND + ["log_firm_size", "log_review_volume", "C(naics2)"]
YT = ["C(tyear)"]

# ------------------------------------------------------------------------------------------------ data
full = load_full()
nxt = con.sql(f"SELECT spell_id, next_seniority_firm::DOUBLE next_sen FROM '{BASE}'").df()
full = full.merge(nxt, on="spell_id", how="left"); full["seniority"] = full.seniority.astype(float)

def add_highest(d, tcol="t"):
    """Highest and latest level reached at the firm by t in a later spell of the same stay."""
    k = d[["spell_id", "user_id", "stay_no", "ord_in_user", tcol]].rename(columns={tcol: "tt"}); con.register("k", k)
    h = con.sql(f"""SELECT k.spell_id, MAX(b.seniority)::DOUBLE hi FROM k JOIN '{BASE}' b ON b.user_id = k.user_id AND b.stay_no = k.stay_no
                    AND b.ord_in_user > k.ord_in_user AND b.startdate <= k.tt GROUP BY 1""").df()
    con.unregister("k"); return d.merge(h, on="spell_id", how="left")
def groups(d):
    nx = np.select([d.next_sen > d.seniority, d.next_sen == d.seniority, d.next_sen < d.seniority], ["promoted", "sideways", "down"], "ended")
    hi = np.select([d.hi > d.seniority, d.hi == d.seniority, d.hi < d.seniority], ["promoted", "sideways", "down"], "ended")
    d["g_next"] = np.where(d.delayed == 1, "delayed", nx); d["g_hi"] = np.where(d.delayed == 1, "delayed", hi)
    return d
def finish(b, cl, exit_col):
    d = make_sample(b, cl, 75, 24, "UOI_hat", exit_col=exit_col, at_risk=False)
    d["t"] = pd.to_datetime(d[f"t_{cl}_q75"]); d["tyear"] = d.t.dt.year; d["tq"] = d[f"tq_{cl}_q75"].astype(float)
    d["syear"] = pd.to_datetime(d.startdate).dt.year; d["exp_t"] = d.experience_at_spell + d.tq / 12
    return groups(add_highest(d))
def sample(cl):
    b = full[(full[f"in7_{cl}_q75"] == 1) & (pd.to_datetime(full[f"t_{cl}_q75"]) >= T0)]
    return finish(b, cl, f"exit7_{cl}_q75")
D = {cl: sample(cl) for cl in CELLS}
assert len(D["A"]) == 88332
rec = []
for cl, c in CELLS.items():
    d = D[cl]; o = d[d.delayed == 0]
    rec.append({"cell": c, "on-time spells": len(o), "promoted (next spell)": (o.g_next == "promoted").sum(), "promoted (highest level by t)": (o.g_hi == "promoted").sum(),
                "changed group": (o.g_next != o.g_hi).sum(), "share changed": (o.g_next != o.g_hi).mean(), "ended, no later spell at firm": (o.g_hi == "ended").sum()})
S["recode"] = pd.DataFrame(rec); log(S["recode"].round(3).to_string(index=False))
a = D["A"]; S["groups"] = a.groupby("g_hi").agg(spells=("exit", "size"), exit=("exit", "mean")); log(S["groups"].round(2).to_string())
P_ = lambda d: d[d.g_hi.isin(["delayed", "promoted"])].copy()

# ------------------------------------------------------------------------------------------------ index recalibration
log("=== index: calibration target, later period, recalibration without regression-sample persons")
u = pd.read_csv(f"{P}/uoi_v5.csv", dtype={"naics2": str}).set_index("firm_key")
u["zp"], u["zs"], u["zc"] = z(-u.mean_rating_promotions_shr), z(-u.mean_rating_job_security_shr), z(u.complaint_share_shr); u["UOI2z"] = z(u.UOI2)
persons = pd.concat([d.user_id for d in D.values()]).drop_duplicates().to_frame("user_id"); con.register("persons", persons)
def npc(lo, hi, exit_sql, excl=False):
    q = f"""SELECT p.firm_key, p.seniority, COUNT(*) n, AVG({exit_sql}) rate FROM '{PANEL}' p JOIN '{BASE}' b USING (spell_id)
            JOIN '{FIX}' x ON b.user_id = x.user_id AND b.stay_no = x.stay_no
            WHERE p.startdate BETWEEN DATE '{lo}' AND DATE '{hi}' AND p.spell_end <= DATE '{hi}' AND p.spell_category IN ('lateral_or_demotion','ended_no_promotion')
            {"AND p.user_id NOT IN (SELECT user_id FROM persons)" if excl else ""} GROUP BY 1, 2"""
    return con.sql(q).df()
def excess(cell):
    cell = cell.merge(u[["naics2"]], left_on="firm_key", right_index=True)
    X = sm.add_constant(pd.get_dummies(cell[["seniority", "naics2"]].astype(str), drop_first=True, dtype=float))
    cell["pred"] = sm.WLS(cell.rate, X, weights=cell.n).fit().fittedvalues
    e = cell.assign(d=cell.n * (cell.rate - cell.pred)).groupby("firm_key").agg(d=("d", "sum"), n=("n", "sum")); return (e.d / e.n).rename("ex"), e.n
def step(ex, n):
    j = u[["zp", "zs", "zc"]].join(ex).join(n.rename("w")).dropna(); m = sm.WLS(j.ex, sm.add_constant(j[["zp", "zs", "zc"]]), weights=j.w).fit()
    return z(pd.Series(m.predict(sm.add_constant(u[["zp", "zs", "zc"]])), u.index)), m
def wr(x, y, w):
    y, w = y.reindex(x.index), w.reindex(x.index)          # align by firm
    ok = x.notna() & y.notna() & w.notna(); c_ = np.cov(x[ok], y[ok], aweights=w[ok]); return c_[0, 1] / np.sqrt(c_[0, 0] * c_[1, 1])
v4x = lambda hi: f"CAST(p.firm_exit = 1 AND p.firm_exit_date <= DATE '{hi}' AS INTEGER)"
okx = lambda hi: f"CAST(x.firm_exit_c = 1 AND x.firm_exit_date_c <= DATE '{hi}' AS INTEGER)"
e0, n0_ = excess(npc("2010-01-01", "2016-12-31", v4x("2016-12-31"))); u0, m0 = step(e0, n0_)
assert np.corrcoef(u0, u.UOI_hat)[0, 1] > 0.9999, np.corrcoef(u0, u.UOI_hat)
e1, n1_ = excess(npc("2010-01-01", "2016-12-31", okx("2016-12-31"))); e2, n2_ = excess(npc("2017-01-01", "2023-12-31", okx("2023-12-31")))
e3, n3_ = excess(npc("2010-01-01", "2016-12-31", okx("2016-12-31"), excl=True)); u3, m3 = step(e3, n3_)
u["UOI_recal"] = u3
tgt = pd.DataFrame({"early": 100 * e1, "late": 100 * e2, "n_early": n1_, "n_late": n2_}).join(u[["UOI_hat", "UOI2z"]])
twn = con.sql(f"""SELECT COUNT(*) n, SUM(CASE WHEN p.user_id IN (SELECT user_id FROM persons) THEN 1 ELSE 0 END) k FROM '{PANEL}' p WHERE p.startdate BETWEEN DATE '2010-01-01' AND DATE '2016-12-31'
                 AND p.spell_end <= DATE '2016-12-31' AND p.spell_category IN ('lateral_or_demotion','ended_no_promotion')""").fetchone()
assert abs(wr(u.UOI_hat, e0, n0_) - np.sqrt(m0.rsquared)) < 0.01      # fitted value vs its own target
S["index"] = {"r_target_orig_w": wr(u.UOI_hat, e0, n0_), "r_target_orig": np.corrcoef(u.UOI_hat[e0.index], e0)[0, 1], "R2": m0.rsquared,
              "r_early_w": wr(tgt.UOI_hat, tgt.early, tgt.n_early), "r_late_w": wr(tgt.UOI_hat, tgt.late, tgt.n_late), "r_early": tgt[["UOI_hat", "early"]].corr().iloc[0, 1],
              "r_late": tgt[["UOI_hat", "late"]].corr().iloc[0, 1], "r2_early_w": wr(tgt.UOI2z, tgt.early, tgt.n_early), "r2_late_w": wr(tgt.UOI2z, tgt.late, tgt.n_late),
              "r_persist": tgt[["early", "late"]].corr().iloc[0, 1], "r_persist_w": wr(tgt.early, tgt.late, tgt.n_early), "n_firms": len(tgt.dropna()),
              "r_recal": np.corrcoef(u.UOI_hat, u3)[0, 1], "calib_spells": twn[0], "calib_spells_of_sample_persons": twn[1], "share_overlap": twn[1] / twn[0]}
log({k: round(float(v), 3) for k, v in S["index"].items()}); S["target"] = tgt
r8 = pd.read_csv("outputs_v8/data/uoi8_final_firm_rating.csv").set_index("firm_key").UOI

# ------------------------------------------------------------------------------------------------ pre-2010 extension
log("=== extension: spells that started 2000-09")
def extension():
    fv = pd.read_csv(f"{P}/uoi_v5.csv")[FIRM_VARS]; fv["naics2"] = fv.naics2.astype(str)
    b = con.sql(f"""SELECT b.spell_id, b.user_id, b.firm_key, b.naics2 spell_naics, b.seniority::DOUBLE seniority, j.job_family, b.startdate, b.stay_no, b.ord_in_user,
          b.next_seniority_firm::DOUBLE next_sen, DATE_DIFF('month', b.career_start, b.startdate) / 12.0 experience_at_spell,
          COALESCE(b.next_startdate_firm, b.enddate, DATE '2026-05-01') spell_end, x.firm_exit_c, x.firm_exit_date_c
        FROM '{BASE}' b JOIN '{P}/job_family_map_v5.parquet' j USING (title_raw) JOIN '{FIX}' x ON b.user_id = x.user_id AND b.stay_no = x.stay_no
        WHERE b.firm_key IS NOT NULL AND b.startdate >= DATE '2000-01-01' AND b.startdate < DATE '2010-01-01'""").df()
    b = b[b.experience_at_spell.between(6, 15) & (pd.to_datetime(b.spell_end) > pd.to_datetime(b.startdate))].reset_index(drop=True)
    kb = pd.read_csv(f"{P}/km_benchmarks_v5cond.csv", dtype={"naics2": str}); kb = kb[kb.usable & kb.t75.notna()]
    keys = {"firm_sen_fam": ["firm_key", "seniority", "job_family"], "firm_sen": ["firm_key", "seniority"], "naics2_sen": ["naics2", "seniority"], "sen": ["seniority"],
            "firm_fam": ["firm_key", "job_family"], "firm": ["firm_key"], "fam": ["job_family"], "fam_sen": ["job_family", "seniority"]}
    chain = {"A": ["firm_sen_fam", "firm_sen", "fam_sen", "sen"], "B": ["firm_sen", "naics2_sen", "sen"], "C": ["firm_fam", "firm", "fam"], "D": ["fam_sen", "fam"]}
    b["naics2"] = b.spell_naics.astype(str); out = {}
    for cl, ch in chain.items():
        d = b.copy(); tq = pd.Series(np.nan, d.index)
        for lv in ch:
            v = d[keys[lv]].merge(kb[kb.level == lv][keys[lv] + ["t75"]], on=keys[lv], how="left").t75; tq = tq.fillna(v)
        d["tq"] = tq; d = d[d.tq.notna()]
        d["t"] = pd.to_datetime(d.startdate) + d.tq.astype(int).map(lambda m: pd.DateOffset(months=m)); d["t"] = pd.to_datetime(d.t)
        xd = pd.to_datetime(d.firm_exit_date_c)
        d = d[(d.t >= T0) & (d.t + pd.DateOffset(months=24) <= CUT) & ~(xd.notna() & (xd <= d.t))].copy(); xd = pd.to_datetime(d.firm_exit_date_c)
        d["delayed"] = (pd.to_datetime(d.spell_end) > d.t).astype(float)
        d["exit"] = 100.0 * ((d.firm_exit_c == 1) & (xd <= d.t + pd.DateOffset(months=24)))
        d = d.drop(columns="naics2").merge(fv, on="firm_key", how="left"); d["uoi"] = d.UOI_hat; d["delayed_x_uoi"] = d.delayed * d.uoi
        d["experience_sq"] = d.experience_at_spell ** 2; d["tyear"] = d.t.dt.year; d["syear"] = pd.to_datetime(d.startdate).dt.year; d["exp_t"] = d.experience_at_spell + d.tq / 12
        out[cl] = groups(add_highest(d.dropna(subset=["seniority", "job_family", "uoi"])))
    return out
EXT = extension()
S["ext"] = pd.DataFrame([{"cell": c, "added spells": len(EXT[cl]), "firms": EXT[cl].firm_key.nunique(), "max P75": EXT[cl].tq.max(), "exit": EXT[cl].exit.mean(), "delayed": EXT[cl].delayed.mean()} for cl, c in CELLS.items()])
log(S["ext"].round(2).to_string(index=False))

# ------------------------------------------------------------------------------------------------ variants
log("=== variants (column 5, delayed vs promoted by t)")
def swap(d, s):
    d = d.copy(); d["uoi"] = d.firm_key.map(s).astype(float); d = d[d.uoi.notna()]; d["delayed_x_uoi"] = d.delayed * d.uoi; return d
rows = []
for cl, c in CELLS.items():
    d0 = D[cl]; m = P_(d0); fn = m.firm_key.map(m.firm_key.value_counts())
    big = m[fn >= 20]
    V_ = [("v12: promoted = next spell, no year effects", d0[d0.g_next.isin(["delayed", "promoted"])], [], None),
          ("promoted = highest level by t, no year effects", m, [], None),
          ("MAIN: + year-of-t effects", m, YT, None),
          ("without TCS", m[m.firm_key != "TCS"], YT, None), ("without Infosys", m[m.firm_key != "Infosys"], YT, None),
          ("without TCS and Infosys", m[~m.firm_key.isin(["TCS", "Infosys"])], YT, None),
          ("firms weighted equally (>= 20 spells)", big, YT, 1 / big.firm_key.map(big.firm_key.value_counts())),
          ("experience at t <= 15 years", m[m.exp_t <= 15], YT, None),
          ("ratings-only index UOI-2", swap(m, u.UOI2z), YT, None),
          ("UOI-hat recalibrated without sample persons", swap(m, u.UOI_recal), YT, None),
          ("leak-free index (2017-18 reviews), t >= 2019", swap(m[m.t >= "2019-01-01"], r8), YT, None),
          ("plus spells started 2000-09", pd.concat([m, P_(EXT[cl])], ignore_index=True), YT, None),
          ("comparison: all on-time", d0, YT, None),
          ("comparison: moved sideways", d0[d0.g_hi.isin(["delayed", "sideways"])], YT, None),
          ("comparison: moved down", d0[d0.g_hi.isin(["delayed", "down"])], YT, None),
          ("current sample (start >= 2017)", m[m.syear >= 2017], YT, None)]
    for nm, d, ex, w in V_:
        d = d.copy(); f = fit(d, C5 + ex, w); b1, s1, p1, w1 = two(f, "delayed"); b2, s2, p2, w2 = two(f, "delayed_x_uoi")
        ub = np.average(d.uoi, weights=w) if w is not None else d.uoi.mean(); sh = d.firm_key.value_counts(normalize=True)
        rows.append({"cell": c, "variant": nm, "b1": b1, "se_b1": s1, "p_b1": p1, "wild_b1": w1, "b2": b2, "se_b2": s2, "p_b2": p2, "wild_b2": w2, "N": f.n, "firms": f.G,
                     "effective_firms": 1 / (sh ** 2).sum() if w is None else f.G, "mean_uoi": ub, "b1_at_mean_uoi": b1 + b2 * ub})
        log(f"({c}) {nm:50s} b1 {b1:+.2f} ({s1:.2f}) w {w1:.3f} | b2 {b2:+.2f} ({s2:.2f}) p {p2:.3f} w {w2:.3f} | N {f.n:,} G {f.G}")
S["variants"] = pd.DataFrame(rows)
log("=== six columns on the rebuilt sample (year-of-t effects in columns 2-6)")
SIX = {"col1": ["delayed", "delayed_x_uoi", "uoi"], "col2": ["delayed", "delayed_x_uoi", "uoi"] + IND + YT, "col3": ["delayed", "delayed_x_uoi", "uoi"] + IND + ["log_firm_size", "log_review_volume"] + YT,
       "col4": C4 + YT, "col5": C5 + YT, "col6": C4 + YT}
rows = []
for cl, c in CELLS.items():
    for nm, d in (("promoted", P_(D[cl])), ("all on-time", D[cl])):
        for col, tt in SIX.items():
            f = fit(swap(d, u.UOI2z) if col == "col6" else d, tt); g3 = "uoi" in f.b.index
            rows.append({"cell": c, "comparison": nm, "col": col, "b1": f.b["delayed"], "se_b1": f.se["delayed"], "wild_b1": wild_bootstrap(f, "delayed", REPS, SEED), "b2": f.b["delayed_x_uoi"], "se_b2": f.se["delayed_x_uoi"],
                         "wild_b2": wild_bootstrap(f, "delayed_x_uoi", REPS, SEED), "b3": f.b["uoi"] if g3 else np.nan, "se_b3": f.se["uoi"] if g3 else np.nan, "wild_b3": wild_bootstrap(f, "uoi", REPS, SEED) if g3 else np.nan, "N": f.n, "firms": f.G})
S["six"] = pd.DataFrame(rows)
log("=== the presentation's own specification (start >= 2017, all on-time, no year effects) without the two largest firms")
rows = []
for cl, c in CELLS.items():
    d0 = D[cl][D[cl].syear >= 2017]
    for nm, d in (("presentation", d0), ("without TCS", d0[d0.firm_key != "TCS"]), ("without Infosys", d0[d0.firm_key != "Infosys"]), ("without TCS and Infosys", d0[~d0.firm_key.isin(["TCS", "Infosys"])])):
        f = fit(d, C5); b1, s1, p1, w1 = two(f, "delayed"); b2, s2, p2, w2 = two(f, "delayed_x_uoi")
        rows.append({"cell": c, "variant": nm, "b1": b1, "se_b1": s1, "wild_b1": w1, "b2": b2, "se_b2": s2, "p_b2": p2, "wild_b2": w2, "N": f.n, "firms": f.G})
S["presentation"] = pd.DataFrame(rows); log(S["presentation"].round(3).to_string(index=False))
assert abs(S["presentation"].query("cell=='a' and variant=='presentation'").b2.iloc[0] - 1.148) < 0.01

# ------------------------------------------------------------------------------------------------ three groups
log("=== cohort vs ladder length: A start>=2017; B start 2010-16, P75<=88; C start 2010-16, P75>88")
rows, lev = [], []
for cl, c in CELLS.items():
    for nm, sub in (("all firms", lambda d: d), ("without TCS and Infosys", lambda d: d[~d.firm_key.isin(["TCS", "Infosys"])])):
        d = sub(P_(D[cl])).copy(); old = (d.syear <= 2016).astype(float); lng = old * (d.tq > 88)
        d["old"], d["lng"] = old, lng
        for k, s in (("old", old), ("lng", lng)):
            d[f"d_{k}"] = d.delayed * s; d[f"dxu_{k}"] = d.delayed_x_uoi * s; d[f"u_{k}"] = d.uoi * s
        f = fit(d, C5 + ["old", "lng", "d_old", "d_lng", "dxu_old", "dxu_lng", "u_old", "u_lng"] + YT)
        for lab, keys in (("A", []), ("B", ["old"]), ("C", ["old", "lng"])):
            for q, base in (("b1", "delayed"), ("b2", "delayed_x_uoi")):
                k = [base] + [("d_" if q == "b1" else "dxu_") + x for x in keys]; est = f.b[k].sum(); se = np.sqrt(f.V.loc[k, k].values.sum())
                n = int(((d.old == (lab != "A")) & (d.lng == (lab == "C"))).sum())
                lev.append({"cell": c, "firms": nm, "group": lab, "coef": q, "est": est, "se": se, "p": 2 * stats.t.sf(abs(est / se), f.df), "n": n})
        for lab, k in (("B-A (cohort)", "old"), ("C-B (ladder length)", "lng")):
            for q, pre in (("b1", "d_"), ("b2", "dxu_")):
                b, s, p, w = two(f, pre + k); rows.append({"cell": c, "firms": nm, "contrast": lab, "coef": q, "est": b, "se": s, "p": p, "wild": w})
S["three_levels"], S["three_contrasts"] = pd.DataFrame(lev), pd.DataFrame(rows)
log(S["three_levels"].query("coef=='b2'").round(3).to_string(index=False)); log(S["three_contrasts"].query("coef=='b2'").round(3).to_string(index=False))

# ------------------------------------------------------------------------------------------------ proportional scale
log("=== logit / complementary log-log (main sample)")
rows = []
for cl, c in CELLS.items():
    d = P_(D[cl]); r = d.groupby("firm_key").exit.mean(); d = d[d.firm_key.map(r).between(0.001, 99.999)].copy()
    X, names = design(d, C5 + YT); X, names, _ = _drop_collinear(X, names); y = (d.exit > 0).astype(float).to_numpy()
    for nm, link in (("logit", sm.families.links.Logit()), ("cloglog", sm.families.links.CLogLog())):
        m = sm.GLM(y, X, family=sm.families.Binomial(link)).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.firm_key)[0]})
        i, j = names.index("delayed"), names.index("delayed_x_uoi")
        rows.append({"cell": c, "model": nm, "b1": m.params[i], "se_b1": m.bse[i], "b2": m.params[j], "se_b2": m.bse[j], "p_b2": m.pvalues[j], "N": len(y), "converged": m.converged})
S["logit"] = pd.DataFrame(rows); log(S["logit"].round(4).to_string(index=False))

# ------------------------------------------------------------------------------------------------ before t
log("=== what happens before t, by UOI (definition (a), t in 2017-01..2026-05, fully observed to t)")
f_ = full[full.tq_A_q75.notna()].copy(); f_["t"] = pd.to_datetime(f_.t_A_q75); f_ = f_[(f_.t >= T0) & (f_.t <= CUT)].dropna(subset=["UOI_hat", "job_family", "seniority"])
nsf, xd = pd.to_datetime(f_.next_startdate_firm), pd.to_datetime(f_.firm_exit_date_c)
mv = nsf.notna() & (nsf <= f_.t); lf = ~mv & xd.notna() & (xd <= f_.t)
f_["ev"] = np.select([lf, mv & (f_.next_sen > f_.seniority), mv], ["left the firm", "promoted", "other move"], "still in grade")
f_["gone_by_t"] = 100.0 * (xd.notna() & (xd <= f_.t)); f_["uoi"] = f_.UOI_hat; f_["tyear"] = f_.t.dt.year
q = pd.qcut(u.UOI_hat, 3, labels=["low", "mid", "high"]); f_["tercile"] = f_.firm_key.map(q).astype(str)
tb = pd.crosstab(f_.tercile, f_.ev, normalize="index").mul(100).loc[["low", "mid", "high"]]; tb["left by t (any route)"] = f_.groupby("tercile").gone_by_t.mean(); tb["spells"] = f_.tercile.value_counts()
nt = f_[~f_.firm_key.isin(["TCS", "Infosys"])]; tb["left first, excl. TCS+Infosys"] = 100 * nt.assign(l=nt.ev == "left the firm").groupby("tercile").l.mean(); S["before_t"] = tb; log(tb.round(1).to_string())
rows = []
for nm, d in (("all firms", f_), ("without TCS and Infosys", nt)):
    for ev in ["left the firm", "promoted", "other move", "still in grade"]:
        d = d.copy(); d["yy"] = 100.0 * (d.ev == ev); f = fit(d, ["uoi"] + IND + ["log_firm_size", "log_review_volume", "C(naics2)"] + YT, y="yy"); b, s, p, w = two(f, "uoi")
        rows.append({"firms": nm, "first event by t": ev, "coef on UOI (pp per SD)": b, "se": s, "p": p, "wild": w, "N": f.n})
S["before_t_reg"] = pd.DataFrame(rows); log(S["before_t_reg"].round(3).to_string(index=False))

# ------------------------------------------------------------------------------------------------ gap reliability
g = P_(a).assign(np_=lambda x: (x.g_hi != "promoted").astype(int)); g = a[a.g_hi != "ended"].assign(np_=lambda x: (x.g_hi != "promoted").astype(int))
G_ = g.groupby(["firm_key", "np_"]).exit.agg(["size", "mean"]).unstack(); G_ = G_[(G_[("size", 0)] >= 20) & (G_[("size", 1)] >= 20)]
gap = (G_[("mean", 1)] - G_[("mean", 0)]).rename("gap").to_frame().join(u[["UOI_hat", "UOI2z"]]); gap["n"] = G_["size"].sum(axis=1)
sv = sum(G_[("mean", k)] * (100 - G_[("mean", k)]) / G_[("size", k)] for k in (0, 1)); gap["se"] = np.sqrt(sv)
def ci(r, n): h = 1.96 / np.sqrt(n - 3); return np.tanh(np.arctanh(r) - h), np.tanh(np.arctanh(r) + h)
r1, r2 = stats.pearsonr(gap.UOI_hat, gap.gap), stats.pearsonr(gap.UOI2z, gap.gap)
S["gap"] = gap; S["gap_stats"] = {"r_hat": r1[0], "p_hat": r1[1], "ci_hat": ci(r1[0], len(gap)), "r_two": r2[0], "p_two": r2[1], "ci_two": ci(r2[0], len(gap)), "n": len(gap),
                                  "noise_share": sv.mean() / gap.gap.var(), "small": int((gap.n < 150).sum())}; log(S["gap_stats"])

# ------------------------------------------------------------------------------------------------ descriptives
sh = a.firm_key.value_counts(normalize=True); fp = full.groupby("firm_key").agg(p75=("tq_A_q75", "mean")).join(u.UOI_hat); rp = stats.pearsonr(fp.p75, fp.UOI_hat)[0]
C12 = pd.read_pickle("v12/outputs/v12_results.pkl")["C"]
mis = lambda rr: {k: 0.5 * (C12.loc[rr].iloc[:, j] - C12.loc[rr].iloc[:, 0]).abs().sum() for k, j in (("current", 1), ("rebuilt", 2))}
lv = [i for i in C12.index if i.startswith("Level")]; sc = [i for i in C12.index if i.endswith("(\\%)") and not i.startswith(("Level", "Start", "Spells at", "Share"))]
S["desc"] = {"share_TCS": sh["TCS"], "share_TCS_INFY": sh["TCS"] + sh["Infosys"], "eff_firms": 1 / (sh ** 2).sum(), "r_p75_uoi": rp, "ci_p75_uoi": ci(rp, len(fp)),
             "mismatch_level": mis(lv), "mismatch_sector": mis(sc), "psu_mean": u[u.psu_flag == 1].UOI_hat.mean(), "nonpsu_mean": u[u.psu_flag == 0].UOI_hat.mean(),
             "exp_t_mean": a.exp_t.mean(), "exp_t_over15": (a.exp_t > 15).mean(), "left_before_t": int((full.tq_A_q75.notna() & pd.to_datetime(full.firm_exit_date_c).le(pd.to_datetime(full.t_A_q75))).sum()),
             "n_bench": int(full.tq_A_q75.notna().sum()), "used_share": len(a) / full.tq_A_q75.notna().sum()}
cu = full[(full.estimation == 1) & full.tq_A_q75.notna()]; ct, cx = pd.to_datetime(cu.t_A_q75), pd.to_datetime(cu.firm_exit_date_c); notleft = ~(cx.notna() & (cx <= ct))
S["desc"]["t_after_end"] = int((notleft & (ct > CUT)).sum()); S["desc"]["window_only"] = int((notleft & (ct <= CUT) & (ct + pd.DateOffset(months=24) > CUT)).sum()); log(S["desc"])
desc = pd.read_csv("outputs_v8/data/uoi8_final_firm_rating.csv")

# ------------------------------------------------------------------------------------------------ figures
h = full[full.tq_A_q75.notna()].copy(); h["t24"] = pd.to_datetime(h.t_A_q75) + pd.DateOffset(months=24); h["new"] = pd.to_datetime(h.startdate) >= T0
fig, axes = plt.subplots(2, 3, figsize=(14, 7.6), sharex=True); bins = pd.date_range("2012-01-01", "2043-01-01", freq="6MS")
for ax, l in zip(axes.flat, range(1, 7)):
    x = h[h.seniority == l]; ax.hist([x[~x.new].t24, x[x.new].t24], bins=bins, stacked=True, color=[GREY, BLUE], label=["started 2010-16", "started 2017 or later"]); ax.axvline(CUT, color=RED, lw=1.5, ls="--", label="data end, May 2026")
    ax.set_title(f"Level {l}: {len(x):,} spells\nbeyond May 2026: {100 * (x.t24 > CUT).mean():.0f}% of all, {100 * (x[x.new].t24 > CUT).mean():.0f}% of 2017+ starts", loc="left", fontsize=10)
    ax.tick_params(labelsize=9)
for ax in axes[1]: ax.set_xlabel("t + 24 months (definition (a))", fontsize=10)
for ax in axes[:, 0]: ax.set_ylabel("Mid-career spells", fontsize=10)
hl = axes[0, 0].get_legend_handles_labels(); fig.legend(*hl, loc="upper center", ncol=3, frameon=False, fontsize=10); fig.tight_layout(rect=(0, 0, 1, .95)); fig.savefig(f"{FIG}/v13_t24_histogram.png", dpi=200); plt.close(fig)
S["level7"] = int((h.seniority == 7).sum())

fig, (l, mid, r) = plt.subplots(1, 3, figsize=(16.5, 4.9)); sz = 10 + 60 * np.sqrt(gap.n / gap.n.max())
l.scatter(gap.UOI_hat, gap.gap, s=sz, color=BLUE, alpha=.7, label=f"UOI-hat: r = {r1[0]:.2f}"); l.scatter(gap.UOI2z, gap.gap, s=sz, color=ORANGE, marker="s", alpha=.6, label=f"UOI-2: r = {r2[0]:.2f}")
l.axhline(0, color="black", lw=.6); l.set_xlabel("Index (SD units)", fontsize=11); l.set_ylabel("Exit if not promoted by t minus\nexit if promoted by t (pp)", fontsize=11); l.legend(frameon=False, fontsize=9); l.set_title(f"Firm up-or-out gap vs the index ({len(gap)} firms)", loc="left", fontsize=11)
PR = pd.read_pickle("v12/outputs/v12_results.pkl")["PR"]; mx = PR[["2010-16", "2017-24"]].max().max(); mid.scatter(PR["2010-16"], PR["2017-24"], s=16, color=BLUE, alpha=.7); mid.plot([0, mx], [0, mx], color=GREY, ls=":", lw=1)
mid.set_xlabel("Firm annual exit rate, 2010-16 (%)", fontsize=11); mid.set_ylabel("Firm annual exit rate, 2017-24 (%)", fontsize=11); mid.set_title(f"Persistence of firm exit rates: r = {PR[['2010-16', '2017-24']].corr().iloc[0, 1]:.2f}", loc="left", fontsize=11)
for col, colr, mk, k in (("early", BLUE, "o", "r_early_w"), ("late", ORANGE, "s", "r_late_w")):
    w_ = tgt[f"n_{col}"]; r.scatter(tgt.UOI_hat, tgt[col], s=8 + 70 * np.sqrt(w_ / w_.max()), color=colr, marker=mk, alpha=.6, label=f"{'2010-16 (calibration)' if col == 'early' else '2017-23 (same measure)'}: weighted r = {S['index'][k]:.2f}")
r.axhline(0, color="black", lw=.6); r.set_xlabel("UOI-hat (SD units)", fontsize=11); r.set_ylabel("Excess exit rate of non-promoted spells (pp)", fontsize=11); r.legend(frameon=False, fontsize=9); r.set_title("UOI-hat vs the exit rate it was fitted to", loc="left", fontsize=11)
fig.tight_layout(); fig.savefig(f"{FIG}/v13_index_diagnostics.png", dpi=200); plt.close(fig)

s = u.sort_values("UOI_hat", ascending=False); t = pd.concat([s.head(15), s.tail(15)]).iloc[::-1]
fig, ax = plt.subplots(figsize=(10, 7.6)); yp = np.r_[np.arange(15), np.arange(16, 31)]; bb = ax.barh(yp, t.UOI_hat, color=[RED if v > 0 else BLUE for v in t.UOI_hat], height=.7)
for b_, k in zip(bb, t.psu_flag):
    if k: b_.set_hatch("///"); b_.set_edgecolor("black")
for y_, v in zip(yp, t.UOI_hat): ax.text(v + (.04 if v > 0 else -.04), y_, f"{v:+.2f}", va="center", ha="left" if v > 0 else "right", fontsize=8)
ax.set_yticks(yp); ax.set_yticklabels(t.index, fontsize=9); ax.axvline(0, color="black", lw=.8); ax.set_xlim(-3.1, 3.3); ax.set_xlabel("UOI-hat (SD units, 127 firms)", fontsize=11); fig.tight_layout(); fig.savefig(f"{FIG}/v13_uoihat_ranking.png", dpi=200); plt.close(fig)
fig, ax = plt.subplots(figsize=(10, 6.2)); ax.scatter(u.mean_rating_promotions, u.mean_rating_job_security, s=14, color="#cfcfcf")
for dd, colr, lb in ((s.head(15), RED, "15 highest UOI-hat"), (s.tail(15), BLUE, "15 lowest UOI-hat")):
    ax.scatter(dd.mean_rating_promotions, dd.mean_rating_job_security, s=42, color=colr, label=lb)
    off = {"Sanofi": (-6, -11), "Reliance Industries": (-62, 6), "Motilal Oswal Financial Services": (5, 5), "Reliance Communications": (5, -8), "Tech Mahindra": (-52, 4), "Hexaware": (5, -8), "IndusInd Bank": (-52, 4),
           "RBL Bank": (0, 6), "Subex": (-26, 3), "Coforge": (5, -4), "R Systems International": (5, -2), "Saksoft": (-30, -9), "Hindalco Industries": (-70, 4)}
    for k, x in dd.iterrows(): ax.annotate(k.strip(), (x.mean_rating_promotions, x.mean_rating_job_security), fontsize=7, xytext=off.get(k.strip(), (5, -3)), textcoords="offset points")
ax.set_xlabel("Mean promotions rating (1-5)", fontsize=11); ax.set_ylabel("Mean job-security rating (1-5)", fontsize=11); ax.legend(frameon=False, fontsize=9, loc="lower right"); fig.tight_layout(); fig.savefig(f"{FIG}/v13_uoihat_ratings.png", dpi=200); plt.close(fig)
fig, axes = plt.subplots(1, 4, figsize=(14, 3.7), sharey=True); S["delay_corr"] = {}
for ax, c in zip(axes, "abcd"):
    x = u[["UOI_hat", f"share_delayed_P75_{c}"]].dropna(); rr = stats.pearsonr(x.iloc[:, 0], x.iloc[:, 1]); S["delay_corr"][c] = rr
    ax.scatter(x.iloc[:, 0], 100 * x.iloc[:, 1], s=14, color=BLUE, alpha=.7); ax.set_title(f"({c}) r = {rr[0]:.2f} (p = {rr[1]:.2f})", loc="left", fontsize=10); ax.set_xlabel("UOI-hat", fontsize=10); ax.tick_params(labelsize=9)
axes[0].set_ylabel("Spells flagged Delayed (%)", fontsize=10); fig.tight_layout(); fig.savefig(f"{FIG}/v13_uoihat_vs_delay.png", dpi=200); plt.close(fig)
S["ratings_r"] = u[["mean_rating_promotions", "mean_rating_job_security"]].corr().iloc[0, 1]; S["top"] = list(s.head(15).index); S["bottom"] = list(s.tail(15).index)

pd.to_pickle(S, f"{OUT}/v13_results.pkl")
with pd.ExcelWriter(f"{TAB}/v13_results.xlsx") as xw:
    for k in ("variants", "three_levels", "three_contrasts", "logit", "before_t_reg", "recode", "ext", "presentation", "six"): S[k].to_excel(xw, sheet_name=k, index=False)
    for k in ("before_t", "groups", "gap", "target"): S[k].to_excel(xw, sheet_name=k)
    pd.Series({**S["index"], **{k: str(v) for k, v in {**S["gap_stats"], **S["desc"]}.items()}}).to_frame("value").to_excel(xw, sheet_name="statistics")
log(f"done ({time.time() - t00:.0f}s)")
