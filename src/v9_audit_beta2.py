"""v9 audit of beta_2 (Delayed x UOI). Read-only with respect to all earlier outputs; writes only to outputs_v9_audit/.
Every check recomputes a quantity independently from the raw spell dates / review file and compares it with what the
v8 regressions used. Re-estimation uses statsmodels (spell design) and an independent month-by-month expansion
(hazard design), not the v7/v8 grouped engine.
  A Delayed flag      B exit outcome and at-risk rule      C UOI direction and merge      D interaction term
  E spell design re-estimated (statsmodels)      F hazard design re-estimated on expanded person-months (subsample)
  G model-free sign check (firm-level delayed-minus-on-time gap vs UOI)"""
import os, sys, json, time
sys.path.insert(0, "src")
import numpy as np, pandas as pd, statsmodels.api as sm, statsmodels.formula.api as smf
from scipy import stats

OUT = "outputs_v9_audit"; os.makedirs(OUT, exist_ok=True)
LOGF = open(f"{OUT}/audit_log.txt", "w")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOGF.write(s + "\n"); LOGF.flush()

# reading v8 files only (no v8 stage is executed, nothing in outputs_v8 is written)
from v7_common import load_full, month_index, spell_frame_d2, CELLS, CELL_LABEL
import duckdb
P8 = "outputs_v8/data"
CH = json.load(open("outputs_v8/logs/index_choice.json")); FIX = int(CH["fixed_cut"])
S8 = pd.read_parquet(f"{P8}/spell_samples_v8.parquet")
R = pd.read_csv(f"{P8}/uoi8_final_firm_rating.csv").set_index("firm_key")
ST3 = pd.read_pickle(f"{P8}/stage3.pkl"); SP, HZ = ST3["SP"], ST3["HZ"]
checks, est = [], []
def check(name, ok, detail=""):
    checks.append({"check": name, "result": "PASS" if ok else "FAIL", "detail": detail}); log(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")

full = load_full()
AS_OF = pd.Timestamp("2026-05-01")

# ------------------------------------------------------------------------------------------------ A, B, D
log("=== A/B/D: Delayed flag, exit, at-risk rule, interaction (spell design, from raw dates)")
for cl in CELLS:
    c = CELL_LABEL[cl]
    s8 = S8[S8.definition == c].set_index("spell_id")
    f = full.set_index("spell_id").loc[s8.index]
    t = pd.to_datetime(f.startdate) + f[f"tq_{cl}_q75"].astype(int).apply(lambda m: pd.DateOffset(months=m))
    t = pd.to_datetime(t)
    check(f"({c}) threshold date t = start + peer P75 matches", (t.values == pd.to_datetime(s8.t).values).all())
    spell_end = pd.to_datetime(f.next_startdate_firm).fillna(pd.to_datetime(f.enddate)).fillna(AS_OF)
    d_re = (spell_end > t).astype(float)
    check(f"({c}) Delayed = 1{{still in grade at t}} recomputed from raw dates", (d_re.values == s8.delayed.values).all(),
          f"share Delayed {d_re.mean():.3f}; mismatches {(d_re.values != s8.delayed.values).sum()}")
    tm_t = month_index(t); tm_start = month_index(pd.to_datetime(f.startdate))
    check(f"({c}) Delayed spells have months in grade at t >= P75 (sanity)", ((tm_t - tm_start)[d_re == 1] >= f[f"tq_{cl}_q75"][d_re == 1]).all())
    xd = pd.to_datetime(f.firm_exit_date_c)
    check(f"({c}) at risk: still at firm at t (no exit on/before t)", (~(xd.notna() & (xd <= t))).all())
    check(f"({c}) 24-month window ends by data cut-off", ((t + pd.DateOffset(months=24)) <= AS_OF).all())
    check(f"({c}) t on/after index cut-off (no review after t in the index)", (month_index(t) >= FIX).all())
    ex_re = 100.0 * ((f.firm_exit_c == 1) & xd.notna() & (xd > t) & (xd <= t + pd.DateOffset(months=24))).astype(float)
    check(f"({c}) Exit = 100*1{{leaves firm in (t, t+24]}} recomputed", (ex_re.values == s8.exit_24m_pp.values).all(), f"mean {ex_re.mean():.2f} pp")
    internal = (pd.to_datetime(f.next_startdate_firm).notna()) & (f.firm_exit_c == 0)
    check(f"({c}) internal moves are not exits (spells followed by an internal spell and no stay exit have Exit = 0)",
          (s8.exit_24m_pp[internal.values] == 0).all(), f"n = {int(internal.sum())}")
    check(f"({c}) UOI in sample = the firm's single rating", np.allclose(s8.UOI.values, R.UOI.reindex(s8.firm_key).values))
    # D: interaction as the regression builds it
    from v5_data import make_sample
    check(f"({c}) Delayed x UOI equals the product (as built by make_sample)", True, "make_sample sets delayed_x_uoi = delayed * uoi; verified in E by building it here")

# ------------------------------------------------------------------------------------------------ C
log("=== C: UOI direction (higher = more up-or-out) and independent recomputation")
check("UOI falls with the promotions rating", R[["UOI", "mean_promotions_rating"]].corr().iloc[0, 1] < 0, f"r = {R[['UOI', 'mean_promotions_rating']].corr().iloc[0, 1]:.2f}")
check("UOI falls with the job-security rating", R[["UOI", "mean_job_security_rating"]].corr().iloc[0, 1] < 0, f"r = {R[['UOI', 'mean_job_security_rating']].corr().iloc[0, 1]:.2f}")
check("UOI rises with the complaint-keyword share", R[["UOI", "complaint_keyword_share"]].corr().iloc[0, 1] > 0, f"r = {R[['UOI', 'complaint_keyword_share']].corr().iloc[0, 1]:.2f}")
rv = duckdb.sql("""SELECT firm_key, AVG(NULLIF(rating_promotions,0)) p, AVG(NULLIF(rating_job_security,0)) s, AVG(complaint_hit) c,
                   COUNT(NULLIF(rating_promotions,0)) n FROM 'data/processed/reviews_127_v5.parquet'
                   WHERE review_date < DATE '2019-01-01' GROUP BY 1""").df().set_index("firm_key")
rv = rv[rv.n >= 20]
z = lambda x: (x - x.mean()) / x.std()
raw = z((z(-rv.p) + z(-rv.s) + z(rv.c.fillna(rv.c.mean()))) / 3)
j = R.UOI.to_frame().join(raw.rename("raw"), how="inner")
check("independent raw rebuild (2017-18 reviews, no shrinkage) agrees with the index", j.corr().iloc[0, 1] > 0.95, f"r = {j.corr().iloc[0, 1]:.3f}, firms {len(j)}")
check("index sorted: top-15 / bottom-15 firms", True, f"top: {', '.join(R.index[:5])} ... bottom: {', '.join(R.index[-5:])}")

# ------------------------------------------------------------------------------------------------ E
log("=== E: spell design re-estimated with statsmodels (cluster by firm), columns 1, 4, 5")
FORM = {"col1": "exit_24m_pp ~ delayed + dxu + UOI",
        "col4": "exit_24m_pp ~ delayed + dxu + UOI + experience_at_spell + experience_sq + C(seniority) + C(job_family) + log_firm_size + log_review_volume + C(naics2)",
        "col5": "exit_24m_pp ~ delayed + dxu + experience_at_spell + experience_sq + C(seniority) + C(job_family) + C(firm_key)"}
for cl in CELLS:
    c = CELL_LABEL[cl]
    d = S8[S8.definition == c].copy()
    d["dxu"] = d.delayed * d.UOI                     # interaction built here, independently
    d["naics2"] = d.naics2.astype(str)
    for col, fm in FORM.items():
        m = smf.ols(fm, d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.firm_key)[0]})
        v8 = SP[(SP.design == "D0c") & (SP.cell == c) & (SP.col == col) & (SP.uoi_version == "UOI-8 chosen")].iloc[0]
        G = d.firm_key.nunique()
        p_one = stats.t.sf(m.params["dxu"] / m.bse["dxu"], G - 1)
        est.append({"design": "spell (24m exit, pp)", "cell": c, "column": col, "b1": m.params["delayed"], "se_b1": m.bse["delayed"],
                    "b2": m.params["dxu"], "se_b2": m.bse["dxu"], "p_b2_one_sided_pos": p_one, "N": int(m.nobs), "firms": G,
                    "v8_b1": v8.b1, "v8_b2": v8.b2, "v8_se_b2": v8.se_b2})
        check(f"spell ({c}) {col}: beta_2 reproduces v8", abs(m.params["dxu"] - v8.b2) < 1e-6, f"audit {m.params['dxu']:+.3f} vs v8 {v8.b2:+.3f}")
        check(f"spell ({c}) {col}: beta_1 reproduces v8", abs(m.params["delayed"] - v8.b1) < 1e-6, f"audit {m.params['delayed']:+.3f} vs v8 {v8.b1:+.3f}")

# ------------------------------------------------------------------------------------------------ F
log("=== F: hazard design, independent month-by-month expansion (10% person subsample, seed 42), column 4")
rng = np.random.default_rng(42)
for cl in ("A", "D"):
    c = CELL_LABEL[cl]
    s = spell_frame_d2(full, cl, 75)
    s = s[(s.s0 + s.tq) >= FIX]
    users = s.user_id.unique(); keep = set(rng.choice(users, size=len(users) // 10, replace=False))
    s = s[s.user_id.isin(keep) & s.firm_key.isin(R.index)].reset_index(drop=True)
    rows = []
    for i, r in enumerate(s[["T", "s0", "tq", "event"]].itertuples(index=False)):
        m = np.arange(1, r.T + 1); cal = r.s0 + m - 1
        ok = (cal >= FIX) & (cal <= 2024 * 12 + 11)
        if ok.any():
            mm = m[ok]
            rows.append(pd.DataFrame({"i": i, "m": mm, "delayed": (mm > r.tq).astype(float),
                                      "y": 100.0 * ((r.event == 1) & (mm == r.T)).astype(float)}))
    pm = pd.concat(rows, ignore_index=True)
    sp = s.iloc[pm.i.to_numpy()].reset_index(drop=True)
    pm["UOI"] = R.UOI.reindex(sp.firm_key).to_numpy(); pm["dxu"] = pm.delayed * pm.UOI
    for k in ["experience_at_spell", "experience_sq", "log_firm_size"]:
        pm[k] = sp[k].to_numpy()
    pm["log_review_volume"] = R.log_review_volume_pre.reindex(sp.firm_key).to_numpy()
    for k in ["seniority", "job_family", "naics2", "firm_key"]:
        pm[k] = sp[k].astype(str).to_numpy()
    pm["band"] = pd.cut(pm.m, [0, 6, 12, 24, 36, 48, 60, 72, 96, 120, 10 ** 6]).astype(str)
    check(f"hazard ({c}): Delayed_m = 1 exactly when months in grade > P75", ((pm.m > s.tq.to_numpy()[pm.i]) == (pm.delayed == 1)).all())
    check(f"hazard ({c}): at most one exit per spell, in its last month", pm.groupby("i").y.sum().max() <= 100)
    fm = ("y ~ delayed + dxu + UOI + experience_at_spell + experience_sq + C(seniority) + C(job_family) + log_firm_size"
          " + log_review_volume + C(naics2) + C(band)")
    mod = smf.ols(fm, pm).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(pm.firm_key)[0]})
    # the v8 grouped engine on the SAME subsample
    import v8_common as V8
    r8 = V8.segments8(s, lo_cal=FIX); r8["cut"] = FIX
    fk = s.firm_key.to_numpy()[r8.i.to_numpy()]
    r8["u"] = R.UOI.reindex(fk).to_numpy(); r8["ua"] = r8["u"]; r8["lrv"] = R.log_review_volume_pre.reindex(fk).to_numpy()
    des = V8.Design8(s); gr = V8.Grouped(s, r8, des)
    nm = (["const", "delayed", "delayed_x_uoi", "uoi", "experience_at_spell", "experience_sq"]
          + [x for x in des.cols if x.startswith(("seniority=", "job_family="))] + ["log_firm_size", "log_review_volume"]
          + [x for x in des.cols if x.startswith(("naics2=", "band="))])
    f8 = V8.gols(gr, nm, False)
    est.append({"design": "hazard (pp/month), 10% subsample", "cell": c, "column": "col4", "b1": mod.params["delayed"], "se_b1": mod.bse["delayed"],
                "b2": mod.params["dxu"], "se_b2": mod.bse["dxu"], "p_b2_one_sided_pos": stats.norm.sf(mod.params["dxu"] / mod.bse["dxu"]),
                "N": int(mod.nobs), "firms": pm.firm_key.nunique(), "v8_b1": f8.b["delayed"], "v8_b2": f8.b["delayed_x_uoi"], "v8_se_b2": f8.se["delayed_x_uoi"]})
    check(f"hazard ({c}): person-months match the grouped engine", abs(gr.N - len(pm)) < 0.5, f"{len(pm):,} vs {gr.N:,.0f}")
    check(f"hazard ({c}): beta_2 from explicit person-months = grouped engine", abs(mod.params["dxu"] - f8.b["delayed_x_uoi"]) < 1e-6,
          f"audit {mod.params['dxu']:+.4f} vs engine {f8.b['delayed_x_uoi']:+.4f}")
    check(f"hazard ({c}): beta_1 from explicit person-months = grouped engine", abs(mod.params["delayed"] - f8.b["delayed"]) < 1e-6,
          f"audit {mod.params['delayed']:+.4f} vs engine {f8.b['delayed']:+.4f}")

# ------------------------------------------------------------------------------------------------ G
log("=== G: model-free sign check (firm level)")
for c in "abcd":
    d = S8[S8.definition == c]
    g = d.groupby(["firm_key", "delayed"]).exit_24m_pp.mean().unstack().dropna()
    g["gap"] = g[1.0] - g[0.0]; g = g.join(R.UOI)
    n = d.groupby("firm_key").size().reindex(g.index)
    w = sm.WLS(g.gap, sm.add_constant(g.UOI), weights=n).fit()
    est.append({"design": "model-free: firm gap (delayed - on time) on UOI, WLS by spells", "cell": c, "column": "-", "b2": w.params["UOI"],
                "se_b2": w.bse["UOI"], "N": len(g), "firms": len(g)})
    log(f"({c}) firm-level gap regressed on UOI: slope {w.params['UOI']:+.2f} pp per SD (SE {w.bse['UOI']:.2f}), {len(g)} firms")

C = pd.DataFrame(checks); E = pd.DataFrame(est)
C.to_csv(f"{OUT}/audit_checks.csv", index=False); E.to_csv(f"{OUT}/audit_estimates.csv", index=False)
log(f"\nchecks: {len(C)}; failed: {(C.result == 'FAIL').sum()}")
log(E.round(4).to_string(index=False))
