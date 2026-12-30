"""v5 Stage 2: main regression programme (Table 1 columns), FE-package cross-check, wild-cluster bootstrap,
role checks. Exit_{i,j,t} (pp) = a + b1 Delayed + b2 Delayed x UOI_j + b3 UOI_j + g'X + e, firm-clustered SEs.
Main case: cell (a) = A, q = 75, H = 24, estimation window, mid-career, at risk at threshold."""
import sys, time
sys.path.insert(0, "src")
import numpy as np, pandas as pd
from v5_common import *
from v5_data import load_base, make_sample
from v5_reg import *

Tee("stage2_regressions")
t0 = time.time()
base = load_base()
hdr("B1. Sample funnel (cell (a), P75, H24)")
c = con()
fun = c.sql(f"""SELECT COUNT(*) all_spells, SUM(estimation) est, SUM(estimation*mid_career) est_mid,
   SUM(CASE WHEN estimation=1 AND mid_career=1 AND in_A_q75_h24=1 THEN 1 ELSE 0 END) at_risk
   FROM '{PANEL}'""").df().iloc[0]
d = make_sample(base, "A", 75, 24, "UOI_hat")
funnel = pd.DataFrame([["spell panel (127 firms, start 2010-01..2024-05, tig>=1)", int(fun.all_spells)],
                       ["estimation window (start 2017-01-01..2024-05-01)", int(fun.est)],
                       ["mid-career (6-15 yrs experience at spell start)", int(fun.est_mid)],
                       ["at risk at cell (a) P75 threshold, H=24 follow-up observed", int(fun.at_risk)],
                       ["non-missing every control in any column (final)", len(d)]], columns=["stage", "spells"])
print(funnel.to_string(index=False)); funnel.to_csv(f"{TAB}/sample_funnel_v5.csv", index=False)
print(f"firms: {d.firm_key.nunique()}; persons: {d.user_id.nunique():,}; mean exit (pp): {d.exit.mean():.3f}; "
      f"delayed share: {d.delayed.mean():.4f}")

hdr("E. Delayed shares by cell and percentile, estimation mid-career sample")
rows = []
for cl in CELLS:
    for q in QS:
        all_ = base[f"delayed_{cl}_q{q}"].mean(); ar = base.loc[base[f"in_{cl}_q{q}_h24"] == 1, f"delayed_{cl}_q{q}"].mean()
        rows.append({"cell": CELL_LABEL[cl], "q": q, "target": 1 - q / 100, "share_delayed_all_defined": all_,
                     "share_delayed_at_risk_h24": ar, "n_defined": int(base[f"delayed_{cl}_q{q}"].notna().sum()),
                     "n_at_risk_h24": int((base[f"in_{cl}_q{q}_h24"] == 1).sum())})
ds = pd.DataFrame(rows); print(ds.round(4).to_string(index=False)); ds.to_csv(f"{TAB}/delayed_shares_by_cell.csv", index=False)

hdr("B2. Controls by level and roles")
for lvl, ctl in CONTROL_GROUPS.items():
    print(f"  {lvl:11s}: {', '.join(ctl)}")
print("  fixed effects: firm (l_j) in col5/col7; industry d_k = naics2 of the firm (col4, col6, col8, col9); "
      "cohort c = spell-start year (col7)")
print("  spell_category: EXCLUDED everywhere")
for s in SPECS:
    fs = formula_string(s); print(f"  {s}: {fs}")
    assert "spell_category" not in fs
check("spell_category is in no formula", all("spell_category" not in formula_string(s) for s in SPECS))

hdr("B3. Table 1 columns (same sample in cols 1-8)")
samples = {u: make_sample(base, "A", 75, 24, u) for u in ["UOI_hat", "UOI2", "UOI4"]}
ids = samples["UOI_hat"].spell_id.values
fits, res = {}, []
for s, spec in SPECS.items():
    dd = make_sample(base, "A", 75, 24, spec["uoi"])
    if s != "col9":
        assert np.array_equal(dd.spell_id.values, ids), f"{s}: sample differs"
    f = ols(dd, formula_terms(s)); fits[s] = f
    print(f"{s:5s} N={f.n:,} firms(clusters)={f.G} K={f.K} R2={f.r2:.4f} | b1={f.b['delayed']:+.4f} ({f.se['delayed']:.4f}) "
          f"b2={f.b['delayed_x_uoi']:+.4f} ({f.se['delayed_x_uoi']:.4f})"
          + (f" b3={f.b['uoi']:+.4f} ({f.se['uoi']:.4f})" if "uoi" in f.b.index else " b3=absorbed")
          + (f"  [dropped collinear: {f.dropped}]" if f.dropped else ""))
    res.append(summary_row(f, s, {"spec": SPEC_LABEL[s], "uoi_version": spec["uoi"], "formula": formula_string(s),
                                  "same_sample": s != "col9"}))
Ns = {s: fits[s].n for s in SPECS if s != "col9"}
check("sample identical across columns 1-8", len(set(Ns.values())) == 1, str(Ns))
check("127 clusters in every main column", all(fits[s].G == 127 for s in SPECS if s != "col9"),
      str({s: fits[s].G for s in SPECS}))
print(f"col9 (group-level UOI_g) runs on the subsample with a qualifying firm x family group: N={fits['col9'].n:,}, "
      f"clusters={fits['col9'].G}")

hdr("B4. Cross-check: statsmodels and linearmodels vs v5 engine")
import statsmodels.formula.api as smf
from linearmodels.iv import IV2SLS, AbsorbingLS
dd = samples["UOI_hat"]
sm1 = smf.ols("exit ~ delayed + delayed_x_uoi + uoi", dd).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(dd.firm_key)[0]})
lm1 = IV2SLS(dd.exit, dd[["delayed", "delayed_x_uoi", "uoi"]].assign(const=1.0), None, None).fit(
    cov_type="clustered", clusters=pd.factorize(dd.firm_key)[0], debiased=True)
chk = []
for t in ["delayed", "delayed_x_uoi", "uoi"]:
    chk.append({"column": "col1", "term": t, "v5_engine": fits["col1"].b[t], "statsmodels": sm1.params[t], "linearmodels": lm1.params[t],
                "se_v5": fits["col1"].se[t], "se_statsmodels": sm1.bse[t], "se_linearmodels": lm1.std_errors[t]})
# col5 via AbsorbingLS (firm FE absorbed) vs dense firm dummies
X5 = dd[["delayed", "delayed_x_uoi", "experience_at_spell", "experience_sq"]].copy()
X5 = pd.concat([X5, pd.get_dummies(dd[["seniority", "job_family"]].astype(str), drop_first=True, dtype=float)], axis=1)
ab = AbsorbingLS(dd.exit, X5, absorb=pd.DataFrame({"firm": pd.Categorical(dd.firm_key)})).fit(
    cov_type="clustered", clusters=pd.factorize(dd.firm_key)[0])
for t in ["delayed", "delayed_x_uoi"]:
    chk.append({"column": "col5", "term": t, "v5_engine": fits["col5"].b[t], "statsmodels": np.nan, "linearmodels": ab.params[t],
                "se_v5": fits["col5"].se[t], "se_statsmodels": np.nan, "se_linearmodels": ab.std_errors[t]})
chk = pd.DataFrame(chk); print(chk.round(6).to_string(index=False)); chk.to_csv(f"{TAB}/fe_package_check.csv", index=False)
ok1 = (np.abs(chk.v5_engine - chk.statsmodels).dropna() < 5e-5).all() and (np.abs(chk.v5_engine - chk.linearmodels) < 5e-5).all()
check("statsmodels and FE-package (linearmodels) agree with v5 engine to 4 decimals (col1; col5 vs AbsorbingLS)", ok1)

hdr("B5. Wild-cluster bootstrap (Rademacher, 9,999 reps, null imposed, seed 42) for cols 1-6")
wb = []
for s in ["col1", "col2", "col3", "col4", "col5", "col6"]:
    t1 = time.time()
    p1 = wild_bootstrap(fits[s], "delayed", 9999, SEED, "two"); p2 = wild_bootstrap(fits[s], "delayed_x_uoi", 9999, SEED, "pos")
    wb.append({"model": s, "p_wild_b1_twosided": p1, "p_wild_b2_onesided": p2})
    print(f"{s}: wild p(b1, two-sided) = {p1:.4f}; wild p(b2 > 0, one-sided) = {p2:.4f}   ({time.time()-t1:.0f}s)")
wb = pd.DataFrame(wb)
res = pd.DataFrame(res).merge(wb, on="model", how="left")
res.to_csv(f"{DAT}/regression_results_v5.csv", index=False)
# long coefficient file (non-dummy terms)
co = []
for s, f in fits.items():
    for t in f.names:
        if "=" not in t:
            co.append({"model": s, "term": t, "coef": f.b[t], "se": f.se[t], "t": f.t[t], "p": f.p[t]})
pd.DataFrame(co).to_csv(f"{DAT}/regression_coefs_v5.csv", index=False)

hdr("B6. Role checks on the col-5 specification")
dd = samples["UOI_hat"].copy()
fams = dd.job_family.value_counts(); ref = fams.index[0]
print("job-family counts in sample:"); print(fams.to_string()); print(f"reference family for interactions: {ref}")
rc = []
dx, ux = [], []
for fam in fams.index[1:]:
    k = fam.replace(" ", "_")
    dd[f"delayed_x_fam_{k}"] = dd.delayed * (dd.job_family == fam); dx.append(f"delayed_x_fam_{k}")
    dd[f"uoi_x_fam_{k}"] = dd.uoi * (dd.job_family == fam); ux.append(f"uoi_x_fam_{k}")
f1 = ols(dd, formula_terms("col5", dx)); F, pF, q = wald(f1, dx)
rc.append({"check": "Delayed x job_family interactions (col5)", "N": f1.n, "b1": f1.b["delayed"], "se_b1": f1.se["delayed"],
           "p_b1": f1.p["delayed"], "b2": f1.b["delayed_x_uoi"], "se_b2": f1.se["delayed_x_uoi"],
           "p_b2_onesided": p_one_sided_pos(f1, "delayed_x_uoi"), "joint_F": F, "joint_p": pF, "joint_q": q,
           "note": f"b1 = delay effect for reference family {ref}; F-test: all Delayed x family = 0"})
f2 = ols(dd, formula_terms("col5", ux)); F2, pF2, q2 = wald(f2, ux)
rc.append({"check": "UOI x job_family interactions (col5)", "N": f2.n, "b1": f2.b["delayed"], "se_b1": f2.se["delayed"],
           "p_b1": f2.p["delayed"], "b2": f2.b["delayed_x_uoi"], "se_b2": f2.se["delayed_x_uoi"],
           "p_b2_onesided": p_one_sided_pos(f2, "delayed_x_uoi"), "joint_F": F2, "joint_p": pF2, "joint_q": q2,
           "note": "F-test: all UOI x family = 0 (UOI main effect absorbed by firm FE)"})
for fam in ["software_engineering", "operations_bpo"]:
    sub = dd[dd.job_family == fam]
    if len(sub) == 0:
        print(f"family {fam} not present"); continue
    spec = dict(groups=["individual"], fe=["firm_key"], uoi="UOI_hat")
    terms = formula_terms(spec) + ["C(seniority)"]
    f3 = ols(sub, terms)
    rc.append({"check": f"within {fam} only (col5 minus family dummies)", "N": f3.n, "b1": f3.b["delayed"], "se_b1": f3.se["delayed"],
               "p_b1": f3.p["delayed"], "b2": f3.b["delayed_x_uoi"], "se_b2": f3.se["delayed_x_uoi"],
               "p_b2_onesided": p_one_sided_pos(f3, "delayed_x_uoi"), "joint_F": np.nan, "joint_p": np.nan, "joint_q": np.nan,
               "note": f"clusters={f3.G}"})
rc = pd.DataFrame(rc); print(rc.drop(columns="note").round(4).to_string(index=False)); rc.to_csv(f"{TAB}/role_checks.csv", index=False)
save_checks("stage2")
print(f"\nstage 2 done ({time.time()-t0:.0f}s)")
