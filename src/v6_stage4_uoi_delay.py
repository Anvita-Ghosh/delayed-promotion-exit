"""v6 Stage 4: UOI vs delayed promotion for all four benchmark definitions (D1-D3)."""
import sys, time
sys.path.insert(0, "src")
from v6_common import *
import statsmodels.api as sm
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

Tee("stage4_uoi_delay")
plt.rcParams.update(STYLE)
t0 = time.time()
base = load_base()
firm = pd.read_csv(f"{P}/uoi_v5.csv")[["firm_key", "UOI_hat", "UOI4", "UOI2"]]
IDX = {"UOI_hat": "UOI-hat", "UOI4": "UOI-4", "UOI2": "UOI-2"}
KEYS = {"A": ["firm_key", "seniority", "job_family"], "B": ["firm_key", "seniority"], "C": ["firm_key", "job_family"],
        "D": ["job_family", "seniority"]}

hdr("D1. Firm-level correlations")
b = base.copy()
b["log_tig"] = np.log(b.time_in_grade_months.clip(lower=1))
for cl, k in KEYS.items():   # time-in-grade z-score vs the cell's benchmark group (log months, within the cell's keys)
    g = b.groupby(k).log_tig
    sd = g.transform("std").where(lambda x: x > 0)          # groups with <2 spells or zero spread -> missing
    b[f"tigz_{cl}"] = (b.log_tig - g.transform("mean")) / sd
rows = []
def corr_rows(fv, var, extra):
    m = fv.merge(firm, on="firm_key").dropna(subset=[var])
    for ix, lab in IDX.items():
        if len(m) < 3 or m[var].nunique() < 2:
            continue
        pr, pp = stats.pearsonr(m[ix], m[var]); sr, sp = stats.spearmanr(m[ix], m[var])
        rows.append({**extra, "index": lab, "variable": var, "n_firms": len(m), "pearson_r": pr, "pearson_p": pp,
                     "spearman_rho": sr, "spearman_p": sp})
for cl in CELLS:
    for q in QS:
        for basis in ("all mid-career, estimation window", "at-risk regression sample (H24)"):
            s = b if basis.startswith("all") else b[b[f"in_{cl}_q{q}_h24"] == 1]
            fv = s.groupby("firm_key").agg(share_delayed=(f"delayed_{cl}_q{q}", "mean"), n_spells=(f"delayed_{cl}_q{q}", "count")).reset_index()
            fv = fv[fv.n_spells > 0]
            corr_rows(fv, "share_delayed", {"cell": CELL_LABEL[cl], "q": q, "basis": basis})
    fv = b.groupby("firm_key").agg(mean_tig_months=("time_in_grade_months", "mean"), mean_tig_z=(f"tigz_{cl}", "mean")).reset_index()
    for v in ("mean_tig_months", "mean_tig_z"):
        corr_rows(fv, v, {"cell": CELL_LABEL[cl], "q": np.nan, "basis": "all mid-career, estimation window"})
R = pd.DataFrame(rows); R.to_csv(f"{TAB}/uoi_delay_corr_firm.csv", index=False)
show = R[(R.variable == "share_delayed") & (R.q == 75)]
print(show.round(3).to_string(index=False))
print(R[R.variable != "share_delayed"].round(3).to_string(index=False))
print(f"\n|r| > 0.5 anywhere: {(R.pearson_r.abs() > 0.5).sum()} of {len(R)}; max |r| = {R.pearson_r.abs().max():.3f}; "
      f"significant at 5% (Pearson): {(R.pearson_p < .05).sum()} of {len(R)}")

hdr("D2. Individual-level LPM: Delayed (pp) on UOI-hat, P75, at-risk sample")
lp = []
SP = {"(i) no controls": [], "(ii) + individual & job": ["individual", "job"], "(iii) + industry FE": ["individual", "job", "industry"]}
for cl in CELLS:
    d = make_sample(base, cl, 75, 24, "UOI_hat"); d["delayed_pp"] = 100 * d.delayed
    for nm, g in SP.items():
        T = ["uoi"] + sum([CONTROL_GROUPS[x] for x in g], [])
        f = ols(d, T, y="delayed_pp")
        lp.append({"cell": CELL_LABEL[cl], "spec": nm, "N": f.n, "firms": f.G, "coef_uoi_hat_pp_per_SD": f.b["uoi"],
                   "se": f.se["uoi"], "p": f.p["uoi"], "mean_delayed_pp": f.ymean, "r2": f.r2})
lp = pd.DataFrame(lp); print(lp.round(4).to_string(index=False)); lp.to_csv(f"{TAB}/uoi_delay_lpm.csv", index=False)

hdr("D3. Figure: UOI-hat vs share delayed, P75, at-risk basis, 2 x 2")
fig, axes = plt.subplots(2, 2, figsize=(14, 11))
for ax, cl in zip(axes.flat, CELLS):
    s = b[b[f"in_{cl}_q75_h24"] == 1]
    fv = s.groupby("firm_key").agg(share=(f"delayed_{cl}_q75", "mean"), n=(f"delayed_{cl}_q75", "count")).reset_index().merge(firm, on="firm_key")
    fv["pct"] = 100 * fv.share
    m = sm.OLS(fv.pct, sm.add_constant(fv.UOI_hat)).fit()
    cook = m.get_influence().cooks_distance[0]; top = fv.assign(cook=cook).nlargest(5, "cook")
    pr, pp = stats.pearsonr(fv.UOI_hat, fv.pct)
    ax.scatter(fv.UOI_hat, fv.pct, s=8 + 80 * np.sqrt(fv.n / fv.n.max()), color=BLUE, alpha=.6)
    xx = np.linspace(fv.UOI_hat.min(), fv.UOI_hat.max(), 50); ax.plot(xx, m.params.iloc[0] + m.params.iloc[1] * xx, color=RED, lw=2)
    for _, r in top.iterrows():
        ax.annotate(r.firm_key[:20], (r.UOI_hat, r.pct), fontsize=8, xytext=(4, 3), textcoords="offset points")
    ax.set_title(f"({CELL_LABEL[cl]}) {CELL_DESC[cl]}: {len(fv)} firms, {int(fv.n.sum()):,} spells\n"
                 f"Pearson r = {pr:+.2f} (p = {pp:.3f}); slope {m.params.iloc[1]:+.1f} pp per SD", loc="left", fontsize=11)
    ax.set_xlabel("UOI-hat (SD across 127 firms)"); ax.set_ylabel("% Delayed (P75), at-risk spells")
fig.suptitle("Do higher-UOI firms delay more? Firm share of delayed spells vs UOI-hat, all four benchmark definitions\n"
             "P75, H = 24 at-risk sample; marker size ~ sqrt(spells); 5 most influential firms (Cook's distance) labelled",
             x=.01, ha="left", fontsize=12)
fig.tight_layout(); savefig(fig, "uoi_vs_share_delayed_abcd.png"); plt.close(fig)
save_checks("stage4")
print(f"stage 4 done ({time.time()-t0:.0f}s)")
