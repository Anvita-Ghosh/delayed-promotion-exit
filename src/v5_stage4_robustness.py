"""v5 Stage 4: robustness grid, selection checks (ability proxies, exits vs moves), drop-lowest-UOI, leave-one-firm-out,
without the five IT majors. All on the col-5 spec unless stated."""
import sys, time
sys.path.insert(0, "src")
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from v5_common import *
from v5_data import load_base, make_sample
from v5_reg import *

Tee("stage4_robustness")
plt.rcParams.update(STYLE)
t0 = time.time()
base = load_base()
firm = pd.read_csv(f"{P}/uoi_v5.csv")
crit = stats.t.ppf(0.975, 126)

# ------------------------------------------------------------------------------------------------ grid
hdr("C6. Robustness grid: cell x q x H x index x spec")
grid = []
for cl in CELLS:
    for q in QS:
        for H in HS:
            for idx in ["UOI4", "UOI_hat", "UOI2"]:
                d = make_sample(base, cl, q, H, idx)
                for sp in ["col4", "col5"]:
                    # guard: too few spells / firms for the spec (thin P90 cells) -> record as not estimable
                    if len(d) < 1000 or d.firm_key.nunique() < 20:
                        grid.append({"cell": CELL_LABEL[cl], "q": q, "H": H, "index": idx.replace("UOI_hat", "UOI-hat").replace("UOI4", "UOI-4").replace("UOI2", "UOI-2"),
                                     "spec": sp, "N": len(d), "n_firms": d.firm_key.nunique(), "mean_exit": d.exit.mean() if len(d) else np.nan,
                                     "note": "not estimated: N < 1000 or < 20 firms"})
                        continue
                    f = ols(d, formula_terms(sp))
                    r = summary_row(f, f"{cl}{q}{H}{idx}{sp}")
                    grid.append({"cell": CELL_LABEL[cl], "q": q, "H": H, "index": idx.replace("UOI_hat", "UOI-hat").replace("UOI4", "UOI-4").replace("UOI2", "UOI-2"),
                                 "spec": sp, "N": f.n, "n_firms": f.G, "mean_exit": f.ymean, "b1": r["b1"], "se_b1": r["se_b1"], "p_b1": r["p_b1"],
                                 "b2": r["b2"], "se_b2": r["se_b2"], "p_b2_onesided": r["p_b2_onesided"], "b3": r["b3"], "se_b3": r["se_b3"],
                                 "p_b3": r["p_b3"], "r2": f.r2, "delayed_share": d.delayed.mean()})
            print(f"cell ({CELL_LABEL[cl]}) q{q} H{H}: N={grid[-1]['N']:,}  last b1={grid[-1].get('b1', float('nan')):+.3f} b2={grid[-1].get('b2', float('nan')):+.3f}  ({time.time()-t0:.0f}s)", flush=True)
grid = pd.DataFrame(grid); grid.to_csv(f"{DAT}/robustness_grid.csv", index=False)
est = grid[grid.b1.notna()]
print(f"grid: {len(est)} of {len(grid)} regressions estimated; firms per estimated regression {est.n_firms.min()}-{est.n_firms.max()}")
check("127 clusters in every grid regression", (est.n_firms == 127).all(), f"min {est.n_firms.min()}, estimated {len(est)}/{len(grid)}")
for sp in ["col4", "col5"]:
    g = grid[(grid.spec == sp) & grid.b1.notna()]
    print(f"{sp}: share of {len(g)} estimated grid regressions with b1>0 & p<0.05 (two-sided): {((g.b1 > 0) & (g.p_b1 < .05)).mean():.3f}; "
          f"b2>0 at 5% one-sided: {(g.p_b2_onesided < .05).mean():.3f}; b1 range [{g.b1.min():+.2f}, {g.b1.max():+.2f}], "
          f"b2 range [{g.b2.min():+.2f}, {g.b2.max():+.2f}]")
g5 = grid[(grid.spec == "col5") & grid.b1.notna()].reset_index(drop=True)
fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True)
keys = g5[["cell", "q", "H"]].drop_duplicates().reset_index(drop=True); keys["x"] = np.arange(len(keys))
cols_ = {"UOI-hat": RED, "UOI-4": BLUE, "UOI-2": "#5b8c3a"}; off = {"UOI-hat": 0, "UOI-4": -.25, "UOI-2": .25}
for ax, (b, s, lab) in zip(axes, (("b1", "se_b1", "b1: Delayed (pp)"), ("b2", "se_b2", "b2: Delayed x UOI (pp per SD)"))):
    for idx, colr in cols_.items():
        m = g5[g5["index"] == idx].merge(keys, on=["cell", "q", "H"])
        ax.errorbar(m.x + off[idx], m[b], yerr=crit * m[s], fmt="o", ms=4, color=colr, label=idx, elinewidth=1, capsize=0)
    ax.axhline(0, color="black", lw=.8); ax.set_ylabel(lab)
    for xx in range(6, len(keys), 6): ax.axvline(xx - .5, color=GREY, lw=.6, ls=":")
axes[0].legend(frameon=False, ncol=3)
axes[1].set_xticks(keys.x); axes[1].set_xticklabels([f"({r.cell}) P{r.q} H{r.H}" for r in keys.itertuples()], rotation=70, fontsize=9)
fig.suptitle(f"Robustness grid, col-5 spec (firm FE): b1 and b2 with 95% CIs across 4 cells x 3 percentiles x 2 horizons x 3 indices\n"
             f"N per regression {g5.N.min():,}-{g5.N.max():,} spells, 127 firms each; firm-clustered SEs", x=0.01, ha="left")
fig.tight_layout(); savefig(fig, "robustness_coefplot.png"); plt.close(fig)

# ------------------------------------------------------------------------------------------------ main sample + extra vars
hdr("C7. Selection checks on the col-5 spec (cell (a), P75, H24)")
d = make_sample(base, "A", 75, 24, "UOI_hat")
c = con("8GB")
c.register("smp", d[["spell_id", "user_id", "startdate", "tq_A_q75"]].assign(startdate=pd.to_datetime(d.startdate)))
# (i)/(ii) prior promotions at ANY employer: employer = firm_key if crosswalk firm, else rcid (same within-employer LEAD rule as v4)
c.sql(f"""CREATE TEMP TABLE pr AS
  WITH u AS (SELECT DISTINCT user_id FROM smp),
  b AS (SELECT s.user_id, s.spell_id, s.seniority, s.startdate, COALESCE(s.firm_key, 'rcid:' || CAST(s.rcid AS VARCHAR)) emp
        FROM '{BASE}' s JOIN u USING (user_id) WHERE s.rcid IS NOT NULL OR s.firm_key IS NOT NULL),
  l AS (SELECT *, LEAD(seniority) OVER w nsen, LEAD(startdate) OVER w nstart FROM b
        WINDOW w AS (PARTITION BY user_id, emp ORDER BY startdate, seniority, spell_id))
  SELECT user_id, nstart promo_date, DATE_DIFF('month', startdate, nstart) tig FROM l WHERE nsen > seniority""")
pa = c.sql("""SELECT s.spell_id, COUNT(p.promo_date) n_prior_promotions, ARG_MAX(p.tig, p.promo_date) last_promo_tig_months
   FROM smp s LEFT JOIN pr p ON s.user_id = p.user_id AND p.promo_date <= s.startdate GROUP BY 1""").df()
# (iii) prestige
pres = c.sql(f"""SELECT u.user_id, u.prestige FROM '{RAW_USERS}' u JOIN (SELECT DISTINCT user_id FROM smp) s USING (user_id)""").df()
# exits vs moves
c.sql(f"""CREATE TEMP TABLE mv AS SELECT b.spell_id, b.user_id, b.firm_key, b.stay_no, b.stay_next_startdate, b.stay_next_firm_key
   FROM '{BASE}' b JOIN smp USING (spell_id)""")
c.sql(f"""CREATE TEMP TABLE lat AS
  WITH u AS (SELECT DISTINCT user_id FROM smp),
  b AS (SELECT s.user_id, s.stay_no, s.startdate, s.seniority,
          LAG(s.seniority) OVER (PARTITION BY s.user_id, s.firm_key ORDER BY s.startdate, s.seniority, s.rcid, s.title_raw) psen
        FROM '{BASE}' s JOIN u USING (user_id) WHERE s.firm_key IS NOT NULL)
  SELECT user_id, stay_no, startdate lat_date FROM b WHERE psen IS NOT NULL AND seniority <= psen""")
latw = c.sql("""SELECT s.spell_id, MAX(CASE WHEN l.lat_date > s.startdate + TO_MONTHS(CAST(s.tq_A_q75 AS INTEGER))
                 AND l.lat_date <= s.startdate + TO_MONTHS(CAST(s.tq_A_q75 AS INTEGER) + 24) THEN 1 ELSE 0 END) lateral_in_window
   FROM smp s JOIN mv m USING (spell_id) LEFT JOIN lat l ON l.user_id = m.user_id AND l.stay_no = m.stay_no GROUP BY 1""").df()
mv = c.sql("SELECT spell_id, stay_next_startdate, stay_next_firm_key FROM mv").df()
d = d.merge(pa, on="spell_id", how="left").merge(pres, on="user_id", how="left").merge(latw, on="spell_id", how="left").merge(mv, on="spell_id", how="left")
d["has_prior_promo"] = (d.n_prior_promotions > 0).astype(float)
d["prior_promo_tig"] = d.last_promo_tig_months.fillna(0); d["prior_promo_tig_missing"] = d.last_promo_tig_months.isna().astype(float)
d["prestige_missing"] = d.prestige.isna().astype(float); d["prestige_f"] = d.prestige.fillna(0)
d["n_prior_promotions"] = d.n_prior_promotions.fillna(0)
print(f"sample N={len(d):,}; with a prior promotion: {d.has_prior_promo.mean():.3f}; mean # prior promotions {d.n_prior_promotions.mean():.3f}; "
      f"median prior time-in-grade {d.last_promo_tig_months.median()} months; prestige missing {d.prestige_missing.mean():.4f}")
sel = []
f0 = ols(d, formula_terms("col5"))
abil = ["prior_promo_tig", "prior_promo_tig_missing", "n_prior_promotions", "prestige_f", "prestige_missing"]
f1 = ols(d, formula_terms("col5", abil))
for nm, f in (("col5 baseline", f0), ("col5 + ability proxies (prior-promotion months [missing-coded], # prior promotions, prestige)", f1)):
    sel.append({"check": nm, "outcome": "exit (pp)", "N": f.n, "mean_outcome": f.ymean, "b1": f.b["delayed"], "se_b1": f.se["delayed"],
                "p_b1": f.p["delayed"], "b2": f.b["delayed_x_uoi"], "se_b2": f.se["delayed_x_uoi"],
                "p_b2_onesided": p_one_sided_pos(f, "delayed_x_uoi"), "share_of_type": np.nan})
print(f"  dropped as collinear/constant: {f1.dropped}")
for a in abil:
    if a in f1.b.index:
        print(f"  ability coef {a}: {f1.b[a]:+.4f} (se {f1.se[a]:.4f})")
# outcomes split
ex = d.exit > 0
fx = pd.to_datetime(d.firm_exit_date); nx = pd.to_datetime(d.stay_next_startdate)
to_emp = ex & nx.notna() & (nx <= fx + pd.DateOffset(months=6))
d["exit_to_employer"] = 100.0 * to_emp; d["exit_gap_or_none"] = 100.0 * (ex & ~to_emp)
d["internal_lateral"] = 100.0 * ((~ex) & (d.lateral_in_window == 1))
assert np.allclose(d.exit_to_employer + d.exit_gap_or_none, d.exit)
shares = {"exit_to_employer": (d.exit_to_employer > 0).mean(), "exit_gap_or_none": (d.exit_gap_or_none > 0).mean(),
          "internal_lateral": (d.internal_lateral > 0).mean()}
print("outcome type shares (of at-risk spells):", {k: round(v, 4) for k, v in shares.items()},
      f"| share of exits going to another employer within 6m: {to_emp.sum() / ex.sum():.4f}")
for y in ["exit_to_employer", "exit_gap_or_none", "internal_lateral"]:
    f = ols(d, formula_terms("col5"), y=y)
    sel.append({"check": f"col5, outcome = {y}", "outcome": y, "N": f.n, "mean_outcome": f.ymean, "b1": f.b["delayed"], "se_b1": f.se["delayed"],
                "p_b1": f.p["delayed"], "b2": f.b["delayed_x_uoi"], "se_b2": f.se["delayed_x_uoi"],
                "p_b2_onesided": p_one_sided_pos(f, "delayed_x_uoi"), "share_of_type": shares[y]})
# drop lowest-UOI firms / LOO / IT majors
low = firm.sort_values("UOI_hat").firm_key.tolist()
drop_rows = []
for k in range(0, 21):
    dd = d[~d.firm_key.isin(low[:k])]; f = ols(dd, formula_terms("col5"))
    drop_rows.append({"n_dropped": k, "dropped_last": low[k - 1] if k else "", "N": f.n, "n_firms": f.G, "b1": f.b["delayed"],
                      "se_b1": f.se["delayed"], "b2": f.b["delayed_x_uoi"], "se_b2": f.se["delayed_x_uoi"],
                      "p_b1": f.p["delayed"], "p_b2_onesided": p_one_sided_pos(f, "delayed_x_uoi")})
dr = pd.DataFrame(drop_rows); dr.to_csv(f"{DAT}/drop_low_uoi.csv", index=False); print(dr.round(4).to_string(index=False))
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, b, s, lab in ((axes[0], "b1", "se_b1", "b1: Delayed (pp)"), (axes[1], "b2", "se_b2", "b2: Delayed x UOI (pp per SD)")):
    ax.errorbar(dr.n_dropped, dr[b], yerr=1.979 * dr[s], fmt="o-", color=BLUE, ms=4, capsize=2)
    ax.axhline(0, color="black", lw=.8); ax.set_xlabel("Number of lowest-UOI-hat firms dropped (cumulative)"); ax.set_title(lab, loc="left")
fig.suptitle(f"Dropping the lowest-UOI-hat firms one at a time (col-5 spec, 95% CIs)\nN = {dr.N.iloc[0]:,} spells / 127 firms at 0 dropped "
             f"to {dr.N.iloc[-1]:,} / {dr.n_firms.iloc[-1]} firms at 20 dropped; cell (a), P75, H = 24", x=.01, ha="left")
fig.tight_layout(); savefig(fig, "drop_low_uoi.png"); plt.close(fig)
loo = []
for fk in firm.firm_key:
    f = ols(d[d.firm_key != fk], formula_terms("col5"))
    loo.append({"dropped_firm": fk, "N": f.n, "b1": f.b["delayed"], "b2": f.b["delayed_x_uoi"], "se_b1": f.se["delayed"], "se_b2": f.se["delayed_x_uoi"]})
loo = pd.DataFrame(loo); loo.to_csv(f"{DAT}/leave_one_firm_out.csv", index=False)
b1_0, b2_0 = f0.b["delayed"], f0.b["delayed_x_uoi"]
loo["d_b1"] = loo.b1 - b1_0; loo["d_b2"] = loo.b2 - b2_0
mb1, mb2 = loo.loc[loo.d_b1.abs().idxmax()], loo.loc[loo.d_b2.abs().idxmax()]
print(f"LOO (127 runs): b1 in [{loo.b1.min():+.4f}, {loo.b1.max():+.4f}] (full {b1_0:+.4f}); most influential: {mb1.dropped_firm} ({mb1.d_b1:+.4f})")
print(f"LOO (127 runs): b2 in [{loo.b2.min():+.4f}, {loo.b2.max():+.4f}] (full {b2_0:+.4f}); most influential: {mb2.dropped_firm} ({mb2.d_b2:+.4f})")
for nm, val in (("LOO min/max b1", f"[{loo.b1.min():+.4f}, {loo.b1.max():+.4f}]; most influential firm {mb1.dropped_firm} ({mb1.d_b1:+.4f})"),
                ("LOO min/max b2", f"[{loo.b2.min():+.4f}, {loo.b2.max():+.4f}]; most influential firm {mb2.dropped_firm} ({mb2.d_b2:+.4f})")):
    sel.append({"check": nm, "outcome": "exit (pp)", "N": np.nan, "mean_outcome": np.nan, "b1": np.nan, "se_b1": np.nan, "p_b1": np.nan,
                "b2": np.nan, "se_b2": np.nan, "p_b2_onesided": np.nan, "share_of_type": np.nan, "detail": val})
# diagnostic (sample restriction, NOT a control): spells still open at the data's as-of date (2026-05-01) are Delayed by
# construction and almost never record an exit; re-estimate col5 without them.
d["open_spell"] = d.enddate.isna() & (pd.to_datetime(d.spell_end) >= pd.Timestamp("2026-05-01"))
print(f"open (ongoing at 2026-05-01) spells: {d.open_spell.sum():,} ({d.open_spell.mean():.3f}); delayed share among them "
      f"{d.loc[d.open_spell, 'delayed'].mean():.3f}; exit rate among them {d.loc[d.open_spell, 'exit'].mean():.2f} pp")
f = ols(d[~d.open_spell], formula_terms("col5"))
sel.append({"check": "col5 excluding spells still open at 2026-05-01 (censoring diagnostic; sample restriction, not a control)",
            "outcome": "exit (pp)", "N": f.n, "mean_outcome": f.ymean, "b1": f.b["delayed"], "se_b1": f.se["delayed"],
            "p_b1": f.p["delayed"], "b2": f.b["delayed_x_uoi"], "se_b2": f.se["delayed_x_uoi"],
            "p_b2_onesided": p_one_sided_pos(f, "delayed_x_uoi"), "share_of_type": d.open_spell.mean(), "detail": f"clusters={f.G}"})
MAJ = ["TCS", "Infosys", "Wipro", "HCL", "Tech Mahindra"]
assert set(MAJ) <= set(firm.firm_key), set(MAJ) - set(firm.firm_key)
print("spell share of the five IT majors in the main sample:", round(d.firm_key.isin(MAJ).mean(), 4))
f = ols(d[~d.firm_key.isin(MAJ)], formula_terms("col5"))
sel.append({"check": "col5 without the five IT majors (TCS, Infosys, Wipro, HCL, Tech Mahindra)", "outcome": "exit (pp)", "N": f.n,
            "mean_outcome": f.ymean, "b1": f.b["delayed"], "se_b1": f.se["delayed"], "p_b1": f.p["delayed"], "b2": f.b["delayed_x_uoi"],
            "se_b2": f.se["delayed_x_uoi"], "p_b2_onesided": p_one_sided_pos(f, "delayed_x_uoi"), "share_of_type": d.firm_key.isin(MAJ).mean(),
            "detail": f"clusters={f.G}"})
for k in (5, 10, 20):
    r = dr[dr.n_dropped == k].iloc[0]
    sel.append({"check": f"col5 dropping the {k} lowest-UOI-hat firms", "outcome": "exit (pp)", "N": r.N, "mean_outcome": np.nan,
                "b1": r.b1, "se_b1": r.se_b1, "p_b1": r.p_b1, "b2": r.b2, "se_b2": r.se_b2, "p_b2_onesided": r.p_b2_onesided, "share_of_type": np.nan})
sel = pd.DataFrame(sel); print(sel.drop(columns=[c_ for c_ in ["detail"] if c_ in sel]).round(4).to_string(index=False))
sel.to_csv(f"{TAB}/selection_checks.csv", index=False)
save_checks("stage4")
print(f"stage 4 done ({time.time()-t0:.0f}s)")
