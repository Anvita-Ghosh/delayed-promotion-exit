"""v5 Stage 3: tests by column, marginal effects, Table 1 / Table 2 (CSV + LaTeX booktabs), tercile and KM figures."""
import sys
sys.path.insert(0, "src")
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from v5_common import *
from v5_data import load_base, make_sample
from v5_reg import *

Tee("stage3_tables")
plt.rcParams.update(STYLE)
res = pd.read_csv(f"{DAT}/regression_results_v5.csv").set_index("model")
firm = pd.read_csv(f"{P}/uoi_v5.csv")
base = load_base()

# ------------------------------------------------------------------------------------------------ tests by column
hdr("C1. Tests by column")
rows = []
for m, r in res.iterrows():
    rows.append({"column": m, "coef_name": "b1 (Delayed)", "estimate": r.b1, "se": r.se_b1, "t": r.t_b1, "p_cluster": r.p_b1,
                 "p_wild": r.get("p_wild_b1_twosided", np.nan), "test_sidedness": "two-sided, H0: b1 = 0"})
    rows.append({"column": m, "coef_name": "b2 (Delayed x UOI)", "estimate": r.b2, "se": r.se_b2, "t": r.t_b2,
                 "p_cluster": r.p_b2_onesided, "p_wild": r.get("p_wild_b2_onesided", np.nan),
                 "test_sidedness": "one-sided, H0: b2 <= 0 vs H1: b2 > 0"})
    rows.append({"column": m, "coef_name": "b3 (UOI)", "estimate": r.b3, "se": r.se_b3, "t": r.t_b3, "p_cluster": r.p_b3,
                 "p_wild": np.nan, "test_sidedness": "two-sided, H0: b3 = 0" if pd.notna(r.b3) else "absorbed by firm FE"})
tbc = pd.DataFrame(rows); tbc.to_csv(f"{TAB}/tests_by_column.csv", index=False)
for m, r in res.iterrows():
    t1 = "REJECT" if r.p_b1 < 0.05 else "do not reject"; t2 = "REJECT" if r.p_b2_onesided < 0.05 else "do not reject"
    w1 = f", wild p={r.p_wild_b1_twosided:.4f}" if pd.notna(r.get("p_wild_b1_twosided")) else ""
    w2 = f", wild p={r.p_wild_b2_onesided:.4f}" if pd.notna(r.get("p_wild_b2_onesided")) else ""
    print(f"{m}: Test 1 b1={r.b1:+.3f} pp (p={r.p_b1:.4f}{w1}) -> {t1} H0 at 5% | "
          f"Test 2 b2={r.b2:+.3f} pp/SD (one-sided p={r.p_b2_onesided:.4f}{w2}) -> {t2} H0 at 5%")

# ------------------------------------------------------------------------------------------------ marginal effects
hdr("C2. Marginal effect of delay ME(UOI) = b1 + b2 x UOI (delta method, clustered V)")
pct = {f"p{p}": np.percentile(firm.UOI_hat, p) for p in (10, 25, 50, 75, 90)}
print("firm UOI-hat percentiles:", {k: round(v, 3) for k, v in pct.items()})
me_rows = []
fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
for ax, m in zip(axes, ["col4", "col5"]):
    r = res.loc[m]; v1, v2, c12 = r.se_b1 ** 2, r.se_b2 ** 2, r.cov_b1_b2
    crit = stats.t.ppf(0.975, r.n_firms - 1)
    def me(u):
        e = r.b1 + r.b2 * u; s = np.sqrt(v1 + u ** 2 * v2 + 2 * u * c12); return e, s
    for k, u in pct.items():
        e, s = me(u)
        me_rows.append({"column": m, "percentile": k, "UOI_hat": u, "ME": e, "se": s, "ci_low": e - crit * s, "ci_high": e + crit * s,
                        "p_two_sided": 2 * stats.t.sf(abs(e / s), r.n_firms - 1)})
    for k, u in (("minus1SD", -1.0), ("plus1SD", 1.0)):
        e, s = me(u)
        me_rows.append({"column": m, "percentile": k, "UOI_hat": u, "ME": e, "se": s, "ci_low": e - crit * s, "ci_high": e + crit * s,
                        "p_two_sided": 2 * stats.t.sf(abs(e / s), r.n_firms - 1)})
    uu = np.linspace(firm.UOI_hat.min(), firm.UOI_hat.max(), 200); e, s = me(uu)
    ax.fill_between(uu, e - crit * s, e + crit * s, color=BLUE, alpha=.2, label="95% CI (firm-clustered)")
    ax.plot(uu, e, color=BLUE, lw=2, label="ME = b1 + b2 x UOI")
    ax.axhline(0, color="black", lw=.8)
    ax.plot(firm.UOI_hat, np.full(len(firm), ax.get_ylim()[0] if False else (e - crit * s).min() - 0.5), "|", color=GREY, ms=10)
    for k in ("p10", "p90"):
        ax.axvline(pct[k], color=GREY, ls=":", lw=1); ax.text(pct[k], ax.get_ylim()[1] if False else (e + crit * s).max(), k, ha="center", fontsize=10)
    ax.set_title(f"{m}: {SPEC_LABEL[m]}", loc="left", fontsize=12); ax.set_xlabel("Firm UOI-hat (SD units)")
axes[0].set_ylabel("Effect of Delayed on exit within 24m (pp)"); axes[0].legend(frameon=False, loc="upper left")
fig.suptitle(f"Marginal effect of delayed promotion on exit, by firm Up-or-Out Index\nN = {int(res.loc['col4'].N):,} spells, "
             f"{int(res.loc['col4'].n_firms)} firms with at-risk spells; cell (a), P75, H = 24; rug = all 127 firms' UOI-hat", x=0.01, ha="left")
fig.tight_layout(); savefig(fig, "marginal_effect_delay_by_uoi.png"); plt.close(fig)
mt = pd.DataFrame(me_rows); print(mt.round(4).to_string(index=False)); mt.to_csv(f"{TAB}/marginal_effects.csv", index=False)
for m in ["col4", "col5"]:
    p10 = mt[(mt.column == m) & (mt.percentile == "p10")].iloc[0]
    print(f"{m}: ME at p10 of UOI = {p10.ME:+.3f} pp, 95% CI [{p10.ci_low:+.3f}, {p10.ci_high:+.3f}], p = {p10.p_two_sided:.4f} -> "
          + ("significantly POSITIVE at 5% (the surprising result)" if (p10.ci_low > 0) else "not significantly positive at 5%"))

# ------------------------------------------------------------------------------------------------ Table 2 fits
hdr("C3. Table 2: preferred spec (col5) across cells (a)-(d), P75, H24 + mid-sem re-estimated")
t2fits, t2res = {}, []
for cl in CELLS:
    d = make_sample(base, cl, 75, 24, "UOI_hat")
    f = ols(d, formula_terms("col5"))
    p1 = wild_bootstrap(f, "delayed", 9999, SEED, "two"); p2 = wild_bootstrap(f, "delayed_x_uoi", 9999, SEED, "pos")
    t2res.append(summary_row(f, f"cell_{CELL_LABEL[cl]}", {"p_wild_b1_twosided": p1, "p_wild_b2_onesided": p2,
                                                          "delayed_share": d.delayed.mean()}))
    print(f"cell ({CELL_LABEL[cl]}) [{CELL_DESC[cl]}]: N={f.n:,} firms={f.G} b1={f.b['delayed']:+.3f} ({f.se['delayed']:.3f}) "
          f"b2={f.b['delayed_x_uoi']:+.3f} ({f.se['delayed_x_uoi']:.3f}) wild p {p1:.4f}/{p2:.4f}")
    check(f"127 clusters, Table 2 cell ({CELL_LABEL[cl]})", f.G == 127, str(f.G))
# mid-sem re-estimated: v3 delayed (z>1) and v3 UOI (re-standardised across 127 firms) under the new spec
d = make_sample(base, "A", 75, 24, "UOI_v3", delayed_col="delayed_v3")
print(f"mid-sem column: at-risk sample of cell (a) P75 H24 with delayed_v3 non-missing: N={len(d):,}; delayed_v3 share {d.delayed.mean():.4f}")
f = ols(d, formula_terms("col5"))
p1 = wild_bootstrap(f, "delayed", 9999, SEED, "two"); p2 = wild_bootstrap(f, "delayed_x_uoi", 9999, SEED, "pos")
t2res.append(summary_row(f, "midsem_reestimated", {"p_wild_b1_twosided": p1, "p_wild_b2_onesided": p2, "delayed_share": d.delayed.mean()}))
print(f"mid-sem re-estimated (col5 spec, v3 delayed z>1, v3 UOI): b1={f.b['delayed']:+.3f} ({f.se['delayed']:.3f}) "
      f"b2={f.b['delayed_x_uoi']:+.3f} ({f.se['delayed_x_uoi']:.3f}); original mid-sem: +11.8 pp, +3.9 pp/SD")
t2 = pd.DataFrame(t2res).set_index("model"); t2.to_csv(f"{DAT}/table2_results_v5.csv")

# ------------------------------------------------------------------------------------------------ table writers
def stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""

def build_table(R, cols, headers, flags):
    """R: results frame indexed by model; flags: dict row label -> list per column."""
    out = []
    def cell(v, p): return "" if pd.isna(v) else f"{v:.3f}{stars(p)}"
    def se(v): return "" if pd.isna(v) else f"({v:.3f})"
    out.append(["Delayed (b1)"] + [cell(R.loc[c, "b1"], R.loc[c, "p_b1"]) for c in cols])
    out.append([""] + [se(R.loc[c, "se_b1"]) for c in cols])
    out.append(["Delayed x UOI (b2)"] + [cell(R.loc[c, "b2"], R.loc[c, "p_b2_onesided"]) for c in cols])
    out.append([""] + [se(R.loc[c, "se_b2"]) for c in cols])
    out.append(["UOI (b3)"] + [("absorbed" if pd.isna(R.loc[c, "b3"]) else cell(R.loc[c, "b3"], R.loc[c, "p_b3"])) for c in cols])
    out.append([""] + [se(R.loc[c, "se_b3"]) for c in cols])
    for k, v in flags.items():
        out.append([k] + v)
    out.append(["p, H0: b1 = 0 (cluster)"] + [f"{R.loc[c, 'p_b1']:.4f}" for c in cols])
    out.append(["p, H0: b2 <= 0 (cluster, one-sided)"] + [f"{R.loc[c, 'p_b2_onesided']:.4f}" for c in cols])
    out.append(["wild p, H0: b1 = 0"] + [("" if pd.isna(R.loc[c].get("p_wild_b1_twosided")) else f"{R.loc[c, 'p_wild_b1_twosided']:.4f}") for c in cols])
    out.append(["wild p, H0: b2 <= 0"] + [("" if pd.isna(R.loc[c].get("p_wild_b2_onesided")) else f"{R.loc[c, 'p_wild_b2_onesided']:.4f}") for c in cols])
    out.append(["N (spells)"] + [f"{int(R.loc[c, 'N']):,}" for c in cols])
    out.append(["Firms"] + [f"{int(R.loc[c, 'n_firms'])}" for c in cols])
    out.append(["R2"] + [f"{R.loc[c, 'r2']:.4f}" for c in cols])
    out.append(["Mean of outcome (pp)"] + [f"{R.loc[c, 'mean_exit']:.2f}" for c in cols])
    return pd.DataFrame(out, columns=[""] + headers)

def to_latex(df, path, caption, note):
    n = df.shape[1] - 1
    L = ["\\begin{table}[htbp]\\centering\\small", f"\\caption{{{caption}}}", f"\\begin{{tabular}}{{l{'c' * n}}}", "\\toprule",
         " & ".join([""] + [f"({i+1})" for i in range(n)]) + " \\\\",
         " & ".join([""] + [h.replace("&", "\\&").replace("_", "\\_") for h in df.columns[1:]]) + " \\\\", "\\midrule"]
    for i, row in df.iterrows():
        if i == 6 or row.iloc[0] in ("p, H0: b1 = 0 (cluster)", "N (spells)"):
            L.append("\\midrule")
        cells = [str(x).replace("&", "\\&").replace("_", "\\_").replace("<=", "$\\le$").replace("x UOI", "$\\times$ UOI")
                 .replace("exp^2", "exp$^2$").replace("R2", "$R^2$").replace("✓", "\\checkmark") for x in row]
        L.append(" & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}",
          f"\\par\\vspace{{2pt}}\\parbox{{0.95\\linewidth}}{{\\footnotesize {note}}}", "\\end{table}"]
    open(path, "w").write("\n".join(L) + "\n"); print("saved", path)

CK = "✓"
NOTE = ("LPM; outcome = exit from the firm within H months of the cell's P-th percentile Kaplan-Meier promotion threshold, in pp. "
        "Sample: estimation window (spell start 2017-01 to 2024-05), mid-career (6-15 yrs experience), at risk at the threshold. "
        "SEs clustered by firm j in parentheses. Stars: * p<0.10, ** p<0.05, *** p<0.01; for b2 stars use the ONE-SIDED p (H1: b2>0). "
        "Wild p: wild-cluster restricted bootstrap, Rademacher, 9,999 reps, null imposed. UOI standardised across the 127 firms. "
        "spell_category is not a control in any column.")

hdr("C4. Table 1 (columns 1-6) and extended (7-9)")
cols = ["col1", "col2", "col3", "col4", "col5", "col6"]
def flags_for(cs):
    g = lambda c: SPECS[c]
    return {"UOI version": [g(c)["uoi"].replace("UOI_hat", "UOI-hat").replace("UOI2_g", "UOI-2 group").replace("UOI2", "UOI-2").replace("UOI4", "UOI-4") for c in cs],
            "Individual controls (experience, exp^2)": [CK if "individual" in g(c)["groups"] else "" for c in cs],
            "Job controls (seniority, job family)": [CK if "job" in g(c)["groups"] else "" for c in cs],
            "Firm controls (log size, log reviews)": [CK if "firm" in g(c)["groups"] else ("absorbed" if "firm_key" in g(c)["fe"] else "") for c in cs],
            "Industry FE (naics2)": [CK if "industry" in g(c)["groups"] else ("absorbed" if "firm_key" in g(c)["fe"] else "") for c in cs],
            "Firm FE": [CK if "firm_key" in g(c)["fe"] else "" for c in cs],
            "Cohort FE (spell-start year)": [CK if "cohort" in g(c)["fe"] else "" for c in cs]}
T1 = build_table(res, cols, [SPEC_LABEL[c] for c in cols], flags_for(cols))
print(T1.to_string(index=False)); T1.to_csv(f"{TAB}/table1_first_order.csv", index=False)
to_latex(T1, f"{TAB}/table1_first_order.tex", "Delayed promotion, Up-or-Out Index and exit: first-order effects (cell (a), P75, H = 24)", NOTE)
ext = ["col5", "col7", "col8", "col9"]
T1e = build_table(res, ext, [SPEC_LABEL[c] for c in ext], flags_for(ext))
T1e.to_csv(f"{TAB}/table1_extended_optional.csv", index=False)
to_latex(T1e, f"{TAB}/table1_extended_optional.tex", "Optional columns: cohort FE, UOI-4, group-level UOI\\_g",
         NOTE + " Column (9) uses the subsample of spells whose firm x job-family group has >= 100 reviews.")

hdr("C5. Table 2 across cells")
c2 = ["cell_a", "cell_b", "cell_c", "cell_d", "midsem_reestimated"]
h2 = [f"({CELL_LABEL[c]}) {CELL_DESC[c]}" for c in CELLS] + ["Mid-sem re-estimated (v3 defs)"]
fl2 = {"Delayed definition": ["KM P75"] * 4 + ["v3 z > 1"], "UOI version": ["UOI-hat"] * 4 + ["v3 UOI"],
       "Individual + job controls": [CK] * 5, "Firm FE": [CK] * 5, "Firm controls / industry FE": ["absorbed"] * 5,
       "Delayed share in sample": [f"{t2.loc[c, 'delayed_share']:.3f}" for c in c2]}
T2 = build_table(t2, c2, h2, fl2)
print(T2.to_string(index=False)); T2.to_csv(f"{TAB}/table2_across_cells.csv", index=False)
to_latex(T2, f"{TAB}/table2_across_cells.tex", "Preferred specification (col. 5, firm FE) across benchmark cells (a)-(d), P75, H = 24",
         NOTE + " Cells: (a) firm x seniority x job family; (b) firm x seniority; (c) firm x job family; (d) job family x seniority. "
         "Mid-sem re-estimated column: v3 delayed flag (velocity z > 1) and v3 UOI (re-standardised across 127 firms) under the "
         "new specification and the cell (a) at-risk sample/outcome. Original mid-sem numbers (v3 spec (c), exit\\_24m outcome, "
         "spell-category controls): Delayed +11.8 pp, Delayed x UOI +3.9 pp per SD.")

# ------------------------------------------------------------------------------------------------ figures
hdr("D. Exit by delayed x UOI tercile (cell (a), P75, H24, at-risk, estimation window)")
d = make_sample(base, "A", 75, 24, "UOI_hat")
ft = firm[["firm_key", "UOI_hat"]].copy(); ft["tercile"] = pd.qcut(ft.UOI_hat, 3, labels=["Low UOI", "Mid UOI", "High UOI"])
d = d.merge(ft[["firm_key", "tercile"]], on="firm_key")
tt = d.groupby(["tercile", "delayed"], observed=True).agg(exit_rate=("exit", "mean"), n=("exit", "size"), firms=("firm_key", "nunique")).reset_index()
print(tt.round(3).to_string(index=False)); tt.to_csv(f"{DAT}/exit_by_delayed_x_uoi_tercile_v5.csv", index=False)
fig, ax = plt.subplots(figsize=(12.8, 7.2)); w = .38
for i, (dl, colr, lab) in enumerate(((0, GREY, "On time"), (1, RED, "Delayed (KM P75)"))):
    s = tt[tt.delayed == dl]; x = np.arange(3) + (i - .5) * w
    bars = ax.bar(x, s.exit_rate, w, color=colr, label=lab)
    for b_, (_, r) in zip(bars, s.iterrows()):
        ax.text(b_.get_x() + w / 2, b_.get_height() + .4, f"{r.exit_rate:.1f}%\nn={r.n:,}", ha="center", fontsize=10)
gap = tt.pivot(index="tercile", columns="delayed", values="exit_rate"); gap = gap[1] - gap[0]
ax.set_xticks(range(3)); ax.set_xticklabels([f"{t}\n(gap {g:+.1f} pp)" for t, g in zip(gap.index, gap.values)])
ax.set_ylabel("Exit within 24 months of threshold (%)"); ax.legend(frameon=False)
ax.set_title(f"Exit rate by delayed promotion and firm UOI-hat tercile\nN = {len(d):,} spells at 127 firms (42/42/43 firms per tercile); "
             "estimation window, mid-career, at risk; cell (a), P75, H = 24", loc="left")
savefig(fig, "exit_by_delayed_x_uoi_tercile_v5.png"); plt.close(fig)

hdr("D. KM P75 waits, cells (a)-(d)")
kb = pd.read_csv(KM_BENCH)   # conditional-KM benchmarks (stage 0b)
lv = {"A": "firm_sen_fam", "B": "firm_sen", "C": "firm_fam", "D": "fam_sen"}
long = []
for cl, l in lv.items():
    k = kb[(kb.level == l) & kb.usable & kb.t75.notna()].copy()
    k["cell"] = CELL_LABEL[cl]; long.append(k)
long = pd.concat(long)[["cell", "level", "firm_key", "seniority", "job_family", "n_spells", "n_events", "t50", "t75", "t90"]]
long.to_csv(f"{DAT}/km_p75_cells_a_to_d_long.csv", index=False)
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
# (a) firm x sen x fam: P75 distribution by seniority; (b) firm x sen: by seniority; (c) firm x fam: by family; (d) fam x sen: grid
native = []
for ax, cl in zip(axes.flat, CELLS):
    k = long[long.cell == CELL_LABEL[cl]]
    if cl in ("A", "B"):
        grp = sorted(k.seniority.dropna().unique()); data = [k[k.seniority == s].t75.values for s in grp]
        ax.boxplot(data, labels=[str(int(s)) for s in grp], showfliers=False); ax.set_xlabel("Seniority level")
        for s, v in zip(grp, data): native.append({"panel": CELL_LABEL[cl], "group": f"seniority {int(s)}", "median_p75_months": np.median(v), "q25": np.percentile(v, 25), "q75": np.percentile(v, 75), "n_cells": len(v)})
    elif cl == "C":
        grp = k.groupby("job_family").t75.median().sort_values().index.tolist(); data = [k[k.job_family == s].t75.values for s in grp]
        ax.boxplot(data, labels=[g[:14] for g in grp], showfliers=False, vert=True); ax.tick_params(axis="x", rotation=60, labelsize=8)
        for s, v in zip(grp, data): native.append({"panel": "c", "group": s, "median_p75_months": np.median(v), "q25": np.percentile(v, 25), "q75": np.percentile(v, 75), "n_cells": len(v)})
    else:
        pv = k.pivot_table(index="job_family", columns="seniority", values="t75")
        im = ax.imshow(pv.values, aspect="auto", cmap="Blues"); ax.set_yticks(range(len(pv))); ax.set_yticklabels([s[:18] for s in pv.index], fontsize=8)
        ax.set_xticks(range(pv.shape[1])); ax.set_xticklabels([str(int(s)) for s in pv.columns]); ax.set_xlabel("Seniority level")
        for (i, j), v in np.ndenumerate(pv.values):
            if not np.isnan(v): ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7)
        for fam in pv.index:
            for s in pv.columns:
                native.append({"panel": "d", "group": f"{fam} | seniority {int(s)}", "median_p75_months": pv.loc[fam, s], "q25": np.nan, "q75": np.nan, "n_cells": 1})
    ax.set_title(f"({CELL_LABEL[cl]}) {CELL_DESC[cl]}: {len(k):,} usable cells", loc="left", fontsize=12)
    ax.set_ylabel("KM P75 wait (months)" if cl != "D" else "")
fig.suptitle("Conditional Kaplan-Meier P75 time-to-promotion by benchmark cell (usable cells: >=100 spells, >=30 promotions)\n"
             f"Spells at 127 firms, start 2010-01..2024-05; N = {int(kb[kb.level=='full'].n_spells.iloc[0]):,} spells", x=0.01, ha="left")
fig.tight_layout(); savefig(fig, "km_p75_cells_a_to_d.png"); plt.close(fig)
pd.DataFrame(native).to_csv(f"{DAT}/km_p75_cells_a_to_d.csv", index=False)
save_checks("stage3")
print("stage 3 done")
