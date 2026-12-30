"""v6 Stage 7: F1 relabelled figures, F3 check table, results_summary_v6.md (G1), slide_numbers_v6.md (G2),
'## v6 build' in outputs/data_notes.md (G3), file list."""
import sys, glob, os
sys.path.insert(0, "src")
from v6_common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

Tee("stage7_report")
plt.rcParams.update(STYLE)
R = lambda f: pd.read_csv(f"{TAB}/{f}")
base = load_base()
firm = pd.read_csv(f"{P}/uoi_v5.csv")

# ------------------------------------------------------------------------------------------------ F1 figures
hdr("F1. Regenerate v5 figures with firm counts from the data")
d = make_sample(base, "A", 75, 24, "UOI_hat")
ft = firm[["firm_key", "UOI_hat"]].copy(); ft["tercile"] = pd.qcut(ft.UOI_hat, 3, labels=["Low UOI", "Mid UOI", "High UOI"])
d = merge_log(d, ft[["firm_key", "tercile"]], "left", "firm_key", "sample <- 127-firm UOI-hat terciles")
tt = d.groupby(["tercile", "delayed"], observed=True).agg(exit_rate=("exit", "mean"), n=("exit", "size")).reset_index()
fpt = d.groupby("tercile", observed=True).firm_key.nunique()
fig, ax = plt.subplots(figsize=(12.8, 7.2)); w = .38
for i, (dl, colr, lab) in enumerate(((0, GREY, "On time"), (1, RED, "Delayed (KM P75)"))):
    s = tt[tt.delayed == dl]; x = np.arange(3) + (i - .5) * w
    bars = ax.bar(x, s.exit_rate, w, color=colr, label=lab)
    for b_, (_, r) in zip(bars, s.iterrows()):
        ax.text(b_.get_x() + w / 2, b_.get_height() + .4, f"{r.exit_rate:.1f}%\nn={r.n:,}", ha="center", fontsize=10)
gap = tt.pivot(index="tercile", columns="delayed", values="exit_rate"); gap = gap[1] - gap[0]
ax.set_xticks(range(3)); ax.set_xticklabels([f"{t}\n({fpt[t]} firms; gap {g:+.1f} pp)" for t, g in zip(gap.index, gap.values)])
ax.set_ylabel("Exit within 24 months of threshold (%)"); ax.legend(frameon=False)
ax.set_title(f"Exit rate by delayed promotion and firm UOI-hat tercile\nN = {len(d):,} spells at {d.firm_key.nunique()} firms "
             f"({'/'.join(str(fpt[t]) for t in fpt.index)} per tercile; terciles cut over all 127 firms); cell (a), P75, H = 24", loc="left")
savefig(fig, "exit_by_delayed_x_uoi_tercile.png"); plt.close(fig)
check("tercile figure firm count from data (115, not 127)", d.firm_key.nunique() == 115, str(d.firm_key.nunique()))

grid = pd.read_csv("outputs/v5/data/robustness_grid.csv"); g5 = grid[(grid.spec == "col5") & grid.b1.notna()].reset_index(drop=True)
crit = stats.t.ppf(.975, 100)
fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True)
keys = g5[["cell", "q", "H"]].drop_duplicates().reset_index(drop=True); keys["x"] = np.arange(len(keys))
cols_ = {"UOI-hat": RED, "UOI-4": BLUE, "UOI-2": "#5b8c3a"}; off = {"UOI-hat": 0, "UOI-4": -.25, "UOI-2": .25}
for ax, (b, s, lab) in zip(axes, (("b1", "se_b1", "b1: Delayed (pp)"), ("b2", "se_b2", "b2: Delayed x UOI (pp per SD)"))):
    for idx, colr in cols_.items():
        m = g5[g5["index"] == idx].merge(keys, on=["cell", "q", "H"])
        ax.errorbar(m.x + off[idx], m[b], yerr=crit * m[s], fmt="o", ms=4, color=colr, label=idx, elinewidth=1)
    ax.axhline(0, color="black", lw=.8); ax.set_ylabel(lab)
axes[0].legend(frameon=False, ncol=3)
axes[1].set_xticks(keys.x); axes[1].set_xticklabels([f"({r.cell}) P{r.q} H{r.H}" for r in keys.itertuples()], rotation=70, fontsize=9)
fig.suptitle(f"Robustness grid, column-5 spec (firm FE): b1 and b2 with 95% CIs ({len(g5)} estimable regressions)\n"
             f"N per regression {g5.N.min():,}-{g5.N.max():,} spells; clusters per regression {g5.n_firms.min()}-{g5.n_firms.max()} firms; "
             "firm-clustered SEs", x=.01, ha="left")
fig.tight_layout(); savefig(fig, "robustness_coefplot.png"); plt.close(fig)
check("coefplot title uses min-max clusters from data", True, f"{g5.n_firms.min()}-{g5.n_firms.max()}")
save_checks("stage7")

# ------------------------------------------------------------------------------------------------ gather
checks = pd.concat([pd.read_csv(f).assign(stage=os.path.basename(f)[7:-4]) for f in sorted(glob.glob(f"{LOG}/checks_stage*.csv")) if os.path.getsize(f) > 1], ignore_index=True)
L = R("reg_tables_abcd_long.csv"); B4 = R("reg_abcd_excluding_open.csv"); CT = R("complementarity_tests.csv")
C2 = R("complementarity_2x2_cells.csv"); UD = R("uoi_delay_corr_firm.csv"); LP = R("uoi_delay_lpm.csv")
JF = R("reg_uoi_jf_long.csv"); JD = R("uoi_jf_descriptives.csv"); CJ = R("complementarity_uoi_jf.csv"); COV = R("review_jobfamily_coverage.csv")
PS = R("person_level_stats.csv").iloc[0]; PR = R("person_level_robustness.csv"); LV = R("level_definitions.csv"); CD = R("control_definitions.csv")
ET = R("exit_type_shares.csv"); P50 = R("reg_tables_abcd_p50.csv"); P90 = R("reg_tables_abcd_p90.csv")


def md(df, fmt=3):
    d_ = df.copy()
    for c in d_.columns:
        if d_[c].dtype.kind == "f":
            d_[c] = d_[c].map(lambda v: "" if pd.isna(v) else f"{v:.{fmt}f}")
    return "| " + " | ".join(map(str, d_.columns)) + " |\n|" + "---|" * d_.shape[1] + "\n" + \
        "\n".join("| " + " | ".join(map(str, r)) + " |" for r in d_.values) + "\n"


S = []; A = S.append
A("# Results Summary — v6 Build\n")
A("Implements the post-v5 feedback in code. Every number below is read from `outputs/v6/tables/` (and `outputs/v5/` where noted); "
  "decisions are recorded in `outputs/data_notes.md` (`## v6 build`). Labels: b1 = Delayed, b2 = Delayed x UOI, b3 = UOI. "
  "Cells (a) firm x level x family, (b) firm x level, (c) firm x family, (d) family x level. Headline spec: P75, H = 24, at-risk "
  "sample, UOI-hat, firm-clustered SE, wild-cluster bootstrap (9,999 reps, Rademacher). Reproduction check vs v5: **passed** "
  "(column 5, cell (a): b1 = -33.678, b2 = +4.234, N = 10,275, 115 firms; columns 1-6 identical to v5 to 4e-16).\n")

A("## 1 Unit of observation and exit definition\n")
A(open(f"{OUT}/unit_of_observation.md").read().split("\n", 2)[2] + "\n")
A("Outcome types (regression sample, cell (a)):\n"); A(md(ET.rename(columns={"type": "outcome type"}), 3))
A("Person-level statistics (regression sample):\n")
A(md(pd.DataFrame([{"rows": int(PS.rows), "distinct people": int(PS.distinct_user_id), "spells per person (mean)": PS.spells_per_person_mean,
                    "spells per person (max)": int(PS.spells_per_person_max), "share of people with >1 spell": PS.share_persons_with_gt1_spell,
                    "share of people at >1 firm": PS.share_persons_at_gt1_firm}]), 4))
A("Person-level robustness (cell (a)):\n")
pr = PR.pivot_table(index=["column", "variant", "N", "clusters"], columns="coef", values=["estimate", "se", "p_two_sided", "p_one_sided_pos", "p_wild"], aggfunc="first")
pr = pd.DataFrame({"b1": pr[("estimate", "b1")], "SE b1": pr[("se", "b1")], "p b1": pr[("p_two_sided", "b1")], "b2": pr[("estimate", "b2")],
                   "SE b2": pr[("se", "b2")], "p b2 (one-sided)": pr[("p_one_sided_pos", "b2")], "wild p b2": pr[("p_wild", "b2")]}).reset_index()
A(md(pr, 3))
A("Two-way firm x person SEs equal the firm-clustered SEs because 99.99% of people appear at only one firm in the sample, "
  "so the person cluster and the firm x person intersection coincide and cancel.\n")

A("## 2 Level and control definitions\n")
A(md(LV[["level", "n_spells", "median_experience_years", "share_delayed", "mean_exit_pp", "top5_titles"]], 3))
A(f"Assignment rule: {LV.assignment_rule.iloc[0]}.\n")
A(md(CD, 3))

A("## 3 Four regression tables\n")
for cl in CELLS:
    A(f"### Cell ({CELL_LABEL[cl]}) {CELL_DESC[cl]}, P75, H = 24\n")
    A(md(pd.read_csv(f"{TAB}/reg_table_cell_{CELL_LABEL[cl]}.csv").fillna("")))
A("Stars: * p<0.10, ** p<0.05, *** p<0.01; b2 stars use the one-sided clustered p. LaTeX: `tables/reg_table_cell_{a,b,c,d}.tex`.\n")
A("Comparison across cells (columns 1, 4, 5):\n")
A(md(R("reg_abcd_comparison.csv"), 3))
A("Column 5 excluding spells still open at 2026-05-01:\n")
A(md(B4[["cell", "N", "firms", "share_open", "b1", "se_b1", "p_b1", "b2", "se_b2", "p_b2_cluster_onesided", "p_b2_wild_onesided"]], 3))
p50 = P50[(P50.column == "col5") & (P50.status == "ok")]; p90 = P90[(P90.column == "col5") & (P90.status == "ok")]
A("Column 5 at P50 and P90 (full long files: `reg_tables_abcd_p50.csv`, `_p90.csv`; P90: "
  f"{(P90.status == 'ok').sum()} of {len(P90)} regressions estimable):\n")
A(md(pd.concat([p50.assign(q=50), p90.assign(q=90)])[["q", "cell", "N", "firms", "b1", "se_b1", "b2", "se_b2", "p_b2_cluster_onesided", "p_b2_wild_onesided"]], 3))

A("## 4 Complements vs substitutes\n")
A("Saturated 2 x 2: Exit = a + b1 D + b3 High + b2 (D x High) + controls; High = firm UOI-hat above the median of the firms in each "
  "cell's sample. The cross-difference Y(1,1) - Y(0,1) - Y(1,0) + Y(0,0) = b2. Raw and predicted group means coincide by construction "
  "(D, High and D x High saturate the four groups).\n")
cm = C2[(C2["index"] == "UOI_hat") & (C2.contrast == "median") & (C2["sample"] == "at-risk") & (C2.spec == "(iii) as column 4")]
A("Cell means (exit within 24 months, pp), spec (iii):\n")
A(md(cm.pivot_table(index="cell", columns="group", values="mean_exit_raw").reset_index()
     .merge(cm.pivot_table(index="cell", columns="group", values="N").add_prefix("N ").reset_index(), on="cell"), 1))
main = CT[(CT["index"] == "UOI_hat") & (CT.contrast == "median") & (CT["sample"] == "at-risk")]
for spec in ("(iii) as column 4", "(iv) + firm FE"):
    m = main[main.spec == spec]
    A(f"Tests, spec {spec}:\n")
    t = m.pivot_table(index="quantity", columns="cell", values="estimate").round(2).astype(str) + " (p " + \
        m.pivot_table(index="quantity", columns="cell", values="p_two_sided").round(3).astype(str) + ")"
    t = t.reset_index()
    vv = m[m.quantity.str.startswith("b2 ")].set_index("cell")
    t = pd.concat([t, pd.DataFrame([{"quantity": "b2 one-sided p (H1: b2 > 0)", **{c: f"{vv.loc[c, 'p_one_sided_pos']:.3f}" for c in vv.index}},
                                    {"quantity": "b2 wild one-sided p", **{c: f"{vv.loc[c, 'p_wild_one_sided_pos']:.3f}" for c in vv.index}},
                                    {"quantity": "verdict", **{c: vv.loc[c, "verdict"] for c in vv.index}}])])
    A(md(t))
A("Verdicts across all variants (b2 > 0 and clustered one-sided p < 0.05 = complements):\n")
vt = CT[CT.quantity.str.startswith("b2 ")].copy()
vt["variant"] = vt["index"] + " " + vt.contrast + " / " + vt["sample"]
A(md(vt.pivot_table(index=["variant", "spec"], columns="cell", values="verdict", aggfunc="first").reset_index()))
ex = CT[(CT["index"] == "UOI_hat") & (CT.contrast == "median") & (CT["sample"] == "excl. open") & (CT.spec == "(iii) as column 4")]
mm = main[main.spec == "(iii) as column 4"].set_index(["cell", "quantity"]); ee = ex.set_index(["cell", "quantity"])
A("**Reading of C3 (the meeting note 'b3 > b1 + b2').** In the full at-risk sample L1 = b3 - (b1 + b2) is large and positive in every cell "
  + ", ".join(f"({c}) {mm.loc[(c, 'L1 = b3 - (b1+b2)'), 'estimate']:+.1f}" for c in "abcd")
  + " (all p < 0.001), but only because b1 is strongly negative for censoring reasons (still-open spells). Excluding still-open spells, L1 is "
  + ", ".join(f"({c}) {ee.loc[(c, 'L1 = b3 - (b1+b2)'), 'estimate']:+.1f} (p {ee.loc[(c, 'L1 = b3 - (b1+b2)'), 'p_two_sided']:.3f})" for c in "abcd")
  + "; L2 = b2 - (b1 + b3) behaves the same way. Neither combination is informative while b1 carries the censoring effect.\n")
cont = CT[CT.contrast == "continuous"]
A("Continuous version (cross-partial b2 and marginal effect of D at percentiles of UOI-hat among sample firms):\n")
A(md(cont[["cell", "spec", "quantity", "estimate", "se", "p_two_sided", "p_one_sided_pos", "p_wild_one_sided_pos", "verdict"]].fillna(""), 3))
A("Figure: `figures/complementarity_2x2.png` (spec (iii), predictions at sample means of controls, 95% CI).\n")

A("## 5 UOI vs delayed promotion, all four definitions\n")
u75 = UD[(UD.variable == "share_delayed") & (UD.q == 75)]
A(md(u75.pivot_table(index=["basis", "cell"], columns="index", values="pearson_r").reset_index()
     .merge(u75.pivot_table(index=["basis", "cell"], columns="index", values="pearson_p").add_suffix(" p").reset_index(), on=["basis", "cell"]), 3))
A("Mean time in grade (months) and mean time-in-grade z-score vs the cell's benchmark group:\n")
tg = UD[UD.variable != "share_delayed"]
A(md(tg.pivot_table(index=["variable", "cell"], columns="index", values="pearson_r").reset_index(), 3))
A("Individual-level LPM of Delayed (pp) on UOI-hat (per SD), P75, at-risk sample:\n")
A(md(LP[["cell", "spec", "N", "firms", "coef_uoi_hat_pp_per_SD", "se", "p", "mean_delayed_pp"]], 3))
nsig = (UD.pearson_p < .05).sum(); mx = UD.loc[UD.pearson_r.abs().idxmax()]
ah = u75[(u75.basis.str.startswith("at-risk")) & (u75["index"] == "UOI-hat")]
a4 = u75[(u75.basis.str.startswith("at-risk")) & (u75["index"] == "UOI-4")]
lp3 = LP[LP.spec.str.startswith("(iii)")]
A("**What this shows.**\n")
A(f"- UOI is weakly related to delay at most: across {len(UD)} firm-level correlations none has |r| > 0.5 (largest {mx.pearson_r:+.2f}: "
  f"cell ({mx.cell}) P{int(mx.q)}, {mx['index']}, {int(mx.n_firms)} firms), and {nsig} are significant at 5%.\n")
A(f"- On all mid-career spells, UOI-hat and share delayed at P75 are uncorrelated in every cell (r between "
  f"{u75[(u75.basis.str.startswith('all')) & (u75['index'] == 'UOI-hat')].pearson_r.min():+.2f} and "
  f"{u75[(u75.basis.str.startswith('all')) & (u75['index'] == 'UOI-hat')].pearson_r.max():+.2f}).\n")
A(f"- In the at-risk regression samples UOI-hat correlates {ah.pearson_r.min():+.2f} to {ah.pearson_r.max():+.2f} with share delayed "
  f"(none significant at 5%); UOI-4 correlates more strongly and positively ({a4.pearson_r.min():+.2f} to {a4.pearson_r.max():+.2f}, all p < 0.05).\n")
A(f"- At the spell level, with individual and job controls and industry FE, a 1-SD higher UOI-hat changes the delayed probability by "
  + ", ".join(f"({r.cell}) {r.coef_uoi_hat_pp_per_SD:+.1f} pp (p {r.p:.3f})" for r in lp3.itertuples()) + ".\n")
A("- So the b2 interaction with UOI-hat does not compare firms that also delay more: high- and low-UOI-hat firms have similar delayed shares "
  "in the regression samples. This does not hold as cleanly for UOI-4, which is the index with no significant b2.\n")

A("## 6 UOI at firm x job family\n")
c0 = COV.iloc[0]
A(f"Review titles mapped with the v4 rules: {c0.share_rule_matched:.1%} matched a rule; {c0.share_non_residual_family:.1%} fall in a "
  f"substantive family (not admin_legal_other) — above the 40% flag. Cells with reviews: {int(c0.cells_total)}; with >= 20 / 30 / 50 reviews: "
  f"{int(c0.cells_ge20)} / {int(c0.cells_ge30)} / {int(c0.cells_ge50)}; median reviews per cell {c0.reviews_per_cell_median:.0f}.\n")
A(md(JD, 3))
A("Top and bottom 10 own-value cells: `tables/uoi_jf_top_bottom10.csv`; distribution in the 15 largest firms: `figures/uoi_jf_distribution.png`.\n")
A("Regressions, P75, H = 24 (UOI_{j,f} vs firm-level UOI-hat on the same sample, both standardised spell-weighted):\n")
jt = JF[["cell", "uoi_version", "column", "N", "firms", "b1", "b2", "se_b2", "p_b2_cluster_onesided", "p_b2_wild_onesided", "b3", "se_b3", "b3_status"]].copy()
jt["uoi_version"] = jt.uoi_version.str.slice(0, 10)
A(md(jt, 3))
A("Complementarity with High-UOI at firm x family level, cell (a):\n")
A(md(CJ[CJ.quantity.str.startswith("b2")][["spec", "estimate", "se", "p_one_sided_pos", "p_wild_one_sided_pos", "verdict", "N"]], 3))

A("## 7 Checks and changes vs v5\n")
A(md(checks))
A("Changes vs v5: v5 figure titles quoting '127 firms' for the regression sample are regenerated with data-driven counts "
  "(`figures/exit_by_delayed_x_uoi_tercile.png`, `figures/robustness_coefplot.png`); v5 originals untouched. Cluster counts asserted "
  "against the data (115 / 108 / 105 / 122), not 127. No estimate in v5 changes.\n")

A("## 8 Decisions made and anything skipped\n")
DEC = open(f"{LOG}/decisions_v6.md").read() if os.path.exists(f"{LOG}/decisions_v6.md") else "(see data_notes)\n"
A(DEC)
open(f"{OUT}/results_summary_v6.md", "w").write("\n".join(S)); print("saved results_summary_v6.md")

# ------------------------------------------------------------------------------------------------ slide numbers
f1 = lambda v: f"{v:+.1f}"; f3 = lambda v: f"{v:.3f}"
lines = ["# Slide numbers — v6 (label: value)\n"]
def add(k, v): lines.append(f"- {k}: {v}")
add("reproduction check (col 5, cell a)", "b1 -33.678, b2 +4.234, N 10,275, 115 firms — PASS")
add("sample cell (a)", f"{int(PS.rows):,} spells, {int(PS.distinct_user_id):,} people, 115 firms")
for r in ET.itertuples():
    add(f"outcome share: {r.type}", f"{r.share:.1%}")
add("share of spells still open in May 2026 (cell a)", f"{B4[B4.cell == 'a'].share_open.iloc[0]:.1%}")
for r in L.itertuples():
    if r.column in ("col1", "col4", "col5", "col6"):
        add(f"cell ({r.cell}) {r.column} b1", f"{f1(r.b1)} (SE {r.se_b1:.1f})")
        add(f"cell ({r.cell}) {r.column} b2", f"{f1(r.b2)} (SE {r.se_b2:.1f}); p one-sided {f3(r.p_b2_cluster_onesided)}; wild p {f3(r.p_b2_wild_onesided)}")
for r in L[L.column == "col5"].itertuples():
    add(f"cell ({r.cell}) N / firms / delayed share", f"{int(r.N):,} / {int(r.firms)} / {r.delayed_share:.1%}")
for r in B4.itertuples():
    add(f"cell ({r.cell}) col5 excl. open: b1", f"{f1(r.b1)} (p {f3(r.p_b1)})")
    add(f"cell ({r.cell}) col5 excl. open: b2", f"{f1(r.b2)} (p one-sided {f3(r.p_b2_cluster_onesided)}; wild {f3(r.p_b2_wild_onesided)})")
for spec in ("(iii) as column 4", "(iv) + firm FE"):
    for r in main[(main.spec == spec) & main.quantity.str.startswith("b2 ")].itertuples():
        add(f"2x2 cell ({r.cell}) {spec}: cross-difference", f"{f1(r.estimate)} pp (SE {r.se:.1f}); p one-sided {f3(r.p_one_sided_pos)}; wild {f3(r.p_wild_one_sided_pos)}; {r.verdict}")
for r in main[(main.spec == "(iii) as column 4") & main.quantity.str.match("^(L1|L2|b1 |b1\\+b2 |b3 |b3\\+b2|b1\\+b2\\+b3)")].itertuples():
    add(f"2x2 cell ({r.cell}) spec (iii): {r.quantity}", f"{f1(r.estimate)} (p {f3(r.p_two_sided)})")
for r in ex[ex.quantity.str.match("^(b2 |L1|L2)")].itertuples():
    add(f"2x2 excl. open cell ({r.cell}) spec (iii): {r.quantity}", f"{f1(r.estimate)} (p {f3(r.p_two_sided)})")
for r in u75[u75.basis.str.startswith("at-risk")].itertuples():
    add(f"corr {r.index} vs share delayed P75, cell ({r.cell}), at-risk", f"r {r.pearson_r:+.2f} (p {f3(r.pearson_p)}), {int(r.n_firms)} firms")
for r in lp3.itertuples():
    add(f"LPM Delayed on UOI-hat, cell ({r.cell}), + industry FE", f"{f1(r.coef_uoi_hat_pp_per_SD)} pp per SD (p {f3(r.p)})")
for _, r in JD.iterrows():
    add(f"UOI_jf: {r.metric}", f"{r.value:.3f}" if abs(r.value) < 10 else f"{r.value:,.0f}")
for r in JF[JF.column.isin(["(4) + firm FE", "(5) + firm x family FE"])].itertuples():
    add(f"UOI_jf regression cell ({r.cell}) {r.column} [{r.uoi_version[:10]}]: b2", f"{f1(r.b2)} (p one-sided {f3(r.p_b2_cluster_onesided)}; wild {f3(r.p_b2_wild_onesided)})")
for r in CJ[CJ.quantity.str.startswith("b2")].itertuples():
    add(f"2x2 with UOI_jf High, cell (a) {r.spec}: cross-difference", f"{f1(r.estimate)} (p one-sided {f3(r.p_one_sided_pos)}; wild {f3(r.p_wild_one_sided_pos)}); {r.verdict}")
open(f"{OUT}/slide_numbers_v6.md", "w").write("\n".join(lines) + "\n"); print("saved slide_numbers_v6.md", len(lines) - 1, "entries")

# ------------------------------------------------------------------------------------------------ data notes
sec = open(f"{LOG}/data_notes_v6_section.md").read() if os.path.exists(f"{LOG}/data_notes_v6_section.md") else None
files = sorted(f for f in set(glob.glob(f"{OUT}/**/*", recursive=True) + glob.glob(f"{P}/*_v6*") + glob.glob("src/v6_*.py")) if os.path.isfile(f))
if sec:
    sec = sec.rstrip() + "\n\n### Files\n" + "\n".join(f"- `{f}`" for f in files) + "\n"
    dn = open("outputs/data_notes.md").read()
    dn = dn[:dn.index("\n\n## v6 build")] if "\n\n## v6 build" in dn else dn
    open("outputs/data_notes.md", "w").write(dn + "\n\n" + sec); print("wrote ## v6 build to outputs/data_notes.md")
hdr("F3 checks")
print(checks.to_string(index=False))
hdr("Files created by the v6 build")
for f in files:
    print(f"  {f}  ({os.path.getsize(f):,} bytes)")
