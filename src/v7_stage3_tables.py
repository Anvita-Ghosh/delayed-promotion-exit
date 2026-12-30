"""v7 Stage 3: results workbooks (B regressions, C comparison, D robustness, E complementarity), coefficient figure,
and the combined Group13_v7_results.xlsx. Reads the stage-2 result files only (no estimation here)."""
import sys, os, time
sys.path.insert(0, "src")
from v7_common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

Tee("stage3_tables")
RULE = json.load(open(f"{LOG}/primary_design.json")); PRIM = RULE["primary"]
S = pd.read_pickle(f"{DAT}/results_spell_designs.pkl")
D2 = pd.read_pickle(f"{DAT}/results_d2_lpm.pkl"); LG = pd.read_pickle(f"{DAT}/results_d2_logit.pkl")
RB = pd.read_pickle(f"{DAT}/results_d2_robustness.pkl")
CP = pd.read_pickle(f"{DAT}/results_d2_complementarity.pkl"); CC = pd.read_pickle(f"{DAT}/results_d2_comp_cells.pkl")
D3 = pd.read_pickle(f"{DAT}/results_d3_cox.pkl") if os.path.exists(f"{DAT}/results_d3_cox.pkl") else pd.DataFrame()
ALL = pd.concat([S, D2], ignore_index=True)
F1, F2, F3 = "0.0", '"("0.0")"', "0.000"
G1, G2 = "0.00", '"("0.00")"'
NUM = "#,##0"


def six_col(g, design):
    """Six-column table for one design x cell (x window)."""
    g = g.set_index("col").reindex([c for c in COLS if c in set(g.col)])
    monthly = design.startswith("D2")
    cf, sf = (G1, G2) if monthly else (F1, F2)
    rows, fm = [], []
    def add(label, vals, f):
        rows.append([label] + list(vals)); fm.append(f)
    add("Delayed (b1)", g.b1, cf); add("", g.se_b1, sf)
    add("Delayed x UOI (b2)", g.b2, cf); add(" ", g.se_b2, sf)
    add("UOI (b3)", [("absorbed" if st == "absorbed" else v) for v, st in zip(g.b3, g.b3_status)], cf)
    add("  ", [(np.nan if st == "absorbed" else v) for v, st in zip(g.se_b3, g.b3_status)], sf)
    add("UOI version", g.uoi_version, "@")
    for k, lab in enumerate(["Individual controls", "Job controls (level, family)", "Firm controls", "Industry FE", "Firm FE"]):
        add(lab, [c[k] for c in g.controls], "@")
    if design.startswith("D1"):
        add("Months since the move at t (Delayed = 0)", ["" if c == "col1" else "✓" for c in g.index], "@")
    if monthly:
        add("Baseline hazard (months-in-grade bands)", ["✓"] * len(g), "@")
    add("p(b1 = 0), clustered", g.p_b1, F3); add("p(b2 <= 0), clustered one-sided", g.p_b2_onesided, F3)
    add("p(b2 <= 0), wild one-sided", g.p_b2_wild_onesided, F3)
    add("N (person-months)" if monthly else "N (spells)", g.N, NUM)
    if monthly:
        add("Spells", g.n_spells, NUM); add("Events (stay exits)", g.events, NUM)
    add("Firms (clusters)", g.firms, NUM); add("R2", g.r2, "0.0000")
    add("Delayed share" + (" (of person-months)" if monthly else ""), g.delayed_share, F3)
    add("Mean Exit (pp per month)" if monthly else "Mean Exit (pp, 24 months)", g.mean_exit, G1 if monthly else F1)
    if monthly:
        add("Implied 24-month b1 (pp)", g.b1_24m_implied, F1); add("   ", g.se_b1_24m_implied, F2)
        add("Implied 24-month b2 (pp)", g.b2_24m_implied, F1); add("    ", g.se_b2_24m_implied, F2)
    df = pd.DataFrame(rows, columns=[""] + [COL_LABEL[c] for c in g.index])
    df.attrs["row_formats"] = fm
    return df


# ======================================================================================================= B
sheets = []
DESC = {"D0": "v6 design, unchanged (v4 stay exit, v4 at-risk flags, spell start 2017-01..2024-05)",
        "D0c": "diagnostic: v6 design with the corrected stay exit (bug fix only)",
        "D1": "landmark design, main window (t in 2017-2024), corrected exit, open spells dropped, + months since move",
        "D1full": "landmark design, full window (t from 2011): robustness",
        "D2": "person-month hazard LPM, main window (months 2017-01..2024-12); coefficients in pp per month",
        "D2full": "person-month hazard LPM, full window (months 2010-01..2026-04): robustness"}
for key, design, wpref in (("D0", "D0", None), ("D0c", "D0c", None), ("D1", "D1", "main"), ("D1full", "D1", "full"),
                           ("D2", "D2", "main"), ("D2full", "D2", "full")):
    for cl in "abcd":
        g = ALL[(ALL.design == design) & (ALL.cell == cl)]
        if wpref:
            g = g[g.window.str.startswith(wpref)]
        t = six_col(g, key)
        t.attrs["desc"] = f"{key} cell ({cl}) {CELL_DESC[cl.upper()]}: {DESC[key]}"
        sheets.append((f"{key}_{cl}", t, "reg"))
for cl in "abcd":
    g = LG[LG.cell == cl].set_index("col")
    rows = [["Delayed (b1, log-odds)"] + list(g.b1), [""] + list(g.se_b1), ["Odds ratio, Delayed"] + list(g.odds_ratio_delayed),
            ["Delayed x UOI (b2, log-odds)"] + list(g.b2), [" "] + list(g.se_b2),
            ["UOI (b3, log-odds)"] + [("absorbed" if s_ == "absorbed" else v) for v, s_ in zip(g.b3, g.b3_status)],
            ["AME of Delayed (pp per month)"] + list(g.ame_delayed_pp_month), ["  "] + list(g.se_ame_delayed),
            ["Implied 24-month AME (pp)"] + list(g.ame_24m_implied),
            ["p(b1 = 0), clustered"] + list(g.p_b1), ["p(b2 <= 0), clustered one-sided"] + list(g.p_b2_onesided),
            ["N (person-months)"] + list(g.N), ["Firms (clusters)"] + list(g.firms), ["Pseudo R2 (McFadden)"] + list(g.pseudo_r2),
            ["Mean Exit (pp per month)"] + list(g.mean_exit)]
    t = pd.DataFrame(rows, columns=["", COL_LABEL["col4"], COL_LABEL["col5"]])
    t.attrs["row_formats"] = [G1, G2, F3, G1, G2, G1, G1, G2, F1, F3, F3, NUM, NUM, "0.0000", G1]
    t.attrs["desc"] = f"D2 logit cell ({cl}), main window, columns 4 and 5 (firm FE as dummies; firms without events dropped); cluster-robust SE by firm."
    sheets.append((f"D2logit_{cl}", t, "reg"))
if len(D3):
    t = D3.drop(columns=[c for c in ("controls",) if c in D3.columns]).copy()
    t.attrs["desc"] = "D3 (optional) Cox model with time-varying Delayed, cell (a) only (see README for sample)."
    sheets.append(("D3_cox_a", t, "table"))
readme = f"""v7 B regressions: six-column tables for every design and cell, P75, H = 24.
Primary design (pre-registered in stage 1, logs/primary_design.json): {PRIM}.
Columns: (1) baseline; (2) + individual (experience, experience^2) & job (seniority, job-family dummies); (3) + firm controls (log firm size, log review volume);
(4) + industry FE (naics2); (5) firm FE instead (absorbs UOI, firm controls, industry); (6) column 4 with UOI-2.
SE clustered by firm (CRV1, Stata small-sample factor, t(G-1)); wild = WCR wild-cluster bootstrap, 9,999 Rademacher draws, H0 imposed, seed 42.
D0/D0c/D1 coefficients are percentage points of the 24-month exit probability (1 decimal).
D2 coefficients are percentage points of the MONTHLY exit hazard and are shown to 2 decimals (1 decimal would round most SEs to 0.0);
'Implied 24-month' rows translate them with g(h) = 1 - (1 - h)^24 at the counterfactual no-delay hazard of the Delayed person-months (delta-method SE).
b3 is 'absorbed' under firm FE. Scripts: src/v7_stage2_designs.py, src/v7_stage2b_hazard.py, src/v7_stage2c_cox.py; tables: src/v7_stage3_tables.py."""
write_book(f"{TAB}/v7_B_regressions.xlsx", sheets, readme)

# ======================================================================================================= C
comp = []
WHAT = {"D0": "nothing (v6 design)", "D0c": "v4 stay-exit bug fixed (corrected exit date and at-risk flag); nothing else",
        "D1 main": "bug fixed + open spells dropped + months-since-move control + window t in 2017-2024 (spells may start 2010-16)",
        "D1 full": "as D1 main, all t (from 2011)",
        "D2 LPM main": "bug fixed + person-month hazard (Delayed time-varying, internal moves censored, baseline hazard bands), months 2017-2024",
        "D2 LPM full": "as D2 LPM main, months 2010-01..2026-04", "D2 logit main": "D2 as logit; b1 shown as AME (pp per month)",
        "D3 Cox main": "Cox with time-varying Delayed; b1 shown as log hazard ratio"}
def pick(design, wpref=None):
    g = ALL[ALL.design == design]
    return g[g.window.str.startswith(wpref)] if wpref else g
base0 = S[S.design == "D0"].set_index(["cell", "col"])
for lab, g in (("D0", pick("D0")), ("D0c", pick("D0c")), ("D1 main", pick("D1", "main")), ("D1 full", pick("D1", "full")),
               ("D2 LPM main", pick("D2", "main")), ("D2 LPM full", pick("D2", "full"))):
    for _, r in g[g.col.isin(["col1", "col4", "col5"])].iterrows():
        b0 = base0.loc[(r.cell, r.col)]
        monthly = lab.startswith("D2")
        b1_24 = r.b1_24m_implied if monthly else r.b1
        b2_24 = r.b2_24m_implied if monthly else r.b2
        comp.append({"design": lab, "cell": r.cell, "column": r.column, "unit of b1/b2": r.unit, "b1": r.b1, "se_b1": r.se_b1, "p_b1": r.p_b1,
                     "b2": r.b2, "se_b2": r.se_b2, "p_b2_onesided": r.p_b2_onesided, "p_b2_wild_onesided": r.p_b2_wild_onesided,
                     "b1 (24-month pp)": b1_24, "b2 (24-month pp)": b2_24, "change in b1 vs D0 (24-month pp)": b1_24 - b0.b1,
                     "change in b2 vs D0 (24-month pp)": b2_24 - b0.b2, "N": r.N, "obs unit": r.obs_unit, "firms": r.firms,
                     "what was removed / changed vs D0": WHAT[lab], "primary": "yes" if (lab == "D2 LPM main" and PRIM == "D2") or (lab == "D1 main" and PRIM == "D1") else ""})
for _, r in LG.iterrows():
    b0 = base0.loc[(r.cell, r.col)]
    comp.append({"design": "D2 logit main", "cell": r.cell, "column": r.column, "unit of b1/b2": "b1 = AME pp per month; b2 = log-odds",
                 "b1": r.ame_delayed_pp_month, "se_b1": r.se_ame_delayed, "p_b1": r.p_b1, "b2": r.b2, "se_b2": r.se_b2,
                 "p_b2_onesided": r.p_b2_onesided, "b1 (24-month pp)": r.ame_24m_implied, "change in b1 vs D0 (24-month pp)": r.ame_24m_implied - b0.b1,
                 "N": r.N, "obs unit": "person-months", "firms": r.firms, "what was removed / changed vs D0": WHAT["D2 logit main"], "primary": ""})
for _, r in D3[D3.get("status", pd.Series(dtype=str)) == "ok"].iterrows() if len(D3) else []:
    comp.append({"design": "D3 Cox main", "cell": r.cell, "column": r.column, "unit of b1/b2": "log hazard ratio", "b1": r.b1, "se_b1": r.se_b1,
                 "p_b1": r.p_b1, "b2": r.b2, "se_b2": r.se_b2, "p_b2_onesided": r.p_b2_onesided, "N": r.N, "obs unit": r.obs_unit, "firms": r.firms,
                 "what was removed / changed vs D0": WHAT["D3 Cox main"] + (f"; {r.sample_fraction:.0%} person subsample" if r.sample_fraction < 1 else ""),
                 "primary": ""})
C = pd.DataFrame(comp)
C.attrs["desc"] = "b1 and b2 by design x cell x column (1, 4, 5), in native units and in 24-month pp where comparable; change vs D0."
wide = C[C.column.str.startswith("(5)")].pivot_table(index="design", columns="cell", values="b1 (24-month pp)", aggfunc="first")
wide2 = C[C.column.str.startswith("(5)")].pivot_table(index="design", columns="cell", values="b2 (24-month pp)", aggfunc="first")
order = [x for x in ["D0", "D0c", "D1 main", "D1 full", "D2 LPM main", "D2 LPM full", "D2 logit main", "D3 Cox main"] if x in wide.index]
W = pd.concat([wide.reindex(order).add_prefix("b1 (").add_suffix(")"), wide2.reindex(order).add_prefix("b2 (").add_suffix(")")], axis=1).reset_index()
W.attrs["desc"] = "Column 5 (firm FE) at a glance, 24-month pp (D2 implied; D2 logit = implied AME; Cox not on this scale)."
write_book(f"{TAB}/v7_C_comparison.xlsx", [("C_column5_glance", W, "table"), ("C_comparison_long", C, "table")],
           f"""v7 C comparison of designs. Primary = {PRIM}. 24-month pp: D0/D0c/D1 coefficients directly; D2 = implied from the monthly hazard
(constant-hazard translation at the counterfactual hazard). 'what was removed / changed' lists the difference from D0 for each design.""")

# ======================================================================================================= D
R = RB.copy()
keep = ["variant", "cell", "column", "uoi_version", "b1", "se_b1", "p_b1", "b2", "se_b2", "p_b2_onesided", "p_b2_wild_onesided",
        "b1_24m_implied", "b2_24m_implied", "N", "n_spells", "firms", "clusters", "cluster_unit", "delayed_share", "mean_exit", "note"]
R = R[[c for c in keep if c in R.columns]].rename(columns={"b1": "b1 (pp/month)", "b2": "b2 (pp/month)"})
R.attrs["desc"] = f"Robustness of the primary design ({PRIM}), columns 4 and 5, cells (a)-(d)."
write_book(f"{TAB}/v7_D_robustness.xlsx", [("D_robustness", R, "table")],
           f"""v7 D robustness for the primary design ({PRIM}): P50 / P90 thresholds; UOI-4 and UOI-2; excluding open spells (outcome-conditioned);
one spell per person (earliest); SE clustered by person; extra: window 2017-2022 (reporting-lag buffer) and the full window.
Coefficients in pp per month (shown to 1 decimal per the formatting rule; see the 24-month columns). Wild p only for firm-clustered rows.""")

# ======================================================================================================= E
CC2 = CC.copy(); CC2.attrs["desc"] = "2 x 2 cell means: monthly exit hazard (pp) by Delayed x High-UOI, with person-months, spells and events."
CP2 = CP.copy(); CP2.attrs["desc"] = "Cross-difference (= b2) and component effects with SE, one-sided and wild p; verdict on the b2 row."
V = CP[CP.quantity.str.startswith("b2")][["cell", "spec", "estimate_pp_month", "se", "p_one_sided_pos", "p_wild_one_sided_pos", "verdict", "person-months", "firms"]]
V = V.rename(columns={"estimate_pp_month": "b2 cross-difference (pp/month)"}); V.attrs["desc"] = "Verdict by cell and specification."
for c in "abcd":
    n = CC[CC.cell == c]["person-months"].sum()
    check(f"E: 2 x 2 cell Ns sum to the sample N, cell ({c})", abs(n - CP[(CP.cell == c)]["person-months"].iloc[0]) < 0.5, f"{n:,.0f}")
write_book(f"{TAB}/v7_E_complementarity.xlsx", [("E_verdicts", V, "table"), ("E_2x2_means", CC2, "table"), ("E_tests", CP2, "table")],
           f"""v7 E complementarity, primary design ({PRIM}, main window). High-UOI = UOI-hat above the median of the firms in that cell's sample.
Saturated 2 x 2 (spec (i), no controls, no bands): b2 equals the raw cross-difference of monthly hazards (asserted). Specs (ii)-(iv) add the baseline-hazard
bands and controls. Verdict: complements if b2 > 0 with one-sided p < 0.05; substitutes if b2 < 0 with mirrored p < 0.05; otherwise not distinguishable from additive.""")

# ======================================================================================================= figure
plt.rcParams.update(STYLE)
SER = [("D0", "D0 (v6)", "#2a78d6", "o"), ("D0c", "D0c (bug fixed)", "#eb6834", "s"), ("D1 main", "D1 (landmark)", "#1baf7a", "^"),
       ("D2 LPM main", "D2 (hazard, implied 24m)" + (" - primary" if PRIM == "D2" else ""), "#eda100", "D")]
fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), sharex=True)
c5 = C[C.column.str.startswith("(5)")]
for ax, which in zip(axes, ("b1", "b2")):
    ax.axhline(0, color="#9a9a9a", lw=1, zorder=0)
    for k, (lab, nm, colr, mk) in enumerate(SER):
        g = c5[c5.design == lab].set_index("cell").reindex(list("abcd"))
        if lab.startswith("D2"):
            est = g[f"{which} (24-month pp)"]
            src = D2[(D2.window.str.startswith("main")) & (D2.col == "col5")].set_index("cell").reindex(list("abcd"))
            se = src[f"se_{which}_24m_implied"]
        else:
            est = g[which]; se = g[f"se_{which}"]
        crit = np.array([stats.t.ppf(0.975, f - 1) for f in g.firms])
        x = np.arange(4) + (k - 1.5) * 0.18
        ax.errorbar(x, est, yerr=crit * se, fmt=mk, color=colr, ms=8, lw=2, capsize=0, label=nm, mec="white", mew=1.2)
    ax.set_xticks(range(4)); ax.set_xticklabels([f"({c}) {CELL_DESC[c.upper()]}" for c in "abcd"], fontsize=10)
    ax.set_ylabel("percentage points, 24-month exit")
    ax.set_title({"b1": "b1: Delayed", "b2": "b2: Delayed x UOI-hat (per SD)"}[which], loc="left", fontsize=13)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
fc = c5.pivot_table(index="design", columns="cell", values="firms", aggfunc="first")
firm_line = "; ".join(f"{lab.split()[0]}: " + "/".join(str(int(fc.loc[lab, c])) for c in "abcd") for lab, *_ in SER)
h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, l_, frameon=False, loc="lower center", ncol=4, fontsize=11, bbox_to_anchor=(0.5, -0.04))
fig.suptitle("b1 and b2 by design and cell, column 5 (firm FE), P75, H = 24, 95% CI (firm-clustered)\n"
             f"Firms (clusters) per cell (a)/(b)/(c)/(d) - {firm_line}", x=0.01, ha="left", fontsize=12)
fig.tight_layout(); savefig(fig, "v7_b1_b2_by_design.png"); plt.close(fig)

# ======================================================================================================= combined
combine_books("outputs/v7/Group13_v7_results.xlsx", ["v7_A_diagnostics", "v7_B_regressions", "v7_C_comparison", "v7_D_robustness", "v7_E_complementarity"])
C.to_pickle(f"{DAT}/comparison_long.pkl")
save_checks("stage3")
print("stage 3 done")
