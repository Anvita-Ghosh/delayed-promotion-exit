"""v7 Stage 4: results_summary_v7.md, slide_numbers_v7.md, '## v7 build' in data_notes.md, combined checks."""
import sys, os, glob
sys.path.insert(0, "src")
from v7_common import *

Tee("stage4_report")
RULE = json.load(open(f"{LOG}/primary_design.json")); PRIM = RULE["primary"]
S = pd.read_pickle(f"{DAT}/results_spell_designs.pkl"); D2 = pd.read_pickle(f"{DAT}/results_d2_lpm.pkl")
LG = pd.read_pickle(f"{DAT}/results_d2_logit.pkl"); RB = pd.read_pickle(f"{DAT}/results_d2_robustness.pkl")
CP = pd.read_pickle(f"{DAT}/results_d2_complementarity.pkl")
D3 = pd.read_pickle(f"{DAT}/results_d3_cox.pkl") if os.path.exists(f"{DAT}/results_d3_cox.pkl") else pd.DataFrame()
A2 = pd.read_pickle(f"{DAT}/stage1_A2.pkl"); A7 = pd.read_pickle(f"{DAT}/stage1_A7.pkl"); rep = pd.read_pickle(f"{DAT}/stage1_rep.pkl")
A2y = pd.read_pickle(f"{DAT}/stage1_A2y.pkl"); bug = pd.read_pickle(f"{DAT}/stage1_bug.pkl"); bugS = pd.read_pickle(f"{DAT}/stage1_bugS.pkl")
bugS2 = pd.read_pickle(f"{DAT}/stage1_bugS2.pkl"); A1 = pd.read_pickle(f"{DAT}/stage1_A1.pkl"); A5c = pd.read_pickle(f"{DAT}/stage1_A5c.pkl")
A4 = pd.read_pickle(f"{DAT}/stage1_A4.pkl"); A4d = pd.read_pickle(f"{DAT}/stage1_A4d.pkl")

# ---------------------------------------------------------------- checks
chk = pd.concat([pd.read_csv(f).assign(stage=os.path.basename(f)[7:-4]) for f in sorted(glob.glob(f"{LOG}/checks_stage*.csv"))
                 if os.path.getsize(f) > 0], ignore_index=True)
chk.to_csv(f"{LOG}/checks_all_v7.csv", index=False)
nfail = int((chk.result == "FAIL").sum())


def md(df, fl=1):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for v in r:
            if isinstance(v, (float, np.floating)):
                cells.append("" if not np.isfinite(v) else f"{v:,.{fl}f}")
            elif isinstance(v, (int, np.integer)):
                cells.append(f"{v:,}")
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def p3(p):
    return "n/a" if pd.isna(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


def a2(prefix, col="(5) + firm FE"):
    return A2[A2.variant.str.startswith(prefix) & (A2.column == col)].iloc[0]


def g(df, design, cell, col, wpref=None):
    x = df[(df.design == design) & (df.cell == cell) & (df.col == col)]
    if wpref:
        x = x[x.window.str.startswith(wpref)]
    return x.iloc[0]


i0, ic, iy = a2("(i)"), a2("(x)"), a2("(xiv)")
openD1 = A1[(A1.delayed == "1") & (A1.cat == "open (current at cut-off)")].iloc[0]
bug_ms = bug[bug.stay_type.str.startswith("stay with") & bug.last_spell.str.startswith("last spell open")].iloc[0]
bs = bugS.set_index("delayed")

# ---------------------------------------------------------------- tables for the summary
rows = []
for cl in "abcd":
    r0, rc = g(S, "D0", cl, "col5"), g(S, "D0c", cl, "col5")
    r1 = g(S, "D1", cl, "col5", "main"); r2 = g(D2, "D2", cl, "col5", "main"); lg = LG[(LG.cell == cl) & (LG.col == "col5")].iloc[0]
    rows.append({"cell": f"({cl}) {CELL_DESC[cl.upper()]}", "D0 b1": r0.b1, "D0c b1": rc.b1, "D1 b1": r1.b1, "D2 b1 (pp/month)": r2.b1,
                 "D2 b1 implied 24m": r2.b1_24m_implied, "D2 logit AME (pp/month)": lg.ame_delayed_pp_month,
                 "D0 b2": r0.b2, "D0c b2": rc.b2, "D1 b2": r1.b2, "D2 b2 (pp/month)": r2.b2, "D2 b2 implied 24m": r2.b2_24m_implied})
CMP = pd.DataFrame(rows)

prim = []
for cl in "abcd":
    for col in ("col4", "col5"):
        r = g(D2, "D2", cl, col, "main")
        prim.append({"cell": f"({cl})", "column": r.column, "b1 (pp/month)": r.b1, "SE b1": r.se_b1, "p(b1=0)": p3(r.p_b1),
                     "b1 implied 24m (pp)": r.b1_24m_implied, "b2 (pp/month)": r.b2, "SE b2": r.se_b2, "one-sided p (H1: b2>0)": p3(r.p_b2_onesided),
                     "wild p": p3(r.p_b2_wild_onesided), "b2 implied 24m (pp)": r.b2_24m_implied, "person-months": int(r.N),
                     "spells": int(r.n_spells), "firms": int(r.firms), "mean hazard (pp/month)": r.mean_exit})
PRIMT = pd.DataFrame(prim)

diag = A7[["rank", "cause", "b1 after removing", "change in b1 vs D0", "b2 after removing", "removal is a valid fix (not conditioned on the outcome)"]].copy()
diag.columns = ["rank", "cause", "b1 after removing (col 5, a)", "change in b1", "b2 after removing", "valid fix?"]
diag["valid fix?"] = diag["valid fix?"].map({True: "yes", False: "no (outcome-conditioned)"})

comp_v = CP[CP.quantity.str.startswith("b2")][["cell", "spec", "estimate_pp_month", "se", "p_one_sided_pos", "verdict"]]
comp_v5 = comp_v[comp_v.spec.str.startswith("(iv)")]

d3txt = "D3 (optional Cox) was not run."
if len(D3) and (D3.get("status") == "ok").any():
    d3r = D3[D3.status == "ok"]
    d3txt = "D3 Cox (cell (a), " + f"{d3r.sample_fraction.iloc[0]:.0%} seeded person subsample, main window): " + "; ".join(
        f"{r.column}: log HR b1 = {r.b1:+.3f} (HR {np.exp(r.b1):.2f}, robust SE {r.se_b1:.3f}, model SE {r.se_b1_model_based:.3f}), "
        f"b2 = {r.b2:+.3f} (robust SE {r.se_b2:.3f}, model SE {r.se_b2_model_based:.3f})" for _, r in d3r.iterrows()) + "."

r5 = {cl: g(D2, "D2", cl, "col5", "main") for cl in "abcd"}
all_b1_neg = all(r5[c].b1 < 0 and r5[c].p_b1 < 0.05 for c in "abcd")
all_b2_neg = all(r5[c].b2 < 0 for c in "abcd")

summary = f"""# Results Summary — v7 Build (diagnose and fix b1 ≈ −34 pp)

Every number below is read from `outputs/v7/tables/*.xlsx` (also in `outputs/v7/Group13_v7_results.xlsx`) or the stage logs in `outputs/v7/logs/`. Labels: b1 = Delayed, b2 = Delayed × UOI-hat, b3 = UOI. Cells (a) firm × level × family, (b) firm × level, (c) firm × family, (d) family × level. P75 thresholds (unchanged conditional Kaplan–Meier), H = 24. SEs clustered by firm; wild = WCR wild-cluster bootstrap, 9,999 Rademacher draws, seed 42. Primary design (pre-registered in stage 1, before any v7 regression): **{PRIM}**.

## 1 Reproduction check

v6 cell (a), P75, H = 24 re-estimated with the unchanged v5/v6 code: **passed**.

{md(rep[["column", "b1", "se_b1", "b2", "se_b2", "b3", "N", "firms"]], 3)}

## 2 Diagnosis (what produces b1 = −34 pp, ranked, with evidence)

**The −34 pp comes from a data construction bug in the v4 stay table** (`src/v4_stage1a_base.py`, lines 54-56), not from behaviour. `stay_end = ARG_MAX(enddate, ord_in_user)` and `stay_next_startdate = ARG_MAX(next_startdate_global, ord_in_user)`: DuckDB's `ARG_MAX` skips NULL arguments, so when the last spell of a stay is still open the stay gets an *earlier* spell's end date (an internal-move date) as its exit date, and a within-stay "next job" that sets `stay_has_next = True`. Result: every stay with an internal move and an open last spell — {int(bug_ms.stays):,} stays — is coded as a firm exit ({bug_ms.exit_share_v4:.0%} in v4 vs {bug_ms.exit_share_corrected:.1%} corrected).

Who is hit is exactly the Delayed = 0 group (they moved internally before t): {bs.loc[0, 'share with a false v4 exit in the window']:.1%} of Delayed = 0 sample spells carry a false exit inside the 24-month window vs {bs.loc[1, 'share with a false v4 exit in the window']:.1%} of Delayed = 1; and {int(bugS2['spells excluded from D0 by a false pre-t exit'].sum()):,} spells (mostly Delayed = 0 stayers) were wrongly dropped from the at-risk sample because the false exit falls before t. Delayed = 1 stayers (single open spell, {int(openD1.N):,} spells, mean Exit {openD1.mean_exit_pp:.1f} pp) were coded correctly. Fixing only this (D0c: same window, thresholds and at-risk rule) moves column 5, cell (a) from b1 = {i0.b1:.1f} to **b1 = {ic.b1:.1f}** (SE {ic.se_b1:.1f}).

Ranked causes (column 5, cell (a); valid, non-outcome-conditioned removals first; `A7_Diagnosis`):

{md(diag, 1)}

Further evidence: (1) b1 by threshold year falls from {A2y[(A2y.variant.str.contains('D0, threshold year 2019')) & (A2y.column == '(5) + firm FE')].b1.iloc[0]:+.1f} (t in 2019) to {A2y[(A2y.variant.str.contains('D0, threshold year 2024')) & (A2y.column == '(5) + firm FE')].b1.iloc[0]:+.1f} (t in 2024) under D0, because open last spells — the bug's trigger — are concentrated near the cut-off; under D0c the gradient is far flatter (`A2_by_t_year`). (2) Dropping open spells (the v6 "excluding open" check) appears to fix b1 (+{a2('(ii)').b1:.1f}) only because it removes stayers from the Delayed = 1 arm after the bug had already removed them from the Delayed = 0 arm; with the bug fixed, dropping open spells gives b1 = {a2('(xiii)').b1:+.1f}, i.e. it is outcome selection, not a fix. (3) No timing leakage: 0 sample spells exit on or before t; 0 Delayed = 0 spells are "on time" because the spell ended in an exit. (4) No outcome-linked controls in any column. (5) 0% of thresholds fall in the 2010-16 calibration period.

**Does b1 stay strongly negative after the fixes?** In the v6 window, no: D0c gives b1 between {min(g(S,'D0c',c,'col5').b1 for c in 'abcd'):.1f} and {max(g(S,'D0c',c,'col5').b1 for c in 'abcd'):.1f} pp across cells (column 5). In the pre-registered primary design (D2) b1 is negative in every cell — moderately, about {min(r5[c].b1_24m_implied for c in 'abcd'):.0f} to {max(r5[c].b1_24m_implied for c in 'abcd'):.0f} pp implied over 24 months, not −34.

## 3 What was changed and why

| change | why | where |
|---|---|---|
| Corrected stay exit: the stay ends iff its **last** spell has an end date or is followed by a job elsewhere; exit date = latest end date (closed) or next-job start (open). Used for D0c, D1, D2, D3. D0 is left exactly as v6. | the v4 `ARG_MAX` bug (section 2) | `src/v7_common.py` `build_stay_fix`, `data/processed/v7_stay_exit_corrected.parquet` |
| v7 at-risk / exit flags (`in7_`, `exit7_`) rebuilt from the corrected exit date with the same rule (at the firm at t, t + 24 ≤ 2026-05-01) and the same KM thresholds | consistent with the fix; D0 definitions untouched | `data/processed/v7_mid_full.parquet` |
| D1: window on t (2017-2024) rather than spell start, so spells starting 2010-16 enter; open spells dropped; months since the move as a control | prompt design; t-window removes index/outcome overlap and the fast-threshold-only selection of D0 (10,275 → {int(A4d.iloc[3]['at-risk spells']):,} at-risk spells in cell (a)) | `src/v7_stage2_designs.py` |
| D2 (primary): person-month discrete-time hazard, Delayed time-varying (months in grade > P75), internal moves censored, censoring at 2026-05-01, baseline hazard dummies, months 2017-2024 | pre-registered rule: Delayed rests on unobserved/imputed spell ends for {RULE['R1_share_D1_end_unobserved'] + RULE['R1_share_D1_end_imputed']:.0%} of Delayed = 1 spells (R1) and role-tenure clocks differ by {RULE['R2_median_role_tenure_gap_months']:.0f} months (R2) | `src/v7_stage2b_hazard.py` |

## 4 Primary design results, cells (a) to (d)

Primary = {PRIM} (LPM, main window, months 2017-01..2024-12; coefficients in pp of the **monthly** exit hazard; "implied 24m" = constant-hazard translation at the counterfactual hazard). Full six-column tables: `v7_B_regressions.xlsx` sheets `D2_a`…`D2_d`.

{md(PRIMT, 2)}

All designs, column 5 (D0/D0c/D1 in pp of the 24-month exit probability):

{md(CMP, 1)}

Logit (column 5) AMEs of Delayed are smaller than the LPM b1 but have the same sign: {', '.join(f'({c}) {LG[(LG.cell==c)&(LG.col=="col5")].ame_delayed_pp_month.iloc[0]:+.2f}' for c in 'abcd')} pp per month. {d3txt}

Robustness of D2 (`v7_D_robustness.xlsx`): b1 stays negative under P50/P90, UOI-4/UOI-2, one spell per person, person-clustered SEs, the 2017-2022 window and the full window. It shrinks towards zero only when open spells are dropped (outcome-conditioned). b2 is negative in every robustness row except "excluding open spells", where it turns small and positive.

Complementarity (D2, High = UOI-hat above the median of sample firms; spec (iv) firm FE; `v7_E_complementarity.xlsx`):

{md(comp_v5, 3)}

## 5 H1 and H2 plainly

- **H1 (b1 = 0): rejected in the primary design.** b1 is **negative** and significant in all four cells (column 5: {', '.join(f'({c}) {r5[c].b1:+.2f} pp/month, p {p3(r5[c].p_b1)}' for c in 'abcd')}); implied 24-month effects {', '.join(f'{r5[c].b1_24m_implied:+.1f}' for c in 'abcd')} pp. Delayed employees are *less* likely to leave in a given month, not more. In the v6 window with only the bug fixed (D0c) b1 is close to zero in (a)-(c) ({', '.join(f'{g(S,"D0c",c,"col5").b1:+.1f}' for c in 'abc')} pp, p {', '.join(p3(g(S,"D0c",c,"col5").p_b1) for c in 'abc')}) and negative in (d) ({g(S,'D0c','d','col5').b1:+.1f}, p {p3(g(S,'D0c','d','col5').p_b1)}). D1 gives b1 ≈ +23 to +24 pp, which is an artefact of dropping open spells (section 2), not evidence for a positive b1.
- **H2 (b2 > 0): not supported in the primary design.** b2 is **negative** in all cells (column 5: {', '.join(f'({c}) {r5[c].b2:+.2f} pp/month, one-sided p (H1: b2 > 0) {p3(r5[c].p_b2_onesided)}, wild {p3(r5[c].p_b2_wild_onesided)}' for c in 'abcd')}). The 2 × 2 verdict is "substitutes" in every cell and specification. The positive b2 of v6 survives only in the spell-level designs: D0c {', '.join(f'({c}) {g(S,"D0c",c,"col5").b2:+.1f} (p {p3(g(S,"D0c",c,"col5").p_b2_onesided)}, wild {p3(g(S,"D0c",c,"col5").p_b2_wild_onesided)})' for c in 'abcd')}; D1 {', '.join(f'({c}) {g(S,"D1",c,"col5","main").b2:+.1f}' for c in 'abcd')}. The sign of b2 therefore depends on the design; the pre-registered primary answer is b2 < 0.

## 6 What is still not fixed (caveats)

- **Open spells: stayers or stale profiles?** {int(openD1.N):,} Delayed = 1 spells in the D0 sample have no end date and no later job (median {openD1.median_numconnections:.0f} LinkedIn-type connections vs {A1[(A1.delayed == '0') & (A1.cat == 'all')].median_numconnections.iloc[0]:.0f} for Delayed = 0). If some are profiles that were never updated, both "still in grade" and "no exit" are mismeasured, which biases b1 downward in every design. These data cannot separate the two.
- **LPM vs logit for b2 in D2.** The LPM interaction is about −0.18 pp/month, while the logit b2 is only {', '.join(f'{LG[(LG.cell==c)&(LG.col=="col5")].b2.iloc[0]:+.3f}' for c in 'abcd')} in log-odds (column 5). A linear interaction on a hazard that varies strongly with months in grade is sensitive to functional form. The sign agrees; the size does not.
- **D1 as specified drops open spells**, which conditions on the outcome. Its positive b1 is not a valid estimate (section 2).
- **UOI-hat inputs.** The review signals date from 2017-01 to 2026-08, overlapping the outcome windows (reverse causality is possible for b2/b3). The step-1 dependent variable (calibration non-promoted exit rate) was built with the buggy v4 exit; corrected and v5 firm rates correlate at r = {A5c.iloc[-1].pearson_r:.3f}. UOI-hat was **not** rebuilt (fixed step-1 coefficients, as instructed).
- **Earlier outputs that inherit the bug.** All v4-v6 exit-based results, and the v6 exit-type shares, use the buggy exit (only D0 is kept as-is for comparison).
- **Thresholds are long** (median cell P75 ≈ 99 months), so in D2 Delayed months come mainly from fast-threshold cells and long spells.
- **D3** ran on a seeded subsample of cell (a) only. lifelines' firm-clustered robust SEs are much larger than the model-based ones and look unreliable.

## 7 Decisions made and anything skipped

- **Primary-design rule**, fixed in stage 1 before any v7 regression (`logs/primary_design.json`): R1 = {RULE['R1']} ({RULE['R1_share_D1_end_unobserved']:.1%} unobserved + {RULE['R1_share_D1_end_imputed']:.1%} imputed ends among Delayed = 1); R2 = {RULE['R2']} (median role-tenure gap {RULE['R2_median_role_tenure_gap_months']:.0f} months) → **{PRIM}**. The bug was found during stage 1 and fixed in stage 1. Neither rule input depends on exit dates, so the rule is unchanged.
- **Corrected exit (v7) used for D0c/D1/D2/D3**; D0 reproduces v6 exactly.
- **Months-since-move** enters D1 columns 2-6 (not column 1).
- **D2 outcome and time.** The D2 outcome is in pp per month. The baseline hazard uses 10 months-in-grade bands. Spells start 2010-01 to 2024-05 and are left-truncated at 2017-01 in the main window. Exits in a spell's first calendar month count as month 1.
- **D2 implied 24-month effects** use g(h) = 1 − (1 − h)^24 at the counterfactual no-delay hazard of the Delayed person-months, with delta-method SEs.
- **D2 logit**: columns 4 and 5 only, main window, firm-clustered sandwich SE with G/(G−1). No wild bootstrap for the logit.
- **D2 monthly coefficients are shown to 2 decimals** in the Excel tables (1 decimal would round SEs to 0.0); 24-month pp use 1 decimal.
- **Complementarity spec (i)** has no controls and no bands, so b2 equals the raw cross-difference (asserted).
- **Skipped / reduced.** D3 covers cell (a) only, on a seeded 10% person subsample (a full-sample lifelines fit takes ~20+ minutes per model). Robustness and complementarity were run for the primary design only.
- **Checks**: {len(chk)} checks logged, {nfail} failed (`logs/checks_all_v7.csv`).
"""
open(f"{OUT}/results_summary_v7.md", "w").write(summary)
print(summary[:3000])

# ---------------------------------------------------------------- slide numbers
L = []
def add(k, v, d=1):
    L.append(f"{k}: " + (f"{v:.{d}f}" if isinstance(v, (float, np.floating)) else str(v)))
add("primary_design", PRIM)
add("repro_D0_col5_a_b1", rep.iloc[4].b1); add("repro_D0_col5_a_b2", rep.iloc[4].b2); add("repro_D0_col5_a_N", int(rep.iloc[4].N)); add("repro_D0_col5_a_firms", int(rep.iloc[4].firms))
add("bug_multi_spell_open_last_stays", int(bug_ms.stays)); add("bug_exit_share_v4", bug_ms.exit_share_v4, 3); add("bug_exit_share_corrected", bug_ms.exit_share_corrected, 3)
add("bug_false_exit_share_delayed0", bs.loc[0, "share with a false v4 exit in the window"], 3); add("bug_false_exit_share_delayed1", bs.loc[1, "share with a false v4 exit in the window"], 3)
add("bug_spells_wrongly_excluded", int(bugS2["spells excluded from D0 by a false pre-t exit"].sum()))
add("open_current_spells_D0a", int(openD1.N)); add("open_current_mean_exit_pp", openD1.mean_exit_pp)
for k, pre in (("D0c", "(x)"), ("D0_excl_open", "(ii)"), ("D0c_excl_open", "(xiii)"), ("D0_t_le_2021", "(xiv)"), ("D0_plus_months_since_move", "(viii)"), ("D0_plus_prior_mobility", "(ix)")):
    r = a2(pre); add(f"diag_{k}_col5_a_b1", r.b1); add(f"diag_{k}_col5_a_b2", r.b2); add(f"diag_{k}_col5_a_N", int(r.N))
for cl in "abcd":
    for dz, df, w in (("D0", S, None), ("D0c", S, None), ("D1", S, "main"), ("D2", D2, "main")):
        for col in ("col1", "col4", "col5"):
            r = g(df, dz, cl, col, w)
            add(f"{dz}_{col}_{cl}_b1", r.b1, 2 if dz == "D2" else 1); add(f"{dz}_{col}_{cl}_se_b1", r.se_b1, 2 if dz == "D2" else 1)
            add(f"{dz}_{col}_{cl}_p_b1", r.p_b1, 3)
            add(f"{dz}_{col}_{cl}_b2", r.b2, 2 if dz == "D2" else 1); add(f"{dz}_{col}_{cl}_se_b2", r.se_b2, 2 if dz == "D2" else 1)
            add(f"{dz}_{col}_{cl}_p_b2_onesided", r.p_b2_onesided, 3); add(f"{dz}_{col}_{cl}_p_b2_wild", r.p_b2_wild_onesided, 3)
            add(f"{dz}_{col}_{cl}_N", int(r.N)); add(f"{dz}_{col}_{cl}_firms", int(r.firms))
            if dz == "D2":
                add(f"D2_{col}_{cl}_b1_implied24m", r.b1_24m_implied); add(f"D2_{col}_{cl}_b2_implied24m", r.b2_24m_implied)
    lg = LG[(LG.cell == cl) & (LG.col == "col5")].iloc[0]
    add(f"D2logit_col5_{cl}_ame_pp_month", lg.ame_delayed_pp_month, 2); add(f"D2logit_col5_{cl}_b2_logodds", lg.b2, 3)
    v = comp_v5[comp_v5.cell == cl].iloc[0]; add(f"D2_complementarity_iv_{cl}_b2", v.estimate_pp_month, 2); add(f"D2_complementarity_iv_{cl}_verdict", v.verdict)
if len(D3):
    for _, r in D3[D3.status == "ok"].iterrows():
        add(f"D3_cox_{r.col}_a_log_hr_b1", r.b1, 3); add(f"D3_cox_{r.col}_a_hr_b1", float(np.exp(r.b1)), 2); add(f"D3_cox_{r.col}_a_b2", r.b2, 3)
add("checks_total", len(chk)); add("checks_failed", nfail)
open(f"{OUT}/slide_numbers_v7.md", "w").write("# v7 slide numbers (label: value; pp to 1 decimal, D2 monthly pp to 2, p to 3)\n\n" + "\n".join(L) + "\n")
print(f"slide_numbers_v7.md: {len(L)} lines")

# ---------------------------------------------------------------- data_notes
dn = open("outputs/data_notes.md").read()
if "## v7 build" in dn:
    dn = dn[:dn.index("## v7 build")].rstrip() + "\n\n"
files = sorted(glob.glob(f"{OUT}/**/*", recursive=True))
files = [f for f in files if os.path.isfile(f) and "/sheets/" not in f]
notes = f"""## v7 build

Goal: find out why v6 gives b1 ≈ −34 pp and fix the design if it is flawed. Scripts: `src/v7_common.py`, `src/v7_stage1_diagnose.py`, `src/v7_stage2_designs.py`, `src/v7_stage2b_hazard.py`, `src/v7_stage2c_cox.py`, `src/v7_stage3_tables.py`, `src/v7_stage4_report.py` (run in this order; `src/v7_run_all.py`).

- **Reproduction.** Cell (a), P75, H = 24, columns 1-6 via the v5/v6 code: b1 = −33.678, b2 = +4.234, N = 10,275, 115 firms. PASS.
- **Root cause: a v4 stay-exit bug.** In `src/v4_stage1a_base.py`, `ARG_MAX(enddate, ord_in_user)` and `ARG_MAX(next_startdate_global, ord_in_user)` skip NULLs in DuckDB. When a stay's last spell is open, the stay gets an earlier spell's end date and a within-stay "next job". {int(bug_ms.stays):,} stays (internal move + open last spell) are coded as exits ({bug_ms.exit_share_v4:.0%}; corrected {bug_ms.exit_share_corrected:.1%}). This hits Delayed = 0 almost exclusively. Fixing it alone (D0c) moves column-5 b1 in cell (a) from −33.7 to {ic.b1:.1f}. v3-v6 files were not modified; the corrected table is `data/processed/v7_stay_exit_corrected.parquet`.
- **Corrected exit rule.** The stay ends iff its last spell (max `ord_in_user`) has an end date or a later job elsewhere. Exit date = the latest end date in the stay (last spell closed) or the next job's start (last spell open). v7 at-risk/exit flags use the unchanged v4 rule and KM thresholds on the corrected date (`in7_*`, `exit7_*` in `data/processed/v7_mid_full.parquet`).
- **Pre-registered primary-design rule** (stage 1, before any D1/D2/D3 regression; `outputs/v7/logs/primary_design.json`). Primary = D2 if (R1) more than 5% of Delayed = 1 spells have status resting on an unobserved (cut-off) or imputed spell end, or (R2) any exit window does not start at t, or the median months in the current role at t differ by more than 12 between groups; otherwise D1. Values: R1 = {RULE['R1_share_D1_end_unobserved'] + RULE['R1_share_D1_end_imputed']:.1%}, R2 gap = {RULE['R2_median_role_tenure_gap_months']:.0f} months, giving **{PRIM}**. The rule inputs do not use exit dates, so the stage-1 re-run after the bug fix left them unchanged.
- **D1.** At risk at t (corrected exit), t in 2017-2024 (main) or all t (full). Open spells (v6 flag) dropped, as specified. Months since the move at t enters columns 2-6. Dropping open spells is outcome-conditioned: with the bug fixed, it alone turns b1 to +{a2('(xiii)').b1:.0f}.
- **D2.** Person-month hazard. Mid-career spells start 2010-01..2024-05 at the 127 firms. Event = the stay ends with this spell (corrected). An internal move or the 2026-05-01 cut-off censors. Delayed_m = 1{{m > tq}}. Baseline hazard uses band dummies 1-6, 7-12, 13-24, 25-36, 37-48, 49-60, 61-72, 73-96, 97-120, 121+. Main window = calendar months 2017-01..2024-12 (left-truncated); full window = 2010-01..2026-04. Estimation is exact from grouped (spell × band × Delayed) cells with per-firm cross-products. It was validated against `v5_reg.ols`/`wild_bootstrap` on the D0 sample: identical b, SE and wild p. Logit (columns 4-5) uses Newton-Raphson on grouped binomial rows, firm-clustered sandwich, and an AME of Delayed. The implied 24-month effects use g(h) = 1 − (1 − h)^24 at the counterfactual hazard.
- **D3 (optional).** lifelines Cox with start-stop data and time-varying Delayed, cell (a) only, seeded 10% person subsample (runtime). Model-based and firm-clustered robust SEs are both reported.
- **Formatting.** Excel tables are via openpyxl: bold header, frozen panes, set widths. pp is shown to 1 decimal, p to 3 decimals, D2 monthly coefficients to 2.
- **Checks.** {len(chk)} logged, {nfail} failed (`outputs/v7/logs/checks_all_v7.csv`). The one prompt claim that does not hold exactly: "open spells have Exit = 0 by construction". It holds for {100 - openD1.mean_exit_pp:.1f}%; the rest are v4-bug exits via the stay.
- **Files:** {', '.join('`' + f + '`' for f in files)}.
"""
open("outputs/data_notes.md", "w").write(dn + notes)
print("appended ## v7 build to outputs/data_notes.md")
print(f"checks: {len(chk)} total, {nfail} failed")
