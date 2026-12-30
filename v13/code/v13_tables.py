"""LaTeX tables and number macros for the v13 report (all numbers from v13/outputs/v13_results.pkl). Run after v13_analysis.py."""
import numpy as np, pandas as pd
GEN = "v13/report/generated"; S = pd.read_pickle("v13/outputs/v13_results.pkl"); M = {}
def f(x, k=1): return "--" if pd.isna(x) else (f"{x:.{k}f}" if round(x, k) != 0 else f"{0:.{k}f}").replace("-", "$-$")
def n0(x): return f"{x:,.0f}".replace(",", "{,}")
def pv(p): return "$<$0.001" if p < 0.001 else f"{p:.3f}"
def pw(p): return "$<$.01" if p < .01 else f"{p:.2f}"
SRC = r"\emph{Source:} authors' calculations, \texttt{v13/outputs/tables/v13\_results.xlsx}."
def table(name, caption, label, spec, head, rows, note, size="footnotesize", sep="4pt"):
    open(f"{GEN}/{name}.tex", "w").write("\n".join([rf"\begin{{table}}[htbp]\centering\{size}\setlength{{\tabcolsep}}{{{sep}}}", rf"\caption{{{caption}}}\label{{{label}}}", rf"\begin{{tabular}}{{{spec}}}\toprule"]
        + head + rows + [r"\bottomrule\end{tabular}", rf"\par\smallskip\parbox{{\linewidth}}{{\footnotesize {note} {SRC}}}", r"\end{table}"]))
v = S["variants"]; g = lambda c, nm: v[(v.cell == c) & (v.variant == nm)].iloc[0]
MAIN = "MAIN: + year-of-t effects"
order = [(MAIN, r"\textbf{Main: delayed vs promoted by $t$}"), ("comparison: all on-time", "Comparison: all on-time spells"), ("comparison: moved sideways", "Comparison: moved sideways"), ("comparison: moved down", "Comparison: moved down"),
         ("without TCS", "Without TCS"), ("without Infosys", "Without Infosys"), ("without TCS and Infosys", "Without TCS and Infosys"), ("firms weighted equally (>= 20 spells)", r"Firms weighted equally ($\ge$20 spells)"),
         ("experience at t <= 15 years", r"Experience at $t$ at most 15 years"), ("ratings-only index UOI-2", "Ratings-only index UOI-2"), ("UOI-hat recalibrated without sample persons", "UOI-hat recalibrated without sample members"),
         ("leak-free index (2017-18 reviews), t >= 2019", r"Index from 2017--18 reviews only, $t\ge$ 2019"), ("plus spells started 2000-09", "Adding spells started 2000--09"), ("current sample (start >= 2017)", r"Only spells started $\ge$ 2017")]
rows = []
for q, ttl in (("b2", r"$\beta_2$ (Delayed $\times$ UOI), pp per SD"), ("b1", r"$\beta_1$ (Delayed), pp")):
    rows.append(rf"\multicolumn{{5}}{{l}}{{\emph{{{ttl}}}}} \\")
    for nm, lab in order:
        rows.append(lab + " & " + " & ".join(f"{f(g(c, nm)[q], 2 if q == 'b2' else 1)} ({f(g(c, nm)['se_' + q], 2 if q == 'b2' else 1)}) [{pw(g(c, nm)['wild_' + q])}]" for c in "abcd") + r" \\")
    if q == "b2": rows.append(r"\midrule")
rows += [r"\midrule Main: N $\cdot$ firms & " + " & ".join(f"{n0(g(c, MAIN).N)} $\\cdot$ {int(g(c, MAIN).firms)}" for c in "abcd") + r" \\"]
table("tab_v13_variants", r"Rebuilt sample: $\beta_2$ and $\beta_1$ in the main version and in every variant", "tab:v13variants", "p{5.7cm}cccc", [r" & (a) & (b) & (c) & (d) \\\midrule"], rows,
      r"Exit within 24 months of $t$ (pp); firm fixed effects, individual and job controls, year-of-$t$ effects. Coefficient (firm-clustered SE) [two-sided wild-bootstrap $p$, 9{,}999 draws]. All variants change one thing relative to the main version. ``Promoted by $t$'' uses the highest level reached at the firm by $t$.", "scriptsize", "3.5pt")
# three groups
L, K = S["three_levels"], S["three_contrasts"]; rows = []
for nm in ("all firms", "without TCS and Infosys"):
    rows.append(rf"\multicolumn{{5}}{{l}}{{\emph{{{nm.capitalize().replace('tcs', 'TCS').replace('infosys', 'Infosys')}}}}} \\")
    for gr, lab in (("A", r"A: started $\ge$ 2017 (all P75 $\le$ 88)"), ("B", r"B: started 2010--16, P75 $\le$ 88"), ("C", r"C: started 2010--16, P75 $>$ 88")):
        x = L[(L.firms == nm) & (L.group == gr) & (L.coef == "b2")].set_index("cell"); rows.append(lab + " & " + " & ".join(f"{f(x.est[c], 2)} ({f(x.se[c], 2)})" for c in "abcd") + r" \\")
    for ct, lab in (("B-A (cohort)", r"B $-$ A: start cohort"), ("C-B (ladder length)", r"C $-$ B: ladder length")):
        x = K[(K.firms == nm) & (K.contrast == ct) & (K.coef == "b2")].set_index("cell"); rows.append(lab + " & " + " & ".join(f"{f(x.est[c], 2)} ({f(x.se[c], 2)}) [{pw(x.wild[c])}]" for c in "abcd") + r" \\")
    if nm == "all firms": rows.append(r"\midrule")
table("tab_v13_three", r"Start cohort or ladder length? $\beta_2$ in three groups of the rebuilt sample", "tab:v13three", "p{5.4cm}cccc", [r" & (a) & (b) & (c) & (d) \\\midrule"], rows,
      r"One regression per definition: Delayed and Delayed $\times$ UOI interacted with the group; group and group $\times$ UOI terms, controls, firm and year-of-$t$ effects; delayed vs promoted by $t$. Clustered SE in parentheses, two-sided wild-bootstrap $p$ in brackets.", "scriptsize")
# presentation
p = S["presentation"]; rows = []
for nm in ("presentation", "without TCS", "without Infosys", "without TCS and Infosys"):
    x = p[p.variant == nm].set_index("cell"); rows.append(("As in Section~\\ref{sec:results}" if nm == "presentation" else nm[0].upper() + nm[1:]) + " & " + " & ".join(f"{f(x.b2[c], 2)} ({f(x.se_b2[c], 2)}) [{pw(x.wild_b2[c])}]" for c in "abcd") + r" \\")
table("tab_v13_present", r"The original $\beta_2$ (start-based sample, column 5) without the two largest firms", "tab:v13present", "p{4.6cm}cccc", [r" & (a) & (b) & (c) & (d) \\\midrule"], rows,
      r"Same specification and sample as Table~\ref{tab:abcd}, column (5). Clustered SE; two-sided wild-bootstrap $p$ in brackets.")
# groups
G = S["groups"]; tot = G.spells.sum(); nm = {"delayed": r"Delayed (still in grade at $t$)", "promoted": r"Promoted by $t$", "sideways": r"Moved sideways only", "down": "Moved down", "ended": "Spell ended, no later spell at the firm"}
table("tab_v13_groups", r"What had happened by $t$ (rebuilt sample, definition (a))", "tab:v13groups", "p{6.6cm}rrr", [r"Group & Spells & Share (\%) & Exit within 24 months (pp) \\\midrule"],
      [f"{nm[k]} & {n0(G.spells[k])} & {f(100 * G.spells[k] / tot)} & {f(G.exit[k])}" + r" \\" for k in nm], r"Classified by the highest seniority level reached in any later spell at the firm by $t$. The last group consists of people whose spell ended while another, overlapping spell at the firm continued; it is left out of every comparison except ``all on-time''.")
# before t
B, Q = S["before_t"], S["before_t_reg"]; rows = []
for ev, lab in (("left the firm", "Left the firm"), ("promoted", "Promoted"), ("other move", "Moved sideways or down"), ("still in grade", r"Still in grade at $t$ (Delayed)")):
    q = Q[Q["first event by t"] == ev].set_index("firms"); rows.append(lab + " & " + " & ".join(f(B.loc[t, ev]) for t in ("low", "mid", "high")) + " & " + " & ".join(f"{f(q['coef on UOI (pp per SD)'][k])} ({f(q.se[k])}) [{pw(q.wild[k])}]" for k in ("all firms", "without TCS and Infosys")) + r" \\")
rows.append(r"\midrule Spells & " + " & ".join(n0(B.loc[t, "spells"]) for t in ("low", "mid", "high")) + " & " + " & ".join(n0(Q[Q.firms == k].N.iloc[0]) for k in ("all firms", "without TCS and Infosys")) + r" \\")
table("tab_v13_before", r"What happens first, before $t$, by the firm's UOI (definition (a))", "tab:v13before", "p{4.3cm}rrrcc", [r" & \multicolumn{3}{c}{Share of spells (\%), UOI tercile} & \multicolumn{2}{c}{Coefficient on UOI (pp per SD)} \\\cmidrule(lr){2-4}\cmidrule(lr){5-6}", r"First event & Low & Middle & High & All firms & Without TCS, Infosys \\\midrule"], rows,
      r"Mid-career spells with $t$ between 2017-01 and 2026-05, so every spell is observed up to $t$ and the four outcomes are exhaustive (competing risks at $t$). Regressions: linear probability with individual, job and firm controls, industry and year-of-$t$ effects. Clustered SE; two-sided wild-bootstrap $p$ in brackets.")
# six columns
X = S["six"]; COLS = [f"col{i}" for i in range(1, 7)]
for comp, nm, lab in (("promoted", "tab_v13_six_promoted", "tab:v13sixp"), ("all on-time", "tab_v13_six_all", "tab:v13sixa")):
    rows = []
    for c in "abcd":
        x = X[(X.cell == c) & (X.comparison == comp)].set_index("col"); rows.append(rf"\multicolumn{{7}}{{l}}{{\textbf{{({c})}} N = {n0(x.N.iloc[0])}, {int(x.firms.iloc[0])} firms}} \\")
        for q, l_, k in (("b1", r"Delayed ($\beta_1$)", 1), ("b2", r"Delayed $\times$ UOI ($\beta_2$)", 2), ("b3", r"UOI ($\beta_3$)", 1)):
            rows.append(l_ + " & " + " & ".join("abs." if pd.isna(x[q][m]) else f"{f(x[q][m], k)} ({f(x['se_' + q][m], k)})" for m in COLS) + r" \\"); rows.append(r"\quad wild $p$ & " + " & ".join("" if pd.isna(x[q][m]) else pv(x["wild_" + q][m]) for m in COLS) + r" \\")
    table(nm, "Rebuilt sample, six columns: delayed vs " + (r"promoted by $t$" if comp == "promoted" else "all on-time spells"), lab, "p{3.3cm}cccccc", [r" & (1) & (2) & (3) & (4) & (5) & (6) UOI-2 \\\midrule"], rows,
          r"Columns as in Table~\ref{tab:spell_a}, plus year-of-$t$ effects in columns (2)--(6). Clustered SE; two-sided wild-bootstrap $p$ for every coefficient.", "scriptsize", "3pt")
# macros
for c in "abcd":
    C = c.upper(); r = g(c, MAIN)
    M[f"mTwo{C}"] = f(r.b2, 2); M[f"mTwoW{C}"] = f"{r.wild_b2:.2f}"; M[f"mOne{C}"] = f(r.b1); M[f"mOneW{C}"] = pv(r.wild_b1); M[f"xTwo{C}"] = f(g(c, "without TCS and Infosys").b2, 2); M[f"eOne{C}"] = f(g(c, "experience at t <= 15 years").b1); M[f"eOneW{C}"] = f"{g(c, 'experience at t <= 15 years').wild_b1:.2f}"
    M[f"mAt{C}"] = f(r.b1_at_mean_uoi)
    q = p[p.cell == c].set_index("variant"); M[f"prTwo{C}"] = f(q.b2["presentation"], 1); M[f"prX{C}"] = f(q.b2["without TCS and Infosys"], 1); M[f"prW{C}"] = f"{q.wild_b2['presentation']:.2f}"
    l_ = S["logit"].query("cell==@c and model=='logit'").iloc[0]; M[f"lgTwo{C}"] = f(l_.b2, 3); M[f"lgP{C}"] = f"{l_.p_b2:.2f}"
m = v[v.variant == MAIN]; M["mTwoWMin"] = f"{m.wild_b2.min():.2f}"; M["mTwoWMax"] = f"{m.wild_b2.max():.2f}"; M["mOneMin"] = f(m.b1.min()); M["mOneMax"] = f(m.b1.max()); M["mOneAbsMin"] = f"{-m.b1.max():.1f}"; M["mOneAbsMax"] = f"{-m.b1.min():.1f}"; M["mTwoMin"] = f(m.b2.min(), 2); M["mTwoMax"] = f(m.b2.max(), 2)
k = K[(K.coef == "b2") & (K.firms == "all firms")]; a = k[k.contrast.str.startswith("B-A")]; b = k[k.contrast.str.startswith("C-B")]
M["baMin"], M["baMax"], M["cbMin"], M["cbMax"] = f(a.est.min(), 1), f(a.est.max(), 1), f(b.est.min(), 1), f(b.est.max(), 1); M["baWMin"], M["baWMax"] = f"{a.wild.min():.2f}", f"{a.wild.max():.2f}"; M["cbWMin"], M["cbWMax"] = f"{b.wild.min():.2f}", f"{b.wild.max():.2f}"
d, i, gs, rc, ex = S["desc"], S["index"], S["gap_stats"], S["recode"].set_index("cell"), S["ext"].set_index("cell")
M.update(shTCS=f"{100 * d['share_TCS']:.0f}", shTwo=f"{100 * d['share_TCS_INFY']:.0f}", effFirms=f"{d['eff_firms']:.0f}", leftBefore=n0(d["left_before_t"]), nBench=n0(d["n_bench"]), leftPct=f"{100 * d['left_before_t'] / d['n_bench']:.0f}", usedPct=f"{100 * d['used_share']:.1f}",
         expT=f"{d['exp_t_mean']:.0f}", expOver=f"{100 * d['exp_t_over15']:.0f}", mlCur=f"{d['mismatch_level']['current']:.0f}", mlReb=f"{d['mismatch_level']['rebuilt']:.0f}", msCur=f"{d['mismatch_sector']['current']:.1f}", msReb=f"{d['mismatch_sector']['rebuilt']:.1f}",
         tAfter=n0(d["t_after_end"]), winOnly=n0(d["window_only"]), rPUl=f(d["ci_p75_uoi"][0], 2), rPUh=f(d["ci_p75_uoi"][1], 2), psuU=f(d["psu_mean"], 2), nonpsuU=f(d["nonpsu_mean"], 2),
         rTarget=f"{i['r_target_orig_w']:.2f}", rTargetU=f"{i['r_target_orig']:.2f}", rEarly=f"{i['r_early_w']:.2f}", rLate=f"{i['r_late_w']:.2f}", rLateU=f"{i['r_late']:.2f}", rPersW=f"{i['r_persist_w']:.2f}", rPersU=f"{i['r_persist']:.2f}", rTwoLate=f"{i['r2_late_w']:.2f}", ovl=f"{100 * i['share_overlap']:.0f}", rRecal=f"{i['r_recal']:.3f}",
         gapR=f(gs["r_hat"], 2), gapL=f(gs["ci_hat"][0], 2), gapH=f(gs["ci_hat"][1], 2), gapRt=f(gs["r_two"], 2), gapN=str(gs["n"]), gapNoise=f"{100 * gs['noise_share']:.0f}",
         recN=n0(rc.loc["a", "changed group"]), recPct=f"{100 * rc.loc['a', 'share changed']:.0f}", promPct=f"{100 * rc.loc['a', 'promoted (highest level by t)'] / rc.loc['a', 'on-time spells']:.0f}", extN=n0(ex.loc["a", "added spells"]), extMax=f"{ex.loc['a', 'max P75']:.0f}",
         befAll=f(Q.iloc[0]["coef on UOI (pp per SD)"]), befX=f(Q.iloc[4]["coef on UOI (pp per SD)"]), befXW=f"{Q.iloc[4].wild:.2f}", befLow=f(B.loc["low", "left the firm"], 0), befHigh=f(B.loc["high", "left the firm"], 0))
c_ = pd.read_pickle("outputs/v7/data/results_d2_comp_cells.pkl").set_index(["cell", "High_UOI", "Delayed"])["monthly exit hazard (pp)"]; r_ = {h: [100 * c_[(c, h, 1)] / c_[(c, h, 0)] for c in "abcd"] for h in (0, 1)}
M["hzRatLow"] = ", ".join(f"{x:.0f}" for x in r_[0]); M["hzRatHigh"] = ", ".join(f"{x:.0f}" for x in r_[1])
hl = pd.read_pickle("outputs/v7/data/results_d2_logit.pkl").query("col=='col5'"); M["hzLgMin"], M["hzLgMax"] = f(hl.b2.min(), 3), f(hl.b2.max(), 3); M["hzLgPMax"] = f"{hl.p_b2_two.max():.2f}"
with open(f"{GEN}/numbers_v13.tex", "w") as fh:
    for k, x in M.items(): assert k.isalpha(), k; fh.write(f"\\newcommand{{\\{k}}}{{{x}}}\n")
print(len(M), "macros"); print({k: M[k] for k in M if k.startswith(("hz", "lg", "mAt", "ba", "cb", "r", "gap"))})
