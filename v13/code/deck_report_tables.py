"""Tables and number macros for report_deck/ (the report that follows the endsem presentation).
Numbers are the presentation's corrected-exit results: spell design D0c and person-month hazard D2 (main window
2017-2024) from outputs/v7 (UOI-hat index; v7 is where the presentation's Tables 6-9 and A2-A4 come from).
The seniority table is recomputed on the corrected 14,715-spell sample (the presentation's version summed to 10,275,
the pre-fix sample). Read-only on all earlier outputs; writes only to report_deck/generated/."""
import os, sys
sys.path.insert(0, "src")
import numpy as np, pandas as pd

GEN = "v13/report/generated"; os.makedirs(GEN, exist_ok=True)
V7 = "outputs/v7/data"
SP = pd.read_pickle(f"{V7}/results_spell_designs.pkl"); SP = SP[SP.design == "D0c"]
HZ = pd.read_pickle(f"{V7}/results_d2_lpm.pkl"); HZ = HZ[HZ.window.str.startswith("main")]
ROB = pd.read_pickle(f"{V7}/results_d2_robustness.pkl")
COMP = pd.read_pickle(f"{V7}/results_d2_complementarity.pkl")
CC = pd.read_pickle(f"{V7}/results_d2_comp_cells.pkl")
COLS = ["col1", "col2", "col3", "col4", "col5", "col6"]
DESC = {"a": "firm $\\times$ level $\\times$ family", "b": "firm $\\times$ level", "c": "firm $\\times$ family", "d": "family $\\times$ level"}
SRC = "authors' calculations (corrected exit coding; UOI-hat)."
M = {}

def f1(x): return "--" if pd.isna(x) else (f"{x:.1f}" if round(x, 1) != 0 else "0.0").replace("-", "$-$")
def f2(x): return "--" if pd.isna(x) else (f"{x:.2f}" if round(x, 2) != 0 else "0.00").replace("-", "$-$")
def n0(x): return f"{x:,.0f}".replace(",", "{,}")
def pv(p): return "--" if pd.isna(p) else ("$<$0.001" if p < 0.001 else f"{p:.3f}")
def st(p): return "" if pd.isna(p) else ("$^{***}$" if p < .01 else "$^{**}$" if p < .05 else "$^{*}$" if p < .10 else "")
def get(T, cell, col): return T[(T.cell == cell) & (T.col == col)].iloc[0]


def regrows(T, cell, dec, hazard):
    rows = {c: get(T, cell, c) for c in COLS}
    L = [r"Delayed ($\beta_1$) & " + " & ".join(dec(rows[c].b1) + st(rows[c].p_b1) for c in COLS) + r" \\",
         r" & " + " & ".join(f"({dec(rows[c].se_b1)})" for c in COLS) + r" \\",
         r"Delayed $\times$ UOI ($\beta_2$) & " + " & ".join(dec(rows[c].b2) + st(rows[c].p_b2_wild_onesided) for c in COLS) + r" \\",
         r" & " + " & ".join(f"({dec(rows[c].se_b2)})" for c in COLS) + r" \\",
         r"UOI ($\beta_3$) & " + " & ".join(("abs." if pd.isna(rows[c].b3) else dec(rows[c].b3) + st(rows[c].p_b3)) for c in COLS) + r" \\",
         r" & " + " & ".join(("" if pd.isna(rows[c].b3) else f"({dec(rows[c].se_b3)})") for c in COLS) + r" \\"]
    if hazard:
        L += [r"Implied 24-month $\beta_1$ (pp) & " + " & ".join(f1(rows[c].b1_24m_implied) for c in COLS) + r" \\",
              r"Implied 24-month $\beta_2$ (pp) & " + " & ".join(f1(rows[c].b2_24m_implied) for c in COLS) + r" \\"]
    L += [r"$p$, $H_0{:}\ \beta_1=0$ (clustered) & " + " & ".join(pv(rows[c].p_b1) for c in COLS) + r" \\",
          r"$p$, $H_0{:}\ \beta_2\le 0$ (clustered, one-sided) & " + " & ".join(pv(rows[c].p_b2_onesided) for c in COLS) + r" \\",
          r"$p$, $H_0{:}\ \beta_2\le 0$ (wild bootstrap) & " + " & ".join(pv(rows[c].p_b2_wild_onesided) for c in COLS) + r" \\",
          ("Person-months" if hazard else "N (spells)") + " & " + " & ".join(n0(rows[c].N) for c in COLS) + r" \\",
          r"Firms (clusters) & " + " & ".join(str(int(rows[c].firms)) for c in COLS) + r" \\",
          r"$R^2$ & " + " & ".join(f"{rows[c].r2:.{4 if hazard else 3}f}" for c in COLS) + r" \\"]
    return L


CTL = [("UOI version", ["UOI-hat"] * 5 + ["UOI-2"]),
       ("Individual \\& job controls", ["--", "$\\bullet$", "$\\bullet$", "$\\bullet$", "$\\bullet$", "$\\bullet$"]),
       ("Firm controls", ["--", "--", "$\\bullet$", "$\\bullet$", "abs.", "$\\bullet$"]),
       ("Industry effects $\\delta_k$", ["--", "--", "--", "$\\bullet$", "abs.", "$\\bullet$"]),
       ("Firm effects $\\lambda_j$", ["--", "--", "--", "--", "$\\bullet$", "--"])]
HEAD = [r"\begin{tabular}{p{4.7cm}*{6}{>{\centering\arraybackslash}p{1.55cm}}}\toprule",
        r" & (1) & (2) & (3) & (4) & (5) & (6) \\",
        r" & Baseline & + indiv.\ \& job & + firm controls & + industry $\delta_k$ & firm FE $\lambda_j$ & UOI-2 \\\midrule"]
NOTE = (r"Standard errors clustered by firm $j$ in parentheses. $^{*}p<0.10$, $^{**}p<0.05$, $^{***}p<0.01$; stars on $\beta_1$ and "
        r"$\beta_3$ use the two-sided clustered $p$, stars on $\beta_2$ the one-sided wild-bootstrap $p$ ($H_1{:}\ \beta_2>0$). abs.\ = absorbed "
        r"by firm effects. Wild bootstrap: wild-cluster restricted, 9,999 Rademacher draws. Column (6) replaces UOI-hat with the "
        r"ratings-only UOI-2.")


def regtab(T, cell, label, caption, unit, hazard):
    dec = f2 if hazard else f1
    L = [r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3.5pt}", rf"\caption{{{caption}}}\label{{{label}}}"] + HEAD
    L += regrows(T, cell, dec, hazard) + [r"\midrule"]
    ctl = CTL + ([("Months-in-grade bands", ["$\\bullet$"] * 6)] if hazard else [])
    L += [f"{a} & " + " & ".join(b) + r" \\" for a, b in ctl]
    L += [r"\bottomrule\end{tabular}", rf"\par\smallskip\parbox{{\linewidth}}{{\footnotesize {unit} {NOTE} \emph{{Source:}} {SRC}}}", r"\end{table}"]
    return "\n".join(L)


def regpanel(T, cells, label, caption, unit, hazard):
    dec = f2 if hazard else f1
    L = [r"\begin{table}[htbp]\centering\scriptsize\setlength{\tabcolsep}{3.5pt}\renewcommand{\arraystretch}{1.0}", rf"\caption{{{caption}}}\label{{{label}}}"] + HEAD
    for c in cells:
        L.append(r"\multicolumn{7}{l}{\textbf{Panel (" + c + ") " + DESC[c] + r"}} \\")
        L += regrows(T, c, dec, hazard) + [r"\midrule"]
    ctl = CTL + ([("Months-in-grade bands", ["$\\bullet$"] * 6)] if hazard else [])
    L += [r"\multicolumn{7}{l}{\emph{All panels}} \\"] + [f"{a} & " + " & ".join(b) + r" \\" for a, b in ctl]
    L += [r"\bottomrule\end{tabular}", rf"\par\smallskip\parbox{{\linewidth}}{{\footnotesize {unit} {NOTE} \emph{{Source:}} {SRC}}}", r"\end{table}"]
    return "\n".join(L)


U_SP = "Linear probability model; outcome = 100 $\\times$ exit within 24 months of $t$ (pp); P75 cut-off."
U_HZ = ("Linear probability model on person-months 2017-01 to 2024-12; outcome = 100 $\\times$ exit in the month (pp per month); "
        "Delayed switches on in the month the spell passes its peer-group P75. Implied 24-month effects use $1-(1-h)^{24}$.")
open(f"{GEN}/tab_spell_a.tex", "w").write(regtab(SP, "a", "tab:spell_a",
    "Exit within 24 months (pp) on Delayed, UOI and their interaction, definition (a)", U_SP, False))
open(f"{GEN}/tab_hazard_a.tex", "w").write(regtab(HZ, "a", "tab:hazard_a",
    "Person-month hazard model, definition (a): monthly exit (pp) on Delayed, UOI and their interaction", U_HZ, True))
open(f"{GEN}/tab_spell_bcd.tex", "w").write(regpanel(SP, "bcd", "tab:spell_bcd",
    "Exit within 24 months (pp), definitions (b)--(d): full specification", U_SP, False))

# four definitions (presentation Table 7 layout)
L = [r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{4pt}", r"\caption{All four definitions of Delayed (exit within 24 months, pp; P75)}\label{tab:abcd}",
     r"\begin{tabular}{p{3.2cm}p{3.4cm}*{3}{>{\centering\arraybackslash}p{2.2cm}}}\toprule", r"Definition & & (1) Base & (4) + $\delta_k$ & (5) + $\lambda_j$ \\\midrule"]
for c in "abcd":
    r = {k: get(SP, c, k) for k in ("col1", "col4", "col5")}
    L.append(f"({c}) {DESC[c]} & Delayed ($\\beta_1$) & " + " & ".join(f1(r[k].b1) + st(r[k].p_b1) for k in r) + r" \\")
    L.append(r" & Delayed $\times$ UOI ($\beta_2$) & " + " & ".join(f"{f1(r[k].b2)}{st(r[k].p_b2_wild_onesided)} ({f1(r[k].se_b2)})" for k in r) + r" \\")
    L.append(r" & UOI ($\beta_3$) & " + " & ".join(("abs." if pd.isna(r[k].b3) else f"{f1(r[k].b3)}{st(r[k].p_b3)} ({f1(r[k].se_b3)})") for k in r) + r" \\")
    L.append(r" & $p(\beta_2\le0)$: clust.\ $\cdot$ wild & " + " & ".join(f"{pv(r[k].p_b2_onesided)} $\\cdot$ {pv(r[k].p_b2_wild_onesided)}" for k in r) + r" \\")
    L.append(r" & N $\cdot$ firms & " + " & ".join(f"{n0(r[k].N)} $\\cdot$ {int(r[k].firms)}" for k in r) + r" \\" + ("\\midrule" if c != "d" else "\\bottomrule"))
L += [r"\end{tabular}", r"\par\smallskip\parbox{\linewidth}{\footnotesize Cells: $\beta$ (SE). Stars on $\beta_2$ use the one-sided wild-bootstrap $p$; $p$ columns give the one-sided clustered and wild-bootstrap $p$ for $H_0{:}\ \beta_2\le0$. Full six-column tables for (b)--(d) in Appendix Table~\ref{tab:spell_bcd}. \emph{Source:} " + SRC + "}", r"\end{table}"]
open(f"{GEN}/tab_abcd.tex", "w").write("\n".join(L))

# design comparison + complements (presentation Tables 8-9)
cv = COMP[(COMP.spec == "(iv) + firm FE") & COMP.quantity.str.startswith("b2")].set_index("cell")
L = [r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{4pt}", r"\caption{$\beta_2$ under the two designs and the $2\times2$ complements test, firm fixed effects (column 5)}\label{tab:comp}",
     r"\begin{tabular}{p{5.6cm}*{4}{>{\centering\arraybackslash}p{2.3cm}}}\toprule", r" & (a) & (b) & (c) & (d) \\\midrule"]
sp5 = {c: get(SP, c, "col5") for c in "abcd"}; hz5 = {c: get(HZ, c, "col5") for c in "abcd"}
def verdict(b, p): return "complements" if (b > 0 and p < 0.05) else ("substitutes" if (b < 0 and 1 - p < 0.05) else "additive")
L += [r"Spell design $\beta_1$ (pp, 24 months) & " + " & ".join(f1(sp5[c].b1) for c in "abcd") + r" \\",
      r"Spell design $\beta_2$ (pp per SD) & " + " & ".join(f"{'+' if sp5[c].b2 > 0 else ''}{f1(sp5[c].b2)}" for c in "abcd") + r" \\",
      r"\quad one-sided $p$ [wild] & " + " & ".join(f"{pv(sp5[c].p_b2_onesided)} [{pv(sp5[c].p_b2_wild_onesided)}]" for c in "abcd") + r" \\",
      r"Hazard $\beta_1$, implied 24 months (pp) & " + " & ".join(f1(hz5[c].b1_24m_implied) for c in "abcd") + r" \\",
      r"Hazard $\beta_2$ (pp per month) & " + " & ".join(f2(hz5[c].b2) for c in "abcd") + r" \\",
      r"\quad implied 24 months (pp) & " + " & ".join(f1(hz5[c].b2_24m_implied) for c in "abcd") + r" \\",
      r"Hazard $2\times2$ cross-difference (pp per month) & " + " & ".join(f"{f2(cv.loc[c, 'estimate_pp_month'])} ({f2(cv.loc[c, 'se'])})" for c in "abcd") + r" \\\midrule",
      r"Verdict, spell design & " + " & ".join(verdict(sp5[c].b2, sp5[c].p_b2_wild_onesided) for c in "abcd") + r" \\",
      r"Verdict, hazard model & " + " & ".join(verdict(cv.loc[c, "estimate_pp_month"], cv.loc[c, "p_wild_one_sided_pos"]) for c in "abcd") + r" \\\bottomrule\end{tabular}",
      r"\par\smallskip\parbox{\linewidth}{\footnotesize Spell design: Table~\ref{tab:spell_a} and Appendix Table~\ref{tab:spell_bcd}, column (5). Hazard model: Table~\ref{tab:hazard_a}, column (5); "
      r"829{,}382 spells, about 25.3 million person-months, 127 firms. Cross-difference $Y(1,1)-Y(0,1)-Y(1,0)+Y(0,0)$ with High = UOI-hat above the sample-median firm, firm effects. "
      r"Verdict: complements if $\beta_2>0$ with one-sided wild-bootstrap $p<0.05$; substitutes if $\beta_2<0$ with $p<0.05$ for the opposite test; otherwise additive. \emph{Source:} " + SRC + "}", r"\end{table}"]
open(f"{GEN}/tab_comp.tex", "w").write("\n".join(L))

# hazard robustness (column 5)
order = ["main (reference)", "P50 threshold", "P90 threshold", "UOI-4", "UOI-2", "one spell per person (earliest)", "SE clustered by person",
         "window 2017-01..2022-12 (exit months >= 40 months before the cut-off)", "full window 2010-01..2026-04", "excluding open spells (outcome-conditioned)"]
lab = {"window 2017-01..2022-12 (exit months >= 40 months before the cut-off)": "window 2017--2022 (exits $\\ge$ 40 months before data end)",
       "full window 2010-01..2026-04": "full window 2010--2026", "excluding open spells (outcome-conditioned)": "excluding open spells (outcome-conditioned)"}
r5 = ROB[ROB.column.str.startswith("(5)")]
L = [r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{4pt}", r"\caption{Robustness of the hazard model, column (5): implied 24-month $\beta_1$ and $\beta_2$ (pp)}\label{tab:robust}",
     r"\begin{tabular}{p{5.8cm}*{4}{>{\centering\arraybackslash}p{2.2cm}}}\toprule", r"Variation & (a) & (b) & (c) & (d) \\\midrule",
     r"\multicolumn{5}{l}{\emph{$\beta_2$ (Delayed $\times$ UOI), implied 24 months}} \\"]
for v in order:
    g = r5[r5.variant == v].set_index("cell")
    L.append(lab.get(v, v) + " & " + " & ".join(f1(g.loc[c, "b2_24m_implied"]) for c in "abcd") + r" \\")
L.append(r"\midrule\multicolumn{5}{l}{\emph{$\beta_1$ (Delayed), implied 24 months}} \\")
for v in order:
    g = r5[r5.variant == v].set_index("cell")
    L.append(lab.get(v, v) + " & " + " & ".join(f1(g.loc[c, "b1_24m_implied"]) for c in "abcd") + r" \\")
L += [r"\bottomrule\end{tabular}", r"\par\smallskip\parbox{\linewidth}{\footnotesize Person-month hazard model as in Table~\ref{tab:hazard_a}, column (5), translated to 24 months. UOI-4 and UOI-2 replace UOI-hat with the four-part and ratings-only indices. The last row conditions on the outcome and is shown for completeness only. \emph{Source:} " + SRC + "}", r"\end{table}"]
open(f"{GEN}/tab_robust.tex", "w").write("\n".join(L))
rb2 = r5[~r5.variant.str.startswith("excluding")]
M["robBtwoMin"] = f1(rb2.b2_24m_implied.min()); M["robBtwoMax"] = f1(rb2.b2_24m_implied.max())
ex = r5[r5.variant.str.startswith("excluding")]
M["robOpenMin"] = f1(ex.b2_24m_implied.min()); M["robOpenMax"] = f1(ex.b2_24m_implied.max())

# seniority table on the corrected sample (cell (a))
from v7_common import load_full
from v5_data import make_sample
full = load_full(); fE = full[(full.estimation == 1) & (full.in7_A_q75 == 1)]
d = make_sample(fE, "A", 75, 24, "UOI_hat", exit_col="exit7_A_q75", at_risk=False)
assert len(d) == int(get(SP, "a", "col5").N), (len(d), get(SP, "a", "col5").N)
titles = {1: "assistant manager; management trainee; specialist programmer; system engineer",
          2: "technology analyst; team lead; technical lead; project manager",
          3: "assistant / associate consultant; key account manager; senior financial analyst",
          4: "manager; senior manager; assistant vice president; vice president",
          5: "senior manager; principal consultant; manager; senior service manager",
          6: "senior architect; senior principal consultant; senior program manager"}
lv = d.groupby("seniority").agg(spells=("spell_id", "size"), exp=("experience_at_spell", "median"), dl=("delayed", "mean"), ex=("exit", "mean")).reset_index()
L = [r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{4pt}", r"\caption{Seniority levels $l$ in the definition (a) sample}\label{tab:levels}",
     r"\begin{tabular}{c r r r r p{7.4cm}}\toprule", r"$l$ & Spells & Median exp.\ (yrs) & Delayed & Exit (pp) & Most common titles \\\midrule"]
for _, r in lv.iterrows():
    L.append(f"{int(r.seniority)} & {n0(r.spells)} & {r.exp:.1f} & {100 * r.dl:.1f}\\% & {r.ex:.1f} & {titles.get(int(r.seniority), '')}" + r" \\")
L += [r"\bottomrule\end{tabular}", r"\par\smallskip\parbox{\linewidth}{\footnotesize Definition (a), P75, at risk at $t$ with 24 months of follow-up: " + n0(len(d)) + r" spells. Level = vendor seniority field (1--7) in the job-history panel. \emph{Source:} " + SRC + "}", r"\end{table}"]
open(f"{GEN}/tab_levels.tex", "w").write("\n".join(L))
print(lv)

# macros
for c in "abcd":
    C = c.upper(); s5 = get(SP, c, "col5"); s4 = get(SP, c, "col4"); h5 = get(HZ, c, "col5")
    M[f"N{C}"] = n0(s5.N); M[f"firms{C}"] = str(int(s5.firms)); M[f"del{C}"] = f"{100 * s5.delayed_share:.1f}"; M[f"exit{C}"] = f"{s5.mean_exit:.1f}"
    M[f"spBtwoFive{C}"] = f1(s5.b2); M[f"spPFive{C}"] = pv(s5.p_b2_onesided); M[f"spWFive{C}"] = pv(s5.p_b2_wild_onesided)
    M[f"spBoneFive{C}"] = f1(s5.b1); M[f"spBtwoFour{C}"] = f1(s4.b2); M[f"spPFour{C}"] = pv(s4.p_b2_onesided)
    M[f"hzBtwoFive{C}"] = f2(h5.b2); M[f"hzBoneFive{C}"] = f2(h5.b1); M[f"hzBoneImp{C}"] = f1(h5.b1_24m_implied); M[f"hzBtwoImp{C}"] = f1(h5.b2_24m_implied)
    M[f"hzW{C}"] = pv(h5.p_b2_wild_onesided)
    M[f"cross{C}"] = f2(cv.loc[c, "estimate_pp_month"])
spa = SP[SP.col.isin(COLS[:5])]
M["spBoneMin"] = f1(spa.b1.min()); M["spBoneMax"] = f1(spa.b1.max())
pa = SP[(SP.cell == "a")]; M["spPoneMinA"] = f"{pa[pa.col.isin(COLS[:5])].p_b1.min():.2f}"; M["spPoneMaxA"] = f"{pa[pa.col.isin(COLS[:5])].p_b1.max():.2f}"
M["hzSpells"] = n0(get(HZ, "a", "col5").n_spells); M["hzPM"] = f"{get(HZ, 'a', 'col5').N / 1e6:.1f}"
M["hzMeanA"] = f2(get(HZ, "a", "col5").mean_exit)
with open(f"{GEN}/numbers.tex", "w") as fh:
    for k, v in M.items():
        assert k.isalpha(), k
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print("macros", len(M))
