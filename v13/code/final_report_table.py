"""Table 22 of the report (tab_extra.tex): logit / cloglog, reclassification counts and the 2000-09 extension.
Run from the project root after v13_analysis.py:  python v13/code/final_report_table.py [output folder]"""
import sys
import pandas as pd

OUT = sys.argv[1] if len(sys.argv) > 1 else "report/generated"
S = pd.read_pickle("v13/outputs/v13_results.pkl")
f = lambda x, k=2: (f"{x:.{k}f}" if round(x, k) != 0 else f"{0:.{k}f}").replace("-", "$-$")
n0 = lambda x: f"{x:,.0f}".replace(",", "{,}")
L, R, E = S["logit"].set_index(["model", "cell"]), S["recode"].set_index("cell"), S["ext"].set_index("cell")
row = lambda lab, g: lab + " & " + " & ".join(g(c) for c in "abcd") + r" \\"
rows = [r"\multicolumn{5}{l}{\emph{Proportional scale (main version, firm effects); clustered SE [clustered $p$]}} \\"]
for m, l in (("logit", "Logit"), ("cloglog", "Complementary log-log")):
    rows += [row(l + r": Delayed ($\beta_1$)", lambda c: f"{f(L.b1[m, c], 3)} ({f(L.se_b1[m, c], 3)})"),
             row(l + r": Delayed $\times$ UOI ($\beta_2$)", lambda c: f"{f(L.b2[m, c], 3)} ({f(L.se_b2[m, c], 3)}) [{L.p_b2[m, c]:.2f}]")]
rows += [r"\midrule\multicolumn{5}{l}{\emph{Reclassifying on-time spells by the highest level reached by $t$}} \\",
         row("Promoted, using the next job only", lambda c: n0(R["promoted (next spell)"][c])),
         row(r"Promoted, using the highest level by $t$", lambda c: n0(R["promoted (highest level by t)"][c])),
         row(r"On-time spells changing group (\%)", lambda c: f(100 * R["share changed"][c], 1)),
         r"\midrule\multicolumn{5}{l}{\emph{Extension: spells started 2000--09 with $t\ge$ 2017}} \\",
         row("Added spells", lambda c: n0(E["added spells"][c])), row("Firms", lambda c: str(int(E["firms"][c]))),
         row("Longest P75 wait (months)", lambda c: f(E["max P75"][c], 0))]
open(f"{OUT}/tab_extra.tex", "w").write("\n".join(
    [r"\begin{table}[H]\centering\scriptsize\setlength{\tabcolsep}{3pt}\caption{Further checks on the rebuilt sample}\label{tab:extra}",
     r"\begin{tabular}{p{4.7cm}cccc}\toprule", r" & (a) & (b) & (c) & (d) \\\midrule"] + rows +
    [r"\bottomrule\end{tabular}", r"\par\smallskip\parbox{\linewidth}{\footnotesize Estimates with the added 2000--09 spells are in Table~\ref{tab:v13variants}. \emph{Source:} authors' calculations, \texttt{v13/outputs/tables/v13\_results.xlsx}.}\end{table}"]))
