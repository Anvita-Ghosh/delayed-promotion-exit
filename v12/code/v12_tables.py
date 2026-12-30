"""LaTeX tables and number macros for the v12 report sections, from v12/outputs/v12_results.pkl (no hand-typed numbers).
Run from the project root after v12_analysis.py:  python v12/code/v12_tables.py"""
import os
import numpy as np, pandas as pd

GEN = "v12/report/generated"; os.makedirs(GEN, exist_ok=True)
R = pd.read_pickle("v12/outputs/v12_results.pkl")
RES, C, FUN, GS, H, ST = R["RES"], R["C"], R["FUN"], R["GS"], R["H"], R["stats"]
M = {}
def f1(x): return "--" if pd.isna(x) else (f"{x:.1f}" if round(x, 1) != 0 else "0.0").replace("-", "$-$")
def f2(x): return "--" if pd.isna(x) else (f"{x:.2f}" if round(x, 2) != 0 else "0.00").replace("-", "$-$")
def n0(x): return f"{x:,.0f}".replace(",", "{,}")
def pv(p): return "--" if pd.isna(p) else ("$<$0.001" if p < 0.001 else f"{p:.3f}")
def st(p): return "" if pd.isna(p) else ("$^{***}$" if p < .01 else "$^{**}$" if p < .05 else "$^{*}$" if p < .10 else "")
DESC = {"a": "firm $\\times$ level $\\times$ family", "b": "firm $\\times$ level", "c": "firm $\\times$ family", "d": "family $\\times$ level"}
SRC = "authors' calculations, \\texttt{v12/outputs/tables/v12\\_results.xlsx}."
def get(sample, comp, cell, col):
    g = RES[(RES["sample"] == sample) & (RES.comparison == comp) & (RES.cell == cell) & (RES.col == col)]
    return g.iloc[0] if len(g) else None

# funnel
lab = {"mid-career spells": "Mid-career spells (6--15 years of experience)", "with a usable P75 benchmark": "with a usable P75 benchmark",
       "still at the firm at t": "still at the firm at threshold $t$", "24 months after t observed (t <= 2024-05)": "24 months after $t$ observed ($t\\le$ 2024-05)",
       "window rule (start >= 2017 / t >= 2017)": "window rule: start $\\ge$ 2017 (current) / $t \\ge$ 2017 (rebuilt)", "final N": "Final sample (complete controls)"}
L = [r"\begin{table}[htbp]\centering\footnotesize", r"\caption{Current and rebuilt sample, definition (a): from mid-career spells to the estimation sample}\label{tab:v12funnel}",
     r"\begin{tabular}{p{9.2cm}rr}\toprule", r" & Current (start $\ge$ 2017) & Rebuilt ($t\ge$ 2017) \\\midrule"]
for k, v in lab.items():
    L.append(f"{v} & {n0(FUN.loc[k, 'current'])} & {n0(FUN.loc[k, 'rebuilt'])}" + r" \\")
L += [r"\bottomrule\end{tabular}", r"\par\smallskip\parbox{\linewidth}{\footnotesize The current rule keeps spells that \emph{start} in 2017 or later (the presentation's sample). The rebuilt rule keeps spells whose \emph{threshold date} $t$ falls between 2017-01 and 2024-05, whatever year they started (the panel starts in 2010-01). Both require the person to be at the firm at $t$ and 24 months of follow-up before the data end (2026-05). \emph{Source:} " + SRC + "}", r"\end{table}"]
open(f"{GEN}/tab_v12_funnel.tex", "w").write("\n".join(L))

# composition
rows = ["Spells", "Firms", "Persons"] + [f"Level {l} (\\%)" for l in range(1, 7)] + [
    "Prof., scientific \\& technical (IT services) (\\%)", "Information (\\%)", "Finance \\& insurance (\\%)", "Manufacturing (\\%)", "Other sectors (\\%)",
    "Mean P75 wait (months)", "Median P75 wait (months)", "Max P75 wait (months)", "Start year 2010--16 (\\%)", "Spells at PSU firms (\\%)",
    "Mean UOI-hat (spell-weighted)", "Share Delayed (\\%)", "Mean exit within 24 months (pp)"]
L = [r"\begin{table}[htbp]\centering\footnotesize", r"\caption{Composition: all mid-career spells, the current sample and the rebuilt sample (definition (a))}\label{tab:v12comp}",
     r"\begin{tabular}{p{7.2cm}rrr}\toprule", r" & All mid-career spells & Current sample & Rebuilt sample \\\midrule"]
for r in rows:
    vals = []
    for col in C.columns:
        x = C.loc[r, col]
        vals.append("--" if pd.isna(x) else (n0(x) if r in ("Spells", "Firms", "Persons") or r.startswith(("Max", "Median")) else (f2(x) if "UOI" in r else f1(x))))
    L.append(f"{r} & " + " & ".join(vals) + r" \\" + ("\\midrule" if r in ("Persons", "Level 6 (\\%)", "Other sectors (\\%)") else ""))
L += [r"\bottomrule\end{tabular}", r"\par\smallskip\parbox{\linewidth}{\footnotesize All mid-career spells: spells at the 127 firms starting 2010-01 to 2024-05 with 6--15 years of experience; P75 statistics over spells with a usable benchmark. Sector = modal 2-digit NAICS of the firm. \emph{Source:} " + SRC + "}", r"\end{table}"]
open(f"{GEN}/tab_v12_comp.tex", "w").write("\n".join(L))

# main comparison table, column (5)
specs = [("current", "all on-time", "Current, vs all on-time"), ("current", "promoted", "Current, vs promoted"),
         ("rebuilt", "all on-time", "Rebuilt, vs all on-time"), ("rebuilt", "promoted", "\\textbf{Rebuilt, vs promoted}"),
         ("rebuilt", "sideways", "Rebuilt, vs sideways"), ("rebuilt", "down", "Rebuilt, vs moved down")]
L = [r"\begin{table}[htbp]\centering\scriptsize\setlength{\tabcolsep}{3pt}", r"\caption{$\beta_1$ and $\beta_2$ by sample and comparison group, spell design with firm fixed effects (column 5)}\label{tab:v12main}",
     r"\begin{tabular}{p{2.0cm}p{1.9cm}*{6}{>{\centering\arraybackslash}p{1.72cm}}}\toprule",
     r"Definition & & " + " & ".join(s[2] for s in specs) + r" \\\midrule"]
for c in "abcd":
    rr = [get(s, cp, c, "col5") for s, cp, _ in specs]
    L.append(f"({c}) " + r"& $\beta_1$ (Delayed) & " + " & ".join(f"{f1(r.b1)}{st(r.p_b1)} ({f1(r.se_b1)})" for r in rr) + r" \\")
    L.append(r" & $\beta_2$ (D $\times$ UOI) & " + " & ".join(f"{f2(r.b2)}{st(r.p_b2_onesided)} ({f2(r.se_b2)})" for r in rr) + r" \\")
    L.append(r" & $p(\beta_2\le0)$ [wild] & " + " & ".join(f"{pv(r.p_b2_onesided)} [{pv(r.p_b2_wild_onesided)}]" for r in rr) + r" \\")
    L.append(r" & N $\cdot$ firms & " + " & ".join(f"{n0(r.N)} $\\cdot$ {int(r.firms)}" for r in rr) + r" \\" + ("\\midrule" if c != "d" else "\\bottomrule"))
L += [r"\end{tabular}", r"\par\smallskip\parbox{\linewidth}{\footnotesize Exit within 24 months of $t$ (pp); column (5): individual and job controls and firm fixed effects; UOI-hat. Coefficient (firm-clustered SE). Stars on $\beta_1$ two-sided; stars on $\beta_2$ one-sided for $H_1{:}\ \beta_2>0$ (a negative $\beta_2$ never earns stars). Comparison group: the Delayed $=0$ spells kept --- all on-time spells (as in the presentation), only those promoted by $t$, only those that moved sideways, or only those that moved down a level (next spell at the same firm at a higher, equal or lower seniority level). The first column reproduces the presentation (Tables 7 and 8). \emph{Source:} " + SRC + "}", r"\end{table}"]
open(f"{GEN}/tab_v12_main.tex", "w").write("\n".join(L))

# group shares (definition a)
g = GS[GS.cell == "a"].pivot_table(index="group", columns="sample", values=["share_of_sample", "exit_24m_pp", "spells"])
order = ["delayed", "promoted", "sideways", "down", "other"]; nm = {"delayed": "Delayed (still in grade at $t$)", "promoted": "Promoted by $t$",
        "sideways": "Moved sideways by $t$ (same level)", "down": "Moved down by $t$ (lower level)", "other": "Moved, level not recorded"}
L = [r"\begin{table}[htbp]\centering\footnotesize", r"\caption{What happened by $t$: Delayed and the three kinds of on-time spells (definition (a))}\label{tab:v12groups}",
     r"\begin{tabular}{p{5.6cm}rrrrrr}\toprule", r" & \multicolumn{3}{c}{Current sample} & \multicolumn{3}{c}{Rebuilt sample} \\\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
     r"Group & Spells & Share (\%) & Exit (pp) & Spells & Share (\%) & Exit (pp) \\\midrule"]
for o in order:
    L.append(nm[o] + " & " + " & ".join([n0(g.loc[o, ("spells", "current")]), f1(100 * g.loc[o, ("share_of_sample", "current")]), f1(g.loc[o, ("exit_24m_pp", "current")]),
                                          n0(g.loc[o, ("spells", "rebuilt")]), f1(100 * g.loc[o, ("share_of_sample", "rebuilt")]), f1(g.loc[o, ("exit_24m_pp", "rebuilt")])]) + r" \\")
L += [r"\bottomrule\end{tabular}", r"\par\smallskip\parbox{\linewidth}{\footnotesize Exit = raw share leaving the firm within 24 months of $t$ (pp). \emph{Source:} " + SRC + "}", r"\end{table}"]
open(f"{GEN}/tab_v12_groups.tex", "w").write("\n".join(L))

# appendix: full six columns, rebuilt sample, delayed vs promoted
COLS = ["col1", "col2", "col3", "col4", "col5", "col6"]
L = [r"\begin{table}[htbp]\centering\scriptsize\setlength{\tabcolsep}{3.5pt}\renewcommand{\arraystretch}{1.0}",
     r"\caption{Rebuilt sample, Delayed vs promoted on time: full specification, definitions (a)--(d)}\label{tab:v12full}",
     r"\begin{tabular}{p{4.4cm}*{6}{>{\centering\arraybackslash}p{1.55cm}}}\toprule",
     r" & (1) Baseline & (2) + indiv.\ \& job & (3) + firm ctrls & (4) + industry & (5) firm FE & (6) UOI-2 \\\midrule"]
for c in "abcd":
    rr = {k: get("rebuilt", "promoted", c, k) for k in COLS}
    L.append(r"\multicolumn{7}{l}{\textbf{Panel (" + c + ") " + DESC[c] + r"}} \\")
    L.append(r"Delayed ($\beta_1$) & " + " & ".join(f"{f1(rr[k].b1)}{st(rr[k].p_b1)}" for k in COLS) + r" \\")
    L.append(r" & " + " & ".join(f"({f1(rr[k].se_b1)})" for k in COLS) + r" \\")
    L.append(r"Delayed $\times$ UOI ($\beta_2$) & " + " & ".join(f"{f2(rr[k].b2)}{st(rr[k].p_b2_onesided)}" for k in COLS) + r" \\")
    L.append(r" & " + " & ".join(f"({f2(rr[k].se_b2)})" for k in COLS) + r" \\")
    L.append(r"UOI ($\beta_3$) & " + " & ".join(("abs." if pd.isna(rr[k].b3) else f"{f1(rr[k].b3)}{st(rr[k].p_b3)}") for k in COLS) + r" \\")
    L.append(r"$p(\beta_2\le0)$ clustered $\cdot$ wild & " + " & ".join(f"{pv(rr[k].p_b2_onesided)} $\\cdot$ {pv(rr[k].p_b2_wild_onesided)}" for k in COLS) + r" \\")
    L.append(r"N $\cdot$ firms & " + " & ".join(f"{n0(rr[k].N)} $\\cdot$ {int(rr[k].firms)}" for k in COLS) + r" \\\midrule")
L += [r"\multicolumn{7}{l}{\emph{Controls as in Table~\ref{tab:spell_a}; (6) replaces UOI-hat with UOI-2.}} \\\bottomrule\end{tabular}",
      r"\par\smallskip\parbox{\linewidth}{\footnotesize Rebuilt sample ($t$ in 2017-01 to 2024-05); comparison group = spells promoted by $t$. Stars as in Table~\ref{tab:spell_a}. \emph{Source:} " + SRC + "}", r"\end{table}"]
open(f"{GEN}/tab_v12_full.tex", "w").write("\n".join(L))

# macros
ra = lambda s, cp, c: get(s, cp, c, "col5")
for c in "abcd":
    C_ = c.upper()
    for key, (s, cp) in {"RP": ("rebuilt", "promoted"), "RA": ("rebuilt", "all on-time"), "CP": ("current", "promoted")}.items():
        r = ra(s, cp, c)
        M[f"bTwo{key}{C_}"] = f2(r.b2); M[f"bOne{key}{C_}"] = f1(r.b1); M[f"pTwo{key}{C_}"] = pv(r.p_b2_onesided); M[f"wTwo{key}{C_}"] = pv(r.p_b2_wild_onesided)
        M[f"N{key}{C_}"] = n0(r.N)
rp = RES[(RES["sample"] == "rebuilt") & (RES.comparison == "promoted") & (RES.col == "col5")]
M["bTwoRPMin"] = f2(rp.b2.min()); M["bTwoRPMax"] = f2(rp.b2.max()); M["bOneRPMin"] = f1(rp.b1.min()); M["bOneRPMax"] = f1(rp.b1.max())
M["wTwoRPMin"] = f"{rp.p_b2_wild_onesided.min():.2f}"
cp_ = RES[(RES["sample"] == "current") & (RES.comparison == "promoted") & (RES.col == "col5")]
M["pTwoCPMin"] = f"{cp_.p_b2_onesided.min():.3f}"; M["pTwoCPMax"] = f"{cp_.p_b2_onesided.max():.3f}"
M["NcurA"] = n0(FUN.loc["final N", "current"]); M["NrebA"] = n0(FUN.loc["final N", "rebuilt"])
M["rebMult"] = f"{FUN.loc['final N', 'rebuilt'] / FUN.loc['final N', 'current']:.1f}"
M["lostObs"] = n0(FUN.loc["still at the firm at t", "current"] - FUN.loc["24 months after t observed (t <= 2024-05)", "current"])
h = H.set_index("level")
M["shLateMin"] = f"{100 * h.share_t24_after_cutoff_start2017.min():.0f}"; M["shLateMax"] = f"{100 * h.share_t24_after_cutoff_start2017.max():.0f}"
M["shLateLvlOne"] = f"{100 * h.loc[1, 'share_t24_after_cutoff_start2017']:.0f}"; M["shLateLvlThreeFour"] = f"{100 * h.loc[3:4, 'share_t24_after_cutoff_start2017'].min():.0f}--{100 * h.loc[3:4, 'share_t24_after_cutoff_start2017'].max():.0f}"
M["levOneCur"] = f1(C.loc["Level 1 (\\%)"].iloc[1]); M["levOnePop"] = f1(C.loc["Level 1 (\\%)"].iloc[0]); M["levOneReb"] = f1(C.loc["Level 1 (\\%)"].iloc[2])
M["meanPpop"] = f"{C.loc['Mean P75 wait (months)'].iloc[0]:.0f}"; M["meanPcur"] = f"{C.loc['Mean P75 wait (months)'].iloc[1]:.0f}"; M["meanPreb"] = f"{C.loc['Mean P75 wait (months)'].iloc[2]:.0f}"
M["maxPreb"] = f"{C.loc['Max P75 wait (months)'].iloc[2]:.0f}"; M["maxPcur"] = f"{C.loc['Max P75 wait (months)'].iloc[1]:.0f}"
M["firmsReb"] = f"{C.loc['Firms'].iloc[2]:.0f}"
M["delReb"] = f1(C.loc["Share Delayed (\\%)"].iloc[2]); M["exitReb"] = f1(C.loc["Mean exit within 24 months (pp)"].iloc[2])
M["rGapHat"] = f2(ST["r_hat"][0]); M["pGapHat"] = f"{ST['r_hat'][1]:.2f}"; M["rGapTwo"] = f2(ST["r_two"][0]); M["pGapTwo"] = f"{ST['r_two'][1]:.2f}"
M["nGapFirms"] = str(len(R["gap"]))
M["rPersist"] = f2(ST["r_per"][0]); M["sPersist"] = f2(ST["s_per"]); M["nPersist"] = str(len(R["PR"]))
M["rUoiEarly"] = f2(ST["r_u1"][0]); M["pUoiEarly"] = f"{ST['r_u1'][1]:.2f}"; M["rUoiLate"] = f2(ST["r_u2"][0]); M["pUoiLate"] = f"{ST['r_u2'][1]:.2f}"
M["rPUoi"] = f2(ST["r_p75_uoi"][0]); M["pPUoi"] = f"{ST['r_p75_uoi'][1]:.2f}"
gg = GS[(GS.cell == "a")].set_index(["sample", "group"])
for s, k in (("current", "Cur"), ("rebuilt", "Reb")):
    M[f"shProm{k}"] = f1(100 * gg.loc[(s, "promoted"), "share_of_sample"]); M[f"shSide{k}"] = f1(100 * gg.loc[(s, "sideways"), "share_of_sample"])
    M[f"shDown{k}"] = f1(100 * gg.loc[(s, "down"), "share_of_sample"])
    ontime = gg.loc[s].drop("delayed").spells.sum()
    M[f"shPromOn{k}"] = f"{100 * gg.loc[(s, 'promoted'), 'spells'] / ontime:.0f}"
with open(f"{GEN}/numbers_v12.tex", "w") as fh:
    for k, v in M.items():
        assert k.isalpha(), k
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print("v12 macros:", len(M))
