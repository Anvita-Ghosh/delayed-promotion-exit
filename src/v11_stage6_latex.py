"""v8 Stage 6: LaTeX tables and number macros for report_v11/ from the v8 pickles (no number is typed by hand, except the
OLD slide values in the 'Changes vs the slides' table, which are quoted from the endsem deck for comparison)."""
import sys, os
sys.path.insert(0, "src")
from v11_common import *

GEN = "report_v11/generated"; os.makedirs(GEN, exist_ok=True)
S1, S2, S3, S5 = (pd.read_pickle(f"{DAT}/stage{k}.pkl") for k in (1, 2, 3, 5))
CH = json.load(open(f"{LOG}/index_choice.json")); SL = json.load(open(f"{LOG}/slide_index_numbers.json"))
CHOSEN, ALT, FIX = CH["chosen"], CH["alternative"], int(CH["fixed_cut"])
SP, HZ = S3["SP"], S3["HZ"]
ALL = pd.concat([SP, HZ], ignore_index=True)
MAIN = ALL[~ALL.uoi_version.str.contains("bridge")]
FUN, CR, CON, ROB, COMP, C2 = S5["funnel"], S5["uoi_delay"], S5["contrasts"], S5["robustness"], S5["comp"], S5["comp_cells"]
FA = S5["facts"]
M = {}                       # macros


def n0(x): return f"{x:,.0f}".replace(",", "{,}")
def f1(x): return "--" if pd.isna(x) else f"{x:.1f}".replace("-", "$-$")
def f2(x): return "--" if pd.isna(x) else f"{x:.2f}".replace("-", "$-$")
def f3(x): return "--" if pd.isna(x) else f"{x:.3f}".replace("-", "$-$")
def pv(p): return "$<$0.001" if p < 0.001 else f"{p:.3f}"
def st(p): return "" if pd.isna(p) else ("$^{***}$" if p < .01 else "$^{**}$" if p < .05 else "$^{*}$" if p < .10 else "")


TIMES = " $\\times$ "
def cdesc(c): return CELL_DESC[c.upper()].replace(" x ", TIMES)
def spname(x): return x.replace("&", "\\&").replace(" x ", TIMES)


def mac(name, val):
    M[name] = val


def get(design, cell, col, idx="UOI-8 chosen"):
    g = ALL[(ALL.design == design) & (ALL.cell == cell) & (ALL.col == col)]
    g = g[g.uoi_version == idx] if idx else g[~g.uoi_version.str.contains("bridge")]
    return g.iloc[0]


# ------------------------------------------------------------------------------------------------ macros: data
mac("posRows", f"{FA['positions_rows'] / 1e6:.1f}M"); mac("posUsers", f"{FA['positions_users'] / 1e6:.1f}M")
mac("posEmployers", f"{FA['positions_employers'] / 1e6:.2f}M"); mac("revRows", f"{FA['reviews_rows'] / 1e6:.2f}M")
mac("revFirms", n0(FA["reviews_firms"])); mac("revOneTwoSeven", n0(FA["reviews_127"]))
mac("panelSpells", n0(FA["panel_spells"])); mac("panelUsers", f"{FA['panel_users'] / 1e6:.2f}M")
mac("estSpells", n0(FA["est_spells"])); mac("estMidSpells", n0(FA["est_mid_spells"]))
mac("shareNoPromo", f"{100 * FA['share_spells_no_promotion']:.0f}")
fa = FUN.set_index("cell")
for c in "abcd":
    C = c.upper()
    mac(f"N{C}", n0(fa.loc[c, "final N (complete controls)"])); mac(f"firms{C}", str(int(fa.loc[c, "firms"])))
    mac(f"atRisk{C}", n0(fa.loc[c, "at risk at t (24m follow-up)"])); mac(f"afterCut{C}", n0(fa.loc[c, "t on/after cut-off, firm rated"]))
    mac(f"delShare{C}", f"{100 * fa.loc[c, 'share Delayed']:.1f}"); mac(f"exitMean{C}", f"{fa.loc[c, 'mean exit 24m (pp)']:.1f}")
    mac(f"usable{C}", str(int(fa.loc[c, "usable groups"]))); mac(f"hzSpells{C}", n0(fa.loc[c, "D2 spells"]))
    mac(f"hzPM{C}", f"{fa.loc[c, 'D2 person-months'] / 1e6:.1f}M")
mac("delShareMin", f"{100 * FUN['share Delayed'].min():.0f}"); mac("delShareMax", f"{100 * FUN['share Delayed'].max():.0f}")
b = S5["bosch"]
mac("boschN", n0(b["n_spells"])); mac("boschP", str(int(b["t50"]))); mac("boschQ", str(int(b["t75"]))); mac("boschEv", n0(b["n_events"]))
mac("pSevenFiveMin", f"{S5['p75_range'][0]:.0f}"); mac("pSevenFiveMax", f"{S5['p75_range'][1]:.0f}")
pl = S5["p75_by_level"]
mac("pSevenFiveLevelOne", f"{pl.loc[1.0, 'firm_sen_fam']:.0f}"); mac("pSevenFiveLevelThreeFive", f"{pl.loc[3.0:5.0, 'firm_sen_fam'].min():.0f}--{pl.loc[3.0:5.0, 'firm_sen_fam'].max():.0f}")
# ------------------------------------------------------------------------------------------------ macros: index
summ = S2["SUMM"]; osan = S1["sanity"].set_index("index")
mac("preLab", SL["pre_label"].replace("reviews ", "")); mac("cutDate", cut_label(FIX)); mac("cutMonth", cut_label(FIX)[:7])
mac("nRated", str(SL["n_firms_ref"])); mac("nRevPre", n0(SL["n_reviews_ref"])); mac("minN", str(MIN_N))
mac("rRatings", f2(SL["r_promotions_vs_security_ref"])); mac("rRatingsThirty", f2(CON["r_ratings_30"]))
mac("rIdxPromo", f2(SL["r_index_vs_promotions_ref"])); mac("rIdxSec", f2(SL["r_index_vs_security_ref"])); mac("rIdxKw", f2(SL["r_index_vs_keyword_ref"]))
mac("rNewOld", f2(SL["r_new_vs_old_UOI_hat"]))
mac("topPromo", f2(CON["top15_promo"])); mac("botPromo", f2(CON["bottom15_promo"])); mac("topSec", f2(CON["top15_sec"])); mac("botSec", f2(CON["bottom15_sec"]))
mac("topKw", f"{100 * CON['top15_kw']:.1f}"); mac("botKw", f"{100 * CON['bottom15_kw']:.1f}")
mac("psuMean", f2(CON["psu_mean"])); mac("nonpsuMean", f2(CON["nonpsu_mean"])); mac("itMean", f2(CON["it_mean"])); mac("nIT", str(CON["n_it"]))
mac("pvtBank", f2(CON["pvt_bank_mean"])); mac("psuBank", f2(CON["psu_bank_mean"]))
for k in ("TCS", "Infosys", "Bosch", "PG"):
    mac(f"rank{k}", str(CON[f"rank_{k}"]))
mac("missingFirms", ", ".join(CON["missing_firms"]).replace("&", "\\&"))
mac("sbChosen", f2(summ.loc[CHOSEN, "spearman_brown"])); mac("yyChosen", f2(summ.loc[CHOSEN, "year_to_year_spearman"]))
mac("aucChosen", f2(summ.loc[CHOSEN, "AUC_IT_above_stable"])); mac("aucOld", f2(osan.loc["UOI-hat (v5-v7 main)", "AUC_IT_above_stable"]))
mac("sbFixed", f2(float(S2["REL"].query("candidate == @CHOSEN and cut_off == @cut_label(@FIX)").spearman_brown.iloc[0])))
mac("oldTCS", f"{100 * osan.loc['UOI-hat (v5-v7 main)', 'TCS_pct']:.0f}"); mac("oldInfosys", f"{100 * osan.loc['UOI-hat (v5-v7 main)', 'Infosys_pct']:.0f}")
mac("oldJS", f2(S1["corr"].loc["UOI_hat", "mean_rating_job_security"]))
for c in "abcd":
    r = CR[CR.cell == c].iloc[0]; mac(f"rDel{c.upper()}", f2(r.pearson_r)); mac(f"pDel{c.upper()}", f"{r.p:.2f}")
mac("rDelMin", f2(CR.pearson_r.min())); mac("rDelMax", f2(CR.pearson_r.max())); mac("pDelMin", f"{CR.p.min():.2f}"); mac("pDelMax", f"{CR.p.max():.2f}")
# ------------------------------------------------------------------------------------------------ macros: results
for c in "abcd":
    C = c.upper()
    s5, s4 = get("D0c", c, "col5"), get("D0c", c, "col4"); h5, h4 = get("D2", c, "col5"), get("D2", c, "col4")
    mac(f"spBoneFive{C}", f1(s5.b1)); mac(f"spBtwoFive{C}", f2(s5.b2)); mac(f"spPtwoFive{C}", pv(s5.p_b2_onesided)); mac(f"spWtwoFive{C}", pv(s5.p_b2_wild_onesided))
    mac(f"hzBoneFive{C}", f2(h5.b1)); mac(f"hzBtwoFive{C}", f2(h5.b2)); mac(f"hzBoneFour{C}", f2(h4.b1)); mac(f"hzBtwoFour{C}", f2(h4.b2))
    mac(f"hzWtwoFive{C}", pv(h5.p_b2_wild_two)); mac(f"hzPtwoFive{C}", pv(h5.p_b2_two)); mac(f"hzWoneFive{C}", pv(h5.p_b1_wild))
    mac(f"hzBoneImp{C}", f1(h5.b1_24m_implied)); mac(f"hzBtwoImp{C}", f1(h5.b2_24m_implied))
    mac(f"hzHzero{C}", f2(h5.h0_monthly_pp)); mac(f"hzMean{C}", f2(h5.mean_exit))
d1 = MAIN[(MAIN.design == "D1") & MAIN.col.isin(["col4", "col5"]) & (MAIN.uoi_version == "UOI-8 chosen")]
mac("dOneBtwoMin", f1(d1.b2.min())); mac("dOneBtwoMax", f1(d1.b2.max())); mac("dOneWildMax", f"{d1.p_b2_wild_onesided.max():.3f}")
mac("hzWildMin", f"{HZ[(HZ.col == 'col5') & (HZ.uoi_version == 'UOI-8 chosen')].p_b2_wild_two.min():.2f}")
mac("hzWildMax", f"{HZ[(HZ.col == 'col5') & (HZ.uoi_version == 'UOI-8 chosen')].p_b2_wild_two.max():.2f}")
spa = SP[(SP.design == "D0c") & (SP.uoi_version == "UOI-8 chosen")]
mac("spBoneMin", f1(spa.b1.min())); mac("spBoneMax", f1(spa.b1.max()))
mac("spBtwoMin", f2(spa[spa.col != "col6"].b2.min())); mac("spBtwoMax", f2(spa[spa.col != "col6"].b2.max()))
mac("spPtwoMin", f"{spa[spa.col != 'col6'].p_b2_onesided.min():.2f}")
hz5 = HZ[(HZ.uoi_version == "UOI-8 chosen")]
mac("hzBtwoMin", f2(hz5.b2.min())); mac("hzBtwoMax", f2(hz5.b2.max()))


# ------------------------------------------------------------------------------------------------ tables
def regtab(design, cell, label, caption, source, unit):
    rows = {c: get(design, cell, c, None) for c in COLS}
    dec = f2 if design == "D2" else f1
    L = [r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3.5pt}", rf"\caption{{{caption}}}\label{{{label}}}", r"\begin{tabular}{p{4.6cm}*{6}{>{\centering\arraybackslash}p{1.55cm}}}\toprule",
         r" & (1) & (2) & (3) & (4) & (5) & (6) \\", r" & Baseline & + indiv.\ \& job & + firm ctrls & + industry & firm FE & alt.\ index \\\midrule"]
    L.append(r"Delayed ($\beta_1$) & " + " & ".join(dec(rows[c].b1) + st(rows[c].p_b1) for c in COLS) + r" \\")
    L.append(r" & " + " & ".join(f"({dec(rows[c].se_b1)})" for c in COLS) + r" \\")
    L.append(r"Delayed $\times$ UOI ($\beta_2$) & " + " & ".join(dec(rows[c].b2) + st(rows[c].p_b2_onesided) for c in COLS) + r" \\")
    L.append(r" & " + " & ".join(f"({dec(rows[c].se_b2)})" for c in COLS) + r" \\")
    L.append(r"UOI ($\beta_3$) & " + " & ".join(("abs." if pd.isna(rows[c].b3) else dec(rows[c].b3) + st(rows[c].p_b3)) for c in COLS) + r" \\")
    L.append(r" & " + " & ".join(("" if pd.isna(rows[c].b3) else f"({dec(rows[c].se_b3)})") for c in COLS) + r" \\\midrule")
    if design == "D2":
        L.append(r"Implied 24-month $\beta_1$ (pp) & " + " & ".join(f1(rows[c].b1_24m_implied) for c in COLS) + r" \\")
        L.append(r"Implied 24-month $\beta_2$ (pp) & " + " & ".join(f1(rows[c].b2_24m_implied) for c in COLS) + r" \\\midrule")
    ctl = [("Individual \\& job controls", ["--", "\\checkmark", "\\checkmark", "\\checkmark", "\\checkmark", "\\checkmark"]),
           ("Firm controls", ["--", "--", "\\checkmark", "\\checkmark", "abs.", "\\checkmark"]),
           ("Industry effects $\\delta_k$", ["--", "--", "--", "\\checkmark", "abs.", "\\checkmark"]),
           ("Firm effects $\\lambda_j$", ["--", "--", "--", "--", "\\checkmark", "--"])]
    ctl.append(("Cohort (start-year) effects", ["--"] + ["\\checkmark"] * 5))
    if design == "D2":
        ctl.append(("Calendar-year effects", ["--"] + ["\\checkmark"] * 5))
        ctl.append(("Months-in-grade bands", ["\\checkmark"] * 6))
    for lab, v in ctl:
        L.append(f"{lab} & " + " & ".join(v) + r" \\")
    L.append(r"\midrule $p$, $H_0{:}\ \beta_1=0$ (clustered) & " + " & ".join(pv(rows[c].p_b1) for c in COLS) + r" \\")
    L.append(r"$p$, $H_0{:}\ \beta_1=0$ (wild) & " + " & ".join(pv(rows[c].p_b1_wild) for c in COLS) + r" \\")
    L.append(r"$p$, $H_0{:}\ \beta_2\le 0$ (clustered, one-sided) & " + " & ".join(pv(rows[c].p_b2_onesided) for c in COLS) + r" \\")
    L.append(r"$p$, $H_0{:}\ \beta_2\le 0$ (wild, one-sided) & " + " & ".join(pv(rows[c].p_b2_wild_onesided) for c in COLS) + r" \\")
    L.append(r"$p$, $H_0{:}\ \beta_2=0$ (wild, two-sided) & " + " & ".join(pv(rows[c].p_b2_wild_two) for c in COLS) + r" \\\midrule")
    nlab = "Person-months" if design == "D2" else "N (spells)"
    L.append(f"{nlab} & " + " & ".join(n0(rows[c].N) for c in COLS) + r" \\")
    L.append(r"Firms (clusters) & " + " & ".join(str(int(rows[c].firms)) for c in COLS) + r" \\")
    L.append(r"$R^2$ & " + " & ".join(f"{rows[c].r2:.{4 if design == 'D2' else 3}f}" for c in COLS) + r" \\\bottomrule\end{tabular}")
    L.append(rf"\par\smallskip\parbox{{\linewidth}}{{\footnotesize {unit} Standard errors clustered by firm in parentheses. $^{{*}}p<0.10$, $^{{**}}p<0.05$, $^{{***}}p<0.01$; stars on $\beta_1$ and $\beta_3$ use two-sided clustered $p$; stars on $\beta_2$ use the one-sided clustered $p$ for $H_1{{:}}\ \beta_2>0$. abs.\ = absorbed by firm effects. Column (6) uses the alternative index (first principal component). Wild = wild-cluster restricted bootstrap, 9,999 Rademacher draws. \emph{{Source:}} {source}}}")
    L.append(r"\end{table}")
    return "\n".join(L)


SRC = "authors' calculations, \\texttt{outputs\\_v11/Group13\\_v11\\_results.xlsx}."
open(f"{GEN}/tab_spell_a.tex", "w").write(regtab("D0c", "a", "tab:spell_a",
    "Spell design, definition (a): exit within 24 months on Delayed, UOI and their interaction",
    SRC, "Linear probability model; outcome = 100 $\\times$ exit within 24 months of $t$ (pp); P75 cut-off; spells with $t\\ge$ \\cutDate."))
open(f"{GEN}/tab_hazard_a.tex", "w").write(regtab("D2", "a", "tab:hazard_a",
    "Person-month hazard design, definition (a): monthly exit on Delayed, UOI and their interaction",
    SRC, "Linear probability model on person-months \\cutMonth--2024-12; outcome = 100 $\\times$ exit in the month (pp per month); Delayed switches on in the month the spell passes its peer-group P75. Implied 24-month effects use $1-(1-h)^{24}$ at the no-delay hazard."))


def regpanel(design, cells, label, caption, unit):
    """Full six-column regressions for several definitions, one panel per definition."""
    dec = f2 if design == "D2" else f1
    L = [r"\begin{table}[htbp]\centering\scriptsize\setlength{\tabcolsep}{3.5pt}\renewcommand{\arraystretch}{1.0}", rf"\caption{{{caption}}}\label{{{label}}}",
         r"\begin{tabular}{p{4.6cm}*{6}{>{\centering\arraybackslash}p{1.55cm}}}\toprule",
         r" & (1) Baseline & (2) + indiv.\ \& job & (3) + firm ctrls & (4) + industry & (5) firm FE & (6) alt.\ index \\"]
    for c in cells:
        rows = {k: get(design, c, k, None) for k in COLS}
        L.append(r"\midrule\multicolumn{7}{l}{\textbf{Panel (" + c + ") " + cdesc(c) + r"}} \\")
        L.append(r"Delayed ($\beta_1$) & " + " & ".join(dec(rows[k].b1) + st(rows[k].p_b1) for k in COLS) + r" \\")
        L.append(r" & " + " & ".join(f"({dec(rows[k].se_b1)})" for k in COLS) + r" \\")
        L.append(r"Delayed $\times$ UOI ($\beta_2$) & " + " & ".join(dec(rows[k].b2) + st(rows[k].p_b2_onesided) for k in COLS) + r" \\")
        L.append(r" & " + " & ".join(f"({dec(rows[k].se_b2)})" for k in COLS) + r" \\")
        L.append(r"UOI ($\beta_3$) & " + " & ".join(("abs." if pd.isna(rows[k].b3) else dec(rows[k].b3) + st(rows[k].p_b3)) for k in COLS) + r" \\")
        L.append(r" & " + " & ".join(("" if pd.isna(rows[k].b3) else f"({dec(rows[k].se_b3)})") for k in COLS) + r" \\")
        if design == "D2":
            L.append(r"Implied 24-month $\beta_1$ (pp) & " + " & ".join(f1(rows[k].b1_24m_implied) for k in COLS) + r" \\")
            L.append(r"Implied 24-month $\beta_2$ (pp) & " + " & ".join(f1(rows[k].b2_24m_implied) for k in COLS) + r" \\")
        L.append(r"$p$, $\beta_1=0$ (clustered) & " + " & ".join(pv(rows[k].p_b1) for k in COLS) + r" \\")
        L.append(r"$p$, $\beta_1=0$ (wild) & " + " & ".join(pv(rows[k].p_b1_wild) for k in COLS) + r" \\")
        L.append(r"$p$, $\beta_2\le0$ (clustered, one-sided) & " + " & ".join(pv(rows[k].p_b2_onesided) for k in COLS) + r" \\")
        L.append(r"$p$, $\beta_2\le0$ (wild, one-sided) & " + " & ".join(pv(rows[k].p_b2_wild_onesided) for k in COLS) + r" \\")
        L.append(r"$p$, $\beta_2=0$ (wild, two-sided) & " + " & ".join(pv(rows[k].p_b2_wild_two) for k in COLS) + r" \\")
        L.append(("Person-months" if design == "D2" else "N (spells)") + " & " + " & ".join(n0(rows[k].N) for k in COLS) + r" \\")
        L.append(r"Firms (clusters) & " + " & ".join(str(int(rows[k].firms)) for k in COLS) + r" \\")
        L.append(r"$R^2$ & " + " & ".join(f"{rows[k].r2:.{4 if design == 'D2' else 3}f}" for k in COLS) + r" \\")
    ctl = [("Individual \\& job controls", ["--", "\\checkmark", "\\checkmark", "\\checkmark", "\\checkmark", "\\checkmark"]),
           ("Firm controls", ["--", "--", "\\checkmark", "\\checkmark", "abs.", "\\checkmark"]),
           ("Industry effects $\\delta_k$", ["--", "--", "--", "\\checkmark", "abs.", "\\checkmark"]),
           ("Firm effects $\\lambda_j$", ["--", "--", "--", "--", "\\checkmark", "--"])]
    ctl.append(("Cohort (start-year) effects", ["--"] + ["\\checkmark"] * 5))
    if design == "D2":
        ctl.append(("Calendar-year effects", ["--"] + ["\\checkmark"] * 5))
        ctl.append(("Months-in-grade bands", ["\\checkmark"] * 6))
    L.append(r"\midrule\multicolumn{7}{l}{\emph{All panels}} \\")
    for lab, v in ctl:
        L.append(f"{lab} & " + " & ".join(v) + r" \\")
    L.append(r"\bottomrule\end{tabular}")
    L.append(rf"\par\smallskip\parbox{{\linewidth}}{{\footnotesize {unit} Clustered SEs (by firm) in parentheses. Stars as in Table~\ref{{tab:spell_a}}: two-sided on $\beta_1$ and $\beta_3$, one-sided ($H_1{{:}}\ \beta_2>0$) on $\beta_2$. abs.\ = absorbed by firm effects. Column (6) uses the alternative index. \emph{{Source:}} {SRC}}}")
    L.append(r"\end{table}")
    return "\n".join(L)


open(f"{GEN}/tab_spell_bcd.tex", "w").write(regpanel("D0c", "bcd", "tab:spell_bcd",
    "Spell design, definitions (b)--(d): exit within 24 months on Delayed, UOI and their interaction (full specification)",
    "Linear probability model; outcome = 100 $\\times$ exit within 24 months of $t$ (pp); P75 cut-off; spells with $t\\ge$ \\cutDate."))
open(f"{GEN}/tab_hazard_bcd.tex", "w").write(regpanel("D2", "bcd", "tab:hazard_bcd",
    "Person-month hazard design, definitions (b)--(d): monthly exit on Delayed, UOI and their interaction (full specification)",
    "Linear probability model on person-months \\cutMonth--2024-12; outcome = 100 $\\times$ exit in the month (pp per month); Delayed switches on when the spell passes its peer-group P75. Implied 24-month effects use $1-(1-h)^{24}$ at the no-delay hazard."))

# four definitions, both designs
L = [r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{4pt}", r"\caption{All four definitions of Delayed: $\beta_1$ and $\beta_2$ under both designs}\label{tab:abcd}",
     r"\begin{tabular}{p{3.7cm}p{2.6cm}*{6}{>{\centering\arraybackslash}p{1.25cm}}}\toprule", r" & & \multicolumn{3}{c}{Spell design (pp, 24 months)} & \multicolumn{3}{c}{Hazard design (pp per month)} \\",
     r"\cmidrule(lr){3-5}\cmidrule(lr){6-8} Definition & & (1) & (4) & (5) & (1) & (4) & (5) \\\midrule"]
for c in "abcd":
    sp = {k: get("D0c", c, k) for k in ("col1", "col4", "col5")}; hz = {k: get("D2", c, k) for k in ("col1", "col4", "col5")}
    L.append(f"({c}) " + r"\raggedright " + f"{cdesc(c)} & " + r"$\beta_1$ & " + " & ".join(f"{f1(sp[k].b1)}{st(sp[k].p_b1)}" for k in sp) + " & " + " & ".join(f"{f2(hz[k].b1)}{st(hz[k].p_b1)}" for k in hz) + r" \\")
    L.append(" & & " + " & ".join(f"({f1(sp[k].se_b1)})" for k in sp) + " & " + " & ".join(f"({f2(hz[k].se_b1)})" for k in hz) + r" \\")
    L.append(r" & $\beta_2$ & " + " & ".join(f"{f2(sp[k].b2)}{st(sp[k].p_b2_onesided)}" for k in sp) + " & " + " & ".join(f"{f2(hz[k].b2)}{st(hz[k].p_b2_onesided)}" for k in hz) + r" \\")
    L.append(" & & " + " & ".join(f"({f2(sp[k].se_b2)})" for k in sp) + " & " + " & ".join(f"({f2(hz[k].se_b2)})" for k in hz) + r" \\")
    L.append(r" & wild $p$, $\beta_2$ & " + " & ".join(pv(sp[k].p_b2_wild_two) for k in sp) + " & " + " & ".join(pv(hz[k].p_b2_wild_two) for k in hz) + r" \\")
    L.append(r" & N $\cdot$ firms & \multicolumn{3}{c}{" + f"{n0(sp['col5'].N)} spells $\\cdot$ {int(sp['col5'].firms)}" + r"} & \multicolumn{3}{c}{"
             + f"{hz['col5'].N / 1e6:.1f}M person-months $\\cdot$ {int(hz['col5'].firms)}" + r"} \\" + ("\\midrule" if c != "d" else "\\bottomrule"))
L += [r"\end{tabular}", r"\par\smallskip\parbox{\linewidth}{\footnotesize Coefficients with clustered SEs in parentheses. Columns as in Table~\ref{tab:spell_a}: (1) baseline, (4) all controls + industry effects, (5) firm fixed effects. Stars on $\beta_2$ use the one-sided clustered $p$ ($H_1{:}\ \beta_2>0$); stars on $\beta_1$ are two-sided. The wild row is the two-sided wild-bootstrap $p$ for $\beta_2$. \emph{Source:} " + SRC + "}", r"\end{table}"]
open(f"{GEN}/tab_abcd.tex", "w").write("\n".join(L))

# funnel / definitions table
L = [r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3.5pt}", r"\caption{From job spells to the estimation samples, by definition of the peer group}\label{tab:funnel}",
     r"\begin{tabular}{p{6.2cm}*{4}{>{\centering\arraybackslash}p{2.1cm}}}\toprule", r" & (a) firm $\times$ level $\times$ family & (b) firm $\times$ level & (c) firm $\times$ family & (d) family $\times$ level \\\midrule",
     r"Usable peer groups ($\ge$100 spells, $\ge$30 promotions) & " + " & ".join(str(int(fa.loc[c, "usable groups"])) for c in "abcd") + r" \\",
     r"Spell design: at risk at $t$, 24 months follow-up & " + " & ".join(n0(fa.loc[c, "at risk at t (24m follow-up)"]) for c in "abcd") + r" \\",
     r"\quad $t\ge$ \cutDate{} and firm rated & " + " & ".join(n0(fa.loc[c, "t on/after cut-off, firm rated"]) for c in "abcd") + r" \\",
     r"\quad final N (complete controls) & " + " & ".join(n0(fa.loc[c, "final N (complete controls)"]) for c in "abcd") + r" \\",
     r"\quad firms & " + " & ".join(str(int(fa.loc[c, "firms"])) for c in "abcd") + r" \\",
     r"\quad share Delayed (\%) & " + " & ".join(f"{100 * fa.loc[c, 'share Delayed']:.1f}" for c in "abcd") + r" \\",
     r"\quad mean exit within 24 months (pp) & " + " & ".join(f"{fa.loc[c, 'mean exit 24m (pp)']:.1f}" for c in "abcd") + r" \\",
     r"Hazard design: spells & " + " & ".join(n0(fa.loc[c, "D2 spells"]) for c in "abcd") + r" \\",
     r"\quad person-months (millions) & " + " & ".join(f"{fa.loc[c, 'D2 person-months'] / 1e6:.1f}" for c in "abcd") + r" \\",
     r"\quad firms & " + " & ".join(str(int(fa.loc[c, "D2 firms"])) for c in "abcd") + r" \\",
     r"\quad Delayed share of person-months (\%) & " + " & ".join(f"{100 * fa.loc[c, 'D2 delayed share of person-months']:.1f}" for c in "abcd") + r" \\\bottomrule\end{tabular}",
     r"\par\smallskip\parbox{\linewidth}{\footnotesize Common steps: spell panel at the 127 firms, starts 2010-01 to 2024-05: \panelSpells{} spells; estimation window (starts 2017-01 or later): \estSpells; mid-career (6--15 years of experience): \estMidSpells. The spell design uses estimation-window mid-career spells; the hazard design uses all mid-career spells starting 2010-01 to 2024-05, observed in months \cutMonth{} to 2024-12. \emph{Source:} authors' calculations, \texttt{outputs\_v11/tables/v8\_report\_inputs.xlsx}.}",
     r"\end{table}"]
open(f"{GEN}/tab_funnel.tex", "w").write("\n".join(L))

# index validation table
L = [r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3.5pt}", r"\caption{Validation of the candidate indices (construct only) and the old index}\label{tab:validation}",
     r"\begin{tabular}{p{4.4cm}*{6}{>{\centering\arraybackslash}p{1.55cm}}}\toprule", r"Index & AUC IT/ITES $>$ stable & Stable firms' mean pct. & Split-half & Year-to-year $\rho$ & $r$ promotions & $r$ job security \\\midrule"]
LAB = {"UOI8_A": "(a) equal-weight $z$-mean", "UOI8_B": "(b) first principal component", "UOI8_C": "(c) (a) + EB shrinkage \\textbf{(chosen)}"}
for cnd in ["UOI8_C", "UOI8_B", "UOI8_A"]:
    r = summ.loc[cnd]
    L.append(f"{LAB[cnd]} & {r.AUC_IT_above_stable:.2f} & {r.stable_mean_pct:.2f} & {r.spearman_brown:.2f} & {r.year_to_year_spearman:.2f} & {f2(r.r_promotions_rating)} & {f2(r.r_job_security_rating)}" + r" \\")
o = osan.loc["UOI-hat (v5-v7 main)"]; cc = S1["corr"]
L.append(r"\midrule Old UOI-hat (exit-fitted weights, 2017--26 reviews) & " + f"{o.AUC_IT_above_stable:.2f} & {o.stable_mean_pct:.2f} & -- & -- & {f2(cc.loc['UOI_hat', 'mean_rating_promotions'])} & {f2(cc.loc['UOI_hat', 'mean_rating_job_security'])}" + r" \\\bottomrule\end{tabular}")
L.append(r"\par\smallskip\parbox{\linewidth}{\footnotesize Candidates are computed on cumulative review windows ending on 1 January of each year 2018--2026 and the criteria averaged; this is only used to choose the formula. AUC = share of (IT/ITES firm, stable firm) pairs in which the IT/ITES firm ranks higher; stable = 7 public-sector firms + P\&G, Bosch, Maruti Suzuki. Split-half = Spearman--Brown reliability, even vs odd review months. Year-to-year $\rho$ = Spearman rank correlation of indices built from single, non-overlapping calendar years. Selection rule: lowest rank sum over the first four criteria. The old-index row uses all 2017--26 reviews (127 firms). \emph{Source:} authors' calculations, \texttt{Group13\_v11\_results.xlsx} sheets B2--B6, A3.}")
L.append(r"\end{table}")
open(f"{GEN}/tab_validation.tex", "w").write("\n".join(L))

# robustness (hazard, column 5)
var_order = list(dict.fromkeys(ROB.variant))
L = [r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3.5pt}", r"\caption{Robustness of the hazard design, column (5) (firm fixed effects): $\beta_2$ in pp per month}\label{tab:robust}",
     r"\begin{tabular}{p{6.4cm}*{4}{>{\centering\arraybackslash}p{2.1cm}}}\toprule", r"Variation & (a) & (b) & (c) & (d) \\\midrule"]
for v in var_order:
    g = ROB[(ROB.variant == v) & (ROB.column == COL_LABEL["col5"])].set_index("cell")
    L.append(v.replace("&", "\\&").replace(">=", "$\\ge$") + " & " + " & ".join(f"{f2(g.loc[c, 'b2'])}{st(g.loc[c, 'p_b2_onesided'])} ({f2(g.loc[c, 'se_b2'])})" for c in "abcd") + r" \\")
L.append(r"\midrule \multicolumn{5}{l}{\emph{$\beta_1$ (Delayed), pp per month}} \\")
for v in var_order:
    g = ROB[(ROB.variant == v) & (ROB.column == COL_LABEL["col5"])].set_index("cell")
    L.append(v.replace("&", "\\&").replace(">=", "$\\ge$") + " & " + " & ".join(f"{f2(g.loc[c, 'b1'])} ({f2(g.loc[c, 'se_b1'])})" for c in "abcd") + r" \\")
L.append(r"\bottomrule\end{tabular}")
L.append(r"\par\smallskip\parbox{\linewidth}{\footnotesize Coefficient (SE). SEs clustered by firm except in the ``by person'' row. Stars on $\beta_2$ as in Table~\ref{tab:spell_a} (one-sided, $H_1{:}\ \beta_2>0$); a negative $\beta_2$ never earns stars. The ``excluding open spells'' row conditions on the outcome and is shown for completeness only. \emph{Source:} authors' calculations, \texttt{outputs\_v11/tables/v8\_report\_inputs.xlsx}, sheet robustness\_D2.}")
L.append(r"\end{table}")
open(f"{GEN}/tab_robust.tex", "w").write("\n".join(L))

# complementarity
L = [r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3.5pt}", r"\caption{Complements or substitutes? 2 $\times$ 2 cross-difference, High vs Low UOI $\times$ Delayed}\label{tab:comp}",
     r"\begin{tabular}{p{2.0cm}p{4.2cm}*{4}{>{\centering\arraybackslash}p{2.0cm}}}\toprule", r"Design & Specification & (a) & (b) & (c) & (d) \\\midrule"]
for dz, unit in (("D0c spell (pp, 24m)", "Spell (pp)"), ("D2 hazard (pp/month)", "Hazard (pp/month)")):
    for sp_ in ["(i) no controls (raw 2 x 2)", "(ii) + individual & job", "(iii) as column 4", "(iv) + firm FE"]:
        g = COMP[(COMP.design == dz) & (COMP.spec == sp_)].set_index("cell")
        fmt = f1 if dz.startswith("D0c") else f2
        L.append(f"{unit if sp_.startswith('(i)') else ''} & {spname(sp_)} & " + " & ".join(f"{fmt(g.loc[c, 'cross_diff'])} ({fmt(g.loc[c, 'se'])})" for c in "abcd") + r" \\")
    g = COMP[(COMP.design == dz) & (COMP.spec == "(iv) + firm FE")].set_index("cell")
    L.append(r" & wild $p$ (two-sided), spec.\ (iv) & " + " & ".join(pv(g.loc[c, "p_wild_two"]) for c in "abcd") + r" \\")
    L.append(r" & \textbf{Verdict}, spec.\ (iv) & " + " & ".join(g.loc[c, "verdict"].replace("not distinguishable from additive", "additive") for c in "abcd") + r" \\" + ("\\midrule" if dz.startswith("D0c") else "\\bottomrule"))
L.append(r"\end{tabular}")
L.append(r"\par\smallskip\parbox{\linewidth}{\footnotesize Cross-difference $[Y(1,1)-Y(0,1)]-[Y(1,0)-Y(0,0)]$, where $Y(D,H)$ is the exit outcome for Delayed $=D$ and High UOI $=H$ (rating above the median of the sample's firms); estimated as the Delayed $\times$ High coefficient (clustered SE). Spec.\ (i) equals the raw difference of cell means. Verdict: complements if positive with one-sided $p<0.05$, substitutes if negative with $p<0.05$ for the opposite one-sided test, otherwise additive. \emph{Source:} authors' calculations, \texttt{v8\_report\_inputs.xlsx}, sheet complementarity.}")
L.append(r"\end{table}")
open(f"{GEN}/tab_comp.tex", "w").write("\n".join(L))
cv = COMP[COMP.spec == "(iv) + firm FE"]
mac("compSpellVerdicts", ", ".join(f"({r.cell}) {r.verdict.replace('not distinguishable from additive', 'additive')}" for _, r in cv[cv.design.str.startswith('D0c')].iterrows()))
mac("compHzVerdicts", ", ".join(f"({r.cell}) {r.verdict.replace('not distinguishable from additive', 'additive')}" for _, r in cv[cv.design.str.startswith('D2')].iterrows()))
mac("compHzMin", f2(cv[cv.design.str.startswith("D2")].cross_diff.min())); mac("compHzMax", f2(cv[cv.design.str.startswith("D2")].cross_diff.max()))


r5 = ROB[ROB.column == COL_LABEL["col5"]]
def rng(mask, col="b2"):
    v = r5[mask][col]; return f"{f2(v.min())} to {f2(v.max())}"
V = r5.variant
mac("robPFifty", rng(V == "P50 threshold")); mac("robPNinety", rng(V == "P90 threshold"))
mac("robAlt", rng(V.str.startswith("alternative"))); mac("robOther", rng(V.isin(["one spell per person (earliest)", "SE clustered by person"]) | V.str.startswith("months")))
mac("robOpen", rng(V.str.startswith("excluding")))
nw = r5[~V.str.startswith("excluding")].p_b2_wild_two.dropna()
mac("robWildMin", f"{nw.min():.2f}"); mac("robWildMax", f"{nw.max():.2f}")
mac("robBoneOpen", rng(V.str.startswith("excluding"), "b1"))
op = r5[V.str.startswith("excluding")]
mac("robOpenPoneMin", f"{op.p_b2_onesided.min():.3f}"); mac("robOpenPoneMax", f"{op.p_b2_onesided.max():.3f}")
mac("robOpenWildMin", f"{op.p_b2_wild_two.min():.2f}"); mac("robOpenWildMax", f"{op.p_b2_wild_two.max():.2f}")
d1w = MAIN[(MAIN.design == "D1") & MAIN.col.isin(["col4", "col5"]) & (MAIN.uoi_version == "UOI-8 chosen")]
mac("dOneWildMin", f"{d1w.p_b2_wild_onesided.min():.3f}")
mac("compHzWildMin", f"{cv[cv.design.str.startswith('D2')].p_wild_two.min():.2f}"); mac("compHzWildMax", f"{cv[cv.design.str.startswith('D2')].p_wild_two.max():.2f}")
mac("compSpMin", f1(COMP[COMP.design.str.startswith('D0c')].cross_diff.min())); mac("compSpMax", f1(COMP[COMP.design.str.startswith('D0c')].cross_diff.max()))
mac("compSpSEMin", f1(COMP[COMP.design.str.startswith('D0c')].se.min()))

with open(f"{GEN}/numbers.tex", "w") as fh:
    for k, v in M.items():
        assert k.isalpha(), k
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(f"wrote {len(M)} macros and tables to {GEN}")
