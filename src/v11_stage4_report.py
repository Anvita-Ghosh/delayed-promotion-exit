"""v8 Stage 4: Excel workbook (index tables, validation, regression tables, old-vs-new comparison), the slide-ready
scatter (with non-overlapping labels), results_summary_v11.md and slide_numbers_v11.md. Numbers are read from the stage
pickles; old (v7) numbers from outputs/v7/data (read only)."""
import sys
sys.path.insert(0, "src")
from v11_common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from v5_common import STYLE, BLUE, RED, GREY

Tee("stage4_report")
plt.rcParams.update(STYLE)
S1 = pd.read_pickle(f"{DAT}/stage1.pkl"); S2 = pd.read_pickle(f"{DAT}/stage2.pkl"); S3 = pd.read_pickle(f"{DAT}/stage3.pkl")
CH = json.load(open(f"{LOG}/index_choice.json")); SL = json.load(open(f"{LOG}/slide_index_numbers.json"))
CHOSEN, ALT = CH["chosen"], CH["alternative"]
LAB = {"UOI8_A": "UOI-8 (a)", "UOI8_B": "UOI-8 (b)", "UOI8_C": "UOI-8 (c)"}
SP, HZ = S3["SP"], S3["HZ"]
ALL = pd.concat([SP, HZ], ignore_index=True)
V7D2 = pd.read_pickle("outputs/v7/data/results_d2_lpm.pkl"); V7D2 = V7D2[V7D2.window.str.startswith("main")]
V7SP = pd.read_pickle("outputs/v7/data/results_spell_designs.pkl"); V7SP = V7SP[V7SP.design.isin(["D0c", "D1"]) & ~V7SP.window.str.startswith("full")]
V7 = pd.concat([V7D2, V7SP], ignore_index=True)


# ------------------------------------------------------------------------------------------------ scatter, no overlaps
def repel(ax, texts, iters=300):
    fig = ax.figure; fig.canvas.draw(); r = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    for _ in range(iters):
        moved = False
        bbs = [t.get_window_extent(r).expanded(1.05, 1.15) for t in texts]
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                if bbs[i].overlaps(bbs[j]):
                    dy = 3 if bbs[i].y0 >= bbs[j].y0 else -3
                    for t, s in ((texts[i], dy), (texts[j], -dy)):
                        x, y = ax.transData.transform(t.get_position()); t.set_position(inv.transform((x, y + s)))
                    moved = True
        if not moved:
            break


ref = S2["REF"]
fig, ax = plt.subplots(figsize=(12.8, 7.2))
mid = ref.iloc[15:-15]
ax.scatter(mid.m_p, mid.m_s, s=14, color="#d0d0d0", label=f"other {len(mid)} firms", zorder=1)
texts = []
for g, colr, dd in (("highest", RED, ref.head(15)), ("lowest", BLUE, ref.tail(15))):
    ax.scatter(dd.m_p, dd.m_s, s=50, color=colr, label=f"{g} 15 on {LAB[CHOSEN]}", zorder=3, edgecolor="white", linewidth=1)
    for _, rr in dd.iterrows():
        t = ax.text(rr.m_p + 0.012, rr.m_s, rr.firm_key.strip()[:24], fontsize=8, color="#333333", va="center")
        texts.append(t)
repel(ax, texts)
for t, (_, rr) in zip(texts, pd.concat([ref.head(15), ref.tail(15)]).iterrows()):
    ax.plot([rr.m_p, t.get_position()[0]], [rr.m_s, t.get_position()[1]], color="#bbbbbb", lw=.5, zorder=2)
ax.set_xlabel(f"Mean promotions rating, {SL['pre_label']} (1-5)"); ax.set_ylabel(f"Mean job-security rating, {SL['pre_label']} (1-5)")
ax.set_title(f"Promotions vs job-security rating ({SL['pre_label']})\nN = {len(ref)} firms; r = {SL['r_promotions_vs_security_ref']:.2f}; "
             "most up-or-out = low on both (bottom-left)", loc="left")
ax.legend(frameon=False, loc="upper left"); savefig(fig, "v8_scatter_promo_vs_security.png"); plt.close(fig)

# coefficient comparison figure: column 5 (firm FE), old v7 vs new v8, by design and cell
cmp_rows = []
for design in ("D2", "D0c", "D1"):
    for cell in "abcd":
        for col in ("col4", "col5"):
            new = ALL[(ALL.design == design) & (ALL.cell == cell) & (ALL.col == col) & (ALL.uoi_version == "UOI-8 chosen")].iloc[0]
            br = ALL[(ALL.design == design) & (ALL.cell == cell) & (ALL.col == col) & ALL.uoi_version.str.contains("bridge")].iloc[0]
            old = V7[(V7.design == design) & (V7.cell == cell) & (V7.col == col)].iloc[0]
            cmp_rows.append({"design": design, "cell": cell, "column": COL_LABEL[col], "unit": new.unit,
                             "b1_v7": old.b1, "se_b1_v7": old.se_b1, "b1_bridge_oldidx_newsample": br.b1, "b1_v8": new.b1, "se_b1_v8": new.se_b1,
                             "p_b1_v8": new.p_b1, "p_b1_wild_v8": new.p_b1_wild,
                             "b2_v7": old.b2, "se_b2_v7": old.se_b2, "b2_bridge_oldidx_newsample": br.b2, "b2_v8": new.b2, "se_b2_v8": new.se_b2,
                             "p_b2_two_v8": new.p_b2_two, "p_b2_wild_two_v8": new.p_b2_wild_two, "p_b2_onesided_v8": new.p_b2_onesided,
                             "p_b2_wild_onesided_v8": new.p_b2_wild_onesided,
                             "b1_sign_change": np.sign(old.b1) != np.sign(new.b1), "b2_sign_change": np.sign(old.b2) != np.sign(new.b2),
                             "N_v7": old.N, "N_v8": new.N, "firms_v8": new.firms})
CMP = pd.DataFrame(cmp_rows)
print(CMP.round(3).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.6), sharey=True)
c5 = CMP[(CMP.design == "D2") & (CMP.column == COL_LABEL["col5"])]
for ax, b in zip(axes, ("b1", "b2")):
    y = np.arange(4)
    ax.errorbar(c5[f"{b}_v7"], y + .12, xerr=1.96 * c5[f"se_{b}_v7"], fmt="o", color=GREY, label="v7 (old UOI-hat)", capsize=3)
    ax.errorbar(c5[f"{b}_v8"], y - .12, xerr=1.96 * c5[f"se_{b}_v8"], fmt="o", color=BLUE, label=f"v8 ({LAB[CHOSEN]}, leak-free)", capsize=3)
    ax.axvline(0, color="black", lw=.8); ax.set_yticks(y); ax.set_yticklabels([f"cell ({c})" for c in "abcd"])
    ax.set_xlabel(f"{b} (pp per month), 95% CI, firm-clustered"); ax.set_title({"b1": "b1: Delayed", "b2": "b2: Delayed x UOI"}[b], loc="left")
axes[0].invert_yaxis(); axes[1].legend(frameon=False, loc="lower right")
fig.suptitle("Primary hazard design D2, column (5) firm FE: old vs leak-free index", x=0.01, ha="left")
savefig(fig, "v8_b1_b2_old_vs_new_D2.png"); plt.close(fig)


# ------------------------------------------------------------------------------------------------ regression tables
def reg_table(design, cell, idx_label="UOI-8"):
    g = ALL[(ALL.design == design) & (ALL.cell == cell) & ~ALL.uoi_version.str.contains("bridge")].set_index("col").loc[COLS]
    dec = "0.00" if design == "D2" else "0.0"
    recs = [("b1 Delayed", "b1", dec), ("(SE b1)", "se_b1", f'"("{dec}")"'), ("p(b1 = 0)", "p_b1", "0.000"), ("p wild (b1 = 0)", "p_b1_wild", "0.000"),
            ("b2 Delayed x UOI", "b2", dec), ("(SE b2)", "se_b2", f'"("{dec}")"'), ("p(b2 = 0)", "p_b2_two", "0.000"),
            ("p wild (b2 = 0)", "p_b2_wild_two", "0.000"), ("p one-sided (H1: b2 > 0)", "p_b2_onesided", "0.000"),
            ("p wild one-sided (H1: b2 > 0)", "p_b2_wild_onesided", "0.000"), ("b3 UOI", "b3", dec), ("(SE b3)", "se_b3", f'"("{dec}")"')]
    if design == "D2":
        recs += [("b1 implied 24m (pp)", "b1_24m_implied", "0.0"), ("b2 implied 24m (pp)", "b2_24m_implied", "0.0")]
    recs += [("Index", None, None), ("Individual controls", 0, None), ("Job controls", 1, None), ("Firm controls", 2, None),
             ("Industry FE", 3, None), ("Firm FE", 4, None),
             ("N (person-months)" if design == "D2" else "N (spells)", "N", "#,##0"), ("Firms (clusters)", "firms", "#,##0"),
             ("Mean outcome", "mean_exit", dec), ("Delayed share", "delayed_share", "0.000"), ("R2", "r2", "0.000")]
    out, fm = [], []
    for lab, key, f_ in recs:
        row = {"": lab}
        for col in COLS:
            r = g.loc[col]
            if key is None:
                v = r.uoi_version
            elif isinstance(key, int):
                v = r.controls[key]
            else:
                v = r[key]
            row[COL_LABEL[col]] = v
        out.append(row); fm.append(f_ or "General")
    df = pd.DataFrame(out)
    df.attrs["row_formats"] = fm
    df.attrs["desc"] = (f"{design} cell ({cell}) {CELL_DESC[cell.upper()]}; P75; {g.iloc[0].unit}; {g.iloc[0].window}; "
                        f"columns (1)-(5) {LAB[CHOSEN]}, column (6) {LAB[ALT]}; firm-clustered CRV1, WCR wild bootstrap 9,999")
    return df


def tbl(df, desc):
    df = df.copy(); df.attrs["desc"] = desc; return df


sheets = [
    ("A1_old_top_bottom15", tbl(S1["top_bottom"], "old indices: top/bottom 15 firms (pooled 2017-26 reviews)"), "table"),
    ("A2_old_correlations", tbl(S1["corr"].reset_index().rename(columns={"index": "variable"}), "Pearson correlations, old indices, raw inputs, share Delayed (127 firms)"), "table"),
    ("A3_old_sanity", tbl(S1["sanity"], "construct sanity of the old indices (percentile, 1 = most up-or-out)"), "table"),
    ("A4_leak_inventory", tbl(S1["leak"], "what leaks in each old index / control"), "table"),
    ("B1_vintage_info", tbl(S2["INFO"], "per cut-off: firms, PC1 loadings / variance share, EB reliabilities"), "table"),
    ("B2_sanity", tbl(S2["SAN"], "ranking sanity by cut-off (stable = 7 PSUs + P&G, Bosch, Maruti; IT/ITES list in code)"), "table"),
    ("B3_split_half", tbl(S2["REL"], "split-half reliability: even vs odd review months, same construction"), "table"),
    ("B4_rank_stability", tbl(S2["STAB"], "year-to-year rank stability: single-year (non-overlapping) and cumulative vintages"), "table"),
    ("B5_corr_ratings", tbl(S2["CR"], "correlation of each candidate with the raw pre-cut-off ratings / keyword share"), "table"),
    ("B6_selection", tbl(S2["SUMM"].drop(columns="tiebreak").reset_index().assign(rule=S2["RULE"]), "selection rule and averaged criteria"), "table"),
    ("B7_top_bottom15", tbl(S2["TOPBOT"], f"{LAB[CHOSEN]} top/bottom 15, the single firm rating ({SL['pre_label']})"), "table"),
    ("B8_ref_all_firms", tbl(S2["REF"][["rank", "firm_key", "naics2", "psu_flag", "UOI8_A", "UOI8_B", "UOI8_C", "m_p", "m_s", "m_c", "n_rev",
                                         "UOI_hat", "old_rank_UOI_hat", "share_delayed_P75_a"]], f"all firms: the single rating ({SL['pre_label']}) used in every regression"), "table"),
    ("B9_vintages_Jan", tbl(S2["WIDE"][["cut_off", "firm_key", "UOI8_A", "UOI8_B", "UOI8_C", "m_p", "m_s", "m_c", "n_rev"]], "every firm at each Jan 1 cut-off 2018-2026"), "table"),
]
for design in ("D2", "D0c", "D1"):
    for cell in "abcd":
        sheets.append((f"C_{design}_{cell}", reg_table(design, cell), "reg"))
sheets += [("D1_old_vs_new", tbl(CMP, "columns 4-5: v7 (old UOI-hat, v7 sample) vs bridge (old UOI-hat, v8 sample) vs v8; sign-change flags"), "table"),
           ("D2_all_results_long", tbl(ALL.drop(columns=["controls"]), "every v8 regression, long format"), "table"),
           ("D3_leak_checks", tbl(S3["LEAK"], "spell designs: index cut-off vs t"), "table"),
           ("D4_D2_coverage", tbl(S3["COVER"], "D2 person-months kept after requiring a pre-cut-off index value"), "table"),
           ("E_slide_numbers", tbl(pd.DataFrame([{"item": k, "value": v} for k, v in SL.items()]), "slide-ready numbers"), "table")]
README = f"""Group 13 - v8 results: leak-free Up-or-Out Index (UOI-8, ONE rating per firm) and the re-run regression suite.
Index: {LAB[CHOSEN]} = {CAND_DESC[CHOSEN]}; column (6) uses {LAB[ALT]} = {CAND_DESC[ALT]}.
Inputs: promotions rating, job-security rating, dislikes-text keyword share (19 v5 keywords). Only reviews dated before the cut-off;
{CH["pre_period"]} No exit/tenure input.
Minimum {MIN_N} promotions ratings before the cut-off. Standardised across firms within each cut-off.
Labels: b1 = Delayed, b2 = Delayed x UOI, b3 = UOI. Cells (a) firm x level x family, (b) firm x level, (c) firm x family, (d) family x level.
Designs: D2 primary (person-month hazard, months {cut_label(CH["fixed_cut"])[:7]}..2024-12, pp per month), D0c (v6 window, corrected exit, 24-month exit, pp),
D1 (landmark at t, t in 2017-2024, open spells dropped - outcome-conditioned, see v7)."""
write_book(f"{OUT}/Group13_v11_results.xlsx", sheets, README)


# ------------------------------------------------------------------------------------------------ markdown
def fmt(x, d=2):
    return "" if pd.isna(x) else f"{x:,.{d}f}"


def pv(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


san = S2["SAN"]; sref = san[san.reference].set_index("candidate")
summ = S2["SUMM"]
old_san = S1["sanity"].set_index("index")
d2 = CMP[CMP.design == "D2"]
lines = [f"# Results Summary — v8 Build (leak-free Up-or-Out Index)", "",
         f"All numbers come from `outputs_v11/Group13_v11_results.xlsx` and `outputs_v11/logs/`. Code: `src/v8_*.py`. Index chosen by a construct-only rule fixed before any regression (`logs/index_choice.json`, {CH['decided_at']}).", "",
         "## 1 What leaked in the old indices", "",
         "| index / control | input | what leaks |", "|---|---|---|"]
for _, r in S1["leak"].iterrows():
    lines.append(f"| {r.index_or_control} | {r.input} | {r['what leaks']} |")
lines += ["", f"The ranking problem has one main cause: the UOI-hat step-1 weights were fitted to exits, which made it almost entirely reverse job security (r = {S1['corr'].loc['UOI_hat','mean_rating_job_security']:.2f}). So TCS (percentile {old_san.loc['UOI-hat (v5-v7 main)','TCS_pct']:.3f}) and Infosys ({old_san.loc['UOI-hat (v5-v7 main)','Infosys_pct']:.3f}) ranked among the *least* up-or-out firms, while SBI sat at {old_san.loc['UOI-hat (v5-v7 main)','SBI_pct']:.3f}. In 1 − AUC terms, UOI-hat put a stable firm above an IT/ITES firm in {1-old_san.loc['UOI-hat (v5-v7 main)','AUC_IT_above_stable']:.1%} of pairs.",
          "", f"**One rating per firm.** The reviews start on 2017-01-07, so a 2010–16 pre-period does not exist. Each firm gets ONE time-invariant rating from a fixed review pre-period: {CH['pre_period']}", "",
          "## 2 The new index", "",
          f"Candidates (each standardised across firms within its cut-off, ≥ {MIN_N} pre-cut-off promotions ratings):", ""]
for c in CANDS:
    lines.append(f"- **{LAB[c]}**: {CAND_DESC[c]}")
lines += ["", "Validation used to choose the formula (each formula computed on cumulative review windows ending Jan 1 of each year 2018–2026, then averaged; this is only a validation device, the final index is the single pre-period rating):", "",
          "| candidate | AUC IT/ITES > stable | stable firms' mean percentile | private − PSU bank percentile | split-half (Spearman-Brown) | year-to-year rank ρ | r with promotions rating | r with job-security rating | rank sum |",
          "|---|---|---|---|---|---|---|---|---|"]
for c, r in summ.iterrows():
    lines.append(f"| {LAB[c]}{' **(chosen)**' if c == CHOSEN else (' (col 6)' if c == ALT else '')} | {r.AUC_IT_above_stable:.3f} | {r.stable_mean_pct:.3f} | {r.pvt_minus_psu_bank_pct:.3f} | {r.spearman_brown:.3f} | {r.year_to_year_spearman:.3f} | {r.r_promotions_rating:.2f} | {r.r_job_security_rating:.2f} | {r.rank_sum:.0f} |")
lines += ["", f"Selection rule: {S2['RULE']}", "",
          f"**How it differs from UOI-hat:** equal weights instead of exit-fitted weights, so promotions rating and keyword share count as much as job security; shrinkage toward the sector mean for thin firms; one rating per firm from pre-period reviews only. For the final rating ({SL['pre_label']}, {SL['n_firms_ref']} firms, {SL['n_reviews_ref']:,} reviews), r(new, old UOI-hat) = {SL['r_new_vs_old_UOI_hat']:.2f}. The new index correlates {SL['r_index_vs_promotions_ref']:.2f} with the promotions rating, {SL['r_index_vs_security_ref']:.2f} with job security and {SL['r_index_vs_keyword_ref']:.2f} with the keyword share. Sanity of the final rating: the 10 stable firms sit at mean percentile {sref.loc[CHOSEN,'stable_mean_pct']:.3f}; TCS is at {sref.loc[CHOSEN,'TCS_pct']:.2f}, Infosys {sref.loc[CHOSEN,'Infosys_pct']:.2f}, SBI {sref.loc[CHOSEN,'State Bank of India_pct']:.2f}, Maruti {sref.loc[CHOSEN,'Maruti Suzuki_pct']:.2f}, P&G {sref.loc[CHOSEN,'Procter & Gamble_pct']:.2f}, Bosch {sref.loc[CHOSEN,'Bosch_pct']:.2f}.", "",
          "## 3 Regression results with the new index", "",
          f"Every spell has t on or after {cut_label(CH['fixed_cut'])} (so the rating never sees a review written after t). Primary design D2 (person-month hazard): months {cut_label(CH['fixed_cut'])[:7]}..2024-12, pp per month. v7 = old UOI-hat, v7 sample (months 2017–2024). Bridge = old UOI-hat on the v8 sample.", "",
          "| cell | column | b1 v7 | b1 bridge | **b1 v8** (SE) | p / wild p | b2 v7 | b2 bridge | **b2 v8** (SE) | p two-sided / wild | one-sided p (H1: b2>0) / wild | sign change b1 / b2 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for _, r in d2.iterrows():
    lines.append(f"| ({r.cell}) | {r.column} | {fmt(r.b1_v7)} | {fmt(r.b1_bridge_oldidx_newsample)} | **{fmt(r.b1_v8)}** ({fmt(r.se_b1_v8)}) | {pv(r.p_b1_v8)} / {pv(r.p_b1_wild_v8)} | {fmt(r.b2_v7)} | {fmt(r.b2_bridge_oldidx_newsample)} | **{fmt(r.b2_v8)}** ({fmt(r.se_b2_v8)}) | {pv(r.p_b2_two_v8)} / {pv(r.p_b2_wild_two_v8)} | {pv(r.p_b2_onesided_v8)} / {pv(r.p_b2_wild_onesided_v8)} | {'YES' if r.b1_sign_change else 'no'} / {'YES' if r.b2_sign_change else 'no'} |")
lines += ["", "Spell designs (pp of the 24-month exit probability):", "",
          "| design | cell | column | b1 v7 | **b1 v8** (SE) | b2 v7 | b2 bridge | **b2 v8** (SE) | one-sided p / wild | sign change b1 / b2 |", "|---|---|---|---|---|---|---|---|---|---|"]
for _, r in CMP[CMP.design != "D2"].iterrows():
    lines.append(f"| {r.design} | ({r.cell}) | {r.column} | {fmt(r.b1_v7, 1)} | **{fmt(r.b1_v8, 1)}** ({fmt(r.se_b1_v8, 1)}) | {fmt(r.b2_v7, 2)} | {fmt(r.b2_bridge_oldidx_newsample, 2)} | **{fmt(r.b2_v8, 2)}** ({fmt(r.se_b2_v8, 2)}) | {pv(r.p_b2_onesided_v8)} / {pv(r.p_b2_wild_onesided_v8)} | {'YES' if r.b1_sign_change else 'no'} / {'YES' if r.b2_sign_change else 'no'} |")
nb1 = int(CMP.b1_sign_change.sum()); nb2 = int(CMP.b2_sign_change.sum())
lines += ["", f"**Sign changes vs v7** (columns 4–5, 24 comparisons): b1 {nb1}, b2 {nb2}." + ("" if nb1 + nb2 else " None."), ""]
c5 = d2[d2.column == COL_LABEL["col5"]]; c4 = d2[d2.column == COL_LABEL["col4"]]
cov = S3["COVER"]
def b2line(design):
    g = CMP[CMP.design == design]
    return "; ".join(f"({r.cell}) col {r.column[1]}: {r.b2_v8:+.2f} (wild 2-sided p {pv(r.p_b2_wild_two_v8)})" for _, r in g.iterrows())
d1 = CMP[CMP.design == "D1"]; d0 = CMP[CMP.design == "D0c"]
lines += ["## 4 Reading the results", "",
          f"- **b1 (Delayed), primary D2:** negative in every cell except (c), where it is about zero, and roughly half the v7 size. Column 5: {', '.join(f'({r.cell}) {r.b1_v8:+.2f}' for _, r in c5.iterrows())} pp/month (v7: {', '.join(f'{r.b1_v7:+.2f}' for _, r in c5.iterrows())}). The bridge rows (old UOI-hat on the same v8 sample) stay close to v7, so most of the change comes from the index. b1 is the delay effect at UOI = 0, i.e. at a firm with an average rating; a different index moves that reference firm. Sign changes vs v7: {int(d2.b1_sign_change.sum())}.",
          f"- **b2 (Delayed × UOI), primary D2:** negative in all cells and columns. Column 5: {', '.join(f'({r.cell}) {r.b2_v8:+.2f}' for _, r in c5.iterrows())} pp/month; firm-clustered p {', '.join(pv(r.p_b2_two_v8) for _, r in c5.iterrows())}, but wild-bootstrap p {', '.join(pv(r.p_b2_wild_two_v8) for _, r in c5.iterrows())}, so the negative sign is not robust to the bootstrap. The one-sided test of H2 (b2 > 0) never comes close. No sign change vs v7.",
          f"- **b2, D0c (v6 window, 24-month exit):** {b2line('D0c')}. Mixed signs, all indistinguishable from zero (v7 had small positives).",
          f"- **b2, D1 (landmark):** {b2line('D1')}. Positive and significant, larger than v7. D1 drops spells still open at the cut-off, i.e. it conditions on the outcome (v7 section 2), so it is not valid evidence for H2.",
          "- **Bottom line:** in the primary hazard design and in D0c there is no support for H2. The only positive b2 comes from D1, the outcome-conditioned design. In D2, delay is associated with lower monthly exit risk, and b2 < 0 points (not robustly) to that association being stronger in high-UOI firms, the opposite of H2.",
"", "## 5 Caveats and decisions", "",
          f"- **One rating per firm, fixed pre-period {SL['pre_label']}.** {SL['n_firms_ref']} of 127 firms have ≥ {MIN_N} promotions ratings in it; the other {127 - SL['n_firms_ref']} firms drop out of the regressions. Spells with t before {cut_label(CH['fixed_cut'])} are dropped ({1 - cov['spells with t >= cut-off'].sum() / cov['spells (all)'].sum():.1%} of D2 spells), because their rating would contain reviews written after t.",
          f"- **D2 window starts {cut_label(CH['fixed_cut'])[:7]}** (v7: 2017-01). The pre-period end was set by a construct-only rule (earliest Jan 1 cut-off with ≥ 95% firm coverage and split-half ≥ 0.90), not by looking at regressions.",
          "- **Construct groups were fixed in code before any candidate was computed:** stable = 7 PSUs + P&G, Bosch, Maruti; IT/ITES = 34 named IT-services/BPO firms; private vs PSU banks. Choosing these is a judgement call. They are listed in `src/v11_common.py`.",
          "- **Keyword list unchanged** (v5's 19 dislikes-text keywords), so the index was not tuned. The rating is standardised across firms within the pre-period.",
          "- **`log_review_volume`** now counts only pre-period reviews. **`log_firm_size`** (all-time crosswalk users) is unchanged and is the one remaining non-index control that uses post-t information (no outcome).",
          "- **Not re-run:** D0 (buggy v4 exit, kept only for comparison in v7), the D2 logit, D3 Cox, the robustness grid and the 2 × 2 complementarity tables. Column (6) now uses the runner-up leak-free candidate instead of UOI-2.",
          "- **Share Delayed** was read only after the index choice was written, for the slide number; exits and delay played no part in the choice.", ""]
pd.to_pickle({"CMP": CMP}, f"{DAT}/stage4.pkl")
tb = S2["TOPBOT"]
sl = ["# Slide numbers — v8 (leak-free UOI)", "",
      f"Index: **{LAB[CHOSEN]}**: {CAND_DESC[CHOSEN]}. One rating per firm from {SL['pre_label']} ({SL['n_reviews_ref']:,} reviews, {SL['n_firms_ref']} firms).", "",
      "## Top 15 (most up-or-out)", "", "| rank | firm | index | promotions | job security | keyword share | old UOI-hat rank |", "|---|---|---|---|---|---|---|"]
for _, r in tb[tb.group.str.startswith("top")].iterrows():
    sl.append(f"| {r['rank']} | {r.firm_key.strip()} | {r[CHOSEN]:.2f} | {r.promotions_rating_pre:.2f} | {r.job_security_rating_pre:.2f} | {r.keyword_share_pre:.3f} | {r.old_rank_UOI_hat} |")
sl += ["", "## Bottom 15 (least up-or-out)", "", "| rank | firm | index | promotions | job security | keyword share | old UOI-hat rank |", "|---|---|---|---|---|---|---|"]
for _, r in tb[~tb.group.str.startswith("top")].iterrows():
    sl.append(f"| {r['rank']} | {r.firm_key.strip()}{' (PSU)' if r.psu_flag else ''} | {r[CHOSEN]:.2f} | {r.promotions_rating_pre:.2f} | {r.job_security_rating_pre:.2f} | {r.keyword_share_pre:.3f} | {r.old_rank_UOI_hat} |")
sl += ["", "## Headline numbers", "",
       f"- Ratings scatter (promotions vs job security, pre-period): **r = {SL['r_promotions_vs_security_ref']:.2f}**, N = {SL['n_firms_ref']} firms (`figures/v8_scatter_promo_vs_security.png`).",
       f"- Firm-level r(index, share Delayed, cell (a) P75): **r = {SL['r_index_vs_share_delayed']:.2f}** (p = {SL['p_index_vs_share_delayed']:.3f}; Spearman {SL['spearman_index_vs_share_delayed']:.2f}; N = {SL['n_firms_share_delayed']}). Old UOI-hat: r = {SL['r_old_UOI_hat_vs_share_delayed']:.2f} (`figures/v8_uoi_vs_share_delayed.png`).",
       f"- r(new index, old UOI-hat) = {SL['r_new_vs_old_UOI_hat']:.2f}; r with promotions {SL['r_index_vs_promotions_ref']:.2f}, job security {SL['r_index_vs_security_ref']:.2f}, keyword share {SL['r_index_vs_keyword_ref']:.2f}.",
       f"- Validity: split-half (Spearman-Brown) {summ.loc[CHOSEN,'spearman_brown']:.2f}; year-to-year rank ρ {summ.loc[CHOSEN,'year_to_year_spearman']:.2f}; AUC (IT/ITES above stable firms) {summ.loc[CHOSEN,'AUC_IT_above_stable']:.2f} vs {old_san.loc['UOI-hat (v5-v7 main)','AUC_IT_above_stable']:.2f} for old UOI-hat.",
       f"- Primary D2, column (5) firm FE: b1 = {', '.join(f'({r.cell}) {r.b1_v8:+.2f}' for _, r in c5.iterrows())} pp/month; b2 = {', '.join(f'({r.cell}) {r.b2_v8:+.2f}' for _, r in c5.iterrows())} pp/month (`figures/v8_b1_b2_old_vs_new_D2.png`).",
       "", "Figures: `v8_uoi_ranking_top_bottom15.png`, `v8_scatter_promo_vs_security.png`, `v8_uoi_vs_share_delayed.png`, `v8_old_vs_new_index.png`, `v8_b1_b2_old_vs_new_D2.png`."]
open(f"{OUT}/slide_numbers_v11.md", "w").write("\n".join(sl) + "\n")
open(f"{OUT}/results_summary_v11.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
save_checks("stage4")
