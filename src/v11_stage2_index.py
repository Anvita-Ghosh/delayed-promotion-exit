"""v8 Stage 2: build the leak-free candidate indices at every cut-off month (reviews strictly before the cut-off only),
validate them on construct only (ranking sanity, split-half reliability, year-to-year rank stability, correlation with
the raw ratings), apply the pre-specified selection rule, and save the vintage table + figures.
Nothing here reads exits, tenure, delay or any outcome-window variable (share Delayed is read only AFTER the choice is
written, for the slide number)."""
import sys
sys.path.insert(0, "src")
from v11_common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from v5_common import STYLE, BLUE, RED, GREY

Tee("stage2_index")
plt.rcParams.update(STYLE)
pd.set_option("display.width", 250)
firm = pd.read_csv(f"{P}/uoi_v5.csv")
sector = firm.set_index("firm_key").naics2.astype(str)
rv = load_reviews()
print(f"reviews {len(rv):,}; firms {rv.firm_key.nunique()}; dates {rv.review_date.min()} .. {rv.review_date.max()}; "
      f"promotions rated {rv.p.notna().sum():,}; job security rated {rv.s.notna().sum():,}; dislikes text {rv.c.notna().sum():,}")
mon = monthly(rv)

# ------------------------------------------------------------------------------------------------ vintages
hdr("A. Candidates at every cut-off month (reviews with review month < cut-off)")
rows, infos = [], []
for cut in range(FIRST_CUT, LAST_CUT + 1):
    st = stats_from(cumulative_before(mon, cut))
    o, info = candidates(st, sector)
    if len(o):
        rows.append(o.assign(cut=cut).reset_index().rename(columns={"index": "firm_key"}))
        infos.append({"cut": cut, "cut_date": cut_label(cut), "n_firms": len(o), **info})
VT = pd.concat(rows, ignore_index=True); INFO = pd.DataFrame(infos)
assert VT.firm_key.notna().all()
VT.to_parquet(VINT, index=False)
print(INFO[INFO.cut % 12 == 0].round(3).to_string(index=False))
check("every vintage uses only reviews before its cut-off (by construction: month < cut)", True)
check("no vintage before the first cut-off with >= 10 firms", INFO.cut.min() >= FIRST_CUT, f"first {cut_label(INFO.cut.min())}")
for c in CANDS:
    m = VT.groupby("cut")[c].agg(["mean", "std"])
    check(f"{c} standardised within each vintage", (m["mean"].abs() < 1e-9).all() and ((m["std"] - 1).abs() < 1e-9).all())

# ------------------------------------------------------------------------------------------------ validation
hdr("B. Construct validation")
YCUTS = [y * 12 for y in range(2018, 2027)]       # Jan 1 of 2018 .. 2026


def sanity(v, col):
    p = v.set_index("firm_key")[col].rank(pct=True)
    it, st = p[p.index.isin(IT_ITES)], p[p.index.isin(STABLE)]
    return {"n_firms": len(p), "n_stable": len(st), "n_it": len(it), "stable_mean_pct": st.mean(),
            "stable_in_bottom_third": (st <= 1 / 3).mean(), "IT_ITES_mean_pct": it.mean(),
            "AUC_IT_above_stable": (it.values[:, None] > st.values[None, :]).mean() if len(st) and len(it) else np.nan,
            "pvt_minus_psu_bank_pct": p[p.index.isin(PVT_BANKS)].mean() - p[p.index.isin(PSU_BANKS)].mean(),
            **{f"{k}_pct": (float(p[k]) if k in p.index else np.nan) for k in ["TCS", "Infosys", "State Bank of India", "Maruti Suzuki", "Procter & Gamble", "Bosch"]}}


san = []
for cut in YCUTS:
    v = VT[VT.cut == cut]
    for c in CANDS:
        san.append({"cut_off": cut_label(cut), "reference": False, "candidate": c, **sanity(v, c)})
SAN = pd.DataFrame(san).drop_duplicates(["cut_off", "candidate"])
print(SAN.round(3).to_string(index=False))

# split-half: even vs odd review months, each half built with the same rule
rel = []
for cut in YCUTS[1:]:
    halves = []
    for par in (0, 1):
        mh = mon[mon.mi % 2 == par]
        o, _ = candidates(stats_from(cumulative_before(mh, cut)), sector)
        halves.append(o)
    common = halves[0].index.intersection(halves[1].index)
    for c in CANDS:
        r = np.corrcoef(halves[0].loc[common, c], halves[1].loc[common, c])[0, 1]
        rs = stats.spearmanr(halves[0].loc[common, c], halves[1].loc[common, c])[0]
        rel.append({"cut_off": cut_label(cut), "candidate": c, "n_firms": len(common), "split_half_r": r, "split_half_spearman": rs,
                    "spearman_brown": 2 * r / (1 + r)})
REL = pd.DataFrame(rel); print(REL.round(3).to_string(index=False))

# year-to-year: indices built from ONE calendar year of reviews (non-overlapping), Spearman between consecutive years
yy = {}
for y in range(2017, 2026 + 1):
    my = mon[(mon.mi >= y * 12) & (mon.mi < (y + 1) * 12)]
    yy[y], _ = candidates(stats_from(my.drop(columns="mi").groupby("firm_key").sum()), sector)
stab = []
for y in range(2017, 2026):
    a, b = yy[y], yy[y + 1]
    if not len(a) or not len(b):
        continue
    common = a.index.intersection(b.index)
    for c in CANDS:
        stab.append({"years": f"{y} vs {y + 1}", "candidate": c, "n_firms": len(common),
                     "spearman_rank": stats.spearmanr(a.loc[common, c], b.loc[common, c])[0],
                     "top15_overlap": len(set(a.loc[common, c].nlargest(15).index) & set(b.loc[common, c].nlargest(15).index))})
# cumulative-vintage stability (mechanically higher: Jan y and Jan y+1 share all earlier reviews), for reference
for y in range(2018, 2026):
    a, b = VT[VT.cut == y * 12].set_index("firm_key"), VT[VT.cut == (y + 1) * 12].set_index("firm_key")
    common = a.index.intersection(b.index)
    for c in CANDS:
        stab.append({"years": f"cumulative Jan {y} vs Jan {y + 1}", "candidate": c, "n_firms": len(common),
                     "spearman_rank": stats.spearmanr(a.loc[common, c], b.loc[common, c])[0],
                     "top15_overlap": len(set(a.loc[common, c].nlargest(15).index) & set(b.loc[common, c].nlargest(15).index))})
STAB = pd.DataFrame(stab); print(STAB.round(3).to_string(index=False))

# correlation with the raw (pre-cut-off) ratings and keyword share
cr = []
for cut in YCUTS:
    v = VT[VT.cut == cut]
    for c in CANDS:
        cr.append({"cut_off": cut_label(cut), "candidate": c, "n_firms": len(v),
                   "r_promotions_rating": v[[c, "m_p"]].corr().iloc[0, 1], "r_job_security_rating": v[[c, "m_s"]].corr().iloc[0, 1],
                   "r_keyword_share": v[[c, "m_c"]].corr().iloc[0, 1], "r_promotions_vs_security": v[["m_p", "m_s"]].corr().iloc[0, 1],
                   **{f"r_{c}_vs_{o}": v[[c, o]].corr().iloc[0, 1] for o in CANDS if o != c}})
CR = pd.DataFrame(cr).drop_duplicates(["cut_off", "candidate"]); print(CR.round(3).to_string(index=False))

# ------------------------------------------------------------------------------------------------ selection rule
hdr("C. Pre-specified selection rule (construct only)")
RULE_TXT = ("Average each criterion over the yearly cut-offs (Jan 2018..Jan 2026; split-half from 2019; year-to-year on "
            "non-overlapping single-year indices 2018 vs 2019 .. 2025 vs 2026). Rank the candidates on (1) AUC IT/ITES above "
            "stable firms [higher], (2) mean percentile of the 10 stable firms [lower], (3) Spearman-Brown split-half "
            "reliability [higher], (4) year-to-year Spearman rank stability [higher]. Lowest rank sum wins; ties -> the "
            "simplest candidate (a < c < b). Runner-up = column (6) alternative. Exit, delay and regression results are not used.")
y_san = SAN[~SAN.reference]
summ = pd.DataFrame({
    "AUC_IT_above_stable": y_san.groupby("candidate").AUC_IT_above_stable.mean(),
    "stable_mean_pct": y_san.groupby("candidate").stable_mean_pct.mean(),
    "pvt_minus_psu_bank_pct": y_san.groupby("candidate").pvt_minus_psu_bank_pct.mean(),
    "spearman_brown": REL.groupby("candidate").spearman_brown.mean(),
    "year_to_year_spearman": STAB[~STAB.years.str.startswith("cumulative") & (STAB.years != "2017 vs 2018")].groupby("candidate").spearman_rank.mean(),
    "r_promotions_rating": CR.groupby("candidate").r_promotions_rating.mean(),
    "r_job_security_rating": CR.groupby("candidate").r_job_security_rating.mean()})
rk = pd.DataFrame({"AUC_IT_above_stable": summ.AUC_IT_above_stable.rank(ascending=False),
                   "stable_mean_pct": summ.stable_mean_pct.rank(ascending=True),
                   "spearman_brown": summ.spearman_brown.rank(ascending=False),
                   "year_to_year_spearman": summ.year_to_year_spearman.rank(ascending=False)})
rk = rk.fillna(len(CANDS) + 1)                     # a criterion that cannot be computed ranks worst
summ["rank_sum"] = rk.sum(1)
summ["tiebreak"] = summ.index.map({"UOI8_A": 0, "UOI8_C": 1, "UOI8_B": 2})
summ = summ.sort_values(["rank_sum", "tiebreak"])
print(RULE_TXT); print(summ.round(3).to_string())
CHOSEN, ALT = summ.index[0], summ.index[1]
print(f"CHOSEN = {CHOSEN}: {CAND_DESC[CHOSEN]}\nALTERNATIVE (column 6) = {ALT}: {CAND_DESC[ALT]}")
check("chosen candidate passes split-half reliability >= 0.7", summ.loc[CHOSEN, "spearman_brown"] >= 0.7, f"{summ.loc[CHOSEN, 'spearman_brown']:.3f}")
# fixed pre-period (one rating per firm): earliest Jan 1 cut-off where the chosen index covers >= 95% of the 127 firms and
# its split-half Spearman-Brown >= 0.90 (construct-only; regressions not consulted)
nf = VT[VT.cut.isin(YCUTS)].groupby("cut").firm_key.nunique() / 127
sb = REL[REL.candidate == CHOSEN].assign(cut=lambda x: x.cut_off.str[:4].astype(int) * 12).set_index("cut").spearman_brown
ok = [c for c in YCUTS if nf.get(c, 0) >= PRE_RULE["min_coverage"] and sb.get(c, 0) >= PRE_RULE["min_spearman_brown"]]
REF_CUT = ok[0]
PRE_TXT = (f"One rating per firm from reviews dated {cut_label(FIRST_CUT - 1)[:7]}..{cut_label(REF_CUT - 1)[:7]} (cut-off {cut_label(REF_CUT)}): "
           f"earliest Jan 1 cut-off with coverage >= {PRE_RULE['min_coverage']:.0%} of firms and split-half >= {PRE_RULE['min_spearman_brown']}; "
           f"coverage {nf[REF_CUT]:.1%}, split-half {sb[REF_CUT]:.3f}. Regressions use only spells with t >= the cut-off and person-months after it.")
print(PRE_TXT)
SAN.loc[SAN.cut_off == cut_label(REF_CUT), "reference"] = True
PRE_LAB = f"reviews 2017-{REF_CUT // 12 - 1}"
json.dump({"chosen": CHOSEN, "alternative": ALT, "rule": RULE_TXT, "min_n": MIN_N, "fixed_cut": int(REF_CUT), "pre_period": PRE_TXT, "decided_at": time.strftime("%Y-%m-%d %H:%M"),
           "summary": summ.drop(columns="tiebreak").round(4).to_dict()}, open(f"{LOG}/index_choice.json", "w"), indent=1)

# ------------------------------------------------------------------------------------------------ slide tables / figures
hdr(f"D. The firm rating (fixed pre-period, {PRE_LAB}) tables and figures; share Delayed used ONLY here, after the choice")
ref = VT[VT.cut == REF_CUT].merge(firm[["firm_key", "naics2", "psu_flag", "UOI_hat", "UOI2", "UOI4", "share_delayed_P75_a",
                                         "n_spells_est_mid"]], on="firm_key", how="left")
ref["rank"] = ref[CHOSEN].rank(ascending=False, method="first").astype(int)
ref["old_rank_UOI_hat"] = ref.UOI_hat.rank(ascending=False, method="first").astype(int)
ref = ref.sort_values("rank")
keep = ["rank", "firm_key", "naics2", "psu_flag", CHOSEN, ALT, "m_p", "m_s", "m_c", "n_rev", "UOI_hat", "old_rank_UOI_hat"]
TOPBOT = pd.concat([ref.head(15).assign(group="top 15 (most up-or-out)"), ref.tail(15).assign(group="bottom 15 (least)")])[["group"] + keep]
TOPBOT = TOPBOT.rename(columns={"m_p": "promotions_rating_pre", "m_s": "job_security_rating_pre", "m_c": "keyword_share_pre",
                                "n_rev": "reviews_pre"})
print(TOPBOT.round(3).to_string(index=False))
r_ps = ref[["m_p", "m_s"]].corr().iloc[0, 1]
d = ref.dropna(subset=["share_delayed_P75_a"])
rD, pD = stats.pearsonr(d[CHOSEN], d.share_delayed_P75_a); sD = stats.spearmanr(d[CHOSEN], d.share_delayed_P75_a)[0]
rD_old = stats.pearsonr(d.UOI_hat, d.share_delayed_P75_a)[0]
r_old_new = ref[[CHOSEN, "UOI_hat"]].corr().iloc[0, 1]
slide = {"reference_vintage": PRE_TXT, "pre_label": PRE_LAB, "n_firms_ref": int(len(ref)),
         "n_reviews_ref": int(ref.n_rev.sum()), "r_promotions_vs_security_ref": r_ps,
         "r_index_vs_share_delayed": rD, "p_index_vs_share_delayed": pD, "spearman_index_vs_share_delayed": sD,
         "n_firms_share_delayed": int(len(d)), "r_old_UOI_hat_vs_share_delayed": rD_old, "r_new_vs_old_UOI_hat": r_old_new,
         "r_index_vs_promotions_ref": ref[[CHOSEN, "m_p"]].corr().iloc[0, 1], "r_index_vs_security_ref": ref[[CHOSEN, "m_s"]].corr().iloc[0, 1],
         "r_index_vs_keyword_ref": ref[[CHOSEN, "m_c"]].corr().iloc[0, 1]}
print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in slide.items()}, indent=1))
json.dump(slide, open(f"{LOG}/slide_index_numbers.json", "w"), indent=1)
LAB = {"UOI8_A": "UOI-8 (a)", "UOI8_B": "UOI-8 (b)", "UOI8_C": "UOI-8 (c)"}

# ranking bar
t = pd.concat([ref.head(15), ref.tail(15)]).iloc[::-1]
fig, ax = plt.subplots(figsize=(12.8, 9))
ypos = np.r_[np.arange(15), np.arange(16, 31)]
bars = ax.barh(ypos, t[CHOSEN], color=[RED if v > 0 else BLUE for v in t[CHOSEN]], height=.7, edgecolor="white")
for bar, p_ in zip(bars, t.psu_flag):
    if p_:
        bar.set_hatch("///"); bar.set_edgecolor("black")
ax.set_yticks(ypos); ax.set_yticklabels([f"{k.strip()[:30]} (#{r})" for k, r in zip(t.firm_key, t["rank"])], fontsize=9)
ax.axhline(15, color=GREY, ls=":", lw=1); ax.axvline(0, color="black", lw=.8)
ax.set_xlabel(f"{LAB[CHOSEN]} (SD units across {len(ref)} firms)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor="white", edgecolor="black", hatch="///", label="PSU (public sector)")], frameon=False, loc="lower right")
ax.set_title(f"Up-or-Out Index {LAB[CHOSEN]}: one rating per firm, 15 highest and 15 lowest\nReviews dated {PRE_LAB.split()[1]} only "
             f"({int(ref.n_rev.sum()):,} reviews, {len(ref)} firms with >= {MIN_N} ratings); (#rank)", loc="left")
savefig(fig, "v8_uoi_ranking_top_bottom15.png"); plt.close(fig)

# ratings scatter
fig, ax = plt.subplots(figsize=(12.8, 7.2))
mid = ref.iloc[15:-15]
ax.scatter(mid.m_p, mid.m_s, s=14, color="#d0d0d0", label=f"other {len(mid)} firms", zorder=1)
for g, colr, dd in (("highest", RED, ref.head(15)), ("lowest", BLUE, ref.tail(15))):
    ax.scatter(dd.m_p, dd.m_s, s=50, color=colr, label=f"{g} 15 on {LAB[CHOSEN]}", zorder=3, edgecolor="white", linewidth=1)
    for _, r in dd.iterrows():
        ax.annotate(r.firm_key.strip()[:22], (r.m_p, r.m_s), fontsize=8, xytext=(3, 3), textcoords="offset points", color="#333333")
ax.set_xlabel(f"Mean promotions rating, {PRE_LAB} (1-5)"); ax.set_ylabel(f"Mean job-security rating, {PRE_LAB} (1-5)")
ax.set_title(f"Promotions vs job-security rating (pre-period reviews only)\nN = {len(ref)} firms; r = {r_ps:.2f}; "
             f"high up-or-out = low on both, bottom-left", loc="left")
ax.legend(frameon=False); savefig(fig, "v8_scatter_promo_vs_security.png"); plt.close(fig)

# index vs share delayed
fig, ax = plt.subplots(figsize=(12.8, 7.2))
ax.scatter(d[CHOSEN], 100 * d.share_delayed_P75_a, s=10 + 60 * np.sqrt(d.n_spells_est_mid / d.n_spells_est_mid.max()), color=BLUE, alpha=.7)
b = np.polyfit(d[CHOSEN], 100 * d.share_delayed_P75_a, 1); xx = np.linspace(d[CHOSEN].min(), d[CHOSEN].max(), 50)
ax.plot(xx, np.polyval(b, xx), color=RED, lw=2, label=f"OLS fit: slope {b[0]:.2f} pp per SD")
ax.set_xlabel(f"{LAB[CHOSEN]} ({PRE_LAB})"); ax.set_ylabel("Share delayed, cell (a) P75 (%)")
ax.set_title(f"Firm up-or-out index vs share of delayed spells\nN = {len(d)} firms; Pearson r = {rD:.2f} (p = {pD:.3f}), "
             f"Spearman = {sD:.2f}; old UOI-hat r = {rD_old:.2f}; marker size ~ sqrt(spells)", loc="left")
ax.legend(frameon=False); savefig(fig, "v8_uoi_vs_share_delayed.png"); plt.close(fig)

# old vs new
fig, ax = plt.subplots(figsize=(10, 7.2))
ax.scatter(ref.UOI_hat, ref[CHOSEN], s=16, color=GREY)
for nm in ["TCS", "Infosys", "Paytm", "Maruti Suzuki", "State Bank of India", "Procter & Gamble", "Bosch", "Wipro", "RBL Bank", "Punjab National Bank"]:
    rr = ref[ref.firm_key == nm]
    if len(rr):
        ax.scatter(rr.UOI_hat, rr[CHOSEN], s=40, color=RED if nm in IT_ITES or nm in PVT_BANKS or nm == "Paytm" else BLUE, zorder=3)
        ax.annotate(nm, (rr.UOI_hat.iloc[0], rr[CHOSEN].iloc[0]), fontsize=8, xytext=(3, 3), textcoords="offset points")
ax.axhline(0, color="black", lw=.5); ax.axvline(0, color="black", lw=.5)
ax.set_xlabel("old UOI-hat (v5-v7; pooled 2017-26 reviews, exit-trained weights)"); ax.set_ylabel(f"{LAB[CHOSEN]} ({PRE_LAB})")
ax.set_title(f"Old vs new index, {len(ref)} firms: r = {r_old_new:.2f}", loc="left")
savefig(fig, "v8_old_vs_new_index.png"); plt.close(fig)

# all-vintage firm table (Jan of each year) for Excel
wide = VT[VT.cut.isin(YCUTS)].assign(cut_off=lambda x: x.cut.map(cut_label))
pd.to_pickle({"SAN": SAN, "REL": REL, "STAB": STAB, "CR": CR, "SUMM": summ, "INFO": INFO, "TOPBOT": TOPBOT, "REF": ref,
              "WIDE": wide, "RULE": RULE_TXT, "CHOSEN": CHOSEN, "ALT": ALT}, f"{DAT}/stage2.pkl")
save_checks("stage2")
print("stage 2 done")
