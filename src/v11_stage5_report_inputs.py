"""v8 Stage 5: inputs for the written report, all with the FINAL v8 index (one rating per firm, reviews 2017-2018).
A data facts and the estimation funnel; B per-definition sample table; C firm-level rating vs share Delayed (all four
definitions) and rating contrasts; D hazard-design (D2) robustness grid; E 2 x 2 complements-vs-substitutes tests (D2 and
the spell design D0c); F report figures (worked example, KM P75 waits, 2 x 2 hazard plot, rating vs share Delayed)."""
import sys
sys.path.insert(0, "src")
from v11_common import *
from v5_reg import ols, wild_bootstrap, p_one_sided_pos, formula_terms
from v6_common import coef
import duckdb
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from v5_common import STYLE, BLUE, RED, GREY, ORANGE, PANEL, BASE

Tee("stage5_report_inputs")
plt.rcParams.update(STYLE)
t00 = time.time()
CH = json.load(open(f"{LOG}/index_choice.json")); CHOSEN, ALT, FIX = CH["chosen"], CH["alternative"], int(CH["fixed_cut"])
VT = pd.read_parquet(VINT); VT["lrv"] = np.log(VT.n_rev)
RT = VT[VT.cut == FIX].set_index("firm_key")                   # THE firm rating
firm = pd.read_csv(f"{P}/uoi_v5.csv")
POS, USERS = "data/raw/data for PE Course - IT/06c_it_positions.parquet", "data/raw/data for PE Course - IT/06c_it_users.parquet"
out = {}

# ================================================================================================ A facts and funnel
hdr("A. Data facts and funnel")
c = duckdb.connect(); c.sql("SET memory_limit='8GB'; SET threads=8")
f = {}
f["positions_rows"], f["positions_users"], f["positions_employers"] = c.sql(
    f"SELECT COUNT(*), COUNT(DISTINCT user_id), COUNT(DISTINCT rcid) FROM '{POS}'").fetchone()
f["reviews_rows"], f["reviews_firms"], f["reviews_min"], f["reviews_max"] = c.sql(
    f"SELECT COUNT(*), COUNT(DISTINCT company_id), MIN(review_date), MAX(review_date) FROM read_csv_auto('{REV_RAW}')").fetchone()
f["reviews_127"] = c.sql(f"SELECT COUNT(*) FROM '{REV}'").fetchone()[0]
f["panel_spells"], f["panel_users"] = c.sql(f"SELECT COUNT(*), COUNT(DISTINCT user_id) FROM '{PANEL}' WHERE startdate BETWEEN DATE '2010-01-01' AND DATE '2024-05-01'").fetchone()
f["panel_users_all"] = c.sql(f"SELECT COUNT(DISTINCT user_id) FROM '{PANEL}'").fetchone()[0]
f["est_spells"] = c.sql(f"SELECT COUNT(*) FROM '{PANEL}' WHERE estimation = 1").fetchone()[0]
f["est_mid_spells"] = c.sql(f"SELECT COUNT(*) FROM '{PANEL}' WHERE estimation = 1 AND mid_career = 1").fetchone()[0]
f["share_spells_no_promotion"] = c.sql(f"SELECT AVG(CASE WHEN spell_category = 'promoted' THEN 0 ELSE 1 END) FROM '{PANEL}'").fetchone()[0]
f["spell_categories"] = c.sql(f"SELECT spell_category, COUNT(*) n FROM '{PANEL}' GROUP BY 1 ORDER BY 2 DESC").df().to_dict("records")
for k, v in f.items():
    print(k, v)
out["facts"] = f

full = load_full()
fullE = full[full.estimation == 1]
S3 = pd.read_pickle(f"{DAT}/stage3.pkl"); SP, HZ = S3["SP"], S3["HZ"]
fun = []
kb = pd.read_csv(f"{P}/km_benchmarks_v5cond.csv")
LV = {"A": "firm_sen_fam", "B": "firm_sen", "C": "firm_fam", "D": "fam_sen"}
for cl in CELLS:
    a = fullE[fullE[f"in7_{cl}_q75"] == 1]
    tm = month_index(a[f"t_{cl}_q75"])
    b = a[tm >= FIX]
    b = b[b.firm_key.isin(RT.index)]
    fin = SP[(SP.design == "D0c") & (SP.cell == CELL_LABEL[cl]) & (SP.col == "col5") & (SP.uoi_version == "UOI-8 chosen")].iloc[0]
    fun.append({"cell": CELL_LABEL[cl], "peer group": CELL_DESC[cl], "usable groups": int((kb[kb.level == LV[cl]].usable).sum()),
                "at risk at t (24m follow-up)": len(a), "t on/after cut-off, firm rated": len(b), "final N (complete controls)": int(fin.N),
                "firms": int(fin.firms), "share Delayed": fin.delayed_share, "mean exit 24m (pp)": fin.mean_exit,
                "D2 spells": int(HZ[(HZ.cell == CELL_LABEL[cl]) & (HZ.col == "col5") & (HZ.uoi_version == "UOI-8 chosen")].n_spells.iloc[0]),
                "D2 person-months": float(HZ[(HZ.cell == CELL_LABEL[cl]) & (HZ.col == "col5") & (HZ.uoi_version == "UOI-8 chosen")].N.iloc[0]),
                "D2 firms": int(HZ[(HZ.cell == CELL_LABEL[cl]) & (HZ.col == "col5") & (HZ.uoi_version == "UOI-8 chosen")].firms.iloc[0]),
                "D2 delayed share of person-months": float(HZ[(HZ.cell == CELL_LABEL[cl]) & (HZ.col == "col5") & (HZ.uoi_version == "UOI-8 chosen")].delayed_share.iloc[0])})
FUN = pd.DataFrame(fun); print(FUN.to_string(index=False)); out["funnel"] = FUN
bosch = kb[(kb.firm_key == "Bosch") & (kb.level == "firm_sen_fam") & (kb.seniority == 2) & (kb.job_family == "operations_bpo")].iloc[0]
out["bosch"] = bosch.to_dict(); print("worked example:", out["bosch"])
k75 = kb[kb.usable & kb.level.isin(["firm_sen_fam", "firm_sen"]) & kb.t75.notna()]
out["p75_by_level"] = k75.groupby(["level", "seniority"]).t75.median().unstack(0).round(1)
out["p75_range"] = (float(kb[kb.usable & kb.level.isin(LV.values())].t75.min()), float(kb[kb.usable & kb.level.isin(LV.values())].t75.max()))
print(out["p75_by_level"]); print("P75 range across usable groups:", out["p75_range"])

# ================================================================================================ C rating facts
hdr("C. Rating vs share Delayed (firm level) and rating contrasts")
R = RT[[CHOSEN, ALT, "m_p", "m_s", "m_c", "n_rev"]].join(firm.set_index("firm_key")[["psu_flag", "naics2", "share_delayed_P75_a",
     "share_delayed_P75_b", "share_delayed_P75_c", "share_delayed_P75_d", "n_spells_est_mid"]])
cr = []
for cl in "abcd":
    d = R.dropna(subset=[f"share_delayed_P75_{cl}"])
    r_, p_ = stats.pearsonr(d[CHOSEN], d[f"share_delayed_P75_{cl}"])
    cr.append({"cell": cl, "n_firms": len(d), "pearson_r": r_, "p": p_, "spearman": stats.spearmanr(d[CHOSEN], d[f"share_delayed_P75_{cl}"])[0]})
CR = pd.DataFrame(cr); print(CR.round(3).to_string(index=False)); out["uoi_delay"] = CR
srt = R.sort_values(CHOSEN, ascending=False)
con_ = {"top15_promo": srt.head(15).m_p.mean(), "bottom15_promo": srt.tail(15).m_p.mean(), "top15_sec": srt.head(15).m_s.mean(),
        "bottom15_sec": srt.tail(15).m_s.mean(), "top15_kw": srt.head(15).m_c.mean(), "bottom15_kw": srt.tail(15).m_c.mean(),
        "psu_mean": R[R.psu_flag == 1][CHOSEN].mean(), "nonpsu_mean": R[R.psu_flag == 0][CHOSEN].mean(), "n_psu": int((R.psu_flag == 1).sum()),
        "r_ratings_30": srt.iloc[np.r_[0:15, -15:0]][["m_p", "m_s"]].corr().iloc[0, 1],
        "it_mean": R[R.index.isin(IT_ITES)][CHOSEN].mean(), "n_it": int(R.index.isin(IT_ITES).sum()),
        "pvt_bank_mean": R[R.index.isin(PVT_BANKS)][CHOSEN].mean(), "psu_bank_mean": R[R.index.isin(PSU_BANKS)][CHOSEN].mean(),
        "rank_TCS": int(srt.index.get_loc("TCS")) + 1, "rank_Infosys": int(srt.index.get_loc("Infosys")) + 1,
        "rank_Bosch": int(srt.index.get_loc("Bosch")) + 1, "rank_PG": int(srt.index.get_loc("Procter & Gamble")) + 1,
        "n_rated": len(R), "missing_firms": sorted(set(firm.firm_key) - set(R.index)),
        "r_new_old": R[[CHOSEN]].join(firm.set_index("firm_key").UOI_hat)[[CHOSEN, "UOI_hat"]].corr().iloc[0, 1]}
print(con_); out["contrasts"] = con_

# ================================================================================================ D2 builders
FULL = full


def d2_frame(cl, q=75, sub=None):
    s = spell_frame_d2(FULL, cl, q)
    s = s[(s.s0 + s.tq) >= FIX]
    if sub is not None:
        s = sub(s)
    s = s.reset_index(drop=True)
    r = segments8(s, lo_cal=FIX); r["cut"] = FIX
    fk = s.firm_key.to_numpy()[r.i.to_numpy()]
    r["u"] = RT[CHOSEN].reindex(fk).to_numpy(); r["ua"] = RT[ALT].reindex(fk).to_numpy(); r["lrv"] = RT["lrv"].reindex(fk).to_numpy()
    r = r.dropna(subset=["u", "ua", "lrv"]).reset_index(drop=True)
    return s, r


def names_for(des, col, u="uoi", bands=True):
    fe = col == "col5"
    g = {"col1": [], "col2": ["ind", "job"], "col4": ["ind", "job", "firm", "ind_k"], "col5": ["ind", "job"]}[col]
    nm = ["const", "delayed", f"delayed_x_{u}"] + ([] if fe else [u])
    if "ind" in g: nm += ["experience_at_spell", "experience_sq"]
    if "job" in g: nm += [c for c in des.cols if c.startswith(("seniority=", "job_family="))]
    if "firm" in g: nm += ["log_firm_size", "log_review_volume"]
    if "ind_k" in g: nm += [c for c in des.cols if c.startswith("naics2=")]
    if bands: nm += [c for c in des.cols if c.startswith("band=")]
    if col != "col1": nm += time_names(des)
    return nm, fe


def person_cluster(s, r, des, f, fe):
    """CRV1 clustered by person for a grouped fit (as v7 stage 2b)."""
    labels = f.names_kept; nf = [l for l in labels if not l.startswith("firm=")]
    idx = [des.pos[l] for l in nf]; K = len(labels)
    fcol = {l[5:]: j for j, l in enumerate(labels) if l.startswith("firm=")}
    b = f.b.values; bnf = f.b[nf].values
    pc = s.user_id.to_numpy()[r.i.to_numpy()]; order = np.argsort(pc, kind="stable"); pcs = pc[order]
    starts = np.r_[0, np.flatnonzero(np.diff(pcs)) + 1]; Gp = len(starts)
    meat = np.zeros((K, K)); CHK = 1_000_000; j0 = 0
    while j0 < Gp:
        j1 = min(Gp, j0 + 1)
        while j1 < Gp and starts[j1] - starts[j0] < CHK:
            j1 += 1
        a, e = starts[j0], (starts[j1] if j1 < Gp else len(order))
        rows = order[a:e]; rr = r.iloc[rows]
        W = des.W(s, rr)[:, idx]
        gl = s.firm_key.to_numpy()[rr.i.to_numpy()]
        fc = np.array([fcol.get(x, -1) for x in gl]) if fe else np.full(len(rows), -1)
        bfe = np.r_[b, 0.0][fc]
        u = 100.0 * rr.ev.to_numpy(float) - rr.n.to_numpy(float) * (W @ bnf + bfe)
        loc = np.searchsorted(starts[j0:j1], np.arange(a, e), side="right") - 1
        S = np.zeros((j1 - j0, K)); jn = [labels.index(l) for l in nf]
        np.add.at(S, (loc[:, None], np.array(jn)[None, :]), W * u[:, None])
        m = fc >= 0; np.add.at(S, (loc[m], fc[m]), u[m])
        meat += S.T @ S; j0 = j1
    n = f.n; ssc = Gp / (Gp - 1) * (n - 1) / (n - K)
    V = ssc * f._XtXi @ meat @ f._XtXi
    return pd.Series(np.sqrt(np.diag(V)), labels), Gp


def fit_row(label, cl, s, r, u="uoi", person=False, note=""):
    des = Design8(s); gr = Grouped(s, r, des); rows = []
    for col in ("col4", "col5"):
        nm, fe = names_for(des, col, u)
        f = gols(gr, nm, fe); dx = f"delayed_x_{u}"
        o = {"variant": label, "cell": CELL_LABEL[cl], "column": COL_LABEL[col], "b1": f.b["delayed"], "se_b1": f.se["delayed"],
             "b2": f.b[dx], "se_b2": f.se[dx], "p_b2_onesided": gonesided(f, dx), "p_b2_wild_onesided": gwild(f, dx, REPS, SEED, "pos"),
             "p_b2_wild_two": gwild(f, dx, REPS, SEED, "two"), "N": f.n, "firms": f.G, "clusters": f.G, "cluster_unit": "firm", "note": note}
        if person:
            se, Gp = person_cluster(s, r, des, f, fe)
            o.update({"se_b1": se["delayed"], "se_b2": se[dx], "p_b2_onesided": stats.t.sf(f.b[dx] / se[dx], Gp - 1),
                      "p_b2_wild_onesided": np.nan, "p_b2_wild_two": np.nan, "clusters": Gp, "cluster_unit": "person"})
        o["b1_24m_x24"] = 24 * o["b1"]; o["b2_24m_x24"] = 24 * o["b2"]
        rows.append(o)
        print(f"  ({CELL_LABEL[cl]}) {label[:46]:46s} {COL_LABEL[col]:18s} b1={o['b1']:+.3f} ({o['se_b1']:.3f}) b2={o['b2']:+.3f} ({o['se_b2']:.3f}) "
              f"p1={o['p_b2_onesided']:.3f} N={o['N']:,.0f}", flush=True)
    return rows


# ================================================================================================ D robustness
hdr("D. Hazard design robustness (columns 4 and 5), final rating")
rob = []
for cl in CELLS:
    s, r = d2_frame(cl)
    rob += fit_row("main (reference)", cl, s, r)
    for q in (50, 90):
        sq, rq = d2_frame(cl, q); rob += fit_row(f"P{q} threshold", cl, sq, rq)
    ra = r.copy(); ra["u"] = ra["ua"]; rob += fit_row(f"alternative index {ALT[-1].lower()} (first principal component)", cl, s, ra)
    rA = r.copy(); rA["u"] = RT["UOI8_A"].reindex(s.firm_key.to_numpy()[rA.i.to_numpy()]).to_numpy()
    rob += fit_row("alternative index a (no shrinkage)", cl, s, rA.dropna(subset=["u"]).reset_index(drop=True))
    so, ro = d2_frame(cl, sub=lambda x: x.sort_values(["user_id", "startdate", "spell_id"]).drop_duplicates("user_id"))
    rob += fit_row("one spell per person (earliest)", cl, so, ro)
    rob += fit_row("SE clustered by person", cl, s, r, person=True)
    rw = r[r.year <= 2022].reset_index(drop=True); rob += fit_row("months 2019-01..2022-12 (exits >= 40 months before data end)", cl, s, rw)
    sx, rx = d2_frame(cl, sub=lambda x: x[~x.open_v6]); rob += fit_row("excluding open spells (outcome-conditioned)", cl, sx, rx,
                                                                        note="conditions on the outcome; shown for completeness")
ROB = pd.DataFrame(rob); out["robustness"] = ROB

# ================================================================================================ E complementarity
hdr("E. 2 x 2 complements vs substitutes (High = rating above the median of the firms in the sample)")
comp, cells2 = [], []
SPEC = {"(i) no controls (raw 2 x 2)": ("col1", False), "(ii) + individual & job": ("col2", True),
        "(iii) as column 4": ("col4", True), "(iv) + firm FE": ("col5", True)}
for cl in CELLS:
    s, r = d2_frame(cl)
    fk = s.firm_key.to_numpy()[r.i.to_numpy()]
    firms_in = np.unique(fk); med = RT[CHOSEN].reindex(firms_in).median()
    hi = RT[CHOSEN].reindex(firms_in) > med
    rh = r.copy(); rh["u"] = hi.reindex(fk).to_numpy().astype(float)
    des = Design8(s); gr = Grouped(s, rh, des)
    cm = {}
    for D in (0, 1):
        for H in (0, 1):
            m = (rh.d.to_numpy() == D) & (rh.u.to_numpy() == H)
            cm[(D, H)] = 100 * rh.ev.to_numpy()[m].sum() / rh.n.to_numpy()[m].sum()
            cells2.append({"design": "D2", "cell": CELL_LABEL[cl], "Delayed": D, "High_UOI": H, "monthly exit hazard (pp)": cm[(D, H)],
                           "person-months": rh.n.to_numpy()[m].sum(), "high firms": int(hi.sum()), "firms": len(firms_in)})
    raw = (cm[(1, 1)] - cm[(0, 1)]) - (cm[(1, 0)] - cm[(0, 0)])
    for sn, (col, bands) in SPEC.items():
        nm, fe = names_for(des, col, bands=bands)
        f = gols(gr, nm, fe)
        if sn.startswith("(i)"):
            check(f"2x2 D2 ({CELL_LABEL[cl]}): spec (i) equals raw cross-difference", abs(f.b["delayed_x_uoi"] - raw) < 1e-8)
        pos = gonesided(f, "delayed_x_uoi")
        comp.append({"design": "D2 hazard (pp/month)", "cell": CELL_LABEL[cl], "spec": sn, "cross_diff": f.b["delayed_x_uoi"],
                     "se": f.se["delayed_x_uoi"], "p_one_sided_pos": pos, "p_wild_two": gwild(f, "delayed_x_uoi", REPS, SEED, "two"),
                     "verdict": V7.verdict(f.b["delayed_x_uoi"], pos), "N": f.n, "firms": f.G})
        print(f"  D2 ({CELL_LABEL[cl]}) {sn:28s} cross-diff {f.b['delayed_x_uoi']:+.3f} ({f.se['delayed_x_uoi']:.3f}) -> {comp[-1]['verdict']}", flush=True)
    # spell design D0c, same split
    a = fullE[fullE[f"in7_{cl}_q75"] == 1].copy()
    tm = month_index(a[f"t_{cl}_q75"]); a = a[(tm >= FIX) & a.firm_key.isin(RT.index)].copy()
    a["UOI8"] = RT[CHOSEN].reindex(a.firm_key).to_numpy(); a["log_review_volume"] = RT["lrv"].reindex(a.firm_key).to_numpy()
    a["HIGH"] = (RT[CHOSEN].reindex(a.firm_key) > med).to_numpy().astype(float)
    d = make_sample(a, cl, 75, 24, "HIGH", exit_col=f"exit7_{cl}_q75", at_risk=False)
    for D in (0, 1):
        for H in (0, 1):
            m = (d.delayed == D) & (d.uoi == H)
            cells2.append({"design": "D0c", "cell": CELL_LABEL[cl], "Delayed": D, "High_UOI": H, "24m exit (pp)": d.exit[m].mean(), "spells": int(m.sum())})
    for sn, (col, _) in SPEC.items():
        tt = {"col1": [], "col2": ["experience_at_spell", "experience_sq", "C(seniority)", "C(job_family)"],
              "col4": formula_terms("col4")[3:], "col5": formula_terms("col5")[2:]}[col]
        if col != "col1":
            tt = list(tt) + list(TIME_TERMS)
        terms = ["delayed", "delayed_x_uoi"] + ([] if col == "col5" else ["uoi"]) + [t for t in tt if t not in ("delayed", "delayed_x_uoi", "uoi")]
        f = ols(d, terms)
        pos = p_one_sided_pos(f, "delayed_x_uoi")
        comp.append({"design": "D0c spell (pp, 24m)", "cell": CELL_LABEL[cl], "spec": sn, "cross_diff": f.b["delayed_x_uoi"],
                     "se": f.se["delayed_x_uoi"], "p_one_sided_pos": pos, "p_wild_two": wild_bootstrap(f, "delayed_x_uoi", REPS, SEED, "two"),
                     "verdict": V7.verdict(f.b["delayed_x_uoi"], pos), "N": f.n, "firms": f.G})
        print(f"  D0c ({CELL_LABEL[cl]}) {sn:28s} cross-diff {f.b['delayed_x_uoi']:+.2f} ({f.se['delayed_x_uoi']:.2f}) -> {comp[-1]['verdict']}", flush=True)
COMP = pd.DataFrame(comp); C2 = pd.DataFrame(cells2); out["comp"] = COMP; out["comp_cells"] = C2

# ================================================================================================ F figures
hdr("F. Figures for the report")
# worked example
fig, ax = plt.subplots(figsize=(10, 2.6))
b = out["bosch"]
ax.barh([0], [90], color=ORANGE, height=.45); ax.barh([0], [b["t75"]], color=BLUE, height=.45)
for x, lab, ls in ((b["t50"], f"P50 = {b['t50']:.0f}", ":"), (b["t75"], f"P75 = {b['t75']:.0f}", "--")):
    ax.axvline(x, color="black", ls=ls, lw=1.2); ax.text(x, 0.36, lab, ha="center", fontsize=10)
ax.text(91, 0, "employee: 90 months  →  Delayed = 1", va="center", fontsize=10)
ax.set_yticks([]); ax.set_xlim(0, 150); ax.set_xlabel("Months in grade")
ax.set_title(f"Bosch, level 2, operations/BPO ({int(b['n_spells'])} spells, {int(b['n_events'])} promotions): blue = up to P75, orange = beyond it",
             loc="left", fontsize=10)
savefig(fig, "v8_report_worked_example.png"); plt.close(fig)
# KM P75 by level, cells a and b
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for ax, (lv, lab) in zip(axes, (("firm_sen_fam", "(a) firm x level x family"), ("firm_sen", "(b) firm x level"))):
    k = kb[kb.usable & (kb.level == lv) & kb.t75.notna()]
    grp = sorted(k.seniority.dropna().unique())
    ax.boxplot([k[k.seniority == g].t75 for g in grp], labels=[str(int(g)) for g in grp], showfliers=False)
    ax.set_xlabel("Seniority level"); ax.set_title(f"{lab}: {len(k)} usable groups", loc="left", fontsize=11)
axes[0].set_ylabel("Conditional KM P75 wait (months)")
savefig(fig, "v8_report_km_p75_by_level.png"); plt.close(fig)
# 2 x 2 hazard plot
fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
for ax, cl in zip(axes, "abcd"):
    g = C2[(C2.design == "D2") & (C2.cell == cl)]
    for H, colr, lab in ((0, BLUE, "Low UOI"), (1, RED, "High UOI")):
        gg = g[g.High_UOI == H].sort_values("Delayed")
        ax.plot([0, 1], gg["monthly exit hazard (pp)"], "o-", color=colr, lw=2, label=lab)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["on time", "delayed"]); ax.set_title(f"({cl})", loc="left"); ax.set_xlim(-.3, 1.3)
axes[0].set_ylabel("Monthly exit hazard (pp)"); axes[-1].legend(frameon=False, fontsize=9)
savefig(fig, "v8_report_2x2_hazard.png"); plt.close(fig)
# rating vs share delayed, 4 panels
fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), sharex=True)
for ax, cl in zip(axes, "abcd"):
    d = R.dropna(subset=[f"share_delayed_P75_{cl}"]); row = CR[CR.cell == cl].iloc[0]
    ax.scatter(d[CHOSEN], 100 * d[f"share_delayed_P75_{cl}"], s=8 + 40 * np.sqrt(d.n_spells_est_mid / d.n_spells_est_mid.max()), color=BLUE, alpha=.6)
    bb = np.polyfit(d[CHOSEN], 100 * d[f"share_delayed_P75_{cl}"], 1); xx = np.linspace(d[CHOSEN].min(), d[CHOSEN].max(), 20)
    ax.plot(xx, np.polyval(bb, xx), color=RED, lw=1.5)
    ax.set_title(f"({cl}) r = {row.pearson_r:.2f} (p = {row.p:.2f})", loc="left", fontsize=10); ax.set_xlabel("UOI-8 (SD)")
axes[0].set_ylabel("Share of spells Delayed (%)")
savefig(fig, "v8_report_uoi_vs_delay_abcd.png"); plt.close(fig)

pd.to_pickle(out, f"{DAT}/stage5.pkl")
with pd.ExcelWriter(f"{TAB}/v8_report_inputs.xlsx") as xw:
    pd.DataFrame([{k: str(v) for k, v in out["facts"].items()}]).T.rename(columns={0: "value"}).to_excel(xw, sheet_name="facts")
    FUN.to_excel(xw, sheet_name="funnel", index=False); CR.to_excel(xw, sheet_name="uoi_vs_delay", index=False)
    pd.DataFrame([{k: str(v) for k, v in con_.items()}]).T.to_excel(xw, sheet_name="rating_contrasts")
    ROB.to_excel(xw, sheet_name="robustness_D2", index=False); COMP.to_excel(xw, sheet_name="complementarity", index=False); C2.to_excel(xw, sheet_name="2x2_cells", index=False)
save_checks("stage5")
print(f"stage 5 done ({time.time() - t00:.0f}s)")
