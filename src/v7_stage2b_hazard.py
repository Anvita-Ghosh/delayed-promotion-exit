"""v7 Stage 2b: D2 person-period discrete-time hazard (cause-specific: internal move = censoring; censored at 2026-05-01).
Outcome = 100 x 1{leaves the firm in month m} (pp per month). Delayed_im = 1{months in grade m > cell P75}.
Baseline hazard: dummies for months-in-grade bands (1-6, 7-12, 13-24, 25-36, 37-48, 49-60, 61-72, 73-96, 97-120, 121+).
LPM six-column progression (firm-clustered CRV1 + WCR wild bootstrap 9,999) for cells (a)-(d), main window (calendar
months 2017-01..2024-12) and full window (2010-01..2026-04); logit (columns 4 and 5, main) with AME of Delayed;
implied 24-month cumulative differences; robustness and 2 x 2 complementarity for the primary design."""
import sys, time
sys.path.insert(0, "src")
from v7_common import *

Tee("stage2b_hazard")
t0 = time.time()
RULE = json.load(open(f"{LOG}/primary_design.json"))
print(f"Primary design (pre-registered in stage 1): {RULE['primary']}")
REPS = 9999
full = load_full()
WINDOWS = {"main": "main (months 2017-01..2024-12)", "full": "full window (months 2010-01..2026-04)"}
CTRL_ROWS = {"col1": ("", "", "", "", ""), "col2": ("✓", "✓", "", "", ""), "col3": ("✓", "✓", "✓", "", ""),
             "col4": ("✓", "✓", "✓", "✓", ""), "col5": ("✓", "✓", "absorbed", "absorbed", "✓"), "col6": ("✓", "✓", "✓", "✓", "")}


def names_for(des, col, uoi="uoi", bands=True):
    fe = col == "col5"
    g = {"col1": [], "col2": ["ind", "job"], "col3": ["ind", "job", "firm"], "col4": ["ind", "job", "firm", "ind_k"],
         "col5": ["ind", "job"], "col6": ["ind", "job", "firm", "ind_k"]}[col]
    u = "uoi2" if col == "col6" else uoi
    nm = ["const", "delayed", f"delayed_x_{u}"] + ([] if fe else [u])
    if "ind" in g: nm += ["experience_at_spell", "experience_sq"]
    if "job" in g: nm += [c for c in des.cols if c.startswith(("seniority=", "job_family="))]
    if "firm" in g: nm += ["log_firm_size", "log_review_volume"]
    if "ind_k" in g: nm += [c for c in des.cols if c.startswith("naics2=")]
    if bands: nm += [c for c in des.cols if c.startswith("band=")]
    return nm, fe, u


def summarise(f, gr, s, r, design, cell, window, col, u, model="LPM", extra=None):
    dx, ux = f"delayed_x_{u}", u
    b1, s1, p1 = f.b["delayed"], f.se["delayed"], f.p["delayed"]
    b2, s2, p2 = f.b[dx], f.se[dx], f.p[dx]
    has3 = ux in f.b.index
    out = {"design": design, "cell": CELL_LABEL[cell], "window": window, "model": model, "column": COL_LABEL.get(col, col), "col": col,
           "uoi_version": {"uoi": "UOI-hat", "uoi2": "UOI-2", "uoi4": "UOI-4"}[u], "unit": "pp per month (monthly exit hazard)",
           "b1": b1, "se_b1": s1, "p_b1": p1, "b2": b2, "se_b2": s2, "p_b2_two": p2, "p_b2_onesided": gonesided(f, dx),
           "p_b2_wild_onesided": gwild(f, dx, REPS, SEED, "pos"),
           "b3": f.b[ux] if has3 else np.nan, "se_b3": f.se[ux] if has3 else np.nan, "p_b3": f.p[ux] if has3 else np.nan,
           "b3_status": "estimated" if has3 else "absorbed", "N": f.n, "obs_unit": "person-months",
           "n_spells": int(r.i.nunique()), "n_persons": int(s.user_id.iloc[r.i.unique()].nunique()), "events": float(r.ev.sum()),
           "firms": f.G, "r2": f.r2, "delayed_share": f.delayed_share, "mean_exit": f.ymean, "cov_b1_b2": f.V.loc["delayed", dx],
           "controls": CTRL_ROWS.get(col, ("", "", "", "", "")), "extra_controls": "months-in-grade band dummies (baseline hazard)"}
    # implied 24-month cumulative differences at the counterfactual (no-delay) hazard of the Delayed = 1 person-months
    ubar = gr.wD1[:, gr.des.pos[u]].sum() / gr.nD1.sum()
    h0 = f.mean_fit_D1 - b1 - b2 * ubar
    V2 = f.V.loc[["delayed", dx], ["delayed", dx]].values
    im = implied24(h0, b1, b2, V2)
    out.update({"h0_monthly_pp": h0, "b1_24m_implied": im["b1_24"], "se_b1_24m_implied": im["se_b1_24"],
                "b2_24m_implied": im["b2_24"], "se_b2_24m_implied": im["se_b2_24"]})
    if extra: out.update(extra)
    return out


def person_cluster(s, r, des, f, fe):
    """CRV1 clustered by person (user_id) for a grouped fit, computed in person-aligned chunks."""
    labels = f.names_kept; nf = [l for l in labels if not l.startswith("firm=")]
    idx = [des.pos[l] for l in nf]; K = len(labels)
    fcol = {l[5:]: j for j, l in enumerate(labels) if l.startswith("firm=")}
    b = f.b.values; bnf = f.b[nf].values
    pc = s.user_id.to_numpy()[r.i.to_numpy()]; order = np.argsort(pc, kind="stable"); pcs = pc[order]
    starts = np.r_[0, np.flatnonzero(np.diff(pcs)) + 1]; Gp = len(starts)
    meat = np.zeros((K, K)); CH = 1_000_000
    j0 = 0
    while j0 < Gp:
        j1 = min(Gp, j0 + 1)
        while j1 < Gp and starts[j1] - starts[j0] < CH:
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
        m = fc >= 0
        np.add.at(S, (loc[m], fc[m]), u[m])
        meat += S.T @ S
        j0 = j1
    n = f.n
    ssc = Gp / (Gp - 1) * (n - 1) / (n - K)
    V = ssc * f._XtXi @ meat @ f._XtXi
    se = pd.Series(np.sqrt(np.diag(V)), labels)
    return se, Gp


rows, logit_rows, rob, comp, comp_cells = [], [], [], [], []
FR = {}
for cl in CELLS:
    hdr(f"D2 cell ({CELL_LABEL[cl]}) {CELL_DESC[cl]}")
    s = spell_frame_d2(full, cl, 75).reset_index(drop=True)
    print(f"spells {len(s):,}; events (stay exits) {s.event.sum():,}; dropped for bad dates {s.attrs['dropped_bad_dates']}")
    des = Design(s)
    for w in ("main", "full"):
        r = segments(s, w)
        assert r.groupby("i").ev.sum().max() <= 1, "more than one event per spell"
        tw = time.time(); gr = Grouped(s, r, des)
        print(f"[{w}] grouped rows {len(r):,} -> person-months {gr.N:,.0f}, events {gr.events:,.0f}, firms {gr.G} ({time.time()-tw:.0f}s)")
        check(f"D2 ({CELL_LABEL[cl]}, {w}): no person-month after the exit month (events only in month T)",
              ((r.ev == 0) | (s["T"].to_numpy()[r.i.to_numpy()] >= 1)).all())
        for col in COLS:
            nm, fe, u = names_for(des, col)
            f = gols(gr, nm, fe)
            if fe:
                assert "uoi" not in f.b.index
            out = summarise(f, gr, s, r, "D2", cl, WINDOWS[w], col, u)
            rows.append(out)
            print(f"  {COL_LABEL[col]:20s} b1={out['b1']:+.3f} ({out['se_b1']:.3f}) b2={out['b2']:+.3f} ({out['se_b2']:.3f}) "
                  f"p1={out['p_b2_onesided']:.3f} wild={out['p_b2_wild_onesided']:.3f} | 24m: b1={out['b1_24m_implied']:+.1f} b2={out['b2_24m_implied']:+.2f}", flush=True)
        if w == "main":
            FR[cl] = (s, r, des, gr)
    # ---------------------------------------------------------------- logit (columns 4 and 5, main window)
    s, r, des, gr = FR[cl]
    for col in ("col4", "col5"):
        nm, fe, u = names_for(des, col)
        tl = time.time(); f = glogit(s, r, des, nm, firm_fe=fe)
        b1, s1 = f.b["delayed"], f.se["delayed"]; b2, s2 = f.b["delayed_x_uoi"], f.se["delayed_x_uoi"]
        im = implied24(f.h0_ame, f.ame_delayed)
        logit_rows.append({"design": "D2", "cell": CELL_LABEL[cl], "window": WINDOWS["main"], "model": "logit", "column": COL_LABEL[col], "col": col,
                           "unit": "log-odds per month (AME in pp per month)", "b1": b1, "se_b1": s1, "p_b1": f.p["delayed"], "b2": b2, "se_b2": s2,
                           "p_b2_two": f.p["delayed_x_uoi"], "p_b2_onesided": float(stats.norm.sf(b2 / s2)), "p_b2_wild_onesided": np.nan,
                           "b3": f.b.get("uoi", np.nan), "se_b3": f.se.get("uoi", np.nan), "p_b3": f.p.get("uoi", np.nan),
                           "b3_status": "estimated" if "uoi" in f.b.index else "absorbed",
                           "N": f.n, "obs_unit": "person-months", "firms": f.G, "pseudo_r2": f.pseudo_r2, "mean_exit": f.ymean,
                           "ame_delayed_pp_month": f.ame_delayed, "se_ame_delayed": f.se_ame_delayed, "h0_monthly_pp": f.h0_ame,
                           "ame_24m_implied": im["b1_24"], "odds_ratio_delayed": float(np.exp(b1)), "iterations": f.iters,
                           "controls": CTRL_ROWS[col], "extra_controls": "months-in-grade band dummies (baseline hazard)"})
        print(f"  logit {COL_LABEL[col]}: b1={b1:+.3f} ({s1:.3f}) OR={np.exp(b1):.3f} b2={b2:+.3f} ({s2:.3f}) AME={f.ame_delayed:+.3f} pp/month "
              f"({f.se_ame_delayed:.3f}); pseudo R2 {f.pseudo_r2:.4f}; {f.iters} iterations ({time.time()-tl:.0f}s)", flush=True)

L = pd.DataFrame(rows); LG = pd.DataFrame(logit_rows)
check("no b3 estimated under firm FE (D2 LPM column 5)", L[L.col == "col5"].b3.isna().all())
check("no b3 estimated under firm FE (D2 logit column 5)", LG[LG.col == "col5"].b3.isna().all())
for w in WINDOWS.values():
    g = L[L.window == w]
    print(f"clusters D2 {w}: " + ", ".join(f"({c}) {int(g[g.cell == c].firms.iloc[0])}" for c in "abcd"))
L.to_pickle(f"{DAT}/results_d2_lpm.pkl"); LG.to_pickle(f"{DAT}/results_d2_logit.pkl")
L.drop(columns=["controls"]).to_csv(f"{DAT}/results_d2_lpm.csv", index=False); LG.drop(columns=["controls"]).to_csv(f"{DAT}/results_d2_logit.csv", index=False)

# ==================================================================================================== robustness (primary)
PRIM = RULE["primary"]
hdr(f"Robustness for the primary design ({PRIM}); columns 4 and 5")
if PRIM == "D2":
    def rob_run(label, s, r, des, uoi="uoi", cols=("col4", "col5"), person=False, note=""):
        gr = Grouped(s, r, des)
        for col in cols:
            nm, fe, u = names_for(des, col, uoi=uoi)
            if col == "col6":
                continue
            f = gols(gr, nm, fe)
            o = summarise(f, gr, s, r, "D2", cl, label, col, u, extra={"variant": label, "note": note})
            if person:
                se, Gp = person_cluster(s, r, des, f, fe)
                dx = f"delayed_x_{u}"
                o.update({"variant": label, "se_b1": se["delayed"], "se_b2": se[dx],
                          "p_b1": 2 * stats.t.sf(abs(f.b["delayed"] / se["delayed"]), Gp - 1),
                          "p_b2_two": 2 * stats.t.sf(abs(f.b[dx] / se[dx]), Gp - 1), "p_b2_onesided": stats.t.sf(f.b[dx] / se[dx], Gp - 1),
                          "p_b2_wild_onesided": np.nan, "firms": f.G, "clusters": Gp, "cluster_unit": "person"})
            else:
                o.update({"clusters": f.G, "cluster_unit": "firm"})
            rob.append(o)
            print(f"  ({CELL_LABEL[cl]}) {label[:48]:48s} {COL_LABEL[col]:18s} b1={o['b1']:+.3f} ({o['se_b1']:.3f}) b2={o['b2']:+.3f} "
                  f"({o['se_b2']:.3f}) p1={o['p_b2_onesided']:.3f} N={o['N']:,.0f} clusters={o['clusters']:,}", flush=True)

    for cl in CELLS:
        s, r, des, gr = FR[cl]
        rob_run("main (reference)", s, r, des)
        for q in (50, 90):
            sq = spell_frame_d2(full, cl, q).reset_index(drop=True); rq = segments(sq, "main")
            rob_run(f"P{q} threshold", sq, rq, Design(sq))
        rob_run("UOI-4", s, r, des, uoi="uoi4")
        rob_run("UOI-2", s, r, des, uoi="uoi2")
        so = s[~s.open_v6].reset_index(drop=True); rob_run("excluding open spells (outcome-conditioned)", so, segments(so, "main"), Design(so),
                                                            note="drops spells still open at the cut-off: conditions on the outcome")
        s1 = s.sort_values(["user_id", "startdate", "spell_id"]).drop_duplicates("user_id").reset_index(drop=True)
        rob_run("one spell per person (earliest)", s1, segments(s1, "main"), Design(s1))
        rob_run("SE clustered by person", s, r, des, person=True)
        rob_run("window 2017-01..2022-12 (exit months >= 40 months before the cut-off)", s, segments(s, (2017 * 12, 2022 * 12 + 11)), des)
        rob_run("full window 2010-01..2026-04", s, segments(s, "full"), des)
    R = pd.DataFrame(rob); R.to_pickle(f"{DAT}/results_d2_robustness.pkl"); R.drop(columns=["controls"]).to_csv(f"{DAT}/results_d2_robustness.csv", index=False)

    # ================================================================================================ complementarity
    hdr("Complementarity, primary design D2 (main window): High = UOI-hat above the median of the firms in the sample")
    SPEC = {"(i) no controls (raw 2 x 2)": dict(col="col1", bands=False), "(ii) + individual & job": dict(col="col2", bands=True),
            "(iii) as column 4": dict(col="col4", bands=True), "(iv) + firm FE": dict(col="col5", bands=True)}
    for cl in CELLS:
        s, r, des, _ = FR[cl]
        firms_in = s.firm_key.iloc[r.i.unique()].unique()
        fu = pd.read_csv(f"{P}/uoi_v5.csv")[["firm_key", "UOI_hat"]]
        fu = fu[fu.firm_key.isin(firms_in)]
        med = fu.UOI_hat.median(); hi = set(fu.firm_key[fu.UOI_hat > med])
        sc = s.copy(); sc["uoi"] = sc.firm_key.isin(hi).astype(float)
        gr = Grouped(sc, r, des)
        hh = sc.uoi.to_numpy()[r.i.to_numpy()]
        tot = 0
        cm = {}
        for D in (0, 1):
            for H in (0, 1):
                m = (r.d.to_numpy() == D) & (hh == H)
                nm_, ev_ = r.n.to_numpy()[m].sum(), r.ev.to_numpy()[m].sum(); tot += nm_
                cm[(D, H)] = 100 * ev_ / nm_
                comp_cells.append({"cell": CELL_LABEL[cl], "Delayed": D, "High_UOI": H,
                                   "group": f"{'delayed' if D else 'on-time'}, {'high' if H else 'low'} UOI", "person-months": nm_,
                                   "spells": int(np.unique(r.i.to_numpy()[m]).size), "events": ev_, "monthly exit hazard (pp)": cm[(D, H)],
                                   "high-UOI firms": len(hi), "firms in sample": len(fu), "median UOI-hat (cut-off)": med})
        check(f"complementarity ({CELL_LABEL[cl]}): 2 x 2 person-months sum to the sample", abs(tot - gr.N) < 0.5, f"{tot:,.0f} vs {gr.N:,.0f}")
        raw_cd = (cm[(1, 1)] - cm[(0, 1)]) - (cm[(1, 0)] - cm[(0, 0)])
        for sname, sp in SPEC.items():
            nm, fe, u = names_for(des, sp["col"], bands=sp["bands"])
            f = gols(gr, nm, fe)
            if sname.startswith("(i)"):
                check(f"complementarity ({CELL_LABEL[cl]}): spec (i) b2 equals the raw cross-difference", abs(f.b["delayed_x_uoi"] - raw_cd) < 1e-8,
                      f"b2 {f.b['delayed_x_uoi']:.6f} vs raw {raw_cd:.6f}")
            pw = gwild(f, "delayed_x_uoi", REPS, SEED, "pos")
            pos = gonesided(f, "delayed_x_uoi")
            for qn, w in {"b2 cross-difference (D x High)": {"delayed_x_uoi": 1}, "b1 delay effect, low UOI": {"delayed": 1},
                          "b1+b2 delay effect, high UOI": {"delayed": 1, "delayed_x_uoi": 1}, "b3 culture effect, on-time": {"uoi": 1},
                          "b3+b2 culture effect, delayed": {"uoi": 1, "delayed_x_uoi": 1}}.items():
                lc = lincom(f, w)
                comp.append({"cell": CELL_LABEL[cl], "spec": sname, "quantity": qn, "estimate_pp_month": lc["est"], "se": lc["se"],
                             "p_two_sided": lc["p_two"], "p_one_sided_pos": lc["p_one_pos"],
                             "p_wild_one_sided_pos": pw if qn.startswith("b2") else np.nan,
                             "verdict": verdict(f.b["delayed_x_uoi"], pos) if qn.startswith("b2") else "",
                             "person-months": f.n, "firms": f.G})
            print(f"  ({CELL_LABEL[cl]}) {sname:30s} b2={f.b['delayed_x_uoi']:+.3f} ({f.se['delayed_x_uoi']:.3f}) p1={pos:.3f} wild={pw:.3f} -> "
                  f"{verdict(f.b['delayed_x_uoi'], pos)}", flush=True)
    pd.DataFrame(comp).to_pickle(f"{DAT}/results_d2_complementarity.pkl"); pd.DataFrame(comp_cells).to_pickle(f"{DAT}/results_d2_comp_cells.pkl")
else:
    print("primary is D1: robustness and complementarity are run in stage 2a-bis (not needed for this build)")
save_checks("stage2b")
print(f"stage 2b done ({time.time()-t0:.0f}s)")
