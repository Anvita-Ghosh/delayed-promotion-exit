"""v8 Stage 3 (FINAL: one fixed rating per firm from the stage-2 pre-period; spells need t >= cut-off; D2 months
from the cut-off). Original notes: re-run the v7 regression suite with the leak-free index chosen in stage 2.
Designs: D0c (v6 window, corrected exit; spell level, 24-month exit), D1 (landmark, t in 2017-2024, open spells dropped,
as v7), D2 (primary, person-month discrete-time hazard, months 2018-01..2024-12; 2017 has no pre-period reviews).
Cells (a)-(d), P75 thresholds, columns (1)-(6): (6) = the runner-up leak-free candidate instead of UOI-2.
Index values: spell designs -> reviews before the month of t; D2 -> reviews before min(Jan 1 of the person-month's year,
month of t). log_review_volume = log # reviews before the same cut-off. Firm-clustered CRV1 SEs + WCR wild bootstrap
(9,999 Rademacher, seed 42). Bridge: the same samples re-estimated with the OLD UOI-hat (columns 4, 5) to separate the
index change from the sample change."""
import sys
sys.path.insert(0, "src")
from v11_common import *
from v5_reg import ols, wild_bootstrap, p_one_sided_pos, SPECS, formula_terms
from v6_common import coef

Tee("stage3_regressions")
t0 = time.time()
CH = json.load(open(f"{LOG}/index_choice.json")); CHOSEN, ALT = CH["chosen"], CH["alternative"]
FIX = int(CH["fixed_cut"])          # ONE rating per firm: reviews before this month; all spells need month(t) >= FIX
print(CH["pre_period"])
WIN = f"months {cut_label(FIX)[:7]}..2024-12"
print(f"index (stage 2 rule, decided {CH['decided_at']}): chosen {CHOSEN}, column (6) alternative {ALT}")
VT = pd.read_parquet(VINT).set_index(["firm_key", "cut"])
VT["lrv"] = np.log(VT.n_rev)
full = load_full()
CTRL_ROWS = {"col1": ("", "", "", "", ""), "col2": ("✓", "✓", "", "", ""), "col3": ("✓", "✓", "✓", "", ""),
             "col4": ("✓", "✓", "✓", "✓", ""), "col5": ("✓", "✓", "absorbed", "absorbed", "✓"), "col6": ("✓", "✓", "✓", "✓", "")}
NAME = {CHOSEN: "UOI-8 chosen", ALT: "UOI-8 alt", "UOI_hat": "old UOI-hat"}


def attach(d, cl):
    """The firm's single rating (fixed pre-period). Spells with t before the cut-off are dropped (their rating would
    contain reviews written after t)."""
    d = d.copy()
    tm = month_index(d[f"t_{cl}_q75"])
    ok = tm.notna() & (tm >= FIX)
    cuts = np.full(len(d), FIX, dtype=np.int64)
    for col, src in (("UOI8", CHOSEN), ("UOI8_alt", ALT), ("lrv8", "lrv")):
        v = lookup(VT, d.firm_key.to_numpy(), cuts, src); v[~ok.to_numpy()] = np.nan
        d[col] = v
    d["cut8"] = np.where(ok, cuts, -1)
    d["log_review_volume"] = d.lrv8                     # pre-cut-off review count replaces the 2017-26 count
    return d


# ================================================================================================ spell designs
def run_col(d, col, design, cell, window, index_col, label, extra=()):
    tt = formula_terms(col, (tuple(extra) + TIME_TERMS) if col != "col1" else ())
    f = ols(d, tt)
    fe = "firm_key" in SPECS[col]["fe"]
    if fe:
        assert "uoi" not in f.b.index, "b3 estimated under firm FE"
    b1, s1, p1 = coef(f, "delayed"); b2, s2, p2 = coef(f, "delayed_x_uoi"); b3, s3, p3 = coef(f, "uoi")
    return {"design": design, "cell": CELL_LABEL[cell], "window": window, "model": "LPM", "column": COL_LABEL[col], "col": col,
            "uoi_version": label, "unit": "pp, 24-month exit",
            "b1": b1, "se_b1": s1, "p_b1": p1, "p_b1_wild": wild_bootstrap(f, "delayed", REPS, SEED, "two"),
            "b2": b2, "se_b2": s2, "p_b2_two": p2, "p_b2_wild_two": wild_bootstrap(f, "delayed_x_uoi", REPS, SEED, "two"),
            "p_b2_onesided": p_one_sided_pos(f, "delayed_x_uoi"), "p_b2_wild_onesided": wild_bootstrap(f, "delayed_x_uoi", REPS, SEED, "pos"),
            "b3": b3, "se_b3": s3, "p_b3": p3, "b3_status": "absorbed" if fe else "estimated",
            "N": f.n, "obs_unit": "spells", "n_persons": d.user_id.nunique(), "firms": f.G, "r2": f.r2,
            "delayed_share": d.delayed.mean(), "mean_exit": d.exit.mean(), "controls": CTRL_ROWS[col],
            "extra_controls": ",".join(extra) if col != "col1" else ""}


hdr("Spell designs D0c and D1")
rows, leak = [], []
fullE = full[full.estimation == 1]
for cl in CELLS:
    for design in ("D0c", "D1"):
        if design == "D0c":
            src = attach(fullE[fullE[f"in7_{cl}_q75"] == 1], cl)
            src = src.dropna(subset=["UOI8", "UOI8_alt"])
            mk = lambda u: make_sample(src, cl, 75, 24, u, exit_col=f"exit7_{cl}_q75", at_risk=False)
            window, extra = "v6 window (spell start 2017-01..2024-05)", ()
        else:
            src = attach(full, cl).dropna(subset=["UOI8", "UOI8_alt"])
            mk = lambda u: make_d1(src, cl, 75, "main", uoi=u)
            window, extra = "main (t in 2017-2024)", ("months_since_move",)
        d0 = mk("UOI8")
        # leak checks: index cut-off is never after t; outcome window starts at t
        tm = month_index(d0[f"t_{cl}_q75"]).to_numpy()
        leak.append({"design": design, "cell": CELL_LABEL[cl], "spells": len(d0), "max(cut - month(t))": int((d0.cut8 - tm).max()),
                     "spells with review after t used": int((d0.cut8 > tm).sum()), "firms": d0.firm_key.nunique(),
                     "first t": str(d0[f"t_{cl}_q75"].min().date()), "last t": str(d0[f"t_{cl}_q75"].max().date())})
        check(f"{design} ({CELL_LABEL[cl]}): index cut-off <= month of t for every spell", (d0.cut8 <= tm).all())
        for col in COLS:
            u = "UOI8_alt" if col == "col6" else "UOI8"
            d = d0 if u == "UOI8" else mk(u)
            assert len(d) == len(d0)
            rows.append(run_col(d, col, design, cl, window, u, NAME[ALT if col == "col6" else CHOSEN], extra))
        for col in ("col4", "col5"):            # bridge: old UOI-hat on the identical sample
            rows.append(run_col(mk("UOI_hat"), col, design, cl, window, "UOI_hat", NAME["UOI_hat"] + " (bridge)", extra))
        for r in rows[-8:]:
            print(f"{r['design']:4s} ({r['cell']}) {r['column']:20s} {r['uoi_version'][:24]:24s} N={r['N']:>7,} firms={r['firms']:>3} "
                  f"b1={r['b1']:+7.2f} ({r['se_b1']:.2f}) b2={r['b2']:+6.2f} ({r['se_b2']:.2f}) p1={r['p_b2_onesided']:.3f} "
                  f"wild1={r['p_b2_wild_onesided']:.3f}", flush=True)
SP = pd.DataFrame(rows)
check("no b3 estimated under firm FE (spell designs)", SP[SP.col == "col5"].b3.isna().all())


# ================================================================================================ hazard D2
def names_for(des, col, bands=True):
    fe = col == "col5"
    g = {"col1": [], "col2": ["ind", "job"], "col3": ["ind", "job", "firm"], "col4": ["ind", "job", "firm", "ind_k"],
         "col5": ["ind", "job"], "col6": ["ind", "job", "firm", "ind_k"]}[col]
    u = "uoia" if col == "col6" else "uoi"
    nm = ["const", "delayed", f"delayed_x_{u}"] + ([] if fe else [u])
    if "ind" in g: nm += ["experience_at_spell", "experience_sq"]
    if "job" in g: nm += [c for c in des.cols if c.startswith(("seniority=", "job_family="))]
    if "firm" in g: nm += ["log_firm_size", "log_review_volume"]
    if "ind_k" in g: nm += [c for c in des.cols if c.startswith("naics2=")]
    if bands: nm += [c for c in des.cols if c.startswith("band=")]
    if col != "col1": nm += time_names(des)
    return nm, fe, u


def summarise(f, gr, s, r, cell, col, u, label):
    dx = f"delayed_x_{u}"
    b1, s1 = f.b["delayed"], f.se["delayed"]; b2, s2 = f.b[dx], f.se[dx]
    has3 = u in f.b.index
    out = {"design": "D2", "cell": CELL_LABEL[cell], "window": WIN, "model": "LPM", "column": COL_LABEL[col],
           "col": col, "uoi_version": label, "unit": "pp per month (monthly exit hazard)",
           "b1": b1, "se_b1": s1, "p_b1": f.p["delayed"], "p_b1_wild": gwild(f, "delayed", REPS, SEED, "two"),
           "b2": b2, "se_b2": s2, "p_b2_two": f.p[dx], "p_b2_wild_two": gwild(f, dx, REPS, SEED, "two"),
           "p_b2_onesided": gonesided(f, dx), "p_b2_wild_onesided": gwild(f, dx, REPS, SEED, "pos"),
           "b3": f.b[u] if has3 else np.nan, "se_b3": f.se[u] if has3 else np.nan, "p_b3": f.p[u] if has3 else np.nan,
           "b3_status": "estimated" if has3 else "absorbed", "N": f.n, "obs_unit": "person-months",
           "n_spells": int(r.i.nunique()), "n_persons": int(s.user_id.iloc[r.i.unique()].nunique()), "events": float(r.ev.sum()),
           "firms": f.G, "r2": f.r2, "delayed_share": f.delayed_share, "mean_exit": f.ymean, "controls": CTRL_ROWS[col],
           "extra_controls": "months-in-grade band dummies (baseline hazard)"}
    ubar = gr.wD1[:, gr.des.pos[u]].sum() / gr.nD1.sum()
    h0 = f.mean_fit_D1 - b1 - b2 * ubar
    im = implied24(h0, b1, b2, f.V.loc[["delayed", dx], ["delayed", dx]].values)
    out.update({"h0_monthly_pp": h0, "b1_24m_implied": im["b1_24"], "se_b1_24m_implied": im["se_b1_24"],
                "b2_24m_implied": im["b2_24"], "se_b2_24m_implied": im["se_b2_24"]})
    return out


hdr("Hazard design D2 (primary)")
hz, cover = [], []
for cl in CELLS:
    s = spell_frame_d2(full, cl, 75)
    n_sp0 = len(s)
    s = s[(s.s0 + s.tq) >= FIX].reset_index(drop=True)        # t on/after the cut-off: the rating never sees a review after t
    r = segments8(s, lo_cal=FIX)
    r["cut"] = FIX
    fk = s.firm_key.to_numpy()[r.i.to_numpy()]
    r["u"] = lookup(VT, fk, r.cut.to_numpy(), CHOSEN); r["ua"] = lookup(VT, fk, r.cut.to_numpy(), ALT)
    r["lrv"] = lookup(VT, fk, r.cut.to_numpy(), "lrv")
    pm_all, ev_all = r.n.sum(), r.ev.sum()
    r = r.dropna(subset=["u", "ua", "lrv"]).reset_index(drop=True)
    # leak checks: cut-off never after the month of t, never after the first calendar month of the row
    tmon = (s.s0 + s.tq).to_numpy()[r.i.to_numpy()]
    check(f"D2 ({CELL_LABEL[cl]}): cut-off <= month of t for every person-month", (r.cut <= tmon).all())
    check(f"D2 ({CELL_LABEL[cl]}): cut-off <= Jan 1 of the person-month's year", (r.cut <= r.year * 12).all())
    assert r.groupby("i").ev.sum().max() <= 1
    cover.append({"cell": CELL_LABEL[cl], "spells (all)": n_sp0, "spells with t >= cut-off": len(s), "person-months before index filter": pm_all, "events before": ev_all,
                  "person-months kept": r.n.sum(), "events kept": r.ev.sum(), "share kept": r.n.sum() / pm_all,
                  "segment rows": len(r), "firms": len(np.unique(s.firm_key.to_numpy()[r.i.to_numpy()]))})
    print(cover[-1])
    des = Design8(s)
    gr = Grouped(s, r, des)
    print(f"[D2 ({CELL_LABEL[cl]})] person-months {gr.N:,.0f}, events {gr.events:,.0f}, firms {gr.G}")
    for col in COLS:
        nm, fe, u = names_for(des, col)
        f = gols(gr, nm, fe)
        o = summarise(f, gr, s, r, cl, col, u, NAME[ALT if col == "col6" else CHOSEN]); hz.append(o)
        print(f"  {COL_LABEL[col]:20s} b1={o['b1']:+.3f} ({o['se_b1']:.3f}) b2={o['b2']:+.3f} ({o['se_b2']:.3f}) "
              f"p1={o['p_b2_onesided']:.3f} wild1={o['p_b2_wild_onesided']:.3f} | 24m b1={o['b1_24m_implied']:+.1f} b2={o['b2_24m_implied']:+.2f}", flush=True)
    # bridge: old UOI-hat (spell-level, pooled 2017-26) on the identical person-month rows
    rb = r.copy(); rb["u"] = s.UOI_hat.to_numpy(float)[rb.i.to_numpy()]
    grb = Grouped(s, rb, des)
    for col in ("col4", "col5"):
        nm, fe, u = names_for(des, col)
        f = gols(grb, nm, fe)
        o = summarise(f, grb, s, rb, cl, col, u, NAME["UOI_hat"] + " (bridge)"); hz.append(o)
        print(f"  bridge {COL_LABEL[col]:13s} b1={o['b1']:+.3f} ({o['se_b1']:.3f}) b2={o['b2']:+.3f} ({o['se_b2']:.3f})", flush=True)
    del gr, grb, r, rb
HZ = pd.DataFrame(hz)
check("no b3 estimated under firm FE (D2)", HZ[HZ.col == "col5"].b3.isna().all())
pd.to_pickle({"SP": SP, "HZ": HZ, "LEAK": pd.DataFrame(leak), "COVER": pd.DataFrame(cover)}, f"{DAT}/stage3.pkl")
pd.concat([SP, HZ]).drop(columns=["controls"]).to_csv(f"{DAT}/results_v8_all.csv", index=False)
save_checks("stage3")
print(f"stage 3 done ({time.time() - t0:.0f}s)")
