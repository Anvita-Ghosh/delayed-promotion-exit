"""v7 Stage 2c (optional D3): Cox proportional-hazards model with time-varying Delayed (start-stop data, time = months in
grade), main window (calendar months 2017-01..2024-12, left-truncated at entry), internal moves censored, corrected stay
exit. Column-4 analogue: Delayed, Delayed x UOI-hat, UOI-hat, individual, job, firm controls, industry dummies.
Column-5 analogue: firm strata (absorbs UOI-hat). Firm-clustered robust (sandwich) SEs via lifelines cluster_col.
Usage: python src/v7_stage2c_cox.py [fraction]  (fraction < 1 runs a seeded person subsample for timing)."""
import sys, time, warnings
sys.path.insert(0, "src")
from v7_common import *
from lifelines import CoxPHFitter

frac = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
Tee("stage2c_cox")
warnings.filterwarnings("ignore")
t0 = time.time()
full = load_full()


def startstop(s, window="main"):
    lo_cal, hi_cal = (2017 * 12, 2024 * 12 + 11) if window == "main" else (2010 * 12, 2026 * 12 + 3)
    T, s0, tq, ev = s["T"].to_numpy(), s["s0"].to_numpy(), s["tq"].to_numpy(), s["event"].to_numpy()
    mlo = np.maximum(1, lo_cal - s0 + 1); mhi = np.minimum(T, hi_cal - s0 + 1)
    parts = []
    for dd in (0, 1):
        lo = np.maximum(mlo, tq + 1) if dd else mlo
        hi = mhi if dd else np.minimum(mhi, tq)
        ok = hi >= lo
        e = (ev == 1) & (hi == T) & ok
        parts.append(pd.DataFrame({"i": np.flatnonzero(ok), "entry": (lo - 1)[ok], "stop": hi[ok], "delayed": dd, "event": e[ok].astype(int)}))
    return pd.concat(parts, ignore_index=True)


rows = []
for cl in ["A"]:   # D3 is optional; run for cell (a) only (time: lifelines Efron fit on ~1M start-stop rows)
    s = spell_frame_d2(full, cl, 75).reset_index(drop=True)
    if frac < 1:
        us = s.user_id.drop_duplicates().sample(frac=frac, random_state=SEED)
        s = s[s.user_id.isin(us)].reset_index(drop=True)
    ss = startstop(s)
    sp = s.iloc[ss.i.to_numpy()].reset_index(drop=True)
    X = pd.DataFrame({"entry": ss.entry.to_numpy(float), "stop": ss.stop.to_numpy(float), "event": ss.event.to_numpy(),
                      "delayed": ss.delayed.to_numpy(float), "delayed_x_uoi": ss.delayed.to_numpy(float) * sp.uoi.to_numpy(float),
                      "uoi": sp.uoi.to_numpy(float), "experience_at_spell": sp.experience_at_spell.to_numpy(float),
                      "experience_sq": sp.experience_sq.to_numpy(float) / 100.0, "log_firm_size": sp.log_firm_size.to_numpy(float),
                      "log_review_volume": sp.log_review_volume.to_numpy(float), "firm_key": sp.firm_key.to_numpy(),
                      "cluster": pd.factorize(sp.firm_key)[0]})
    for col, pref in (("seniority", "sen"), ("job_family", "fam"), ("naics2", "nai")):
        dm = pd.get_dummies(sp[col].astype(str), prefix=pref, dtype=float).iloc[:, 1:]
        X = pd.concat([X, dm], axis=1)
    X = X[X.stop > X.entry]
    print(f"({CELL_LABEL[cl]}) start-stop rows {len(X):,} from {len(s):,} spells; events {X.event.sum():,}", flush=True)
    base_cols = ["delayed", "delayed_x_uoi", "experience_at_spell", "experience_sq"] + [c for c in X.columns if c.startswith(("sen_", "fam_"))]
    for col, cols, strata in (("col4", base_cols + ["uoi", "log_firm_size", "log_review_volume"] + [c for c in X.columns if c.startswith("nai_")], None),
                              ("col5", base_cols, ["firm_key"])):
        tc = time.time()
        use = X[["entry", "stop", "event", "firm_key", "cluster"] + cols].copy()
        keep = [c for c in cols if use[c].std() > 0]
        use = use[["entry", "stop", "event", "firm_key", "cluster"] + keep]
        if not strata:
            use = use.drop(columns=["firm_key"])
        cph = CoxPHFitter(penalizer=0.0)
        try:
            if strata:
                cph.fit(use, duration_col="stop", event_col="event", entry_col="entry", strata=strata, cluster_col="cluster", robust=True)
            else:
                cph.fit(use, duration_col="stop", event_col="event", entry_col="entry", cluster_col="cluster", robust=True)
            naive = CoxPHFitter(penalizer=0.0)
            naive.fit(use.drop(columns=["cluster"]), duration_col="stop", event_col="event", entry_col="entry", **({"strata": strata} if strata else {}))
        except Exception as e:
            print(f"   {col}: FAILED {type(e).__name__}: {e}"); rows.append({"cell": CELL_LABEL[cl], "col": col, "status": f"failed: {e}"}); continue
        sm = cph.summary
        b1, s1 = sm.loc["delayed", "coef"], sm.loc["delayed", "se(coef)"]; b2, s2 = sm.loc["delayed_x_uoi", "coef"], sm.loc["delayed_x_uoi", "se(coef)"]
        G = use.cluster.nunique(); nsm = naive.summary
        r = {"design": "D3", "cell": CELL_LABEL[cl], "window": "main (months 2017-01..2024-12)", "model": "Cox", "col": col,
             "column": {"col4": "(4) + industry FE", "col5": "(5) + firm FE"}[col] + (" [firm strata]" if strata else ""),
             "unit": "log hazard ratio", "b1": b1, "se_b1": s1, "p_b1": sm.loc["delayed", "p"], "hr_delayed": float(np.exp(b1)),
             "b2": b2, "se_b2": s2, "p_b2_two": sm.loc["delayed_x_uoi", "p"], "p_b2_onesided": float(stats.norm.sf(b2 / s2)),
             "p_b2_wild_onesided": np.nan, "b3": sm.loc["uoi", "coef"] if "uoi" in sm.index else np.nan,
             "se_b3": sm.loc["uoi", "se(coef)"] if "uoi" in sm.index else np.nan, "p_b3": sm.loc["uoi", "p"] if "uoi" in sm.index else np.nan,
             "b3_status": "estimated" if "uoi" in sm.index else "absorbed (firm strata)", "N": len(use), "obs_unit": "start-stop rows",
             "n_spells": len(s), "events": int(use.event.sum()), "firms": G, "concordance": cph.concordance_index_,
             "se_b1_model_based": nsm.loc["delayed", "se(coef)"], "se_b2_model_based": nsm.loc["delayed_x_uoi", "se(coef)"],
             "sample_fraction": frac, "status": "ok", "seconds": time.time() - tc}
        rows.append(r)
        print(f"   {col}: b1={b1:+.3f} (robust {s1:.3f}, model {r['se_b1_model_based']:.3f}) HR={np.exp(b1):.3f}; b2={b2:+.3f} (robust {s2:.3f}, "
              f"model {r['se_b2_model_based']:.3f}) one-sided p={r['p_b2_onesided']:.3f}; "
              f"{time.time()-tc:.0f}s", flush=True)
    if frac < 1:
        break
C = pd.DataFrame(rows)
C.to_pickle(f"{DAT}/results_d3_cox.pkl")
print(f"stage 2c done ({time.time()-t0:.0f}s)")
