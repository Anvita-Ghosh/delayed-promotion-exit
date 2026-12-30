"""v7 Stage 2a: spell-level designs D0 (v6), D0c (v6 design with the corrected stay exit; diagnostic) and D1 (landmark),
cells (a)-(d), P75, H = 24, six-column progression, firm-clustered SE + WCR wild bootstrap (9,999 Rademacher, seed 42).
Stage 2b (src/v7_stage2b_hazard.py) runs D2/D3. The primary design is read from logs/primary_design.json (fixed in stage 1)."""
import sys, time
sys.path.insert(0, "src")
from v7_common import *
from v5_reg import SPECS, formula_terms

Tee("stage2a_spell_designs")
t0 = time.time()
RULE = json.load(open(f"{LOG}/primary_design.json"))
print(f"Primary design (pre-registered in stage 1, {RULE['decided_at']}): {RULE['primary']}")
REPS = 9999
base = load_base()
for _c in ["startdate", "enddate", "spell_end", "firm_exit_date"]:
    base[_c] = pd.to_datetime(base[_c])
full = load_full()
fullE = full[full.estimation == 1]
CTRL_ROWS = {"col1": ("", "", "", "", ""), "col2": ("✓", "✓", "", "", ""), "col3": ("✓", "✓", "✓", "", ""),
             "col4": ("✓", "✓", "✓", "✓", ""), "col5": ("✓", "✓", "absorbed", "absorbed", "✓"), "col6": ("✓", "✓", "✓", "✓", "")}


def run_col(d, col, design, cell, window, extra=()):
    tt = formula_terms(col, extra if col != "col1" else ())
    f = ols(d, tt)
    fe = "firm_key" in SPECS[col]["fe"]
    if fe:
        assert "uoi" not in f.b.index, "b3 estimated under firm FE"
    b1, s1, p1 = coef(f, "delayed"); b2, s2, p2 = coef(f, "delayed_x_uoi"); b3, s3, p3 = coef(f, "uoi")
    return {"design": design, "cell": CELL_LABEL[cell], "window": window, "model": "LPM", "column": COL_LABEL[col], "col": col,
            "uoi_version": "UOI-2" if col == "col6" else "UOI-hat", "unit": "pp, 24-month exit",
            "b1": b1, "se_b1": s1, "p_b1": p1, "b2": b2, "se_b2": s2, "p_b2_two": p2, "p_b2_onesided": p_one_sided_pos(f, "delayed_x_uoi"),
            "p_b2_wild_onesided": wild_bootstrap(f, "delayed_x_uoi", REPS, SEED, "pos"),
            "b3": b3, "se_b3": s3, "p_b3": p3, "b3_status": "absorbed" if fe else "estimated",
            "N": f.n, "obs_unit": "spells", "n_spells": f.n, "n_persons": d.user_id.nunique(), "firms": f.G, "r2": f.r2,
            "delayed_share": d.delayed.mean(), "mean_exit": d.exit.mean(), "cov_b1_b2": f.V.loc["delayed", "delayed_x_uoi"],
            "controls": CTRL_ROWS[col], "extra_controls": ",".join(extra) if col != "col1" else ""}


rows = []
for cl in CELLS:
    hdr(f"Cell ({CELL_LABEL[cl]}) {CELL_DESC[cl]}")
    for col in COLS:
        uoi = SPECS[col]["uoi"]
        # D0: the v6 design, unchanged (v4 exit dates / at-risk flags)
        d = make_sample(base, cl, 75, 24, uoi)
        rows.append(run_col(d, col, "D0", cl, "v6 window (spell start 2017-01..2024-05)"))
        # D0c: same window / thresholds / rule, corrected stay exit (diagnostic)
        d = make_sample(fullE[fullE[f"in7_{cl}_q75"] == 1], cl, 75, 24, uoi, exit_col=f"exit7_{cl}_q75", at_risk=False)
        assert not (d.firm_exit_date_c.notna() & (d.firm_exit_date_c <= d[f"t_{cl}_q75"])).any()
        rows.append(run_col(d, col, "D0c", cl, "v6 window (spell start 2017-01..2024-05)"))
        # D1: landmark, corrected exit, open spells dropped, months since move, main = t in 2017-2024, robustness = full window
        for w in ("main", "full"):
            d = make_d1(full, cl, 75, w, uoi=uoi)
            assert not (d.firm_exit_date_c.notna() & (d.firm_exit_date_c <= d.t)).any(), "exit on or before t in D1"
            rows.append(run_col(d, col, "D1", cl, "main (t in 2017-2024)" if w == "main" else "full window (t from 2011)",
                                extra=("months_since_move",)))
        for r in rows[-4:]:
            print(f"{r['design']:4s} {r['window'][:22]:22s} {r['column']:20s} N={r['N']:>7,} firms={r['firms']:>3} b1={r['b1']:+7.2f} ({r['se_b1']:.2f}) "
                  f"b2={r['b2']:+6.2f} ({r['se_b2']:.2f}) p1={r['p_b2_onesided']:.3f} wild={r['p_b2_wild_onesided']:.3f}", flush=True)
L = pd.DataFrame(rows)
for cl in CELLS:
    n = L[(L.design == "D0") & (L.cell == CELL_LABEL[cl])].firms.unique()
    check(f"D0 cluster count cell ({CELL_LABEL[cl]}) = {EXPECTED_CLUSTERS_D0[cl]}", list(n) == [EXPECTED_CLUSTERS_D0[cl]], f"actual {list(n)}")
r5 = L[(L.design == "D0") & (L.cell == "a") & (L.col == "col5")].iloc[0]
check("D0 reproduces v6 column 5 cell (a)", round(r5.b1, 3) == -33.678 and round(r5.b2, 3) == 4.234 and r5.N == 10275)
check("no b3 estimated under firm FE (spell designs)", L[L.col == "col5"].b3.isna().all())
for (dz, w), g in L.groupby(["design", "window"]):
    print(f"clusters {dz} {w}: " + ", ".join(f"({c}) {int(g[g.cell == c].firms.iloc[0])}" for c in "abcd"))
L.to_pickle(f"{DAT}/results_spell_designs.pkl"); L.drop(columns=["controls"]).to_csv(f"{DAT}/results_spell_designs.csv", index=False)
save_checks("stage2a")
print(f"stage 2a done ({time.time()-t0:.0f}s)")
