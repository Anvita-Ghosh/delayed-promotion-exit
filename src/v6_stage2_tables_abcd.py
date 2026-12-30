"""v6 Stage 2: six-column regression tables for every benchmark cell (a)-(d) (B1-B5)."""
import sys, time
sys.path.insert(0, "src")
from v6_common import *

Tee("stage2_tables_abcd")
t0 = time.time()
base = load_base()
CK = "✓"


def run_cell(cell, q=75, H=24, cols=COLS, wild=True, sample_filter=None, label=""):
    rows = []
    for s in cols:
        d = make_sample(base, cell, q, H, SPECS[s]["uoi"])
        if sample_filter is not None:
            d = d[sample_filter(d)]
        T = formula_terms(s)
        r = {"q": q, "H": H, "cell": CELL_LABEL[cell], "column": s, "column_label": COL_LABEL.get(s, s), "sample": label or "at-risk",
             "N": len(d), "firms": d.firm_key.nunique(), "delayed_share": d.delayed.mean() if len(d) else np.nan,
             "mean_exit": d.exit.mean() if len(d) else np.nan}
        X, names = design(d, T) if len(d) else (np.zeros((0, 1)), [])
        if len(d) < 200 or len(d) - X.shape[1] < 30 or d.firm_key.nunique() < 20:
            r["status"] = "not estimated (N < 200, N - K < 30 or < 20 firms)"; rows.append(r); continue
        f = ols(d, T)
        b1, s1, p1 = coef(f, "delayed"); b2, s2, _ = coef(f, "delayed_x_uoi"); b3, s3, p3 = coef(f, "uoi")
        if "firm_key" in SPECS[s]["fe"]:
            assert "uoi" not in f.b.index, "b3 estimated under firm FE with firm-level UOI"
        r.update({"status": "ok", "N": f.n, "firms": f.G, "r2": f.r2, "b1": b1, "se_b1": s1, "p_b1": p1, "b2": b2, "se_b2": s2,
                  "p_b2_cluster_onesided": p_one_sided_pos(f, "delayed_x_uoi"), "b3": b3, "se_b3": s3, "p_b3": p3,
                  "b3_status": "absorbed" if pd.isna(b3) else "estimated", "cov_b1_b2": f.V.loc["delayed", "delayed_x_uoi"],
                  "p_b1_wild": wild_bootstrap(f, "delayed", 9999, SEED, "two") if wild else np.nan,
                  "p_b2_wild_onesided": wild_bootstrap(f, "delayed_x_uoi", 9999, SEED, "pos") if wild else np.nan})
        rows.append(r)
        print(f"P{q} H{H} cell ({CELL_LABEL[cell]}) {s}{(' ['+label+']') if label else ''}: N={f.n:,} firms={f.G} "
              f"b1={b1:+.3f} ({s1:.3f}) b2={b2:+.3f} ({s2:.3f}) p1(b2)={r['p_b2_cluster_onesided']:.4f} wild={r['p_b2_wild_onesided']:.4f}", flush=True)
    return rows


def wide(R, cell):
    R = R.set_index("column")
    def cf(v, p): return "" if pd.isna(v) else f"{v:.3f}{stars(p)}"
    def se(v): return "" if pd.isna(v) else f"({v:.3f})"
    sp = SPECS
    out = [["Delayed (b1)"] + [cf(R.loc[c, "b1"], R.loc[c, "p_b1"]) for c in COLS],
           [""] + [se(R.loc[c, "se_b1"]) for c in COLS],
           ["Delayed x UOI (b2)"] + [cf(R.loc[c, "b2"], R.loc[c, "p_b2_cluster_onesided"]) for c in COLS],
           [""] + [se(R.loc[c, "se_b2"]) for c in COLS],
           ["UOI (b3)"] + ["absorbed" if R.loc[c, "b3_status"] == "absorbed" else cf(R.loc[c, "b3"], R.loc[c, "p_b3"]) for c in COLS],
           [""] + [se(R.loc[c, "se_b3"]) for c in COLS],
           ["UOI version"] + ["UOI-2" if sp[c]["uoi"] == "UOI2" else "UOI-hat" for c in COLS],
           ["Individual controls"] + [CK if "individual" in sp[c]["groups"] else "" for c in COLS],
           ["Job controls (level, family)"] + [CK if "job" in sp[c]["groups"] else "" for c in COLS],
           ["Firm controls"] + [CK if "firm" in sp[c]["groups"] else ("absorbed" if "firm_key" in sp[c]["fe"] else "") for c in COLS],
           ["Industry FE"] + [CK if "industry" in sp[c]["groups"] else ("absorbed" if "firm_key" in sp[c]["fe"] else "") for c in COLS],
           ["Firm FE"] + [CK if "firm_key" in sp[c]["fe"] else "" for c in COLS],
           ["p(b1 = 0), clustered"] + [f"{R.loc[c, 'p_b1']:.4f}" for c in COLS],
           ["p(b2 <= 0), clustered one-sided"] + [f"{R.loc[c, 'p_b2_cluster_onesided']:.4f}" for c in COLS],
           ["p(b2 <= 0), wild one-sided"] + [f"{R.loc[c, 'p_b2_wild_onesided']:.4f}" for c in COLS],
           ["N (spells)"] + [f"{int(R.loc[c, 'N']):,}" for c in COLS],
           ["Firms"] + [f"{int(R.loc[c, 'firms'])}" for c in COLS],
           ["R2"] + [f"{R.loc[c, 'r2']:.4f}" for c in COLS],
           ["Delayed share"] + [f"{R.loc[c, 'delayed_share']:.3f}" for c in COLS]]
    return pd.DataFrame(out, columns=[""] + [COL_LABEL[c] for c in COLS])


NOTE = ("LPM; outcome = exit from the firm within 24 months of the threshold date t, in pp. Sample: estimation window, "
        "mid-career, at risk at t. Delayed = still in the spell at t (conditional Kaplan-Meier P75 wait for the cell). "
        "Firm-clustered SEs in parentheses. * p<0.10, ** p<0.05, *** p<0.01; b2 stars use the one-sided p. Wild: wild-cluster "
        "restricted bootstrap, Rademacher, 9,999 reps, null imposed.")

hdr("B1/B2. Four regression tables, P75, H24")
allrows = []
for cl in CELLS:
    R = pd.DataFrame(run_cell(cl)); allrows.append(R)
    check(f"cell ({CELL_LABEL[cl]}) clusters = {EXPECTED_CLUSTERS[cl]} (data, not 127)", (R.firms == EXPECTED_CLUSTERS[cl]).all(),
          str(R.firms.unique().tolist()))
    check(f"cell ({CELL_LABEL[cl]}) same N in all six columns", R.N.nunique() == 1, str(R.N.unique().tolist()))
    W = wide(R, cl); W.to_csv(f"{TAB}/reg_table_cell_{CELL_LABEL[cl]}.csv", index=False)
    to_latex(W, f"{TAB}/reg_table_cell_{CELL_LABEL[cl]}.tex",
             f"Delayed promotion, UOI and exit: cell ({CELL_LABEL[cl]}) {CELL_DESC[cl]}, P75, H = 24", NOTE)
L75 = pd.concat(allrows, ignore_index=True); L75.to_csv(f"{TAB}/reg_tables_abcd_long.csv", index=False)
v5t2 = pd.read_csv("outputs/v5/data/table2_results_v5.csv").set_index("model")
same = all(abs(L75[(L75.cell == CELL_LABEL[c]) & (L75.column == "col5")].b1.iloc[0] - v5t2.loc[f"cell_{CELL_LABEL[c]}", "b1"]) < 1e-9
           and L75[(L75.cell == CELL_LABEL[c]) & (L75.column == "col5")].N.iloc[0] == v5t2.loc[f"cell_{CELL_LABEL[c]}", "N"] for c in CELLS)
check("col5 by cell reproduces v5 Table 2 (b1 and N)", same)
check("no b3 estimated under firm FE (col5)", L75[L75.column == "col5"].b3.isna().all())

hdr("B3. P50 and P90 (long)")
for q in (50, 90):
    Lq = pd.DataFrame(sum([run_cell(cl, q) for cl in CELLS], []))
    Lq.to_csv(f"{TAB}/reg_tables_abcd_p{q}.csv", index=False)
    print(f"P{q}: {(Lq.status == 'ok').sum()} of {len(Lq)} regressions estimated")

hdr("B4. Column 5 per cell excluding spells still open at 2026-05-01")
B4 = []
for cl in CELLS:
    d_all = make_sample(base, cl, 75, 24, "UOI_hat")
    rr = run_cell(cl, cols=["col5"], sample_filter=lambda d: ~open_flag(d), label="excluding still-open spells")
    for r in rr:
        r["n_open_dropped"] = int(open_flag(d_all).sum()); r["share_open"] = open_flag(d_all).mean()
    B4 += rr
B4 = pd.DataFrame(B4); B4.to_csv(f"{TAB}/reg_abcd_excluding_open.csv", index=False)
print(B4[["cell", "N", "firms", "share_open", "b1", "se_b1", "b2", "se_b2", "p_b2_cluster_onesided", "p_b2_wild_onesided"]].round(4).to_string(index=False))

hdr("B5. Comparison of b1, b2 by cell for columns 1, 4, 5")
cmp = L75[L75.column.isin(["col1", "col4", "col5"])][["cell", "column", "N", "firms", "b1", "se_b1", "p_b1", "b2", "se_b2",
                                                      "p_b2_cluster_onesided", "p_b2_wild_onesided"]]
cmp.to_csv(f"{TAB}/reg_abcd_comparison.csv", index=False); print(cmp.round(3).to_string(index=False))
save_checks("stage2")
print(f"stage 2 done ({time.time()-t0:.0f}s)")
