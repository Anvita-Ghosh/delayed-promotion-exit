"""v6 Stage 3: complements vs substitutes (C1-C7). Saturated 2 x 2: Exit = a + b1 D + b3 High + b2 (D x High) + controls.
Cross-difference Y(1,1) - Y(0,1) - Y(1,0) + Y(0,0) = b2. Complements if b2 > 0 (supermodular), substitutes if b2 < 0."""
import sys, time
sys.path.insert(0, "src")
from v6_common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

Tee("stage3_complementarity")
plt.rcParams.update(STYLE)
t0 = time.time()
base = load_base()
firm = pd.read_csv(f"{P}/uoi_v5.csv")[["firm_key", "UOI_hat", "UOI4", "UOI2"]]
SPEC = {"(i) no controls": dict(groups=[], fe=[]), "(ii) + individual & job": dict(groups=["individual", "job"], fe=[]),
        "(iii) as column 4": dict(groups=["individual", "job", "firm", "industry"], fe=[]),
        "(iv) + firm FE": dict(groups=["individual", "job"], fe=["firm_key"])}
GROUPS = [(0, 0, "on-time, low UOI"), (1, 0, "delayed, low UOI"), (0, 1, "on-time, high UOI"), (1, 1, "delayed, high UOI")]


def prep(cell, index="UOI_hat", contrast="median", exclude_open=False):
    d = make_sample(base, cell, 75, 24, "UOI_hat")
    if exclude_open:
        d = d[~open_flag(d)]
    fs = firm[firm.firm_key.isin(d.firm_key.unique())].copy()        # cut-offs over the firms in THIS sample
    if contrast == "median":
        fs["high"] = (fs[index] > fs[index].median()).astype(float)
    else:                                                               # tercile: top vs bottom, middle dropped
        lo, hi = fs[index].quantile([1 / 3, 2 / 3])
        fs["high"] = np.where(fs[index] >= hi, 1.0, np.where(fs[index] <= lo, 0.0, np.nan))
    n0 = len(d)
    d = d.drop(columns=["uoi", "delayed_x_uoi"]).merge(fs[["firm_key", "high"]], on="firm_key", how="left")
    assert len(d) == n0
    d = d.dropna(subset=["high"]).copy()
    d["uoi"] = d.high; d["delayed_x_uoi"] = d.delayed * d.high
    return d, fs


def verdict(b2, p_pos, p_neg):
    if pd.isna(b2):
        return ""
    if b2 > 0 and p_pos < 0.05:
        return "complements"
    if b2 < 0 and p_neg < 0.05:
        return "substitutes"
    return "not distinguishable from additive"


tests, cells_rows, figdat = [], [], {}
VARIANTS = [("UOI_hat", "median", False), ("UOI4", "median", False), ("UOI2", "median", False),
            ("UOI_hat", "tercile", False), ("UOI_hat", "median", True)]
hdr("C1-C5. 2 x 2 complementarity regressions")
for index, contrast, exo in VARIANTS:
    vlabel = f"{index} {contrast}{' excl. open spells' if exo else ''}"
    for cl in CELLS:
        d, fs = prep(cl, index, contrast, exo)
        cuts = f"high = {int(fs.high.sum())} of {fs.high.notna().sum()} firms"
        for sname, sp in SPEC.items():
            fe_firm = "firm_key" in sp["fe"]
            f = ols(d, terms(sp["groups"], sp["fe"], uoi=not fe_firm))
            if fe_firm:
                assert "uoi" not in f.b.index
            yhat = f._X @ f.b.values
            # C2 cell means
            ntot = 0
            for D, Hh, lab in GROUPS:
                m = (d.delayed.values == D) & (d.high.values == Hh); ntot += m.sum()
                cells_rows.append({"index": index, "contrast": contrast, "sample": "excl. open" if exo else "at-risk", "cell": CELL_LABEL[cl],
                                   "spec": sname, "D": D, "High": Hh, "group": lab, "N": int(m.sum()),
                                   "mean_exit_raw": d.exit.values[m].mean() if m.any() else np.nan,
                                   "mean_exit_predicted": yhat[m].mean() if m.any() else np.nan})
            assert ntot == len(d), "2x2 cell Ns do not sum to N"
            b2 = lincom(f, {"delayed_x_uoi": 1})
            pw_pos = wild_bootstrap(f, "delayed_x_uoi", 9999, SEED, "pos"); pw_two = wild_bootstrap(f, "delayed_x_uoi", 9999, SEED, "two")
            p_neg = 1 - b2["p_one_pos"]
            v = verdict(b2["est"], b2["p_one_pos"], p_neg)
            combos = {"b2 cross-difference (D x High)": {"delayed_x_uoi": 1},
                      "b1 delay effect, weak culture": {"delayed": 1},
                      "b1+b2 delay effect, strong culture": {"delayed": 1, "delayed_x_uoi": 1},
                      "b3 culture effect, on-time spells": {"uoi": 1},
                      "b3+b2 culture effect, delayed spells": {"uoi": 1, "delayed_x_uoi": 1},
                      "b1+b2+b3 joint effect": {"delayed": 1, "delayed_x_uoi": 1, "uoi": 1},
                      "L1 = b3 - (b1+b2)": {"uoi": 1, "delayed": -1, "delayed_x_uoi": -1},
                      "L2 = b2 - (b1+b3)": {"delayed_x_uoi": 1, "delayed": -1, "uoi": -1}}
            for q_, w in combos.items():
                r = lincom(f, w)
                tests.append({"index": index, "contrast": contrast, "sample": "excl. open" if exo else "at-risk", "cell": CELL_LABEL[cl],
                              "spec": sname, "quantity": q_, "estimate": r["est"], "se": r["se"], "p_two_sided": r["p_two"],
                              "p_one_sided_pos": r["p_one_pos"], "p_wild_one_sided_pos": pw_pos if q_.startswith("b2 ") else np.nan,
                              "p_wild_two_sided": pw_two if q_.startswith("b2 ") else np.nan,
                              "verdict": v if q_.startswith("b2 ") else "", "N": f.n, "firms": f.G, "high_definition": cuts})
            print(f"[{vlabel}] cell ({CELL_LABEL[cl]}) {sname}: N={f.n:,} firms={f.G} b2={b2['est']:+.3f} ({b2['se']:.3f}) "
                  f"p1={b2['p_one_pos']:.4f} wild={pw_pos:.4f} -> {v}", flush=True)
            if (index, contrast, exo) == ("UOI_hat", "median", False) and sname == "(iii) as column 4":
                xbar = f._X.mean(0); pts = {}
                for D, Hh, lab in GROUPS:
                    w = {nm: xbar[i] for i, nm in enumerate(f.names)}
                    w.update({"const": 1.0, "delayed": D, "uoi": Hh, "delayed_x_uoi": D * Hh})
                    pts[(D, Hh)] = lincom(f, w)
                figdat[cl] = (pts, b2, pw_pos, f.n, f.G, cuts)
check("2x2 cell Ns sum to the sample N in every regression", True)
T = pd.DataFrame(tests); T.to_csv(f"{TAB}/complementarity_tests.csv", index=False)
C = pd.DataFrame(cells_rows); C.to_csv(f"{TAB}/complementarity_2x2_cells.csv", index=False)

hdr("C6. Continuous version (columns 4 and 5): cross-partial b2 and ME of D at p10/p50/p90 of UOI-hat")
L = pd.read_csv(f"{TAB}/reg_tables_abcd_long.csv")
cont = []
for cl in CELLS:
    d = make_sample(base, cl, 75, 24, "UOI_hat")
    fu = firm[firm.firm_key.isin(d.firm_key.unique())].UOI_hat
    for col in ("col4", "col5"):
        r = L[(L.cell == CELL_LABEL[cl]) & (L.column == col)].iloc[0]
        cont.append({"index": "UOI_hat", "contrast": "continuous", "sample": "at-risk", "cell": CELL_LABEL[cl], "spec": col,
                     "quantity": "b2 cross-partial (D x UOI-hat, per SD)", "estimate": r.b2, "se": r.se_b2,
                     "p_two_sided": 2 * min(r.p_b2_cluster_onesided, 1 - r.p_b2_cluster_onesided), "p_one_sided_pos": r.p_b2_cluster_onesided,
                     "p_wild_one_sided_pos": r.p_b2_wild_onesided, "N": r.N, "firms": r.firms,
                     "verdict": verdict(r.b2, r.p_b2_cluster_onesided, 1 - r.p_b2_cluster_onesided)})
        for pc in (10, 50, 90):
            u = np.percentile(fu, pc)
            est = r.b1 + r.b2 * u; se = np.sqrt(r.se_b1 ** 2 + u ** 2 * r.se_b2 ** 2 + 2 * u * r.cov_b1_b2)
            tt = est / se
            cont.append({"index": "UOI_hat", "contrast": "continuous", "sample": "at-risk", "cell": CELL_LABEL[cl], "spec": col,
                         "quantity": f"ME of D at p{pc} of UOI-hat ({u:+.2f})", "estimate": est, "se": se,
                         "p_two_sided": 2 * stats.t.sf(abs(tt), r.firms - 1), "p_one_sided_pos": stats.t.sf(tt, r.firms - 1), "N": r.N, "firms": r.firms})
cont = pd.DataFrame(cont); print(cont[["cell", "spec", "quantity", "estimate", "se", "p_two_sided"]].round(3).to_string(index=False))
T = pd.concat([T, cont], ignore_index=True); T.to_csv(f"{TAB}/complementarity_tests.csv", index=False)

hdr("C4 summary: verdicts")
vv = T[T.quantity.str.startswith("b2 ")][["index", "contrast", "sample", "cell", "spec", "estimate", "se", "p_one_sided_pos",
                                         "p_wild_one_sided_pos", "verdict"]]
print(vv.round(4).to_string(index=False))
print("\nverdict counts:"); print(vv.verdict.value_counts().to_string())

hdr("C7. Figure")
fig, axes = plt.subplots(2, 2, figsize=(13, 10), sharey=True)
for ax, cl in zip(axes.flat, CELLS):
    pts, b2, pw, n, G, cuts = figdat[cl]
    for Hh, colr, lab in ((0, BLUE, "Low UOI-hat (<= median)"), (1, RED, "High UOI-hat (> median)")):
        y = [pts[(0, Hh)]["est"], pts[(1, Hh)]["est"]]; e = [1.96 * pts[(0, Hh)]["se"], 1.96 * pts[(1, Hh)]["se"]]
        ax.errorbar([0 + (Hh - .5) * .06, 1 + (Hh - .5) * .06], y, yerr=e, color=colr, marker="o", lw=2, capsize=4, label=lab)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["On time", "Delayed (P75)"]); ax.set_xlim(-.3, 1.3)
    ax.set_title(f"({CELL_LABEL[cl]}) {CELL_DESC[cl]}: N = {n:,}, {G} firms", loc="left", fontsize=12)
    ax.text(.03, .05, f"cross-difference b2 = {b2['est']:+.1f} pp (SE {b2['se']:.1f})\none-sided p = {b2['p_one_pos']:.3f}; wild p = {pw:.3f}",
            transform=ax.transAxes, fontsize=10, va="bottom")
    ax.grid(axis="y", color="#e5e5e5")
axes[0, 0].set_ylabel("Predicted exit within 24 months (pp)"); axes[1, 0].set_ylabel("Predicted exit within 24 months (pp)")
axes[0, 0].legend(frameon=False, loc="upper right")
fig.suptitle("Complements or substitutes? Predicted exit by delay and high/low UOI-hat (column-4 controls at sample means, 95% CI)\n"
             "Parallel lines = additive; fanning out = complements; converging or crossing = substitutes. High = above the median "
             "UOI-hat of the firms in each sample.", x=.01, ha="left", fontsize=12)
fig.tight_layout(); savefig(fig, "complementarity_2x2.png"); plt.close(fig)
save_checks("stage3")
print(f"stage 3 done ({time.time()-t0:.0f}s)")
