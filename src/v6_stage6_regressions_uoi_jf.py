"""v6 Stage 6: regressions with UOI at firm x job family (E4) and its 2 x 2 complementarity check (E5)."""
import sys, time
sys.path.insert(0, "src")
from v6_common import *

Tee("stage6_regressions_uoi_jf")
t0 = time.time()
base = load_base()
cells = pd.read_csv(f"{DAT}/uoi_jf_v6.csv"); cells = cells[cells.min_reviews == 30]
ffb = pd.read_csv(f"{P}/uoi_jf_firm_fallback_v6.csv")
n0 = len(base)
base = merge_log(base, cells[["firm_key", "job_family", "UOI_hat_jf", "fallback"]], "left", ["firm_key", "job_family"], "base <- UOI_hat_jf cells")
base = merge_log(base, ffb[["firm_key", "UOI_hat_jf", "firm_UOI_hat_sw"]].rename(columns={"UOI_hat_jf": "fb"}), "left", "firm_key", "base <- firm fallback")
assert len(base) == n0
nocell = base.UOI_hat_jf.isna()
base.loc[nocell, "UOI_hat_jf"] = base.loc[nocell, "fb"]; base["fallback"] = base.fallback.fillna(1)
base["firm_fam"] = base.firm_key.astype(str) + "|" + base.job_family.astype(str)
check("UOI_hat_jf finite for every estimation spell after fallback", np.isfinite(base.UOI_hat_jf).all(), f"{int(nocell.sum()):,} spells without a review cell")

CC = {"(1) baseline": dict(groups=[], fe=[]), "(2) + indiv & job": dict(groups=["individual", "job"], fe=[]),
      "(3) + firm ctrls + industry FE": dict(groups=["individual", "job", "firm", "industry"], fe=[]),
      "(4) + firm FE": dict(groups=["individual", "job"], fe=["firm_key"]),
      "(5) + firm x family FE": dict(groups=["individual", "job"], fe=["firm_fam"]),
      "(6) = (4) excl. fallback cells": dict(groups=["individual", "job"], fe=["firm_key"], own_only=True)}
rows = []
hdr("E4. Regressions, P75, H24")
for cl in CELLS:
    for version, ucol in (("UOI_hat_jf (firm x family)", "UOI_hat_jf"), ("firm UOI-hat (same sample, spell-weighted std)", "firm_UOI_hat_sw")):
        for cname, sp in CC.items():
            d = make_sample(base, cl, 75, 24, ucol)
            if sp.get("own_only"):
                d = d[d.fallback == 0]
            within_firm = ucol == "UOI_hat_jf"
            inc_uoi = not ("firm_fam" in sp["fe"] or ("firm_key" in sp["fe"] and not within_firm))
            f = ols(d, terms(sp["groups"], sp["fe"], uoi=inc_uoi))
            if not inc_uoi:
                assert "uoi" not in f.b.index
            b1, s1, p1 = coef(f, "delayed"); b2, s2, _ = coef(f, "delayed_x_uoi"); b3, s3, p3 = coef(f, "uoi")
            r = {"cell": CELL_LABEL[cl], "uoi_version": version, "column": cname, "N": f.n, "firms": f.G,
                 "share_fallback": d.fallback.mean(), "r2": f.r2, "b1": b1, "se_b1": s1, "p_b1": p1, "b2": b2, "se_b2": s2,
                 "p_b2_cluster_onesided": p_one_sided_pos(f, "delayed_x_uoi"),
                 "p_b2_wild_onesided": wild_bootstrap(f, "delayed_x_uoi", 9999, SEED, "pos"),
                 "b3": b3, "se_b3": s3, "p_b3": p3, "b3_status": "absorbed" if not inc_uoi else "estimated", "delayed_share": d.delayed.mean()}
            rows.append(r)
            print(f"({CELL_LABEL[cl]}) {version[:12]:12s} {cname:30s} N={f.n:,} firms={f.G} b1={b1:+.2f} b2={b2:+.3f} ({s2:.3f}) "
                  f"p1={r['p_b2_cluster_onesided']:.4f} wild={r['p_b2_wild_onesided']:.4f} b3={b3:+.2f}", flush=True)
L = pd.DataFrame(rows); L.to_csv(f"{TAB}/reg_uoi_jf_long.csv", index=False)
v5N = {"a": 10275, "b": 8762, "c": 11167, "d": 4715}
full = L[~L.column.str.startswith("(6)")]
check("UOI_{j,f} regressions keep the v5 sample N (cols 1-5)", all((full[full.cell == k].N == n).all() for k, n in v5N.items()))
check("no b3 estimated with firm-level UOI under firm FE / with any UOI under firm x family FE",
      L[(L.b3_status == "absorbed")].b3.isna().all() and
      L[(L.uoi_version.str.startswith("firm")) & L.column.str.contains("firm FE|excl")].b3.isna().all())
for cl in CELLS:
    w = L[(L.cell == CELL_LABEL[cl]) & L.uoi_version.str.startswith("UOI_hat_jf")].set_index("column")
    def cf(v, p): return "" if pd.isna(v) else f"{v:.3f}{stars(p)}"
    tab = pd.DataFrame({c: [cf(w.loc[c, "b1"], w.loc[c, "p_b1"]), f"({w.loc[c, 'se_b1']:.3f})",
                            cf(w.loc[c, "b2"], w.loc[c, "p_b2_cluster_onesided"]), f"({w.loc[c, 'se_b2']:.3f})",
                            "absorbed" if w.loc[c, "b3_status"] == "absorbed" else cf(w.loc[c, "b3"], w.loc[c, "p_b3"]),
                            "" if pd.isna(w.loc[c, "se_b3"]) else f"({w.loc[c, 'se_b3']:.3f})",
                            f"{w.loc[c, 'p_b2_cluster_onesided']:.4f}", f"{w.loc[c, 'p_b2_wild_onesided']:.4f}",
                            f"{int(w.loc[c, 'N']):,}", f"{int(w.loc[c, 'firms'])}", f"{w.loc[c, 'r2']:.4f}", f"{w.loc[c, 'share_fallback']:.3f}"]
                        for c in CC}, index=["Delayed (b1)", "", "Delayed x UOI_jf (b2)", " ", "UOI_jf (b3)", "  ",
                                             "p(b2 <= 0), clustered one-sided", "p(b2 <= 0), wild one-sided", "N (spells)", "Firms", "R2",
                                             "Share fallback"])
    tab.to_csv(f"{TAB}/reg_uoi_jf_cell_{CELL_LABEL[cl]}.csv")
vs = L.pivot_table(index=["cell", "column"], columns="uoi_version", values=["b1", "b2", "se_b2", "p_b2_cluster_onesided", "b3", "N"], aggfunc="first")
vs.columns = [f"{a} | {b[:14]}" for a, b in vs.columns]; vs.reset_index().to_csv(f"{TAB}/reg_uoi_jf_vs_firm.csv", index=False)

hdr("E5. Complementarity with High-UOI at firm x family level, cell (a)")
d0 = make_sample(base, "A", 75, 24, "UOI_hat_jf")
cl_med = d0.drop_duplicates(["firm_key", "job_family"]).UOI_hat_jf.median()
d0["uoi"] = (d0.UOI_hat_jf > cl_med).astype(float); d0["delayed_x_uoi"] = d0.delayed * d0.uoi
print(f"High = UOI_hat_jf above the median of the {d0.drop_duplicates(['firm_key','job_family']).shape[0]} firm x family cells in the sample "
      f"(median {cl_med:+.3f}); share of spells High = {d0.uoi.mean():.3f}")
cr = []
for sname, sp in {"(i) no controls": ([], []), "(ii) + individual & job": (["individual", "job"], []),
                  "(iii) as column 4": (["individual", "job", "firm", "industry"], []), "(iv) + firm FE (b3 within firm)": (["individual", "job"], ["firm_key"])}.items():
    f = ols(d0, terms(sp[0], sp[1], uoi=True))
    b2 = lincom(f, {"delayed_x_uoi": 1}); pw = wild_bootstrap(f, "delayed_x_uoi", 9999, SEED, "pos")
    ver = "complements" if b2["est"] > 0 and b2["p_one_pos"] < .05 else "substitutes" if b2["est"] < 0 and 1 - b2["p_one_pos"] < .05 else "not distinguishable from additive"
    for q_, w in {"b2 cross-difference": {"delayed_x_uoi": 1}, "b1": {"delayed": 1}, "b1+b2": {"delayed": 1, "delayed_x_uoi": 1},
                  "b3": {"uoi": 1}, "b3+b2": {"uoi": 1, "delayed_x_uoi": 1}, "L1 = b3-(b1+b2)": {"uoi": 1, "delayed": -1, "delayed_x_uoi": -1},
                  "L2 = b2-(b1+b3)": {"delayed_x_uoi": 1, "delayed": -1, "uoi": -1}}.items():
        r = lincom(f, w)
        cr.append({"cell": "a", "spec": sname, "quantity": q_, "estimate": r["est"], "se": r["se"], "p_two_sided": r["p_two"],
                   "p_one_sided_pos": r["p_one_pos"], "p_wild_one_sided_pos": pw if q_.startswith("b2") else np.nan,
                   "verdict": ver if q_.startswith("b2") else "", "N": f.n, "firms": f.G})
    print(f"{sname}: b2={b2['est']:+.2f} ({b2['se']:.2f}) p1={b2['p_one_pos']:.4f} wild={pw:.4f} -> {ver}")
pd.DataFrame(cr).to_csv(f"{TAB}/complementarity_uoi_jf.csv", index=False)
save_checks("stage6")
print(f"stage 6 done ({time.time()-t0:.0f}s)")
