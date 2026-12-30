"""v6 Stage 5: UOI at firm x job family (E1-E3, E6). Review job titles -> job family with the v4 rules; cell signals;
UOI-hat_{j,f} = FIXED v5 step-1 coefficients applied to cell z-signals (z on the v5 firm-level scale); empirical-Bayes
shrinkage toward the firm's value; thin cells fall back to the firm value; spell-weighted standardisation."""
import sys, time
sys.path.insert(0, "src")
from v6_common import *
from v4_jobfamily_rules import normalise, map_titles, RESIDUAL
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

Tee("stage5_uoi_jf")
plt.rcParams.update(STYLE)
t0 = time.time()
MIN_REV, SENS = 30, (20, 50)
MIN_CALIB = 30            # min calibration non-promoted spells for a cell-level exit rate (else firm value)

hdr("E1. Map review job titles to job families (v4 rules)")
rv = pd.read_parquet(f"{P}/reviews_127_v5.parquet")
rv["promo"] = rv.rating_promotions.where(rv.rating_promotions > 0); rv["sec"] = rv.rating_job_security.where(rv.rating_job_security > 0)
tt = pd.DataFrame({"job_title": rv.job_title.dropna().unique()})
tt["norm"] = normalise(tt.job_title); fam, idx = map_titles(tt.norm); tt["job_family"] = fam; tt["rule_index"] = idx
rv = merge_log(rv, tt[["job_title", "job_family", "rule_index"]], "left", "job_title", "reviews <- title family map")
rv["rule_matched"] = rv.rule_index.fillna(-1) >= 0
rv["job_family"] = rv.job_family.fillna(RESIDUAL)
share_rule = rv.rule_matched.mean(); share_nonres = (rv.job_family != RESIDUAL).mean()
print(f"reviews: {len(rv):,}; matched by a v4 rule: {share_rule:.3f}; in a non-residual family: {share_nonres:.3f}")
if share_nonres < 0.40:
    print("!!! FLAG: under 40% of reviews map to a substantive job family - UOI_{j,f} built anyway, interpret with care !!!")
fam_share = rv.job_family.value_counts(normalize=True)
print(fam_share.round(4).to_string())

g = rv.groupby(["firm_key", "job_family"])
cell = pd.DataFrame({"n_reviews": g.size(), "promo": g.promo.mean(), "n_promo": g.promo.count(), "var_promo": g.promo.var(),
                     "sec": g.sec.mean(), "n_sec": g.sec.count(), "var_sec": g.sec.var(),
                     "compl": g.complaint_hit.mean(), "n_compl": g.complaint_hit.count(), "var_compl": g.complaint_hit.var()}).reset_index()
cov = pd.DataFrame([{"reviews": len(rv), "share_rule_matched": share_rule, "share_non_residual_family": share_nonres,
                     "flag_under_40pct": share_nonres < 0.40, "cells_total": len(cell), "cells_ge20": (cell.n_reviews >= 20).sum(),
                     "cells_ge30": (cell.n_reviews >= 30).sum(), "cells_ge50": (cell.n_reviews >= 50).sum(),
                     "reviews_per_cell_median": cell.n_reviews.median(), "reviews_per_cell_mean": cell.n_reviews.mean(),
                     "reviews_per_cell_p10": cell.n_reviews.quantile(.1), "reviews_per_cell_p90": cell.n_reviews.quantile(.9)}]
                   + [{"family": k, "share_of_reviews": v} for k, v in fam_share.items()])
cov.to_csv(f"{TAB}/review_jobfamily_coverage.csv", index=False)
print(cov.iloc[0].to_string())

hdr("E2. Cell-level signals, fixed v5 step-1 coefficients, EB shrinkage toward the firm")
fv = pd.read_csv(f"{P}/uoi_v5.csv")
st1 = pd.read_csv("outputs/v5/tables/uoi_hat_step1.csv").set_index("term")["Coef."]
mp, sp_ = (-fv.mean_rating_promotions_shr).mean(), (-fv.mean_rating_promotions_shr).std()
ms, ss_ = (-fv.mean_rating_job_security_shr).mean(), (-fv.mean_rating_job_security_shr).std()
mc, sc_ = fv.complaint_share_shr.mean(), fv.complaint_share_shr.std()
me_, se_ = fv.nonpromoted_exit_rate_calib.mean(), fv.nonpromoted_exit_rate_calib.std()
fv["zp"] = (-fv.mean_rating_promotions_shr - mp) / sp_; fv["zs"] = (-fv.mean_rating_job_security_shr - ms) / ss_
fv["zc"] = (fv.complaint_share_shr - mc) / sc_; fv["ze"] = (fv.nonpromoted_exit_rate_calib - me_) / se_
fv["hat_raw"] = st1["const"] + st1["z_neg_promotions"] * fv.zp + st1["z_neg_job_security"] * fv.zs + st1["z_complaint_share"] * fv.zc
assert np.allclose(fv.hat_raw, fv.UOI_hat_raw), "firm UOI_hat_raw not reproduced from step-1 coefficients"
check("firm-level UOI-hat raw reproduced from v5 step-1 coefficients", True)
fv["u2_raw"] = (fv.zp + fv.zs) / 2; fv["u4_raw"] = (fv.zp + fv.zs + fv.zc + fv.ze) / 4

cdb = con()
calib = cdb.sql(f"""SELECT firm_key, job_family, COUNT(*) n_np_calib,
     AVG(CAST(firm_exit = 1 AND firm_exit_date <= DATE '2016-12-31' AS INTEGER)) np_exit_calib,
     MAX(firm_exit_date) FILTER (WHERE firm_exit = 1 AND firm_exit_date <= DATE '2016-12-31') max_exit
   FROM '{PANEL}' WHERE calibration = 1 AND spell_category IN ('lateral_or_demotion','ended_no_promotion')
     AND spell_end <= DATE '2016-12-31' GROUP BY 1, 2""").df()
check("cell calibration exits all <= 2016-12-31", pd.to_datetime(calib.max_exit).max() <= pd.Timestamp("2016-12-31"))
cell = merge_log(cell, calib.drop(columns="max_exit"), "left", ["firm_key", "job_family"], "review cells <- calibration exit rates")
cell = merge_log(cell, fv[["firm_key", "zp", "zs", "zc", "ze", "hat_raw", "u2_raw", "u4_raw"]].rename(
    columns={c: f"firm_{c}" for c in ["zp", "zs", "zc", "ze", "hat_raw", "u2_raw", "u4_raw"]}), "left", "firm_key", "cells <- firm values")
cell["zp"] = (-cell.promo - mp) / sp_; cell["zs"] = (-cell.sec - ms) / ss_; cell["zc"] = (cell.compl - mc) / sc_
own_e = cell.n_np_calib.fillna(0) >= MIN_CALIB
cell["ze"] = np.where(own_e, (cell.np_exit_calib - me_) / se_, cell.firm_ze); cell["exit_part_own"] = own_e.astype(int)
cell["hat_raw"] = st1["const"] + st1["z_neg_promotions"] * cell.zp + st1["z_neg_job_security"] * cell.zs + st1["z_complaint_share"] * cell.zc
cell["u2_raw"] = (cell.zp + cell.zs) / 2; cell["u4_raw"] = (cell.zp + cell.zs + cell.zc + cell.ze) / 4
# sampling variances of the cell indices (review-level variances / n; covariances between signals ignored)
vp = cell.var_promo / (sp_ ** 2 * cell.n_promo); vs = cell.var_sec / (ss_ ** 2 * cell.n_sec); vc = cell.var_compl / (sc_ ** 2 * cell.n_compl)
ve = np.where(own_e, cell.np_exit_calib * (1 - cell.np_exit_calib) / (se_ ** 2 * cell.n_np_calib.clip(lower=1)), 0.0)
cell["sv_hat"] = st1["z_neg_promotions"] ** 2 * vp + st1["z_neg_job_security"] ** 2 * vs + st1["z_complaint_share"] ** 2 * vc
cell["sv_u2"] = (vp + vs) / 4; cell["sv_u4"] = (vp + vs + vc + ve) / 16


def build(minrev):
    c = cell.copy()
    q = (c.n_reviews >= minrev) & c[["hat_raw", "u2_raw", "u4_raw", "sv_hat", "sv_u2", "sv_u4"]].notna().all(1)
    info = {}
    for ix in ("hat", "u2", "u4"):
        dev2 = (c.loc[q, f"{ix}_raw"] - c.loc[q, f"firm_{ix}_raw"]) ** 2
        tau2 = max(dev2.mean() - c.loc[q, f"sv_{ix}"].mean(), 1e-8)     # within-firm between-cell variance net of sampling
        lam = tau2 / (tau2 + c[f"sv_{ix}"])
        c[f"lambda_{ix}"] = np.where(q, lam, 0.0)
        c[f"{ix}_shr"] = np.where(q, c[f"firm_{ix}_raw"] + lam * (c[f"{ix}_raw"] - c[f"firm_{ix}_raw"]), c[f"firm_{ix}_raw"])
        info[ix] = {"tau2": tau2, "mean_sampling_var": c.loc[q, f"sv_{ix}"].mean(), "mean_lambda": c.loc[q, f"lambda_{ix}"].mean()}
    c["fallback"] = (~q).astype(int); c["min_reviews"] = minrev
    return c, info


hdr("E2b. Standardise spell-weighted in the estimation sample")
base = load_base()
sw = base[["firm_key", "job_family"]].copy()
out, infos = [], {}
for mr in (MIN_REV,) + SENS:
    c, info = build(mr); infos[mr] = info
    print(f"min reviews {mr}: own-value cells {int((c.fallback == 0).sum())} of {len(c)}; EB: " +
          "; ".join(f"{k}: tau2={v['tau2']:.4g}, mean sampling var={v['mean_sampling_var']:.4g}, mean lambda={v['mean_lambda']:.3f}" for k, v in info.items()))
    s = merge_log(sw, c[["firm_key", "job_family", "hat_shr", "u2_shr", "u4_shr", "fallback"]], "left", ["firm_key", "job_family"],
                  f"estimation spells <- cells (min {mr})")
    ff = fv.set_index("firm_key")
    nf = s.hat_shr.isna()
    for ix in ("hat", "u2", "u4"):     # families with no review cell at all -> firm value
        s.loc[nf, f"{ix}_shr"] = s.loc[nf, "firm_key"].map(ff[f"{ix}_raw"])
    s["fallback"] = s.fallback.fillna(1)
    stats_ = {ix: (s[f"{ix}_shr"].mean(), s[f"{ix}_shr"].std()) for ix in ("hat", "u2", "u4")}
    for ix, nm in (("hat", "UOI_hat_jf"), ("u2", "UOI2_jf"), ("u4", "UOI4_jf")):
        c[nm] = (c[f"{ix}_shr"] - stats_[ix][0]) / stats_[ix][1]
    c["firm_UOI_hat_sw"] = (c.firm_hat_raw - s.firm_key.map(ff.hat_raw).mean()) / s.firm_key.map(ff.hat_raw).std()
    c["sw_mean_hat"], c["sw_sd_hat"] = stats_["hat"]
    c["share_est_spells_own_cell"] = 1 - s.fallback.mean()
    out.append(c)
    if mr == MIN_REV:
        main_c, main_s, main_stats = c, s, stats_
allc = pd.concat(out, ignore_index=True)
cols = ["min_reviews", "firm_key", "job_family", "n_reviews", "promo", "sec", "compl", "n_np_calib", "np_exit_calib", "exit_part_own",
        "hat_raw", "lambda_hat", "hat_shr", "u2_raw", "u2_shr", "u4_raw", "u4_shr", "fallback", "UOI_hat_jf", "UOI2_jf", "UOI4_jf",
        "firm_hat_raw", "firm_UOI_hat_sw", "sw_mean_hat", "sw_sd_hat"]
allc[cols].to_csv(f"{DAT}/uoi_jf_v6.csv", index=False)
check("UOI_{j,f} finite after fallback (all variants)", np.isfinite(allc[["UOI_hat_jf", "UOI2_jf", "UOI4_jf"]].values).all())
# firm-level fallback values for (firm, family) pairs with no review cell (used in stage 6)
ffb = fv[["firm_key", "hat_raw", "u2_raw", "u4_raw"]].copy()
for ix, nm in (("hat", "UOI_hat_jf"), ("u2", "UOI2_jf"), ("u4", "UOI4_jf")):
    ffb[nm] = (ffb[f"{ix}_raw"] - main_stats[ix][0]) / main_stats[ix][1]
ffb["firm_UOI_hat_sw"] = (ffb.hat_raw - main_s.firm_key.map(fv.set_index("firm_key").hat_raw).mean()) / main_s.firm_key.map(fv.set_index("firm_key").hat_raw).std()
ffb.to_csv(f"{P}/uoi_jf_firm_fallback_v6.csv", index=False)
pd.DataFrame([{"min_reviews": k, "index": ix, **v} for k, d_ in infos.items() for ix, v in d_.items()]).to_csv(f"{TAB}/uoi_jf_eb_reliability.csv", index=False)

hdr("E3. Descriptives")
s = main_s.copy()
s["UOI_hat_jf"] = (s.hat_shr - main_stats["hat"][0]) / main_stats["hat"][1]
s["firm_sw"] = s.firm_key.map(ffb.set_index("firm_key").firm_UOI_hat_sw)
fm = s.groupby("firm_key").UOI_hat_jf.transform("mean")
between = fm.var(); within = ((s.UOI_hat_jf - fm) ** 2).mean()
own = main_c[main_c.fallback == 0]
desc = pd.DataFrame([
    {"metric": "cells (firm x family) with reviews", "value": len(main_c)},
    {"metric": f"cells with own value (>= {MIN_REV} reviews)", "value": len(own)},
    {"metric": "firms with >= 1 own-value cell", "value": own.firm_key.nunique()},
    {"metric": "share of estimation spells with own-cell value", "value": 1 - s.fallback.mean()},
    {"metric": "share of estimation spells on firm fallback", "value": s.fallback.mean()},
    {"metric": "corr(UOI_hat_jf, firm UOI-hat), spell-weighted", "value": s[["UOI_hat_jf", "firm_sw"]].corr().iloc[0, 1]},
    {"metric": "corr(UOI_hat_jf, firm UOI-hat), own cells only (cell level)", "value": own[["UOI_hat_jf", "firm_UOI_hat_sw"]].corr().iloc[0, 1]},
    {"metric": "variance between firms (spell-weighted)", "value": between},
    {"metric": "variance within firms across families (spell-weighted)", "value": within},
    {"metric": "share of variance within firms", "value": within / (between + within)},
    {"metric": "mean EB reliability lambda, own cells (UOI-hat)", "value": own.lambda_hat.mean()}])
for mr in SENS:
    cc = allc[allc.min_reviews == mr]
    desc = pd.concat([desc, pd.DataFrame([{"metric": f"sensitivity min {mr} reviews: own cells", "value": int((cc.fallback == 0).sum())},
                                          {"metric": f"sensitivity min {mr}: share of estimation spells own-cell", "value": cc.share_est_spells_own_cell.iloc[0]},
                                          {"metric": f"sensitivity min {mr}: corr(UOI_hat_jf, main min-30 version), cells",
                                           "value": cc.merge(main_c[["firm_key", "job_family", "UOI_hat_jf"]], on=["firm_key", "job_family"])[["UOI_hat_jf_x", "UOI_hat_jf_y"]].corr().iloc[0, 1]}])])
print(desc.to_string(index=False))
tb = pd.concat([own.nlargest(10, "UOI_hat_jf").assign(rank_group="top 10"), own.nsmallest(10, "UOI_hat_jf").assign(rank_group="bottom 10")])
tb = tb[["rank_group", "firm_key", "job_family", "n_reviews", "UOI_hat_jf", "firm_UOI_hat_sw", "lambda_hat"]]
print(tb.round(3).to_string(index=False))
desc.to_csv(f"{TAB}/uoi_jf_descriptives.csv", index=False); tb.to_csv(f"{TAB}/uoi_jf_top_bottom10.csv", index=False)

hdr("E6. Strip plot within the 15 largest firms")
big = base.firm_key.value_counts().head(15).index.tolist()
fig, ax = plt.subplots(figsize=(13, 8))
for i, fk in enumerate(big):
    o = own[own.firm_key == fk]
    ax.scatter(o.UOI_hat_jf, np.full(len(o), i) + np.random.default_rng(SEED).uniform(-.15, .15, len(o)),
               s=10 + 3 * np.sqrt(o.n_reviews), color=BLUE, alpha=.7)
    ax.plot([ffb.set_index("firm_key").loc[fk, "firm_UOI_hat_sw"]] * 2, [i - .35, i + .35], color=RED, lw=2)
ax.set_yticks(range(len(big))); ax.set_yticklabels(big); ax.invert_yaxis()
ax.set_xlabel("UOI-hat at firm x job family (spell-weighted SD units)")
ax.set_title(f"UOI-hat by job family within the 15 largest firms\nDots = own-value cells (>= {MIN_REV} reviews; size ~ sqrt(reviews)); "
             f"red line = firm-level UOI-hat; {int(own[own.firm_key.isin(big)].shape[0])} cells", loc="left")
savefig(fig, "uoi_jf_distribution.png"); plt.close(fig)
save_checks("stage5")
print(f"stage 5 done ({time.time()-t0:.0f}s)")
