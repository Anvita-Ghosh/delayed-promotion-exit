"""v8 Stage 1: diagnose the existing indices (UOI-v3, UOI-4, UOI-2, UOI-3 no-exit, UOI-hat): top/bottom 15 firms,
correlations with each other and with the two ratings, construct-sanity of each, and an explicit leak inventory."""
import sys
sys.path.insert(0, "src")
from v11_common import *

Tee("stage1_diagnose")
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
f = pd.read_csv(f"{P}/uoi_v5.csv")
f["UOI_v3"] = z(f.UOI_v3)
OLD = {"UOI_hat": "UOI-hat (v5-v7 main)", "UOI4": "UOI-4", "UOI2": "UOI-2", "UOI3_noexit": "UOI-3 (no exit part)", "UOI_v3": "UOI v3 (mid-sem)"}
show = ["firm_key", "naics2", "psu_flag", "n_reviews", "mean_rating_promotions", "mean_rating_job_security", "complaint_share",
        "nonpromoted_exit_rate_calib"]
tb = []
for idx, lab in OLD.items():
    s = f.sort_values(idx, ascending=False).reset_index(drop=True)
    s["rank"] = np.arange(1, len(s) + 1)
    t = pd.concat([s.head(15).assign(group="top 15"), s.tail(15).assign(group="bottom 15")])
    t = t[["group", "rank"] + show + [idx]].rename(columns={idx: "index_value"}).assign(index=lab)
    tb.append(t)
    hdr(f"{lab}: top / bottom 15")
    print(t.drop(columns="index").round(3).to_string(index=False))
TB = pd.concat(tb)

hdr("Correlations of the old indices with each other and with the raw inputs (127 firms, Pearson)")
cc = ["UOI_hat", "UOI4", "UOI2", "UOI3_noexit", "UOI_v3", "mean_rating_promotions", "mean_rating_job_security", "complaint_share",
      "nonpromoted_exit_rate_calib", "share_delayed_P75_a"]
C = f[cc].corr(); print(C.round(3).to_string())
CS = f[cc].corr(method="spearman")

hdr("Construct sanity of the old indices (percentile rank across 127 firms; 1 = most up-or-out)")
pct = {idx: f[idx].rank(pct=True) for idx in OLD}
san = []
for idx, lab in OLD.items():
    p = pct[idx]
    it, st = p[f.firm_key.isin(IT_ITES)], p[f.firm_key.isin(STABLE)]
    auc = (it.values[:, None] > st.values[None, :]).mean()
    san.append({"index": lab, "stable_mean_pct": st.mean(), "stable_in_bottom_third": (st <= 1 / 3).mean(),
                "IT_ITES_mean_pct": it.mean(), "AUC_IT_above_stable": auc,
                "pvt_minus_psu_bank_pct": p[f.firm_key.isin(PVT_BANKS)].mean() - p[f.firm_key.isin(PSU_BANKS)].mean(),
                "TCS_pct": float(p[f.firm_key == "TCS"].iloc[0]), "Infosys_pct": float(p[f.firm_key == "Infosys"].iloc[0]),
                "Maruti_pct": float(p[f.firm_key == "Maruti Suzuki"].iloc[0]), "SBI_pct": float(p[f.firm_key == "State Bank of India"].iloc[0])})
SAN = pd.DataFrame(san); print(SAN.round(3).to_string(index=False))

hdr("Leak inventory")
LEAK = pd.DataFrame([
    ["UOI-hat", "step-1 weights", "WLS of calibration-window EXCESS NON-PROMOTED EXIT RATE on the review signals: weights are chosen to predict exits (outcome information), and the exit rate was built with the v4 ARG_MAX stay-exit bug (v7 section 2)", "outcome", "yes"],
    ["UOI-hat", "review signals", "promotions / job-security ratings and keyword share pooled over ALL reviews 2017-01..2026-08: overlaps every exit window (t, t+24] and includes reviews written after t", "timing", "yes"],
    ["UOI-hat", "EB shrinkage", "shrinkage weights and sector targets computed on the pooled 2017-26 reviews", "timing", "yes"],
    ["UOI-4", "non-promoted exit rate", "z(exit rate of non-promoted 2010-16 calibration spells): an exit outcome (and buggy v4 exit; mean 0.93 across firms)", "outcome", "yes"],
    ["UOI-4", "review signals", "pooled 2017-26 reviews, as UOI-hat", "timing", "yes"],
    ["UOI-2", "review signals", "pooled 2017-26 ratings: overlaps outcome windows / after t", "timing", "yes"],
    ["UOI-3 (no exit)", "review signals", "pooled 2017-26 ratings and keyword share: overlaps outcome windows / after t", "timing", "yes"],
    ["UOI v3", "non-promoted exit rate", "exit rate of non-promoted spells pooled over spell starts 2010-2024, i.e. the estimation-window exits themselves", "outcome", "yes"],
    ["(control) log_review_volume", "review count", "log of ALL reviews 2017-26 (written after t); not the index, but post-t information in columns 3, 4, 6", "timing", "yes (fixed in v8: pre-cut-off count)"],
    ["(control) log_firm_size", "crosswalk users", "log # users ever linked to the firm (all years); no outcome, not review-based; kept unchanged", "timing (minor)", "kept"],
], columns=["index_or_control", "input", "what leaks", "type", "leaks?"])
print(LEAK.to_string(index=False))
rv_dates = pd.read_parquet(REV, columns=["review_date"]).review_date
print(f"\nreview dates in the review extract: {rv_dates.min()} .. {rv_dates.max()}  -> no review exists before 2017-01, so a 2010-16"
      " firm-level pre-period is impossible; v8 uses reviews before each spell's t (time-varying index).")
check("old UOI-hat mostly reverse job-security (|r| > 0.8)", abs(C.loc["UOI_hat", "mean_rating_job_security"]) > 0.8,
      f"r = {C.loc['UOI_hat', 'mean_rating_job_security']:.3f}")
pd.to_pickle({"top_bottom": TB, "corr": C, "corr_s": CS, "sanity": SAN, "leak": LEAK}, f"{DAT}/stage1.pkl")
save_checks("stage1")
