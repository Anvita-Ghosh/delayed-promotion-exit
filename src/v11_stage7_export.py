"""v8 Stage 7: submission exports from the saved v8 results (no re-estimation).
  * outputs_v11/tables/v8_report_inputs.xlsx  (rebuilt from data/stage5.pkl)
  * outputs_v11/logs/checks_stage5.csv         (CHECK lines of the stage-5 log)
  * outputs_v11/data/uoi8_final_firm_rating.csv  - THE index: one row per firm (reviews 2017-2018)
  * outputs_v11/data/spell_samples_v8.parquet    - spell-design estimation samples (a)-(d) with Delayed, Exit, UOI, controls
"""
import sys, re
sys.path.insert(0, "src")
from v11_common import *

S5 = pd.read_pickle(f"{DAT}/stage5.pkl")
with pd.ExcelWriter(f"{TAB}/v8_report_inputs.xlsx") as xw:
    pd.Series({k: str(v) for k, v in S5["facts"].items()}, name="value").to_frame().to_excel(xw, sheet_name="facts")
    S5["funnel"].to_excel(xw, sheet_name="funnel", index=False)
    S5["uoi_delay"].to_excel(xw, sheet_name="uoi_vs_delay", index=False)
    pd.Series({k: str(v) for k, v in S5["contrasts"].items()}, name="value").to_frame().to_excel(xw, sheet_name="rating_contrasts")
    S5["robustness"].to_excel(xw, sheet_name="robustness_D2", index=False)
    S5["comp"].to_excel(xw, sheet_name="complementarity", index=False)
    S5["comp_cells"].to_excel(xw, sheet_name="2x2_cells", index=False)
print("saved", f"{TAB}/v8_report_inputs.xlsx")
ck = [m.groups() for m in re.finditer(r"CHECK \[(PASS|FAIL)\] (.*)", open(f"{LOG}/stage5_report_inputs.log").read())]
pd.DataFrame([{"check": c.strip(), "result": r} for r, c in ck]).to_csv(f"{LOG}/checks_stage5.csv", index=False)
print(f"stage-5 checks: {len(ck)} ({sum(r == 'PASS' for r, _ in ck)} pass)")

CH = json.load(open(f"{LOG}/index_choice.json")); CHOSEN, ALT, FIX = CH["chosen"], CH["alternative"], int(CH["fixed_cut"])
VT = pd.read_parquet(VINT); RT = VT[VT.cut == FIX].set_index("firm_key")
firm = pd.read_csv(f"{P}/uoi_v5.csv").set_index("firm_key")
out = RT[[CHOSEN, ALT, "UOI8_A", "m_p", "m_s", "m_c", "n_p", "n_s", "n_rev"]].rename(columns={
    CHOSEN: "UOI", ALT: "UOI_alt_pc1", "UOI8_A": "UOI_equal_weight_no_shrink", "m_p": "mean_promotions_rating",
    "m_s": "mean_job_security_rating", "m_c": "complaint_keyword_share", "n_p": "n_promotions_ratings",
    "n_s": "n_job_security_ratings", "n_rev": "n_reviews_pre_period"})
out = out.join(firm[["company_name", "naics2", "psu_flag", "log_firm_size"]])
out["log_review_volume_pre"] = np.log(out.n_reviews_pre_period)
out["rank"] = out.UOI.rank(ascending=False, method="first").astype(int)
out = out.sort_values("rank").reset_index()
out.insert(1, "review_window", CH["pre_period"].split(" (")[0].replace("One rating per firm from reviews dated ", ""))
out.to_csv(f"{DAT}/uoi8_final_firm_rating.csv", index=False)
print(f"saved {DAT}/uoi8_final_firm_rating.csv: {len(out)} firms")

full = load_full(); fullE = full[full.estimation == 1]
keep = ["spell_id", "user_id", "firm_key", "naics2", "seniority", "job_family", "startdate", "experience_at_spell", "experience_sq",
        "log_firm_size", "log_review_volume", "cohort", "delayed", "exit", "uoi", "UOI_alt_pc1"]
smp = []
for cl in CELLS:
    a = fullE[fullE[f"in7_{cl}_q75"] == 1].copy()
    tm = month_index(a[f"t_{cl}_q75"])
    a = a[(tm >= FIX) & a.firm_key.isin(RT.index)].copy()
    a["UOI8"] = RT[CHOSEN].reindex(a.firm_key).to_numpy(); a["UOI_alt_pc1"] = RT[ALT].reindex(a.firm_key).to_numpy()
    a["log_review_volume"] = np.log(RT["n_rev"].reindex(a.firm_key).to_numpy())
    d = make_sample(a, cl, 75, 24, "UOI8", exit_col=f"exit7_{cl}_q75", at_risk=False)
    d = d.assign(t=d[f"t_{cl}_q75"], definition=CELL_LABEL[cl])[["definition", "t"] + keep]
    smp.append(d)
    print(f"({CELL_LABEL[cl]}) {len(d):,} spells, {d.firm_key.nunique()} firms, share Delayed {d.delayed.mean():.3f}, mean exit {d.exit.mean():.1f}")
S = pd.concat(smp, ignore_index=True).rename(columns={"uoi": "UOI", "exit": "exit_24m_pp"})
S.to_parquet(f"{DAT}/spell_samples_v8.parquet", index=False)
S3 = pd.read_pickle(f"{DAT}/stage3.pkl")["SP"]
for cl in "abcd":
    n3 = int(S3[(S3.design == "D0c") & (S3.cell == cl) & (S3.col == "col5") & (S3.uoi_version == "UOI-8 chosen")].N.iloc[0])
    assert (S.definition == cl).sum() == n3, (cl, (S.definition == cl).sum(), n3)
print(f"saved {DAT}/spell_samples_v8.parquet ({len(S):,} rows); sample sizes match the regressions")
