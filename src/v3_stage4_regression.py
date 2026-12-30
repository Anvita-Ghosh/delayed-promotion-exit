"""v3 Stage 4: analysis_sample_v3.parquet + four descriptive regressions (PRELIMINARY)."""
import duckdb
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf

OUT_DIR = "data/processed"

con = duckdb.connect()
spells = con.sql(f"SELECT * FROM read_parquet('{OUT_DIR}/spells_v3.parquet')").df()
uoi = pd.read_csv(f"{OUT_DIR}/uoi_v3.csv")

def z(s):
    return (s - s.mean()) / s.std(ddof=1)
uoi["uoi_z"] = z(uoi["UOI"])

mid = spells[spells.career_stage == "mid_career"].copy()
print(f"mid-career spells: {len(mid)} of {len(spells)} total scored spells")

mid = mid.merge(uoi[["firm_key", "uoi_z", "uoi_tercile"]], on="firm_key", how="left")
n_missing_uoi = mid.uoi_z.isna().sum()
print(f"mid-career spells missing a UOI match: {n_missing_uoi}")
mid = mid.dropna(subset=["uoi_z"])

mid["naics2"] = mid["naics2"].astype(str)
mid["firm_key_cat"] = mid["firm_key"].astype(str)
mid["spell_category"] = pd.Categorical(
    mid["spell_category"],
    categories=["lateral_or_demotion", "promoted", "open", "ended_no_promotion"]
)

con.sql(f"COPY (SELECT * FROM mid) TO '{OUT_DIR}/analysis_sample_v3.parquet'") if False else None
mid.to_parquet(f"{OUT_DIR}/analysis_sample_v3.parquet", index=False)
print(f"saved {OUT_DIR}/analysis_sample_v3.parquet ({len(mid)} rows)")

results = {}

# (a) exit ~ delayed + spell_category + seniority + NAICS2 FE + firm FE
m_a = smf.ols("exit ~ delayed + C(spell_category) + seniority + C(naics2) + C(firm_key_cat)", data=mid)
r_a = m_a.fit(cov_type="cluster", cov_kwds={"groups": mid["firm_key_cat"]})
results["(a) exit ~ delayed + category + seniority + NAICS2 FE + firm FE"] = r_a

# (b) same + delayed:uoi_z (uoi_z main effect dropped -- collinear with firm FE, same reasoning as v2)
m_b = smf.ols("exit ~ delayed + delayed:uoi_z + C(spell_category) + seniority + C(naics2) + C(firm_key_cat)", data=mid)
r_b = m_b.fit(cov_type="cluster", cov_kwds={"groups": mid["firm_key_cat"]})
results["(b) (a) + delayed:uoi_z"] = r_b

# (c) same as (b) but outcome = exit_24m
m_c = smf.ols("exit_24m ~ delayed + delayed:uoi_z + C(spell_category) + seniority + C(naics2) + C(firm_key_cat)", data=mid)
r_c = m_c.fit(cov_type="cluster", cov_kwds={"groups": mid["firm_key_cat"]})
results["(c) (b) with exit_24m as outcome"] = r_c

# (d) (b) with continuous velocity_z instead of delayed
m_d = smf.ols("exit ~ velocity_z + velocity_z:uoi_z + C(spell_category) + seniority + C(naics2) + C(firm_key_cat)", data=mid)
r_d = m_d.fit(cov_type="cluster", cov_kwds={"groups": mid["firm_key_cat"]})
results["(d) (b) with continuous velocity_z instead of delayed"] = r_d

lines = []
lines.append("=" * 100)
lines.append("PRELIMINARY DESCRIPTIVE REGRESSIONS -- v3 build")
lines.append("Sanity checks, NOT causal estimates. OLS/LPM, firm_key-clustered SEs.")
lines.append("Sample: mid-career spells (6-15 years experience at spell date) at the 127 analysis-set firms.")
lines.append("=" * 100)

for label, res in results.items():
    lines.append(f"\n\n{'-'*100}\n{label}\n{'-'*100}")
    lines.append(f"N = {int(res.nobs)}, R2 = {res.rsquared:.4f}")
    coef_table = res.summary2().tables[1]
    keep_rows = [r for r in coef_table.index
                 if not r.startswith("C(naics2)") and not r.startswith("C(firm_key_cat)")]
    substantive = coef_table.loc[keep_rows]
    lines.append(substantive.to_string())
    print(f"\n{label}")
    print(f"N = {int(res.nobs)}, R2 = {res.rsquared:.4f}")
    print(substantive.to_string())

with open("outputs/regression_v3.txt", "w") as f:
    f.write("\n".join(lines))
print("\nsaved outputs/regression_v3.txt")

# also save full summaries for the record
with open(f"{OUT_DIR}/regression_v3_full_summaries.txt", "w") as f:
    for label, res in results.items():
        f.write(f"\n\n{'='*100}\n{label}\n{'='*100}\n")
        f.write(str(res.summary()))
print(f"saved {OUT_DIR}/regression_v3_full_summaries.txt")
