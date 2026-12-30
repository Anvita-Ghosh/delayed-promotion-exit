"""Export the spell-design estimation samples behind the report and presentation tables (definitions (a)-(d), P75,
24-month window, corrected exit coding, UOI-hat) to Group13_PE_CleanDatasets/. Read-only on all earlier outputs."""
import os, sys
sys.path.insert(0, "src")
import pandas as pd
from v7_common import load_full
from v5_data import make_sample

OUT = "Group13_PE_CleanDatasets"; os.makedirs(OUT, exist_ok=True)
full = load_full(); fE = full[full.estimation == 1]
SP = pd.read_pickle("outputs/v7/data/results_spell_designs.pkl")
keep = ["spell_id", "user_id", "firm_key", "naics2", "seniority", "job_family", "startdate", "cohort", "experience_at_spell",
        "experience_sq", "log_firm_size", "log_review_volume", "UOI_hat", "UOI2", "UOI4", "delayed", "exit"]
out = []
for cl, c in zip("ABCD", "abcd"):
    d = make_sample(fE[fE[f"in7_{cl}_q75"] == 1], cl, 75, 24, "UOI_hat", exit_col=f"exit7_{cl}_q75", at_risk=False)
    n = int(SP[(SP.design == "D0c") & (SP.cell == c) & (SP.col == "col5")].N.iloc[0])
    assert len(d) == n, (c, len(d), n)
    out.append(d.assign(definition=c, threshold_date=d[f"t_{cl}_q75"])[["definition", "threshold_date"] + keep])
    print(f"({c}) {len(d):,} spells, {d.firm_key.nunique()} firms - matches the regression N")
S = pd.concat(out, ignore_index=True).rename(columns={"exit": "exit_24m_pp", "delayed": "Delayed"})
S.to_parquet(f"{OUT}/estimation_samples_spell_design.parquet", index=False)
print("saved", len(S))
