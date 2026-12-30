"""v3 Stage 1C: merge brand+fuzzy tiers, QA-exclude false positives, reconcile
cross-tier firm_key conflicts, apply the analysis-set filter, run all CHECKS.
"""
import pandas as pd

OUT_DIR = "data/processed"

brand = pd.read_csv(f"{OUT_DIR}/crosswalk_v3_brand_tier.csv")
fuzzy = pd.read_csv(f"{OUT_DIR}/crosswalk_v3_fuzzy_tier.csv")
print(f"brand tier: {len(brand)} rows, fuzzy tier: {len(fuzzy)} rows")

# ---- QA exclusions found by eyeballing every fuzzy-tier match (token_set_ratio
# subset-matching false positives, same failure mode documented in v2) ----
FUZZY_FALSE_POSITIVES = {
    199179: "Tata 1mg Technologies Pvt Ltd. -> matched 'Tata Technologies' on shared "
            "tokens {tata, technologies}; Tata 1mg is a pharmacy/health-tech e-commerce "
            "company, unrelated to Tata Technologies (engineering/automotive design)",
    5059584: "Mood Indigo IIT Bombay -> matched 'InterGlobe Aviation' on the token "
             "'indigo' (IndiGo airline brand); Mood Indigo is IIT Bombay's annual "
             "cultural festival, completely unrelated",
    94656504: "Lloyds Offshore Global Services Pvt Ltd. -> matched 'Global Offshore "
              "Services' (only 10 reviews) on generic shared industry tokens "
              "{global, offshore, services}; same review firm was already flagged as "
              "a false-positive magnet in the v2 build (matched to Lloyds Banking "
              "Group there) -- too thin/generic to trust either time",
}
n_before = len(fuzzy)
dropped = fuzzy[fuzzy.rcid.isin(FUZZY_FALSE_POSITIVES.keys())]
for _, r in dropped.iterrows():
    print(f"  DROP rcid={r.rcid} ({r.it_name}): {FUZZY_FALSE_POSITIVES[r.rcid]}")
fuzzy = fuzzy[~fuzzy.rcid.isin(FUZZY_FALSE_POSITIVES.keys())]
print(f"fuzzy tier after QA exclusions: {len(fuzzy)} (dropped {n_before - len(fuzzy)})")

# ---- reconcile cross-tier firm_key conflicts: brand tier's firm_key wins ----
brand_firm_key_by_cid = brand.drop_duplicates("company_id").set_index("company_id").firm_key.to_dict()
brand_firm_label_by_cid = brand.drop_duplicates("company_id").set_index("company_id").firm_label.to_dict()

n_reassigned = 0
for idx, row in fuzzy.iterrows():
    if row.company_id in brand_firm_key_by_cid:
        fuzzy.loc[idx, "firm_key"] = brand_firm_key_by_cid[row.company_id]
        fuzzy.loc[idx, "firm_label"] = brand_firm_label_by_cid[row.company_id]
        n_reassigned += 1
print(f"fuzzy-tier rows reassigned to an existing brand firm_key: {n_reassigned}")

combined = pd.concat([brand, fuzzy], ignore_index=True)
print(f"\ncombined crosswalk_v3 (rcid level): {len(combined)} rows")

# ---- CHECKS ----
dupe_rcid = combined.rcid.value_counts()
dupe_rcid = dupe_rcid[dupe_rcid > 1]
print(f"CHECK - rcid appearing twice: {len(dupe_rcid)} "
      f"({'PASS' if len(dupe_rcid) == 0 else 'FAIL'})")
if len(dupe_rcid):
    print(combined[combined.rcid.isin(dupe_rcid.index)].to_string())

dupe_cid = combined.groupby("company_id").firm_key.nunique()
dupe_cid = dupe_cid[dupe_cid > 1]
print(f"CHECK - company_id mapping to >1 firm_key: {len(dupe_cid)} "
      f"({'PASS' if len(dupe_cid) == 0 else 'FAIL'})")
if len(dupe_cid):
    print(combined[combined.company_id.isin(dupe_cid.index)]
          [["firm_key", "company_id", "rcid", "it_name"]].to_string())

firm_totals = combined.groupby(["firm_key", "firm_label", "company_id", "review_name", "review_count"],
                                as_index=False).n_users.sum().rename(columns={"n_users": "total_users"})
firm_totals = firm_totals.sort_values("total_users", ascending=False)

for brand_name in ["TCS", "Infosys", "Wipro", "HCL", "Cognizant"]:
    row = firm_totals[firm_totals.firm_key == brand_name]
    if row.empty:
        print(f"CHECK - {brand_name} > 100,000 users: NOT IN CROSSWALK "
              f"(no review counterpart exists in the data -- see log) -- FAIL, unresolvable")
    else:
        u = row.total_users.iloc[0]
        print(f"CHECK - {brand_name} > 100,000 users: {u:,} ({'PASS' if u > 100000 else 'FAIL'})")

combined.to_csv(f"{OUT_DIR}/crosswalk_v3_all.csv", index=False)
print(f"\nsaved {OUT_DIR}/crosswalk_v3_all.csv ({len(combined)} rcid-level rows, "
      f"{firm_totals.shape[0]} distinct firms)")

print(f"\ntop 40 firms by total users (with review_count):")
print(firm_totals.head(40).to_string(index=False))

# ---- analysis-set filter ----
analysis_set = firm_totals[(firm_totals.review_count >= 200) & (firm_totals.total_users >= 2000)]
n_dropped = len(firm_totals) - len(analysis_set)
print(f"\nfirms meeting >=200 reviews AND >=2000 users: {len(analysis_set)} "
      f"(dropped {n_dropped} of {len(firm_totals)})")
dropped_firms = firm_totals[~firm_totals.firm_key.isin(analysis_set.firm_key)]
print("dropped firms (name, users, review_count):")
print(dropped_firms[["firm_key", "total_users", "review_count"]].to_string(index=False))

analysis_set.to_csv(f"{OUT_DIR}/crosswalk_v3_analysis_set.csv", index=False)
print(f"\nsaved {OUT_DIR}/crosswalk_v3_analysis_set.csv ({len(analysis_set)} firms)")

# crosswalk_v3.csv = rcid-level rows restricted to analysis-set firms
crosswalk_v3 = combined[combined.firm_key.isin(analysis_set.firm_key)]
crosswalk_v3.to_csv(f"{OUT_DIR}/crosswalk_v3.csv", index=False)
print(f"saved {OUT_DIR}/crosswalk_v3.csv ({len(crosswalk_v3)} rcid-level rows, "
      f"{crosswalk_v3.firm_key.nunique()} firms)")

total_users_covered = crosswalk_v3.n_users.sum()
print(f"\ntotal users covered by analysis-set crosswalk: {total_users_covered:,}")
