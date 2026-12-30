"""v3 Stage 1B: long-tail fuzzy match for rcids not captured by a brand group."""
import duckdb
import pandas as pd
import numpy as np
from rapidfuzz import fuzz, process

IT_DIR = "data/raw/data for PE Course - IT"
REV_DIR = "data/raw/Dataset for PE - Employee Reviews"
OUT_DIR = "data/processed"

con = duckdb.connect()
con.sql(f"""
    CREATE OR REPLACE TEMP TABLE company_ref AS
    SELECT rcid, company FROM '{IT_DIR}/06c_it_company_ref.parquet' WHERE company IS NOT NULL
""")
con.sql(f"""
    CREATE OR REPLACE TEMP TABLE rcid_users AS
    SELECT rcid, COUNT(DISTINCT user_id) AS n_users
    FROM '{IT_DIR}/06c_it_positions.parquet' GROUP BY rcid
""")
con.sql(f"""
    CREATE OR REPLACE TEMP TABLE rev_firms AS
    SELECT company_id, company_name, company_slug, COUNT(*) AS review_count
    FROM read_csv_auto('{REV_DIR}/All_rev_combined.csv') GROUP BY 1, 2, 3
""")

brand_df = pd.read_csv(f"{OUT_DIR}/crosswalk_v3_brand_tier.csv")
already_rcids = set(brand_df.rcid.tolist())
print(f"rcids already captured by a brand group: {len(already_rcids)}")

candidates = con.sql("""
    SELECT c.rcid, c.company, r.n_users
    FROM company_ref c JOIN rcid_users r ON c.rcid = r.rcid
    WHERE r.n_users >= 2000
""").df()
candidates = candidates[~candidates.rcid.isin(already_rcids)]
print(f"long-tail candidates (>=2000 users, not already brand-matched): {len(candidates)}")

rev_df = con.sql("SELECT * FROM rev_firms").df()
it_names = candidates.company.str.lower().tolist()
rev_names = rev_df.company_name.str.lower().tolist()
rev_slugs = rev_df.company_slug.fillna("").str.lower().tolist()

score_name = process.cdist(it_names, rev_names, scorer=fuzz.token_set_ratio, workers=-1)
score_slug = process.cdist(it_names, rev_slugs, scorer=fuzz.token_set_ratio, workers=-1)
score = np.maximum(score_name, score_slug)
best_idx = score.argmax(axis=1)
best_score = score.max(axis=1)

candidates = candidates.reset_index(drop=True)
candidates["best_score"] = best_score
candidates["best_company_id"] = rev_df.company_id.values[best_idx]
candidates["best_review_name"] = rev_df.company_name.values[best_idx]
candidates["best_review_count"] = rev_df.review_count.values[best_idx]

accepted = candidates[candidates.best_score >= 95].copy()
review_tier = candidates[(candidates.best_score >= 85) & (candidates.best_score < 95)].copy()
print(f"accepted (score>=95): {len(accepted)}")
print(f"manual-review tier (85-94), NOT used, saved separately: {len(review_tier)}")

review_tier = review_tier.sort_values("n_users", ascending=False)
review_tier.to_csv(f"{OUT_DIR}/crosswalk_v3_review.csv", index=False)
print(f"saved {OUT_DIR}/crosswalk_v3_review.csv")

if len(accepted):
    print("\n--- accepted long-tail matches (score>=95) -- eyeball QA before trusting ---")
    print(accepted[["rcid", "company", "n_users", "best_company_id", "best_review_name",
                     "best_review_count", "best_score"]].sort_values("n_users", ascending=False).to_string(index=False))

fuzzy_rows = []
for _, r in accepted.iterrows():
    fuzzy_rows.append(dict(
        firm_key=r.best_review_name, firm_label=r.best_review_name, rcid=r.rcid, it_name=r.company,
        n_users=r.n_users, company_id=r.best_company_id, review_name=r.best_review_name,
        review_count=r.best_review_count, match_method="fuzzy"
    ))
fuzzy_df = pd.DataFrame(fuzzy_rows)
fuzzy_df.to_csv(f"{OUT_DIR}/crosswalk_v3_fuzzy_tier.csv", index=False)
print(f"\nsaved {OUT_DIR}/crosswalk_v3_fuzzy_tier.csv ({len(fuzzy_df)} rows)")
