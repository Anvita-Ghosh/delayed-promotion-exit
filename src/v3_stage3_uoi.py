"""v3 Stage 3: Up-or-Out Index per firm_key."""
import duckdb
import pandas as pd
import numpy as np

REV_DIR = "data/raw/Dataset for PE - Employee Reviews"
OUT_DIR = "data/processed"

con = duckdb.connect()

con.sql(f"""
    CREATE OR REPLACE TEMP TABLE crosswalk AS
    SELECT DISTINCT firm_key, company_id, review_name FROM read_csv_auto('{OUT_DIR}/crosswalk_v3.csv')
""")
n_firms = con.sql("SELECT COUNT(*) FROM crosswalk").fetchone()[0]
print(f"analysis-set firms: {n_firms}")

con.sql(f"""
    CREATE OR REPLACE TEMP TABLE reviews_cw AS
    SELECT r.company_id, c.firm_key, c.review_name,
           r.rating_promotions, r.rating_job_security, r.dislikes_text
    FROM read_csv_auto('{REV_DIR}/All_rev_combined.csv') r
    JOIN crosswalk c ON r.company_id = c.company_id
""")
n_reviews = con.sql("SELECT COUNT(*) FROM reviews_cw").fetchone()[0]
print(f"reviews at analysis-set firms: {n_reviews}")

n_zero_promo = con.sql("SELECT COUNT(*) FROM reviews_cw WHERE rating_promotions = 0").fetchone()[0]
n_zero_sec = con.sql("SELECT COUNT(*) FROM reviews_cw WHERE rating_job_security = 0").fetchone()[0]
print(f"rating_promotions=0 excluded: {n_zero_promo} ({n_zero_promo/n_reviews:.1%})")
print(f"rating_job_security=0 excluded: {n_zero_sec} ({n_zero_sec/n_reviews:.1%})")

KEYWORDS = [
    "no growth", "no career growth", "lack of growth", "no career progression",
    "no promotion", "not promoted", "never promoted",
    "forced to resign", "forced to leave", "forced resignation",
    "asked to resign", "asked to leave",
    "laid off", "layoffs", "layoff",
    "fired", "terminated",
    "performance improvement plan", " pip ",
]
esc = lambda k: k.replace("'", "''")
or_clause = " OR ".join([f"lower(dislikes_text) LIKE '%{esc(k)}%'" for k in KEYWORDS])

hit_rows = []
for kw in KEYWORDS:
    pat = esc(kw)
    hits = con.sql(f"""
        SELECT COUNT(*) FROM reviews_cw
        WHERE dislikes_text IS NOT NULL AND lower(dislikes_text) LIKE '%{pat}%'
    """).fetchone()[0]
    hit_rows.append((kw, hits))
hits_df = pd.DataFrame(hit_rows, columns=["keyword", "hits_at_analysis_set_firms"])
print(hits_df.to_string())
hits_df.to_csv(f"{OUT_DIR}/uoi_keyword_hits_v3.csv", index=False)

n_any_hit = con.sql(f"""
    SELECT COUNT(*) FROM reviews_cw WHERE dislikes_text IS NOT NULL AND ({or_clause})
""").fetchone()[0]
print(f"reviews with >=1 keyword hit: {n_any_hit} of {n_reviews}")

con.sql(f"""
    CREATE OR REPLACE TEMP TABLE firm_components AS
    SELECT firm_key, review_name AS company_name,
           AVG(CASE WHEN rating_promotions != 0 THEN rating_promotions END) AS mean_rating_promotions,
           AVG(CASE WHEN rating_job_security != 0 THEN rating_job_security END) AS mean_rating_job_security,
           AVG(CASE WHEN dislikes_text IS NOT NULL
                    THEN CASE WHEN ({or_clause}) THEN 1.0 ELSE 0.0 END END) AS dislike_keyword_share,
           COUNT(*) AS n_reviews
    FROM reviews_cw
    GROUP BY firm_key, review_name
""")
n_fc = con.sql("SELECT COUNT(*) FROM firm_components").fetchone()[0]
print(f"firm_components rows: {n_fc}")

nonpromoted_exit = pd.read_csv(f"{OUT_DIR}/nonpromoted_exit_rate_by_firm_v3.csv")

fc = con.sql("SELECT * FROM firm_components").df()
uoi_raw = fc.merge(nonpromoted_exit[["firm_key", "nonpromoted_exit_rate", "n_nonpromoted_spells"]],
                    on="firm_key", how="inner")
n_uoi = len(uoi_raw)
n_dropped_join = n_fc - n_uoi
print(f"firms with both review components AND spell-based exit rate: {n_uoi} "
      f"(dropped {n_dropped_join} missing one side)")

def z(s):
    return (s - s.mean()) / s.std(ddof=1)

uoi_raw["z_neg_promo_rating"] = z(-uoi_raw["mean_rating_promotions"])
uoi_raw["z_neg_job_security"] = z(-uoi_raw["mean_rating_job_security"])
uoi_raw["z_dislike_keyword_share"] = z(uoi_raw["dislike_keyword_share"])
uoi_raw["z_nonpromoted_exit_rate"] = z(uoi_raw["nonpromoted_exit_rate"])

comp_cols = ["z_neg_promo_rating", "z_neg_job_security", "z_dislike_keyword_share", "z_nonpromoted_exit_rate"]
uoi_raw["UOI"] = uoi_raw[comp_cols].mean(axis=1)
uoi_raw["uoi_tercile"] = pd.qcut(uoi_raw["UOI"], 3, labels=["Low", "Mid", "High"])
uoi_raw = uoi_raw.sort_values("UOI", ascending=False)

print("\n=== UOI ranking ===")
print(uoi_raw[["firm_key", "company_name", "n_reviews", "mean_rating_promotions",
               "mean_rating_job_security", "dislike_keyword_share", "nonpromoted_exit_rate",
               "UOI", "uoi_tercile"]].to_string(index=False))

corr = uoi_raw[comp_cols].corr()
print("\n=== CHECK: correlation matrix of the 4 UOI components ===")
print(corr.to_string())
neg_pairs = []
for i, c1 in enumerate(comp_cols):
    for c2 in comp_cols[i+1:]:
        if corr.loc[c1, c2] < 0:
            neg_pairs.append((c1, c2, corr.loc[c1, c2]))
if neg_pairs:
    print(f"CHECK FLAG: {len(neg_pairs)} component pair(s) with NEGATIVE correlation:")
    for c1, c2, v in neg_pairs:
        print(f"  {c1} vs {c2}: r={v:.3f}")
else:
    print("CHECK PASS: all component pairs positively correlated")

uoi_raw.to_csv(f"{OUT_DIR}/uoi_v3.csv", index=False)
print(f"\nsaved {OUT_DIR}/uoi_v3.csv")
