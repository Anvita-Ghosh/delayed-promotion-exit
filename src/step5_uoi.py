"""Step 5: Up-or-Out Index v0, per crosswalk firm.

Four standardized (mean 0, sd 1 across the 14 firms) components, equal-weighted:
  1. -mean(rating_promotions)          -- lower promotion ratings -> higher UOI
  2. -mean(rating_job_security)        -- lower job-security ratings -> higher UOI
  3. share of dislikes_text hitting a promotion-pressure/forced-exit keyword list
  4. non-promoted exit rate (from step 2/4, computed on the IT positions panel)
"""
import duckdb

REV_DIR = "data/raw/Dataset for PE - Employee Reviews"
OUT_DIR = "data/processed"

con = duckdb.connect()

con.sql(f"""
    CREATE OR REPLACE TEMP TABLE crosswalk AS
    SELECT * FROM read_csv_auto('{OUT_DIR}/crosswalk.csv')
""")

# confirm rating_job_security exists and is usable
schema = con.sql(f"DESCRIBE SELECT * FROM read_csv_auto('{REV_DIR}/All_rev_combined.csv')").df()
has_job_sec = 'rating_job_security' in schema.column_name.values
print("rating_job_security column present:", has_job_sec)

con.sql(f"""
    CREATE OR REPLACE TEMP TABLE reviews_cw AS
    SELECT r.company_id, c.company_name, r.rating_promotions, r.rating_job_security, r.dislikes_text
    FROM read_csv_auto('{REV_DIR}/All_rev_combined.csv') r
    JOIN crosswalk c ON r.company_id = c.company_id
""")
n_reviews_cw = con.sql("SELECT COUNT(*) FROM reviews_cw").fetchone()[0]
print(f"reviews at crosswalk firms: {n_reviews_cw}")
null_job_sec = con.sql("SELECT SUM(CASE WHEN rating_job_security IS NULL THEN 1 ELSE 0 END) FROM reviews_cw").fetchone()[0]
print(f"null rating_job_security among these: {null_job_sec}")

# ---- keyword list: promotion-denial + forced-exit language ----
KEYWORDS = [
    "up or out",
    "no growth", "no career growth", "lack of growth", "no career progression",
    "no promotion", "not promoted", "never promoted", "denied promotion",
    "promotion denied", "passed over",
    "forced to resign", "forced to leave", "forced resignation",
    "asked to resign", "asked to leave",
    "pushed out",
    "laid off", "layoffs", "layoff",
    "fired", "terminated",
    "performance improvement plan", " pip ",
]
print(f"keyword list ({len(KEYWORDS)} terms):", KEYWORDS)

# hit counts across the FULL review corpus (for calibration) and within crosswalk firms
esc = lambda k: k.replace("'", "''")
hit_rows = []
for kw in KEYWORDS:
    pat = esc(kw)
    full_hits = con.sql(f"""
        SELECT COUNT(*) FROM read_csv_auto('{REV_DIR}/All_rev_combined.csv')
        WHERE dislikes_text IS NOT NULL AND lower(dislikes_text) LIKE '%{pat}%'
    """).fetchone()[0]
    cw_hits = con.sql(f"""
        SELECT COUNT(*) FROM reviews_cw
        WHERE dislikes_text IS NOT NULL AND lower(dislikes_text) LIKE '%{pat}%'
    """).fetchone()[0]
    hit_rows.append((kw, full_hits, cw_hits))

import pandas as pd
hits_df = pd.DataFrame(hit_rows, columns=["keyword", "full_corpus_hits", "crosswalk_firm_hits"])
print(hits_df.to_string())
hits_df.to_csv(f"{OUT_DIR}/uoi_keyword_hits.csv", index=False)
print(f"saved {OUT_DIR}/uoi_keyword_hits.csv")

# combined OR condition
or_clause = " OR ".join([f"lower(dislikes_text) LIKE '%{esc(k)}%'" for k in KEYWORDS])

con.sql(f"""
    CREATE OR REPLACE TEMP TABLE dislikes_flag AS
    SELECT company_id, company_name, dislikes_text,
           CASE WHEN dislikes_text IS NOT NULL AND ({or_clause}) THEN 1 ELSE 0 END AS kw_hit,
           CASE WHEN dislikes_text IS NOT NULL THEN 1 ELSE 0 END AS has_dislikes
    FROM reviews_cw
""")
n_any_hit = con.sql("SELECT SUM(kw_hit) FROM dislikes_flag").fetchone()[0]
print(f"reviews (crosswalk firms) with >=1 keyword hit in dislikes_text: {n_any_hit} of {n_reviews_cw}")

con.sql(f"""
    CREATE OR REPLACE TEMP TABLE firm_components AS
    SELECT r.company_id, r.company_name,
           AVG(r.rating_promotions) AS mean_rating_promotions,
           AVG(r.rating_job_security) AS mean_rating_job_security,
           AVG(CASE WHEN r.dislikes_text IS NOT NULL
                    THEN CASE WHEN ({or_clause}) THEN 1.0 ELSE 0.0 END END) AS dislike_keyword_share,
           COUNT(*) AS n_reviews
    FROM reviews_cw r
    GROUP BY r.company_id, r.company_name
""")
print(con.sql("SELECT * FROM firm_components ORDER BY company_id").df().to_string())

con.sql(f"""
    CREATE OR REPLACE TEMP TABLE nonpromoted_exit AS
    SELECT * FROM read_csv_auto('{OUT_DIR}/nonpromoted_exit_rate_by_firm.csv')
""")

con.sql("""
    CREATE OR REPLACE TEMP TABLE uoi_raw AS
    SELECT f.company_id, f.company_name, f.n_reviews,
           f.mean_rating_promotions, f.mean_rating_job_security, f.dislike_keyword_share,
           n.nonpromoted_exit_rate
    FROM firm_components f
    JOIN nonpromoted_exit n ON f.company_id = n.company_id
""")
n_uoi = con.sql("SELECT COUNT(*) FROM uoi_raw").fetchone()[0]
print(f"firms with all 4 UOI components: {n_uoi}")
print(con.sql("SELECT * FROM uoi_raw ORDER BY company_id").df().to_string())

df = con.sql("SELECT * FROM uoi_raw").df()

def z(s):
    return (s - s.mean()) / s.std(ddof=1)

df["z_neg_promo_rating"] = z(-df["mean_rating_promotions"])
df["z_neg_job_security"] = z(-df["mean_rating_job_security"])
df["z_dislike_keyword_share"] = z(df["dislike_keyword_share"])
df["z_nonpromoted_exit_rate"] = z(df["nonpromoted_exit_rate"])
df["UOI_v0"] = df[["z_neg_promo_rating", "z_neg_job_security", "z_dislike_keyword_share", "z_nonpromoted_exit_rate"]].mean(axis=1)
df = df.sort_values("UOI_v0", ascending=False)
print(df.to_string())
df.to_csv(f"{OUT_DIR}/uoi_by_firm.csv", index=False)
print(f"saved {OUT_DIR}/uoi_by_firm.csv")
