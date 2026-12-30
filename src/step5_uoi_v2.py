"""Step 5 v2: Up-or-Out Index, per crosswalk-v2 firm (26 firms).

Corrections vs v0:
  1. rating_promotions == 0 excluded before averaging (0 looks like a "not
     applicable"/missing code, not a genuine bottom-of-scale rating -- see v1
     data_notes: 0's share of the 1-5 scale was oddly small and flat next to it).
  2. keywords with 0 hits at the (now larger) crosswalk firm set are dropped.
  3. standardized across the new 26-firm set instead of the old 14.
"""
import duckdb
import pandas as pd

REV_DIR = "data/raw/Dataset for PE - Employee Reviews"
OUT_DIR = "data/processed"

con = duckdb.connect()

con.sql(f"""
    CREATE OR REPLACE TEMP TABLE crosswalk AS
    SELECT * FROM read_csv_auto('{OUT_DIR}/crosswalk_v2.csv')
""")
n_cw = con.sql("SELECT COUNT(*) FROM crosswalk").fetchone()[0]
print(f"crosswalk v2 firms: {n_cw}")

con.sql(f"""
    CREATE OR REPLACE TEMP TABLE reviews_cw AS
    SELECT r.company_id, c.review_name AS company_name, r.rating_promotions,
           r.rating_job_security, r.dislikes_text
    FROM read_csv_auto('{REV_DIR}/All_rev_combined.csv') r
    JOIN crosswalk c ON r.company_id = c.company_id
""")
n_reviews_cw = con.sql("SELECT COUNT(*) FROM reviews_cw").fetchone()[0]
print(f"reviews at crosswalk v2 firms: {n_reviews_cw}")

n_zero_promo = con.sql("SELECT COUNT(*) FROM reviews_cw WHERE rating_promotions = 0").fetchone()[0]
print(f"reviews with rating_promotions = 0 (excluded from the average): {n_zero_promo} "
      f"({n_zero_promo / n_reviews_cw:.1%})")

# ---- keyword list (same candidate list as v0; hits recomputed on the new firm set) ----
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

esc = lambda k: k.replace("'", "''")
hit_rows = []
for kw in KEYWORDS:
    pat = esc(kw)
    cw_hits = con.sql(f"""
        SELECT COUNT(*) FROM reviews_cw
        WHERE dislikes_text IS NOT NULL AND lower(dislikes_text) LIKE '%{pat}%'
    """).fetchone()[0]
    hit_rows.append((kw, cw_hits))

hits_df = pd.DataFrame(hit_rows, columns=["keyword", "crosswalk_v2_firm_hits"])
print(hits_df.to_string())

dropped_keywords = hits_df.loc[hits_df.crosswalk_v2_firm_hits == 0, "keyword"].tolist()
kept_keywords = hits_df.loc[hits_df.crosswalk_v2_firm_hits > 0, "keyword"].tolist()
print(f"\ndropping {len(dropped_keywords)} keyword(s) with 0 hits at the 26-firm set: {dropped_keywords}")
print(f"keeping {len(kept_keywords)} keyword(s)")
hits_df.to_csv(f"{OUT_DIR}/uoi_keyword_hits_v2.csv", index=False)
print(f"saved {OUT_DIR}/uoi_keyword_hits_v2.csv")

or_clause = " OR ".join([f"lower(dislikes_text) LIKE '%{esc(k)}%'" for k in kept_keywords])

n_any_hit = con.sql(f"""
    SELECT COUNT(*) FROM reviews_cw WHERE dislikes_text IS NOT NULL AND ({or_clause})
""").fetchone()[0]
print(f"reviews (crosswalk v2 firms) with >=1 keyword hit in dislikes_text: {n_any_hit} of {n_reviews_cw}")

con.sql(f"""
    CREATE OR REPLACE TEMP TABLE firm_components AS
    SELECT r.company_id, r.company_name,
           AVG(CASE WHEN r.rating_promotions != 0 THEN r.rating_promotions END) AS mean_rating_promotions,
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
    SELECT * FROM read_csv_auto('{OUT_DIR}/nonpromoted_exit_rate_by_firm_v2.csv')
""")

con.sql("""
    CREATE OR REPLACE TEMP TABLE uoi_raw AS
    SELECT f.company_id, f.company_name, f.n_reviews,
           f.mean_rating_promotions, f.mean_rating_job_security, f.dislike_keyword_share,
           n.nonpromoted_exit_rate
    FROM firm_components f JOIN nonpromoted_exit n ON f.company_id = n.company_id
""")
n_uoi = con.sql("SELECT COUNT(*) FROM uoi_raw").fetchone()[0]
print(f"firms with all 4 UOI components: {n_uoi}")

df = con.sql("SELECT * FROM uoi_raw").df()

def z(s):
    return (s - s.mean()) / s.std(ddof=1)

df["z_neg_promo_rating"] = z(-df["mean_rating_promotions"])
df["z_neg_job_security"] = z(-df["mean_rating_job_security"])
df["z_dislike_keyword_share"] = z(df["dislike_keyword_share"])
df["z_nonpromoted_exit_rate"] = z(df["nonpromoted_exit_rate"])
df["UOI_v2"] = df[["z_neg_promo_rating", "z_neg_job_security", "z_dislike_keyword_share", "z_nonpromoted_exit_rate"]].mean(axis=1)
df = df.sort_values("UOI_v2", ascending=False)
print(df.to_string())
df.to_csv(f"{OUT_DIR}/uoi_by_firm_v2.csv", index=False)
print(f"saved {OUT_DIR}/uoi_by_firm_v2.csv")
