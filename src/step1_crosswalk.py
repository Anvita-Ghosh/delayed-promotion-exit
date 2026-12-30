"""Step 1: firm crosswalk between IT positions (rcid) and employee reviews (company_id).

Match rule: normalize both names to lowercase with punctuation stripped (words kept,
no suffix-stripping). Roll IT rcids up to ultimate_parent_rcid before aggregating
headcount. Keep review firms with >=50 reviews and >=500 distinct IT-panel users.
"""
import duckdb

IT_DIR = "data/raw/data for PE Course - IT"
REV_DIR = "data/raw/Dataset for PE - Employee Reviews"
OUT_DIR = "data/processed"

NORM = lambda col: (
    f"trim(regexp_replace(regexp_replace(lower({col}), '[^a-z0-9 ]', '', 'g'), '\\s+', ' ', 'g'))"
)

con = duckdb.connect()

con.sql(f"""
    CREATE OR REPLACE TEMP TABLE rcid_parent AS
    SELECT rcid, COALESCE(ultimate_parent_rcid, rcid) AS parent_rcid, company
    FROM '{IT_DIR}/06c_it_company_ref.parquet'
""")
print("rcid_parent rows:", con.sql("SELECT COUNT(*) FROM rcid_parent").fetchone()[0])
print("distinct parent_rcid:", con.sql("SELECT COUNT(DISTINCT parent_rcid) FROM rcid_parent").fetchone()[0])

con.sql(f"""
    CREATE OR REPLACE TEMP TABLE it_firms_norm AS
    SELECT rcid, parent_rcid, company, {NORM('company')} AS norm_name
    FROM rcid_parent
    WHERE company IS NOT NULL
""")
print("it_firms_norm rows:", con.sql("SELECT COUNT(*) FROM it_firms_norm").fetchone()[0])

con.sql(f"""
    CREATE OR REPLACE TEMP TABLE rev_firms AS
    SELECT company_id, company_name, COUNT(*) AS review_count
    FROM read_csv_auto('{REV_DIR}/All_rev_combined.csv')
    GROUP BY 1, 2
""")
print("rev_firms rows:", con.sql("SELECT COUNT(*) FROM rev_firms").fetchone()[0])

con.sql(f"""
    CREATE OR REPLACE TEMP TABLE rev_firms_norm AS
    SELECT company_id, company_name, review_count, {NORM('company_name')} AS norm_name
    FROM rev_firms
    WHERE company_name IS NOT NULL
""")

# name match: review firm -> distinct IT parent_rcid(s)
con.sql("""
    CREATE OR REPLACE TEMP TABLE matches AS
    SELECT DISTINCT r.company_id, r.company_name, r.review_count, i.parent_rcid, i.company AS it_company_name
    FROM rev_firms_norm r
    JOIN it_firms_norm i ON r.norm_name = i.norm_name
    WHERE r.norm_name != ''
""")
n_matches = con.sql("SELECT COUNT(*) FROM matches").fetchone()[0]
n_rev_matched = con.sql("SELECT COUNT(DISTINCT company_id) FROM matches").fetchone()[0]
n_parent_matched = con.sql("SELECT COUNT(DISTINCT parent_rcid) FROM matches").fetchone()[0]
print(f"raw name-match rows: {n_matches}, distinct review firms matched: {n_rev_matched}, distinct parent_rcid matched: {n_parent_matched}")

# headcount per parent_rcid across ALL subsidiary rcids (not just the matched one)
con.sql(f"""
    CREATE OR REPLACE TEMP TABLE parent_headcount AS
    SELECT rp.parent_rcid, COUNT(DISTINCT p.user_id) AS distinct_user_count
    FROM '{IT_DIR}/06c_it_positions.parquet' p
    JOIN rcid_parent rp ON p.rcid = rp.rcid
    WHERE rp.parent_rcid IN (SELECT DISTINCT parent_rcid FROM matches)
    GROUP BY 1
""")
print("parent firms with headcount computed:", con.sql("SELECT COUNT(*) FROM parent_headcount").fetchone()[0])

# collapse matches to one row per (company_id, parent_rcid), then resolve ambiguity:
# keep the single best parent_rcid per company_id (largest headcount), and the
# single best company_id per parent_rcid (largest review_count).
con.sql("""
    CREATE OR REPLACE TEMP TABLE match_pairs AS
    SELECT m.company_id, m.company_name, m.review_count, m.parent_rcid,
           STRING_AGG(DISTINCT m.it_company_name, ' | ') AS it_company_names,
           h.distinct_user_count
    FROM matches m
    JOIN parent_headcount h ON m.parent_rcid = h.parent_rcid
    GROUP BY m.company_id, m.company_name, m.review_count, m.parent_rcid, h.distinct_user_count
""")
print("match_pairs (company_id x parent_rcid) rows:", con.sql("SELECT COUNT(*) FROM match_pairs").fetchone()[0])

n_ambig_company = con.sql("""
    SELECT COUNT(*) FROM (SELECT company_id FROM match_pairs GROUP BY company_id HAVING COUNT(*) > 1)
""").fetchone()[0]
n_ambig_parent = con.sql("""
    SELECT COUNT(*) FROM (SELECT parent_rcid FROM match_pairs GROUP BY parent_rcid HAVING COUNT(*) > 1)
""").fetchone()[0]
print(f"review firms with >1 candidate parent_rcid: {n_ambig_company}")
print(f"parent_rcids with >1 candidate review firm: {n_ambig_parent}")

con.sql("""
    CREATE OR REPLACE TEMP TABLE best_per_company AS
    SELECT *, ROW_NUMBER() OVER (PARTITION BY company_id ORDER BY distinct_user_count DESC) AS rn
    FROM match_pairs
""")
con.sql("""
    CREATE OR REPLACE TEMP TABLE dedup1 AS
    SELECT company_id, company_name, review_count, parent_rcid, it_company_names, distinct_user_count
    FROM best_per_company WHERE rn = 1
""")
con.sql("""
    CREATE OR REPLACE TEMP TABLE best_per_parent AS
    SELECT *, ROW_NUMBER() OVER (PARTITION BY parent_rcid ORDER BY review_count DESC) AS rn
    FROM dedup1
""")
con.sql("""
    CREATE OR REPLACE TEMP TABLE crosswalk_all AS
    SELECT company_id, company_name, review_count, parent_rcid, it_company_names, distinct_user_count
    FROM best_per_parent WHERE rn = 1
""")
print("crosswalk after de-duplication (1:1 company_id<->parent_rcid):", con.sql("SELECT COUNT(*) FROM crosswalk_all").fetchone()[0])

con.sql("""
    CREATE OR REPLACE TEMP TABLE crosswalk AS
    SELECT * FROM crosswalk_all
    WHERE review_count >= 50 AND distinct_user_count >= 500
    ORDER BY distinct_user_count DESC
""")
n_final = con.sql("SELECT COUNT(*) FROM crosswalk").fetchone()[0]
print(f"FINAL crosswalk firms (review_count>=50 AND distinct_user_count>=500): {n_final}")

con.sql(f"COPY crosswalk TO '{OUT_DIR}/crosswalk.csv' (HEADER, DELIMITER ',')")
print(f"saved {OUT_DIR}/crosswalk.csv")

top100 = con.sql("SELECT * FROM crosswalk ORDER BY distinct_user_count DESC LIMIT 100").df()
top100.to_csv(f"{OUT_DIR}/crosswalk_top100.csv", index=False)
print(f"saved {OUT_DIR}/crosswalk_top100.csv")
print(top100.to_string())
