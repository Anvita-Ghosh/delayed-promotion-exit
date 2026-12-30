"""Step 1 v2: IT-panel-first crosswalk.

Rank firms by IT-panel headcount (in_target_industry=TRUE) first, then fuzzy-match
the top 300 against the 1,830 review firms, plus a hand alias table for the large
IT/BPO employers whose names differ by legal-suffix/rebrand across the two datasets.
"""
import duckdb

IT_DIR = "data/raw/data for PE Course - IT"
REV_DIR = "data/raw/Dataset for PE - Employee Reviews"
OUT_DIR = "data/processed"

con = duckdb.connect()

con.sql(f"""
    CREATE OR REPLACE TEMP TABLE rcid_parent AS
    SELECT rcid, COALESCE(ultimate_parent_rcid, rcid) AS parent_rcid, company, naics_code
    FROM '{IT_DIR}/06c_it_company_ref.parquet'
""")
print("rcid_parent rows:", con.sql("SELECT COUNT(*) FROM rcid_parent").fetchone()[0])

con.sql(f"""
    CREATE OR REPLACE TEMP TABLE pos_target AS
    SELECT p.user_id, p.rcid, rp.parent_rcid
    FROM '{IT_DIR}/06c_it_positions.parquet' p
    JOIN rcid_parent rp ON p.rcid = rp.rcid
    WHERE p.in_target_industry = TRUE
""")
n_pos_target = con.sql("SELECT COUNT(*) FROM pos_target").fetchone()[0]
print(f"positions with in_target_industry=TRUE: {n_pos_target}")

con.sql("""
    CREATE OR REPLACE TEMP TABLE rcid_headcount_target AS
    SELECT rcid, COUNT(DISTINCT user_id) AS n_users FROM pos_target GROUP BY rcid
""")

con.sql("""
    CREATE OR REPLACE TEMP TABLE parent_headcount_v2 AS
    SELECT parent_rcid, COUNT(DISTINCT user_id) AS n_users FROM pos_target GROUP BY parent_rcid
    ORDER BY n_users DESC
""")
n_parents = con.sql("SELECT COUNT(*) FROM parent_headcount_v2").fetchone()[0]
print(f"distinct parent_rcid among in_target_industry positions: {n_parents}")

con.sql("""
    CREATE OR REPLACE TEMP TABLE top300 AS
    SELECT * FROM parent_headcount_v2 ORDER BY n_users DESC LIMIT 300
""")
print("top300 built. min headcount in top300:",
      con.sql("SELECT MIN(n_users) FROM top300").fetchone()[0])

# ---- sanity check 1: top 30 with anchor name + naics + subsidiary name list ----
top30 = con.sql("""
    SELECT t.parent_rcid, t.n_users,
           anchor.company AS parent_anchor_name, anchor.naics_code AS parent_anchor_naics,
           COUNT(DISTINCT rp.rcid) AS n_subsidiary_rcids,
           STRING_AGG(DISTINCT rp.company, ' | ') AS all_names_under_parent
    FROM top300 t
    LEFT JOIN rcid_parent anchor ON t.parent_rcid = anchor.rcid
    JOIN rcid_parent rp ON rp.parent_rcid = t.parent_rcid
    GROUP BY t.parent_rcid, t.n_users, anchor.company, anchor.naics_code
    ORDER BY t.n_users DESC
    LIMIT 30
""").df()
import pandas as pd
pd.set_option("display.max_colwidth", 80)
print(top30.to_string())
top30.to_csv(f"{OUT_DIR}/crosswalk_v2_top30_sanity.csv", index=False)
print(f"saved {OUT_DIR}/crosswalk_v2_top30_sanity.csv")

# ---- sanity check 2: named-entity search across the FULL company_ref universe ----
patterns = [
    "%tata consultancy%", "%infosys%", "%wipro%", "%hcl%",
    "%tech mahindra%", "%cognizant%", "%accenture%", "%capgemini%",
]
rows = []
for pat in patterns:
    df = con.sql(f"""
        SELECT '{pat}' AS search_term, rp.rcid, rp.company, rp.parent_rcid,
               COALESCE(rh.n_users, 0) AS rcid_n_users,
               COALESCE(ph.n_users, 0) AS parent_n_users
        FROM rcid_parent rp
        LEFT JOIN rcid_headcount_target rh ON rp.rcid = rh.rcid
        LEFT JOIN parent_headcount_v2 ph ON rp.parent_rcid = ph.parent_rcid
        WHERE lower(rp.company) LIKE '{pat}'
        ORDER BY rcid_n_users DESC
    """).df()
    rows.append(df)
named_entity_search = pd.concat(rows, ignore_index=True)
print(f"\nnamed-entity search: {len(named_entity_search)} rcids found across {len(patterns)} patterns")
named_entity_search.to_csv(f"{OUT_DIR}/crosswalk_v2_named_entity_search.csv", index=False)
print(f"saved {OUT_DIR}/crosswalk_v2_named_entity_search.csv")

# =====================================================================
# Fuzzy match: top-300 IT parents  <->  1,830 review firms
# =====================================================================
from rapidfuzz import fuzz, process
import numpy as np

it_names_df = con.sql("""
    SELECT t.parent_rcid, t.n_users AS it_headcount, lower(rp.company) AS it_name
    FROM top300 t JOIN rcid_parent rp ON rp.parent_rcid = t.parent_rcid
    WHERE rp.company IS NOT NULL
""").df().drop_duplicates()
print(f"\nflattened (parent, IT-name) rows for fuzzy matching: {len(it_names_df)}")

rev_df = con.sql(f"""
    SELECT company_id, company_name, company_slug,
           lower(company_name) AS rev_name_norm, lower(company_slug) AS rev_slug_norm,
           COUNT(*) AS review_count
    FROM read_csv_auto('{REV_DIR}/All_rev_combined.csv')
    GROUP BY 1, 2, 3
""").df()
print(f"review firms: {len(rev_df)}")

it_name_list = it_names_df.it_name.tolist()
rev_name_list = rev_df.rev_name_norm.tolist()
rev_slug_list = rev_df.rev_slug_norm.tolist()

score_vs_name = process.cdist(it_name_list, rev_name_list, scorer=fuzz.token_set_ratio, workers=-1)
score_vs_slug = process.cdist(it_name_list, rev_slug_list, scorer=fuzz.token_set_ratio, workers=-1)
score_matrix = np.maximum(score_vs_name, score_vs_slug)  # (n_it_names, n_rev_firms)
print("score matrix shape:", score_matrix.shape)

# collapse multiple IT names per parent -> max score per (parent, review firm)
it_names_df = it_names_df.reset_index(drop=True)
parent_ids = it_names_df.parent_rcid.values
unique_parents = it_names_df.parent_rcid.unique()
parent_idx = {p: i for i, p in enumerate(unique_parents)}
collapsed = np.full((len(unique_parents), score_matrix.shape[1]), -1.0)
for row_i, p in enumerate(parent_ids):
    pi = parent_idx[p]
    collapsed[pi] = np.maximum(collapsed[pi], score_matrix[row_i])

headcount_by_parent = it_names_df.drop_duplicates("parent_rcid").set_index("parent_rcid").it_headcount.to_dict()

candidates = []
for pi, p in enumerate(unique_parents):
    for rj in range(len(rev_df)):
        s = collapsed[pi, rj]
        if s >= 80:
            candidates.append((p, headcount_by_parent[p], rev_df.company_id.iloc[rj],
                                rev_df.company_name.iloc[rj], rev_df.review_count.iloc[rj], s))

cand_df = pd.DataFrame(candidates, columns=["parent_rcid", "it_headcount", "company_id",
                                             "review_name", "review_count", "score"])
cand_df["match_tier"] = np.where(cand_df.score >= 95, "auto", "manual_review")
cand_df = cand_df.sort_values(["score", "it_headcount"], ascending=[False, False])
print(f"\nfuzzy candidates with score >= 80: {len(cand_df)}")
print(f"  auto-accept (>=95): {(cand_df.match_tier == 'auto').sum()}")
print(f"  manual review (80-94): {(cand_df.match_tier == 'manual_review').sum()}")

# =====================================================================
# Hand alias table
# =====================================================================
import re

def word_boundary_clause(col, phrases):
    parts = [f"regexp_matches(lower({col}), '\\b{re.escape(p.lower())}\\b')" for p in phrases]
    return " OR ".join(parts)

# NOTE: matched on WORD BOUNDARIES, not raw substrings — a first pass using plain
# LIKE '%lti%' / '%infosys%' produced real false positives ("Multi Commodity
# Exchange" and "Invigorated Business Consulting" both contain the substring
# "lti"; "HCL Infosystems" contains the substring "infosys"). Word-boundary
# regex avoids both.
ALIASES = {
    "TCS":            {"review_phrases": ["tcs", "tata consultancy"],
                        "it_phrases": ["tata consultancy services"]},
    "HCL":            {"review_phrases": ["hcltech", "hcl technologies"],
                        "it_phrases": ["hcl technologies", "hcltech"]},
    "Tech Mahindra":  {"review_phrases": ["tech mahindra"],
                        "it_phrases": ["tech mahindra", "mahindra satyam"]},
    "Cognizant":      {"review_phrases": ["cognizant"],
                        "it_phrases": ["cognizant technology solutions"]},
    "Accenture":      {"review_phrases": ["accenture"],
                        "it_phrases": ["accenture india", "accenture solutions", "accenture plc"]},
    "Infosys":        {"review_phrases": ["infosys"],
                        "it_phrases": ["infosys limited", "infosys ltd", "infosys bpm", "infosys technologies"]},
    "Wipro":          {"review_phrases": ["wipro"],
                        "it_phrases": ["wipro limited", "wipro ltd", "wipro technologies"]},
    "LTI":            {"review_phrases": ["l&t infotech", "ltimindtree", "mindtree"],
                        "it_phrases": ["l&t infotech", "ltimindtree", "mindtree"]},
    "IBM":            {"review_phrases": ["ibm", "international business machines"],
                        "it_phrases": ["ibm india", "international business machines"]},
}

alias_rows = []
for canon, spec in ALIASES.items():
    rev_where = word_boundary_clause("company_name", spec["review_phrases"])
    rev_matches = con.sql(f"""
        SELECT company_id, company_name, COUNT(*) AS review_count
        FROM read_csv_auto('{REV_DIR}/All_rev_combined.csv')
        WHERE {rev_where}
        GROUP BY 1, 2
    """).df()
    it_where = word_boundary_clause("rp.company", spec["it_phrases"])
    it_matches = con.sql(f"""
        SELECT DISTINCT rp.parent_rcid, ph.n_users AS it_headcount
        FROM rcid_parent rp
        JOIN parent_headcount_v2 ph ON rp.parent_rcid = ph.parent_rcid
        WHERE {it_where}
        ORDER BY ph.n_users DESC
    """).df()
    # a name match with zero in_target_industry positions is a defunct/shell
    # entity, not a useful candidate -- inner join above already drops those
    print(f"\nalias '{canon}': {len(rev_matches)} review-side matches, {len(it_matches)} IT parent_rcid matches")
    if rev_matches.empty or it_matches.empty:
        print(f"  ⚠ NO MATCH on one side — alias '{canon}' cannot be resolved, needs manual attention")
        continue
    print("  review side:\n", rev_matches.to_string(index=False))
    print("  IT side:\n", it_matches.to_string(index=False))
    for _, rv in rev_matches.iterrows():
        for _, itv in it_matches.iterrows():
            alias_rows.append((itv.parent_rcid, itv.it_headcount, rv.company_id, rv.company_name,
                                rv.review_count, 100.0, "alias", canon))

alias_df = pd.DataFrame(alias_rows, columns=["parent_rcid", "it_headcount", "company_id",
                                              "review_name", "review_count", "score",
                                              "match_tier", "alias_canonical_name"])
print(f"\nalias-table candidate rows: {len(alias_df)}")

cand_df["alias_canonical_name"] = ""
final_candidates = pd.concat([alias_df, cand_df], ignore_index=True)
final_candidates = final_candidates.drop_duplicates(subset=["parent_rcid", "company_id"], keep="first")
final_candidates = final_candidates.sort_values(["match_tier", "score", "it_headcount"],
                                                 ascending=[True, False, False])
final_candidates.to_csv(f"{OUT_DIR}/crosswalk_candidates_v2.csv", index=False)
print(f"\ncrosswalk_candidates_v2.csv: {len(final_candidates)} rows "
      f"({(final_candidates.match_tier=='alias').sum()} alias, "
      f"{(final_candidates.match_tier=='auto').sum()} auto, "
      f"{(final_candidates.match_tier=='manual_review').sum()} manual_review)")

# =====================================================================
# Build the v2 firm crosswalk from alias + auto tiers only.
# manual_review (80-94) stays a candidate list pending confirmation.
# =====================================================================
confirmed = final_candidates[final_candidates.match_tier.isin(["alias", "auto"])].copy()
print(f"\nconfirmed tier (alias+auto) before collision resolution: {len(confirmed)} rows, "
      f"{confirmed.parent_rcid.nunique()} distinct parent_rcid, "
      f"{confirmed.company_id.nunique()} distinct company_id")

# conglomerate/collision diagnostic: same parent_rcid claimed by >1 distinct
# review firm (e.g. TCS + Tata Communications + Tata Technologies all under
# the "Tata Sons" ultimate parent), or same review firm matched to >1 parent_rcid
dupe_parent = confirmed.groupby("parent_rcid").company_id.nunique()
dupe_parent = dupe_parent[dupe_parent > 1]
print(f"\nparent_rcid claimed by >1 distinct review firm ({len(dupe_parent)} cases):")
for p in dupe_parent.index:
    rows = confirmed[confirmed.parent_rcid == p][["company_id", "review_name", "review_count", "it_headcount", "score", "match_tier"]]
    print(f"  parent_rcid={p}:\n{rows.to_string(index=False)}")

dupe_company = confirmed.groupby("company_id").parent_rcid.nunique()
dupe_company = dupe_company[dupe_company > 1]
print(f"\nreview company_id claimed by >1 distinct parent_rcid ({len(dupe_company)} cases):")
for c in dupe_company.index:
    rows = confirmed[confirmed.company_id == c][["parent_rcid", "review_name", "it_headcount", "score", "match_tier"]]
    print(f"  company_id={c}:\n{rows.to_string(index=False)}")

# resolve exactly as v1: keep the best company per parent_rcid (by review_count),
# then the best parent per company_id (by it_headcount) -- this naturally picks
# the dominant/named entity in every conglomerate collision found above and
# documents (via the printed diagnostic) which sibling firms got dropped, rather
# than silently merging distinct companies' review pools together.
confirmed["rn_company"] = confirmed.groupby("parent_rcid")["review_count"].rank(method="first", ascending=False)
best_company = confirmed[confirmed.rn_company == 1].drop(columns="rn_company")
best_company["rn_parent"] = best_company.groupby("company_id")["it_headcount"].rank(method="first", ascending=False)
crosswalk_v2 = best_company[best_company.rn_parent == 1].drop(columns="rn_parent")
crosswalk_v2 = crosswalk_v2.sort_values("it_headcount", ascending=False)
print(f"\nFINAL crosswalk_v2 (1:1 parent_rcid <-> company_id): {len(crosswalk_v2)} firms")
print(crosswalk_v2[["parent_rcid", "it_headcount", "company_id", "review_name",
                     "review_count", "score", "match_tier"]].to_string(index=False))

crosswalk_v2.to_csv(f"{OUT_DIR}/crosswalk_v2_prevalidation.csv", index=False)
print(f"saved {OUT_DIR}/crosswalk_v2_prevalidation.csv (BEFORE manual name-plausibility QA)")

# =====================================================================
# Manual QA pass: token_set_ratio gives a false 100 score whenever one
# name's token set is a SUBSET of the other's (e.g. "Bank of India" tokens
# are a subset of "State Bank of India" tokens) -- this is a known weakness
# of token_set_ratio for short/generic institutional names. Every one of the
# 42 confirmed (alias+auto) rows was checked by hand against its IT-side
# anchor name (company_ref.company where rcid = parent_rcid); 16 are
# unrelated-entity false positives and are dropped here. A few that LOOK
# wrong at first glance are real, verifiable ownership links and are kept.
# =====================================================================
EXCLUDE_FALSE_POSITIVES = {
    # (parent_rcid, company_id): reason
    (1192920, 4817):     "Capgemini SE anchor vs 'Pricol' (Indian auto-parts maker) -- unrelated",
    (398197, 622404):    "NTT Inc. anchor vs 'Empower' -- unrelated, no verifiable link",
    (358589, 153802):    "Publicis Groupe anchor vs 'InterGlobe Aviation' (IndiGo) -- unrelated",
    (173842, 12263):     "Tenarai Corp. anchor vs 'Blue Star' (AC/appliances) -- unrelated",
    (1150433, 220343):   "Mastek Ltd anchor vs 'R Systems International' -- two distinct, unrelated IT firms",
    (642845, 283075):    "Inspirisys Solutions anchor vs 'Accel Limited' -- unrelated",
    (74001, 222160):     "IT-side anchor name is NULL in company_ref -- unverifiable, dropped",
    (413183, 6015):      "Platinum Equity Advisors (PE firm) vs 'Cybermedia' -- unrelated",
    (1093894, 177528):   "Teleperformance SE vs 'IST' -- unrelated, generic 3-letter collision",
    (1314485, 270206):   "Siemens AG vs 'MAC' -- unrelated, generic collision",
    (291535, 3828):      "Omnicom Group (ad agency) vs 'Abbott' (pharma) -- unrelated",
    (698058, 180120):    "Hella Infra Market vs 'Shalimar Paints' -- unrelated",
    (95607775, 153664):  "IT-side anchor name is NULL in company_ref -- unverifiable, dropped",
    (655375, 4964):      "IT-side anchor is literally 'Government of India' -- not a single firm; "
                          "every Indian PSU/bank rolls up to this same parent_rcid, so ANY match here "
                          "is meaningless. (The correct real-world entity, State Bank of India, was "
                          "already captured independently by the v1 build at the same parent_rcid.)",
    (1270580, 176957):   "Alten SA (French engineering consultancy) vs 'Premier' -- unrelated",
    (330434, 259675):    "Lloyds Banking Group vs 'Global Offshore Services' -- unrelated",
}
# kept despite a surprising-looking anchor name -- verified real ownership links:
#   (656613, 203414)  DXC Technology Co. / Onward Technologies Inc
#     -> Revelio's ownership graph assigns Onward Technologies' ultimate parent
#        as DXC; treated as a real (if unexpected) corporate-parent linkage.
#   (21035789, 10372) RPSG Ventures Ltd / Firstsource Solutions
#     -> Firstsource Solutions is a genuine RP-Sanjiv Goenka Group company.
#   (296301, 83)       S&P Global, Inc. / Crisil
#     -> S&P Global holds a majority stake in CRISIL -- real, well-known link.
#   (793243, 91)       Robert Bosch Stiftung GmbH / Bosch
#     -> Robert Bosch Stiftung is the foundation that owns the Bosch group;
#        Bosch Ltd (India) sits under that ownership umbrella.
#   (1038484, 725111)  Moody's Corp. / ICRA Analytics
#     -> Moody's holds a majority stake in ICRA -- real, well-known link.

n_before_qa = len(crosswalk_v2)
crosswalk_v2["qa_key"] = list(zip(crosswalk_v2.parent_rcid, crosswalk_v2.company_id))
dropped = crosswalk_v2[crosswalk_v2.qa_key.isin(EXCLUDE_FALSE_POSITIVES.keys())]
print(f"\nManual QA: dropping {len(dropped)} of {n_before_qa} confirmed matches as false positives:")
for _, r in dropped.iterrows():
    print(f"  parent_rcid={r.parent_rcid} company_id={r.company_id} ({r.review_name}): "
          f"{EXCLUDE_FALSE_POSITIVES[(r.parent_rcid, r.company_id)]}")

crosswalk_v2_final = crosswalk_v2[~crosswalk_v2.qa_key.isin(EXCLUDE_FALSE_POSITIVES.keys())].drop(columns="qa_key")
crosswalk_v2_final = crosswalk_v2_final.sort_values("it_headcount", ascending=False)
print(f"\nFINAL crosswalk_v2.csv after QA: {len(crosswalk_v2_final)} firms")
print(crosswalk_v2_final[["parent_rcid", "it_headcount", "company_id", "review_name",
                           "review_count", "score", "match_tier"]].to_string(index=False))
crosswalk_v2_final.to_csv(f"{OUT_DIR}/crosswalk_v2.csv", index=False)
print(f"saved {OUT_DIR}/crosswalk_v2.csv")
