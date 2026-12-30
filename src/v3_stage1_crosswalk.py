"""v3 Stage 1: rcid-level crosswalk, NO ultimate_parent rollup.

Brand groups matched by explicit include/exclude regex on company_ref.company
(word-anchored, not fuzzy) -> avoids the v2 problem where ultimate_parent_rcid
rollup merged TCS into Tata Sons, Onward into DXC, Mindtree into L&T.
"""
import re
import duckdb
import pandas as pd
import numpy as np

IT_DIR = "data/raw/data for PE Course - IT"
REV_DIR = "data/raw/Dataset for PE - Employee Reviews"
OUT_DIR = "data/processed"

con = duckdb.connect()

con.sql(f"""
    CREATE OR REPLACE TEMP TABLE company_ref AS
    SELECT rcid, company, naics_code FROM '{IT_DIR}/06c_it_company_ref.parquet'
    WHERE company IS NOT NULL
""")
n_ref = con.sql("SELECT COUNT(*) FROM company_ref").fetchone()[0]
print(f"company_ref rows (non-null company): {n_ref}")

con.sql(f"""
    CREATE OR REPLACE TEMP TABLE rcid_users AS
    SELECT rcid, COUNT(DISTINCT user_id) AS n_users
    FROM '{IT_DIR}/06c_it_positions.parquet'
    GROUP BY rcid
""")
print("rcid_users rows:", con.sql("SELECT COUNT(*) FROM rcid_users").fetchone()[0])

con.sql(f"""
    CREATE OR REPLACE TEMP TABLE rev_firms AS
    SELECT company_id, company_name, company_slug, COUNT(*) AS review_count
    FROM read_csv_auto('{REV_DIR}/All_rev_combined.csv')
    GROUP BY 1, 2, 3
""")
print("rev_firms rows:", con.sql("SELECT COUNT(*) FROM rev_firms").fetchone()[0])

company_ref_df = con.sql("SELECT * FROM company_ref").df()
rcid_users_df = con.sql("SELECT * FROM rcid_users").df()
rev_firms_df = con.sql("SELECT * FROM rev_firms").df()
company_ref_df["company_lower"] = company_ref_df.company.str.lower()
rev_firms_df["name_lower"] = rev_firms_df.company_name.str.lower()
rev_firms_df["slug_lower"] = rev_firms_df.company_slug.fillna("").str.lower()

def word_re(phrase):
    return r"\b" + re.escape(phrase.lower()) + r"\b"

BRANDS = {
    "TCS":            dict(include=[r"^tata consultancy", r"^tcs\b"],
                            exclude=[r"tata communications", r"tata consultengineers"],
                            review_terms=["tcs", "tata consultancy"]),
    "Infosys":        dict(include=[r"^infosys", r"^edgeverve"], exclude=[],
                            review_terms=["infosys"]),
    "Wipro":          dict(include=[r"^wipro"],
                            exclude=[r"wipro ge", r"wipro unza", r"wipro enterprises",
                                     r"wipro consumer", r"wipro lighting"],
                            review_terms=["wipro"]),
    "HCL":            dict(include=[r"^hcl tech", r"^hcl america", r"^hcl comnet",
                                     r"^hcl australia", r"^hcltech"], exclude=[],
                            review_terms=["hcltech", "hcl technologies"]),
    "Tech Mahindra":  dict(include=[r"^tech mahindra", r"^satyam computer", r"^mahindra satyam"],
                            exclude=[], review_terms=["tech mahindra"]),
    "Cognizant":      dict(include=[r"^cognizant"], exclude=[], review_terms=["cognizant"]),
    "Accenture":      dict(include=[r"^accenture"], exclude=[], review_terms=["accenture"]),
    "Capgemini":      dict(include=[r"^capgemini", r"^igate"], exclude=[],
                            review_terms=["capgemini", "igate"]),
    "IBM":            dict(include=[r"^ibm", r"^international business machines"], exclude=[],
                            review_terms=["ibm", "international business machines"]),
    "LTIMindtree":    dict(include=[r"mindtree", r"larsen & toubro infotech",
                                     r"^ltimindtree", r"l&t infotech"], exclude=[],
                            review_terms=["ltimindtree", "mindtree", "l&t infotech",
                                          "larsen toubro infotech"]),
    "Mphasis":        dict(include=[r"^mphasis"], exclude=[], review_terms=["mphasis"]),
    "Coforge":        dict(include=[r"^coforge", r"^niit technologies"], exclude=[],
                            review_terms=["coforge", "niit technologies"]),
    "Persistent":     dict(include=[r"^persistent systems"], exclude=[],
                            review_terms=["persistent systems", "persistent"]),
    "Hexaware":       dict(include=[r"^hexaware"], exclude=[], review_terms=["hexaware"]),
    "Zensar":         dict(include=[r"^zensar"], exclude=[], review_terms=["zensar"]),
    "Cyient":         dict(include=[r"^cyient", r"^infotech enterprises"], exclude=[],
                            review_terms=["cyient", "infotech enterprises"]),
    "KPIT":           dict(include=[r"^kpit"], exclude=[], review_terms=["kpit"]),
    "Birlasoft":      dict(include=[r"^birlasoft"], exclude=[], review_terms=["birlasoft"]),
    "Sonata":         dict(include=[r"^sonata software"], exclude=[],
                            review_terms=["sonata software", "sonata"]),
    "Mastek":         dict(include=[r"^mastek"], exclude=[], review_terms=["mastek"]),
    "Tata Elxsi":     dict(include=[r"^tata elxsi"], exclude=[], review_terms=["tata elxsi"]),
    "L&T Technology Services": dict(include=[r"^l&t technology services"], exclude=[],
                            review_terms=["l&t technology services", "ltts"]),
    "Firstsource":    dict(include=[r"^firstsource"], exclude=[], review_terms=["firstsource"]),
    "WNS":            dict(include=[r"^wns"], exclude=[], review_terms=["wns"]),
    "Genpact":        dict(include=[r"^genpact"], exclude=[], review_terms=["genpact"]),
    "EXL":            dict(include=[r"^exl service", r"^exlservice"], exclude=[],
                            review_terms=["exl service", "exlservice", "exl"]),
    "Virtusa":        dict(include=[r"^virtusa"], exclude=[], review_terms=["virtusa"]),
    "Sutherland":     dict(include=[r"^sutherland global"], exclude=[], review_terms=["sutherland"]),
    "Concentrix":     dict(include=[r"^concentrix", r"^convergys"], exclude=[],
                            review_terms=["concentrix", "convergys"]),
    "DXC":            dict(include=[r"^dxc", r"^computer sciences corp"], exclude=[],
                            review_terms=["dxc technology", "dxc"]),
    "NTT Data":       dict(include=[r"^ntt data"], exclude=[], review_terms=["ntt data", "ntt"]),
    "Amdocs":         dict(include=[r"^amdocs"], exclude=[], review_terms=["amdocs"]),
    "Oracle":         dict(include=[r"^oracle"], exclude=[], review_terms=["oracle"]),
    "SAP":            dict(include=[r"^sap "], exclude=[], review_terms=["sap"]),
    "Dell":           dict(include=[r"^dell"], exclude=[], review_terms=["dell"]),
    "HP":             dict(include=[r"^hp\b", r"^hewlett"], exclude=[],
                            review_terms=["hp", "hewlett packard", "hewlett-packard"]),
    "Microsoft":      dict(include=[r"^microsoft"], exclude=[], review_terms=["microsoft"]),
    "Amazon":         dict(include=[r"^amazon"], exclude=[], review_terms=["amazon"]),
    "Google":         dict(include=[r"^google"], exclude=[], review_terms=["google"]),
    "Deloitte":       dict(include=[r"^deloitte"], exclude=[], review_terms=["deloitte"]),
    "EY":             dict(include=[r"^ey\b", r"^ernst"], exclude=[],
                            review_terms=["ey", "ernst young", "ernst & young"]),
    "KPMG":           dict(include=[r"^kpmg"], exclude=[], review_terms=["kpmg"]),
    "PwC":            dict(include=[r"^pwc", r"^pricewaterhouse"], exclude=[],
                            review_terms=["pwc", "pricewaterhousecoopers", "pricewaterhouse coopers"]),
}

def match_it(df, includes, excludes):
    inc_mask = np.zeros(len(df), dtype=bool)
    for pat in includes:
        inc_mask |= df.company_lower.str.contains(pat, regex=True, na=False)
    exc_mask = np.zeros(len(df), dtype=bool)
    for pat in excludes:
        exc_mask |= df.company_lower.str.contains(pat, regex=True, na=False)
    return df[inc_mask & ~exc_mask]

def match_review(df, terms):
    mask = np.zeros(len(df), dtype=bool)
    for t in terms:
        r = word_re(t)
        mask |= df.name_lower.str.contains(r, regex=True, na=False) | df.slug_lower.str.contains(r, regex=True, na=False)
    return df[mask]

brand_rows = []
no_review_counterpart = []
for brand, spec in BRANDS.items():
    it_matches = match_it(company_ref_df, spec["include"], spec["exclude"])
    it_matches = it_matches.merge(rcid_users_df, on="rcid", how="left")
    it_matches["n_users"] = it_matches["n_users"].fillna(0).astype(int)
    it_total_users = it_matches.n_users.sum()

    rev_matches = match_review(rev_firms_df, spec["review_terms"])
    if rev_matches.empty:
        no_review_counterpart.append((brand, len(it_matches), it_total_users))
        print(f"[{brand}] {len(it_matches)} IT rcids, {it_total_users:,} users -- NO REVIEW COUNTERPART, skipped")
        continue

    best_rev = rev_matches.sort_values("review_count", ascending=False).iloc[0]
    if len(rev_matches) > 1:
        print(f"[{brand}] review matches: {len(rev_matches)} candidates, "
              f"picked top by review_count: {rev_matches[['company_id','company_name','review_count']].sort_values('review_count', ascending=False).to_dict('records')}")

    print(f"[{brand}] {len(it_matches)} IT rcids, {it_total_users:,} total users -> "
          f"review company_id={best_rev.company_id} ({best_rev.company_name}, {best_rev.review_count} reviews)")
    if len(it_matches):
        print(it_matches[["rcid", "company", "n_users"]].sort_values("n_users", ascending=False).to_string(index=False))

    for _, r in it_matches.iterrows():
        brand_rows.append(dict(
            firm_key=brand, firm_label=brand, rcid=r.rcid, it_name=r.company, n_users=r.n_users,
            company_id=best_rev.company_id, review_name=best_rev.company_name,
            review_count=best_rev.review_count, match_method="brand"
        ))

print(f"\nbrands with NO review counterpart ({len(no_review_counterpart)}): "
      f"{[b[0] for b in no_review_counterpart]}")

brand_df = pd.DataFrame(brand_rows)
print(f"\nbrand-tier rows (rcid level): {len(brand_df)}, "
      f"distinct firm_key: {brand_df.firm_key.nunique()}, distinct rcid: {brand_df.rcid.nunique()}")
brand_df.to_csv(f"{OUT_DIR}/crosswalk_v3_brand_tier.csv", index=False)
print(f"saved {OUT_DIR}/crosswalk_v3_brand_tier.csv")
