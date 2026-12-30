"""v4 Stage 0: locate v3 inputs, print shapes/columns, inspect raw positions schema."""
import duckdb
con = duckdb.connect(); con.sql("SET memory_limit='5GB'; SET threads=6")
P = "data/processed"; RAW = "data/raw/data for PE Course - IT/06c_it_positions.parquet"
files = {
 "crosswalk (rcid->firm_key)": f"{P}/crosswalk_v3.csv",
 "spells (outcome spells, 127 firms)": f"{P}/spells_v3.parquet",
 "uoi": f"{P}/uoi_v3.csv",
 "analysis sample (mid-career)": f"{P}/analysis_sample_v3.parquet",
}
for k, f in files.items():
    src = f"read_csv_auto('{f}')" if f.endswith(".csv") else f"'{f}'"
    n = con.sql(f"SELECT COUNT(*) FROM {src}").fetchone()[0]
    cols = [r[0] for r in con.sql(f"DESCRIBE SELECT * FROM {src}").fetchall()]
    print(f"\n== {k}: {f}\n   rows={n:,}  ncols={len(cols)}\n   cols={cols}")
print("\ncrosswalk distinct firm_key:", con.sql(f"SELECT COUNT(DISTINCT firm_key) FROM read_csv_auto('{P}/crosswalk_v3.csv')").fetchone()[0])
print("\nNOTE: v3's all-employer spell base (user_spells_full/spells_ordered) was a TEMP table in"
      " src/v3_stage2_spells.py and never written to disk -> rebuilt in v4 stage 1 with identical logic.")
print("\n== raw positions schema:", RAW)
for r in con.sql(f"DESCRIBE SELECT * FROM '{RAW}'").fetchall(): print("  ", r[0], r[1])
