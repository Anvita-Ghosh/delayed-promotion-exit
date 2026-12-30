"""v5 Stage 0b: CONDITIONAL Kaplan-Meier thresholds (user decision 2026-11-19) and the spell panel built on them.

WHY: reproduced exactly (stage 0), v4's threshold t_q = min{t : F(t) >= q/100}, where F = 1 - S is the KM cumulative
promotion probability (event = promoted, all else censored). Because ~89% of spells end without a promotion, F tops out
at 0.50 (seniority 1) down to 0.11 (seniority 5), so P75/P90 thresholds almost never exist (Delayed P75 defined for 0.6%
of estimation mid-career spells in cell (a), 0% in (d)).

CHANGE (the only one): t_q = min{t : F(t) >= (q/100) * F_max(cell)}, F_max = the cell's final KM CDF value, i.e. the
KM-estimated q-th percentile of the wait among people who DO get promoted. Same cells, same usability rule
(>=30 promotions and >=100 spells), same fallback chains, same Delayed / at-risk / exit_H definitions (v4 stage 3 code).

Executes the original v4 source (src/v4_stage2_km.py, src/v4_stage3_outcome.py) with:
  - file names *_v4.* -> *_v5cond.*, except inputs spell_base -> spell_base_v5.parquet (stage 0) and
    job_family_map -> exact parquet sidecar job_family_map_v5.parquet (stage 0);
  - DuckDB memory_limit 5GB -> 16GB (performance only);
  - the one threshold-formula line above.
The undo check asserts nothing else differs. Outputs: data/processed/*_v5cond.*; v4 and stage-0 *_v5 files untouched.
"""
import os, re, sys, time, difflib

P = "data/processed"
FORCE = "--force" in sys.argv
TQ_OLD = 'tq = a[a.F >= q / 100 - 1e-12].groupby(gk).t.min().rename(f"t{q}")'
TQ_NEW = 'tq = a[a.F >= q / 100 * a.groupby(gk).F.transform("max") - 1e-12].groupby(gk).t.min().rename(f"t{q}")'
MAP_OLD = "read_csv_auto('{P}/job_family_map_v4.csv', all_varchar=true)"
MAP_NEW = "read_parquet('{P}/job_family_map_v5.parquet')"
SCRIPTS = [("src/v4_stage2_km.py", f"{P}/km_thresholds_v5cond.parquet"),
           ("src/v4_stage3_outcome.py", f"{P}/spell_panel_v5cond.parquet")]


def _ok(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return False
    import duckdb
    try:
        duckdb.sql(f"SELECT COUNT(*) FROM '{path}'").fetchone(); return True
    except Exception:
        return False


def patch(src):
    counts = {}
    new = src
    new, counts["map"] = re.subn(re.escape(MAP_OLD), MAP_NEW, new)
    new, counts["tq"] = re.subn(re.escape(TQ_OLD), TQ_NEW, new)
    new, counts["base"] = re.subn(r"spell_base_v4\.parquet", "spell_base_v5.parquet", new)
    new, counts["files"] = re.subn(r"(\w)_v4\.(parquet|csv)", r"\1_v5cond.\2", new)
    new, counts["mem"] = re.subn(r"SET memory_limit='5GB'", "SET memory_limit='16GB'", new)
    return new, counts


def undo(new):
    inv = new.replace(TQ_NEW, TQ_OLD).replace(MAP_NEW, MAP_OLD).replace("spell_base_v5.parquet", "spell_base_v4.parquet")
    inv = re.sub(r"(\w)_v5cond\.(parquet|csv)", r"\1_v4.\2", inv)
    return inv.replace("SET memory_limit='16GB'", "SET memory_limit='5GB'")


for need in (f"{P}/spell_base_v5.parquet", f"{P}/job_family_map_v5.parquet"):
    assert _ok(need), f"stage 0 output missing: {need}"
diff = []
for path, done in SCRIPTS:
    src = open(path).read(); new, k = patch(src)
    assert undo(new) == src, f"{path}: patch changed more than the documented substitutions"
    assert k["tq"] == (1 if "stage2" in path else 0), f"{path}: threshold rewrite count {k['tq']}"
    assert k["mem"] == 1 and k["base"] == 1, f"{path}: {k}"
    assert "_v4." not in new, f"{path}: unredirected v4 path"
    diff += list(difflib.unified_diff(src.splitlines(), new.splitlines(), path, path + " (v5cond)", lineterm="", n=0))
    print(f"[stage0b] {path}: {k}")
    if _ok(done) and not FORCE:
        print(f"[stage0b]   {done} exists -> skip"); continue
    t0 = time.time(); print(f"[stage0b]   running {path} ...", flush=True)
    exec(compile(new, path + " (v5cond)", "exec"), {"__name__": "__main__"})
    print(f"[stage0b]   done in {time.time() - t0:.0f}s", flush=True)
open("outputs/v5/logs/stage0b_km_conditional_diff.txt", "w").write("\n".join(diff) + "\n")
print("[stage0b] diff written to outputs/v5/logs/stage0b_km_conditional_diff.txt")
