"""v5 Stage 0: regenerate the v4 spell base / job family / KM / spell panel chain under *_v5 names.

WHY: the archived data/processed/spell_base_v4.parquet is truncated (valid 'PAR1' header, no footer;
the zip CRC is fine, so the file was zipped while still being written), and the downstream v4 outputs
(job_family_map_v4.csv, km_*_v4.*, spell_panel_v4.parquet) were never delivered. The v5 build needs
spell_panel_v4. Hard limits: do not overwrite v4 files, do not change the KM thresholds / at-risk
definitions. So this wrapper executes the ORIGINAL v4 source files with ONE kind of change only:
output/input file NAMES `*_v4.parquet|csv` -> `*_v5.parquet|csv`, output dirs -> outputs/v5/, and (performance only,
user-approved) DuckDB memory_limit 4/5GB -> 16GB, and (performance only, user-approved) one semantically
equivalent rewrite of the stays LEFT JOIN in v4_stage1a_base.py (nested-loop -> hash join; see patch()).
Every substitution is asserted and the full diff is written to outputs/v5/logs/stage0_path_diff.txt.

Usage: python src/v5_stage0_rebuild_v4.py [--force]
Skips a stage when its final output already exists (unless --force).
"""
import os, re, sys, time, difflib

SCRIPTS = [  # (v4 source, final output that marks it as done)
    ("src/v4_stage1a_base.py", "data/processed/spell_base_v5.parquet"),
    ("src/v4_stage1_jobfamily.py", "data/processed/job_family_map_v5.parquet"),
    ("src/v4_stage2_km.py", "data/processed/km_thresholds_v5.parquet"),
    ("src/v4_stage3_outcome.py", "data/processed/spell_panel_v5.parquet"),
]
FORCE = "--force" in sys.argv
os.makedirs("outputs/v5/validation", exist_ok=True); os.makedirs("outputs/v5/logs", exist_ok=True)


# CSV round trip of job_family_map is lossy: ~280 raw titles contain embedded \r / \n; DuckDB 1.4 rejects the file
# ("CSV Parser state machine reached an invalid state") and pandas' default reader splits rows. The map built in memory
# by v4_stage1_jobfamily.py (variable `m`) is saved as a parquet sidecar and v4_stage2_km.py reads that instead (exact).
MAP_OLD = "read_csv_auto('{P}/job_family_map_v5.csv', all_varchar=true)"
MAP_NEW = "read_parquet('{P}/job_family_map_v5.parquet')"
JOIN_OLD = "LEFT JOIN stays s ON g2.user_id = s.user_id AND g2.stay_no = s.stay_no AND g2.firm_key IS NOT NULL"
JOIN_NEW = "LEFT JOIN stays s ON g2.user_id = s.user_id AND (CASE WHEN g2.firm_key IS NOT NULL THEN g2.stay_no END) = s.stay_no"


def _ok(path):
    """output exists AND is complete (a killed run can leave a 0-byte / footer-less parquet)."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return False
    if path.endswith(".parquet"):
        import duckdb
        try:
            duckdb.sql(f"SELECT COUNT(*) FROM '{path}'").fetchone()
        except Exception:
            return False
    return True


def patch(src: str):
    n_files = 0
    new, k = re.subn(r"(\w)_v4\.(parquet|csv)", r"\1_v5.\2", src); n_files += k
    new, k1 = re.subn(r"outputs/validation/", "outputs/v5/validation/", new)
    new, k2 = re.subn(r"outputs/figures/v4/jobfamily_distribution\.png",
                      "outputs/v5/figures/jobfamily_distribution_v4logic.png", new)
    # performance only (user-approved 2026-11-19): DuckDB memory cap 4/5GB -> 16GB; no change to spell logic
    new, k3 = re.subn(r"SET memory_limit='[45]GB'", "SET memory_limit='16GB'", new)
    # performance only (user-approved 2026-11-19): the stays LEFT JOIN with 'AND g2.firm_key IS NOT NULL' in the ON clause
    # is planned as a BLOCKWISE nested-loop join (hours at full size). Equivalent equi-join: the CASE yields NULL when
    # firm_key IS NULL and NULL never matches, so the join matches exactly the same rows. A/B on a deterministic 4% user
    # sample: 48.0s -> 1.4s; 0 differing rows among users without fully tied sort keys (the 318 differing rows equal the
    # v4 script's own run-to-run nondeterminism of 317 rows from ROW_NUMBER/LEAD tie ordering).
    new, k4 = re.subn(re.escape(JOIN_OLD), JOIN_NEW, new)
    new, k5 = re.subn(re.escape(MAP_OLD), MAP_NEW, new)
    return new, n_files, k1, k2, k3, k4, k5


diff_lines = []
for path, done in SCRIPTS:
    src = open(path).read()
    new, nf, nv, nfig, nmem, njoin, nmap = patch(src)
    # nothing other than paths may change: re-applying the inverse substitution must give back the source
    # undo content rewrites first (they contain _v5 names), then the file-name / directory redirects
    inv = new.replace(MAP_NEW, MAP_OLD).replace(JOIN_NEW, JOIN_OLD)
    inv = re.sub(r"(\w)_v5\.(parquet|csv)", r"\1_v4.\2", inv).replace("outputs/v5/validation/", "outputs/validation/") \
        .replace("outputs/v5/figures/jobfamily_distribution_v4logic.png", "outputs/figures/v4/jobfamily_distribution.png")
    inv = re.sub(r"SET memory_limit='16GB'", "SET memory_limit='MEM'", inv)
    src_cmp = re.sub(r"SET memory_limit='[45]GB'", "SET memory_limit='MEM'", src)
    assert inv == src_cmp, f"{path}: patch changed more than file paths / memory limit"
    assert nmem == 1, f"{path}: expected exactly one memory_limit setting"
    assert nmap == (1 if path.endswith("v4_stage2_km.py") else 0), f"{path}: unexpected job-family-map read rewrite count {nmap}"
    assert njoin == (1 if path.endswith("v4_stage1a_base.py") else 0), f"{path}: unexpected stays-join rewrite count {njoin}"
    assert nf > 0, f"{path}: no *_v4 file name found to redirect"
    assert "_v4.parquet" not in new and "_v4.csv" not in new, f"{path}: unredirected v4 path remains"
    diff_lines += list(difflib.unified_diff(src.splitlines(), new.splitlines(), path, path + " (v5 paths)", lineterm="", n=0))
    print(f"[stage0] {path}: {nf} file-name substitutions, {nv} validation-dir, {nfig} figure-path, {nmem} memory-limit (->16GB), {njoin} stays-join rewrite, {nmap} map-read rewrite")
    if _ok(done) and not FORCE:
        print(f"[stage0]   output {done} exists -> skip"); continue
    t0 = time.time(); print(f"[stage0]   running {path} ...", flush=True)
    ns = {"__name__": "__main__"}
    exec(compile(new, path + " (v5 paths)", "exec"), ns)
    if path.endswith("v4_stage1_jobfamily.py"):
        jm = ns["m"][["title_raw", "job_family"]].astype({"title_raw": "string", "job_family": "string"})
        jm.to_parquet("data/processed/job_family_map_v5.parquet", index=False)
        print(f"[stage0]   saved exact in-memory map: data/processed/job_family_map_v5.parquet ({len(jm):,} rows, "
              f"{jm.title_raw.nunique():,} distinct titles)", flush=True)
    print(f"[stage0]   done in {time.time() - t0:.0f}s", flush=True)
open("outputs/v5/logs/stage0_path_diff.txt", "w").write("\n".join(diff_lines) + "\n")
print("[stage0] path diff written to outputs/v5/logs/stage0_path_diff.txt")
