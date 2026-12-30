"""Run the v5 build end to end, in order. Each stage tees its console output into outputs/v5/logs/.
Stage 0 regenerates the v4 chain under *_v5 names only if the delivered v4 files are missing/broken (it skips
work whose output already exists)."""
import subprocess, sys, time

STAGES = ["v5_stage0_rebuild_v4", "v5_stage0b_km_conditional", "v5_stage1_uoi", "v5_stage2_regressions", "v5_stage3_tables",
          "v5_stage4_robustness", "v5_stage5_report"]
start = [s for s in STAGES if len(sys.argv) > 1 and s.endswith(sys.argv[1])]
todo = STAGES[STAGES.index(start[0]):] if start else STAGES
for s in todo:
    t0 = time.time(); print(f"\n######## {s}", flush=True)
    r = subprocess.run([sys.executable, "-u", f"src/{s}.py"])
    print(f"######## {s} exit={r.returncode} ({time.time()-t0:.0f}s)", flush=True)
    if r.returncode != 0:
        sys.exit(r.returncode)
