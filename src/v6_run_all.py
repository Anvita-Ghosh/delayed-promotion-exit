"""Run the v6 build in order; each stage writes its console output to outputs/v6/logs/."""
import subprocess, sys, time
STAGES = ["v6_stage1_unit", "v6_stage2_tables_abcd", "v6_stage3_complementarity", "v6_stage4_uoi_delay",
          "v6_stage5_uoi_jf", "v6_stage6_regressions_uoi_jf", "v6_stage7_report"]
start = [s for s in STAGES if len(sys.argv) > 1 and s.endswith(sys.argv[1])]
for s in (STAGES[STAGES.index(start[0]):] if start else STAGES):
    t0 = time.time(); print(f"######## {s}", flush=True)
    r = subprocess.run([sys.executable, "-u", f"src/{s}.py"], stdout=subprocess.DEVNULL)
    print(f"######## {s} exit={r.returncode} ({time.time()-t0:.0f}s)", flush=True)
    if r.returncode:
        sys.exit(r.returncode)
