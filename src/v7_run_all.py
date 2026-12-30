"""Run the v7 build end to end: python src/v7_run_all.py"""
import subprocess, sys
for s in ["v7_stage1_diagnose.py", "v7_stage2_designs.py", "v7_stage2b_hazard.py", ["v7_stage2c_cox.py", "0.1"],
          "v7_stage3_tables.py", "v7_stage4_report.py"]:
    args = s if isinstance(s, list) else [s]
    print("running", args, flush=True)
    subprocess.run([sys.executable, f"src/{args[0]}"] + args[1:], check=True)
