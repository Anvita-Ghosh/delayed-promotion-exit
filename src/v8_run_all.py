"""Run the v8 build end to end (leak-free UOI + regression suite): python src/v8_run_all.py  (~8 minutes); then: cd report_v8 && tectonic -X compile report.tex"""
import subprocess, sys
for s in ["v8_stage1_diagnose.py", "v8_stage2_index.py", "v8_stage3_regressions.py", "v8_stage4_report.py", "v8_stage5_report_inputs.py", "v8_stage6_latex.py", "v8_stage7_export.py", "v8_stage8_slide_numbers.py"]:
    print("running", s, flush=True)
    subprocess.run([sys.executable, f"src/{s}"], check=True)
