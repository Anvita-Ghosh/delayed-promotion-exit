"""Run the v8 build end to end (leak-free UOI + regression suite): python src/v11_run_all.py  (~8 minutes); then: cd report_v11 && tectonic -X compile report.tex"""
import subprocess, sys
for s in ["v11_stage1_diagnose.py", "v11_stage2_index.py", "v11_stage3_regressions.py", "v11_stage4_report.py", "v11_stage5_report_inputs.py", "v11_stage6_latex.py", "v11_stage7_export.py", "v11_stage8_slide_numbers.py"]:
    print("running", s, flush=True)
    subprocess.run([sys.executable, f"src/{s}"], check=True)
