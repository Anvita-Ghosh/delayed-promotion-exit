"""Shared paths / helpers for the v5 build. Seed 42 everywhere."""
import os, sys, random
import numpy as np, pandas as pd, duckdb

SEED = 42
random.seed(SEED); np.random.seed(SEED)

P = "data/processed"
RAW_REV = "data/raw/Dataset for PE - Employee reviews/All_rev_combined.csv"
RAW_BSE = "data/raw/Dataset for PE - Employee reviews/Company_List_with_BSE_Code.csv"
RAW_ID = "data/raw/data for PE - Firm Financials/Companies_Identity.xlsx"
RAW_USERS = "data/raw/data for PE Course - IT/06c_it_users.parquet"
OUT = "outputs/v5"; TAB = f"{OUT}/tables"; FIG = f"{OUT}/figures"; DAT = f"{OUT}/data"; LOG = f"{OUT}/logs"
for d in (TAB, FIG, DAT, LOG):
    os.makedirs(d, exist_ok=True)

CELLS = ["A", "B", "C", "D"]                       # code labels
CELL_LABEL = {"A": "a", "B": "b", "C": "c", "D": "d"}   # slide labels (a)-(d)
CELL_DESC = {"A": "firm x seniority x job family", "B": "firm x seniority",
             "C": "firm x job family", "D": "job family x seniority"}
QS, HS = [50, 75, 90], [12, 24]


def _valid_parquet(path):
    try:
        duckdb.sql(f"SELECT COUNT(*) FROM '{path}'").fetchone(); return True
    except Exception:
        return False


def resolve(v4_name, v5_name):
    """Prefer the delivered v4 file when it exists and is readable, else the stage-0 regenerated *_v5 copy."""
    a, b = f"{P}/{v4_name}", f"{P}/{v5_name}"
    if os.path.exists(a) and (not a.endswith(".parquet") or _valid_parquet(a)):
        return a
    if os.path.exists(b):
        return b
    return None


# User decision 2026-11-19: Delayed uses CONDITIONAL KM thresholds (stage 0b). The exact-v4 reproduction
# (spell_panel_v5.parquet) gives P75/P90 thresholds for <1% of spells and is kept only for comparison.
PANEL = f"{P}/spell_panel_v5cond.parquet" if os.path.exists(f"{P}/spell_panel_v5cond.parquet") else None
PANEL_EXACT_V4 = resolve("spell_panel_v4.parquet", "spell_panel_v5.parquet")
KM_BENCH = f"{P}/km_benchmarks_v5cond.csv"
BASE = resolve("spell_base_v4.parquet", "spell_base_v5.parquet")


class Tee:
    """Mirror stdout/stderr into outputs/v5/logs/<name>.log."""
    def __init__(self, name):
        self.f = open(f"{LOG}/{name}.log", "w"); self.o = sys.stdout
        sys.stdout = self; sys.stderr = self
    def write(self, s):
        self.o.write(s); self.f.write(s); self.f.flush()
    def flush(self):
        self.o.flush(); self.f.flush()


def z(s):
    s = pd.Series(s, dtype=float)
    return (s - s.mean()) / s.std(ddof=1)


def hdr(t):
    print("\n" + "=" * 100 + f"\n{t}\n" + "=" * 100, flush=True)


CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append({"check": name, "result": "PASS" if ok else "FAIL", "detail": detail})
    print(f"CHECK [{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    return ok


def save_checks(stage):
    f = f"{LOG}/checks_{stage}.csv"
    pd.DataFrame(CHECKS).to_csv(f, index=False)


def con(mem="6GB"):
    c = duckdb.connect(); c.sql(f"SET memory_limit='{mem}'; SET threads=8"); return c


def savefig(fig, name):
    path = f"{FIG}/{name}"
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight"); print("saved figure", path)
    return path


STYLE = {"font.size": 12, "axes.spines.top": False, "axes.spines.right": False}
BLUE, ORANGE, GREY, RED = "#2a78d6", "#e8833a", "#9a9a9a", "#c2410c"
