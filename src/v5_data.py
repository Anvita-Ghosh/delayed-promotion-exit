"""v5 estimation data: estimation-window (start 2017-01..2024-05) mid-career spells from the spell panel, with
firm-level indices merged. Cohort c = spell-start year (see data_notes v5 for why)."""
import os, sys
sys.path.insert(0, "src")
import numpy as np, pandas as pd
from v5_common import P, PANEL, CELLS, QS, HS, con, z

EST = f"{P}/est_midcareer_v5.parquet"
FIRM_VARS = ["firm_key", "naics2", "psu_flag", "UOI_hat", "UOI2", "UOI4", "UOI3_noexit", "UOI_v3", "log_firm_size",
             "log_review_volume", "n_reviews"]


def build_extract(mid_col="mid_career", force=False):
    path = EST if mid_col == "mid_career" else EST.replace(".parquet", f"_{mid_col}.parquet")
    if os.path.exists(path) and not force:
        return path
    flags = []
    for d in CELLS:
        for q in QS:
            flags += [f"delayed_{d}_q{q}", f"tq_{d}_q{q}"]
            for H in HS:
                flags += [f"in_{d}_q{q}_h{H}", f"exit_{d}_q{q}_h{H}"]
    c = con()
    c.sql(f"""COPY (SELECT spell_id, user_id, firm_key AS firm_key_spell, naics2 AS naics2_spell, seniority, job_family,
                 startdate, enddate, spell_end, career_start, experience_at_spell, time_in_grade_months, firm_exit,
                 firm_exit_date, title_raw, mid_career, mid_career_8_12, mid_career_5_15,
                 delayed_v3, velocity_z_v3, exit_24m_v3, {', '.join(flags)}
              FROM '{PANEL}' WHERE estimation = 1 AND {mid_col} = 1) TO '{path}' (FORMAT PARQUET)""")
    return path


def load_base(mid_col="mid_career"):
    path = build_extract(mid_col)
    b = pd.read_parquet(path)
    b = b.rename(columns={"firm_key_spell": "firm_key"})
    fv = pd.read_csv(f"{P}/uoi_v5.csv")[FIRM_VARS].copy()
    fv["UOI_v3"] = z(fv.UOI_v3)            # v3 UOI re-standardised across the 127 firms (mid-sem column)
    fv["naics2"] = fv.naics2.astype(str)
    b = b.merge(fv, on="firm_key", how="left")
    g = pd.read_csv(f"{P}/uoi_group_v5.csv")[["firm_key", "job_family", "UOI2_g"]]
    b = b.merge(g, on=["firm_key", "job_family"], how="left")
    b["experience_sq"] = b.experience_at_spell ** 2
    b["cohort"] = pd.to_datetime(b.startdate).dt.year
    return b


REQUIRED = ["experience_at_spell", "seniority", "job_family", "log_firm_size", "log_review_volume", "naics2", "cohort",
            "UOI_hat", "UOI2", "UOI4", "firm_key"]


def make_sample(base, cell="A", q=75, H=24, uoi="UOI_hat", delayed_col=None, exit_col=None, at_risk=True):
    """Same-sample rule: at risk at threshold + non-missing every control used in ANY column."""
    d = base
    if at_risk:
        d = d[d[f"in_{cell}_q{q}_h{H}"] == 1]
    d = d.dropna(subset=REQUIRED).copy()
    d["delayed"] = d[delayed_col or f"delayed_{cell}_q{q}"].astype(float)
    d["exit"] = 100.0 * d[exit_col or f"exit_{cell}_q{q}_h{H}"].astype(float)
    d = d.dropna(subset=["delayed", "exit"])
    d["uoi"] = d[uoi].astype(float)
    d = d.dropna(subset=["uoi"])            # only bites for the group-level UOI_g column (documented subsample)
    d["delayed_x_uoi"] = d.delayed * d.uoi
    return d
