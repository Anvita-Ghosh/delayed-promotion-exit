"""v11 = v8 + TIME EFFECTS (the cohort effect alpha_cohort of the project specification): columns (2)-(6) add cohort
(spell-start year) fixed effects in both designs and calendar-year fixed effects in the hazard design. Everything else as v8.
Shared helpers for the v8 build: leak-free Up-or-Out Index (UOI). FINAL VERSION = ONE time-invariant rating per firm,
built from a fixed review pre-period (reviews before the cut-off chosen in stage 2); every regression spell has t on/after
the cut-off and every person-month lies after it. The vintage machinery below is used for validation only.
Original description: built only from review ratings and
review text dated strictly BEFORE the relevant cut-off, then the v7 regression suite re-run with it.

Why time-varying: the review data start on 2017-01-07, so a firm-level 2010-16 pre-period does not exist. Instead every
index value is indexed by a cut-off month c and uses only reviews with review month < c:
  * spell designs (D0c, D1): c = the month of the spell's threshold date t  -> reviews before t;
  * hazard design (D2): person-month m of spell i uses c = min(Jan 1 of year(m), month(t_i)) -> never after t and
    never after the outcome month.
Inputs (per review): promotions rating (1-5), job-security rating (1-5), dislikes-text keyword hit (v5 19-keyword list).
No exits, tenure or any outcome-window variable enter. Standardised across firms within each cut-off (vintage).

Reuses the v7 engine (v7_common: grouped person-month OLS, CRV1 firm clusters, WCR wild bootstrap; v5_reg.ols for the
spell designs). Everything is written to outputs_v11/ (v7 module paths are redirected so nothing in outputs/v7 is touched)."""
import os, sys, json, pickle, time
sys.path.insert(0, "src")
import numpy as np, pandas as pd
from scipy import stats
import v7_common as V7
from v7_common import (Design, Grouped, gols, gwild, gonesided, implied24, month_index, month_diff, load_full, make_d1,
                       spell_frame_d2, BAND_EDGES, BAND_LABEL, CELLS, CELL_LABEL, CELL_DESC, COLS, COL_LABEL, SEED, P,
                       REQUIRED, make_sample, write_book, lincom)

OUT = "outputs_v11"; TAB = f"{OUT}/tables"; FIG = f"{OUT}/figures"; DAT = f"{OUT}/data"; LOG = f"{OUT}/logs"
SHEETS = f"{DAT}/sheets"
for d in (TAB, FIG, DAT, LOG, SHEETS):
    os.makedirs(d, exist_ok=True)
# redirect every v7 module-level path so v7 helpers (write_book pickles, etc.) write into outputs_v11
V7.OUT, V7.TAB, V7.FIG, V7.DAT, V7.LOG, V7.SHEETS = OUT, TAB, FIG, DAT, LOG, SHEETS

REV = f"{P}/reviews_127_v5.parquet"            # 990k reviews at the 127 firms (v5 extract; keyword hit precomputed)
REV_RAW = "data/raw/Dataset for PE - Employee reviews/All_rev_combined.csv"
VINT = f"{DAT}/uoi8_vintages.parquet"           # firm x cut-off month table of all candidates
MIN_N = 20                                       # minimum pre-cut-off promotions ratings for an index value
FIRST_CUT, LAST_CUT = 2017 * 12 + 1, 2026 * 12 + 8   # cut-off month indices (2017-02 .. 2026-09)
PRE_RULE = dict(min_coverage=0.95, min_spearman_brown=0.90)   # fixed pre-period: earliest Jan 1 cut-off meeting both
CANDS = ["UOI8_A", "UOI8_B", "UOI8_C"]
CAND_DESC = {"UOI8_A": "(a) equal-weight mean of z(-promotions), z(-job security), z(keyword share), re-standardised",
             "UOI8_B": "(b) first principal component of the same three z-inputs (sign: higher = more up-or-out)",
             "UOI8_C": "(c) as (a) after empirical-Bayes shrinkage of each input toward its sector mean"}
REPS = 9999

# pre-specified construct-validity groups (fixed before any candidate was computed)
PSU = ["Bank of Baroda", "Bharat Electronics", "Bharat Petroleum", "Hindustan Petroleum", "Punjab National Bank",
       "State Bank of India", "Steel Authority Of India"]
STABLE_NAMED = ["Procter & Gamble", "Bosch", "Maruti Suzuki"]
STABLE = PSU + STABLE_NAMED
IT_ITES = ["Coforge", "Tech Mahindra", "Wipro", "HCL", "Infosys", "TCS", "Persistent", "Mastek", "Sonata", "Mphasis",
           "Hexaware", "Zensar", "Birlasoft", "Cyient", "Tata Technologies", "Tata Elxsi", "ITC Infotech ", "R Systems International",
           "Saksoft", "Sasken", "Mindteck", "Trigyn Technologies", "3i Infotech", "Allied Digital Services", "Kellton",
           "Datamatics Global Services", "Firstsource", "eClerx", "Xchanging", "Sify Technologies", "Aurionpro Solutions",
           "Nucleus Software Exports", "Ramco Systems", "Subex"]
PVT_BANKS = ["RBL Bank", "IndusInd Bank", "Yes Bank", "Axis Bank", "Bandhan Bank", "Kotak Mahindra Bank", "IDFC FIRST Bank",
             "HDFC Bank", "ICICI Bank", "AU Small Finance Bank"]
PSU_BANKS = ["Bank of Baroda", "Punjab National Bank", "State Bank of India"]


class Tee:
    def __init__(self, name):
        self.f = open(f"{LOG}/{name}.log", "w"); self.o = sys.stdout
        sys.stdout = self; sys.stderr = self
    def write(self, s):
        self.o.write(s); self.f.write(s); self.f.flush()
    def flush(self):
        self.o.flush(); self.f.flush()


CHECKS = []


def check(name, ok, detail=""):
    ok = bool(ok)
    CHECKS.append({"check": name, "result": "PASS" if ok else "FAIL", "detail": detail})
    print(f"CHECK [{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    return ok


def save_checks(stage):
    pd.DataFrame(CHECKS, columns=["check", "result", "detail"]).to_csv(f"{LOG}/checks_{stage}.csv", index=False)


def hdr(t):
    print("\n" + "=" * 100 + f"\n{t}\n" + "=" * 100, flush=True)


def savefig(fig, name):
    path = f"{FIG}/{name}"
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight"); print("saved figure", path)


def cut_label(c):
    return f"{c // 12}-{c % 12 + 1:02d}-01"


def z(x):
    x = pd.Series(x, dtype=float)
    return (x - x.mean()) / x.std(ddof=1)


# ================================================================================================ index construction
SIG = ["p", "s", "c"]      # promotions rating, job-security rating, keyword hit


def stats_from(agg):
    """agg: DataFrame indexed by firm with n_x, sum_x, ss_x for x in p, s, c -> firm means / within variances."""
    o = pd.DataFrame(index=agg.index)
    for x in SIG:
        n = agg[f"n_{x}"].astype(float)
        m = agg[f"sum_{x}"] / n.where(n > 0)
        var = (agg[f"ss_{x}"] - n * m ** 2) / (n - 1).where(n > 1)
        o[f"m_{x}"], o[f"n_{x}"], o[f"v_{x}"] = m, n, var.clip(lower=0)
    o["n_rev"] = agg["n_rev"]
    return o


def candidates(st, sector):
    """st: firm stats for ONE cut-off; sector: Series firm -> shrink sector. Returns A, B, C (standardised across the
    firms with >= MIN_N promotions ratings) plus inputs, PCA loadings and EB reliabilities."""
    st = st[st.n_p >= MIN_N].copy()
    out = pd.DataFrame(index=st.index)
    if len(st) < 10:
        return out, {}
    sign = {"p": -1, "s": -1, "c": 1}
    zin = pd.DataFrame({x: z(sign[x] * st[f"m_{x}"]) for x in SIG}, index=st.index)
    zin = zin.fillna(0.0)                                    # firm with ratings but no dislikes text -> keyword input at mean
    out["zp"], out["zs"], out["zc"] = zin.p, zin.s, zin.c
    out["UOI8_A"] = z(zin.mean(1))
    R = np.corrcoef(zin.values.T); w, V = np.linalg.eigh(R); v = V[:, -1]
    v = v if v.sum() > 0 else -v
    out["UOI8_B"] = z(pd.Series(zin.values @ v, index=st.index))
    info = {"pc1_load_p": v[0], "pc1_load_s": v[1], "pc1_load_c": v[2], "pc1_share": w[-1] / w.sum()}
    # empirical-Bayes shrinkage toward the sector mean (method-of-moments k per input, within this cut-off)
    sec = sector.reindex(st.index)
    cnt = sec.value_counts(); sec = sec.where(sec.map(cnt) >= 3, "pooled_small")
    zs = {}
    for x in SIG:
        m, n, v_ = st[f"m_{x}"], st[f"n_{x}"], st[f"v_{x}"]
        ok = n > 1
        s2w = ((v_ * (n - 1))[ok].sum() / (n - 1)[ok].sum())
        tau2 = max(m[ok].var() - (s2w / n[ok]).mean(), 1e-12)
        lam = (tau2 / (tau2 + s2w / n)).where(ok, 0.0)
        tgt = m.groupby(sec).transform("mean")
        shr = lam * m.fillna(tgt) + (1 - lam) * tgt
        zs[x] = z(sign[x] * shr).fillna(0.0)
        info[f"eb_rel_median_{x}"] = float(lam.median()); info[f"eb_rel_min_{x}"] = float(lam.min())
        out[f"lam_{x}"] = lam
    out["UOI8_C"] = z(pd.DataFrame(zs).mean(1))
    for x in SIG:
        out[f"m_{x}"], out[f"n_{x}"] = st[f"m_{x}"], st[f"n_{x}"]
    out["n_rev"] = st.n_rev
    return out, info


def load_reviews():
    import duckdb
    rv = duckdb.sql(f"""SELECT firm_key, review_date, NULLIF(rating_promotions, 0) p, NULLIF(rating_job_security, 0) s,
                        CAST(complaint_hit AS DOUBLE) c FROM '{REV}'""").df()
    rv["mi"] = month_index(rv.review_date)
    return rv


def monthly(rv):
    """firm x review-month sufficient statistics."""
    g = rv.assign(p2=rv.p ** 2, s2=rv.s ** 2, c2=rv.c ** 2).groupby(["firm_key", "mi"])
    a = pd.DataFrame({"n_rev": g.size(), "n_p": g.p.count(), "sum_p": g.p.sum(), "ss_p": g.p2.sum(),
                      "n_s": g.s.count(), "sum_s": g.s.sum(), "ss_s": g.s2.sum(),
                      "n_c": g.c.count(), "sum_c": g.c.sum(), "ss_c": g.c2.sum()})
    return a.reset_index()


def cumulative_before(mon, cut):
    """Sufficient statistics of reviews with review month < cut."""
    return mon[mon.mi < cut].drop(columns="mi").groupby("firm_key").sum()


# ================================================================================================ hazard segments (v8)
def segments8(s, lo_cal=2018 * 12, hi_cal=2024 * 12 + 11):
    """Person-month segments split by (months-in-grade band, Delayed, calendar year). Each row carries the index cut-off
    c = min(Jan 1 of the row's calendar year, month of t). Delayed_m = 1{m > tq}; calendar month of m = s0 + m - 1."""
    T = s["T"].to_numpy(); s0 = s["s0"].to_numpy(); tq = s["tq"].to_numpy(); ev = s["event"].to_numpy()
    idx = np.arange(len(s)); out = []
    for y in range(lo_cal // 12, hi_cal // 12 + 1):
        ylo, yhi = max(lo_cal, y * 12), min(hi_cal, y * 12 + 11)
        mlo = np.maximum(1, ylo - s0 + 1); mhi = np.minimum(T, yhi - s0 + 1)
        cut = np.minimum(y * 12, s0 + tq)
        for k, (blo, bhi) in enumerate(BAND_EDGES):
            for dd in (0, 1):
                lo = np.maximum.reduce([np.full_like(T, blo), mlo, (tq + 1) if dd else np.ones_like(T)])
                hi = np.minimum.reduce([np.full_like(T, bhi), mhi, np.full_like(T, 10_000) if dd else tq])
                n = hi - lo + 1; ok = n > 0
                e = (ev == 1) & (T >= lo) & (T <= hi) & ok
                out.append(pd.DataFrame({"i": idx[ok], "band": k, "d": dd, "n": n[ok], "ev": e[ok].astype(np.int64),
                                         "year": y, "cut": cut[ok]}))
    return pd.concat(out, ignore_index=True)


class Design8(Design):
    """v7 Design with row-level (cut-off-specific) index values: uoi = chosen index, uoia = alternative (column 6),
    log_review_volume = log # reviews before the cut-off. Other controls are spell-level as in v7."""
    def __init__(self, s):
        super().__init__(s)
        self.cols = (["const", "delayed", "delayed_x_uoi", "uoi", "delayed_x_uoia", "uoia",
                      "experience_at_spell", "experience_sq", "log_firm_size", "log_review_volume"]
                     + [f"seniority={v}" for v in self.sen[1:]] + [f"job_family={v}" for v in self.fam[1:]]
                     + [f"naics2={v}" for v in self.nai[1:]] + [f"band={b}" for b in BAND_LABEL[1:]])
        self.coh = sorted(s.cohort.dropna().unique()); self.yrs = list(range(2019, 2025))
        self.cols += [f"cohort={c}" for c in self.coh[1:]] + [f"year={y}" for y in self.yrs[1:]]
        self.pos = {c: i for i, c in enumerate(self.cols)}

    def W(self, s, r, extra=None):
        sp = s.iloc[r["i"].to_numpy()]
        n = len(r); W = np.zeros((n, len(self.cols)))
        d = r["d"].to_numpy(float)
        W[:, 0] = 1; W[:, 1] = d
        for nm, src in (("uoi", "u"), ("uoia", "ua")):
            v = r[src].to_numpy(float)
            W[:, self.pos[nm]] = v; W[:, self.pos[f"delayed_x_{nm}"]] = d * v
        for c in ["experience_at_spell", "experience_sq", "log_firm_size"]:
            W[:, self.pos[c]] = sp[c].to_numpy(float)
        W[:, self.pos["log_review_volume"]] = r["lrv"].to_numpy(float)
        for pref, vals, col in (("seniority", self.sen, "seniority"), ("job_family", self.fam, "job_family"),
                                ("naics2", self.nai, "naics2")):
            v = sp[col].astype(str).to_numpy() if col != "seniority" else sp[col].to_numpy()
            for x in vals[1:]:
                W[:, self.pos[f"{pref}={x}"]] = (v == x)
        b = r["band"].to_numpy()
        for k in range(1, len(BAND_LABEL)):
            W[:, self.pos[f"band={BAND_LABEL[k]}"]] = (b == k)
        cv = sp["cohort"].to_numpy()
        for c in self.coh[1:]:
            W[:, self.pos[f"cohort={c}"]] = (cv == c)
        yv = r["year"].to_numpy()
        for y in self.yrs[1:]:
            W[:, self.pos[f"year={y}"]] = (yv == y)
        return W


TIME_TERMS = ("C(cohort)",)            # spell design, columns (2)-(6)
def time_names(des):                   # hazard design, columns (2)-(6)
    return [c for c in des.cols if c.startswith(("cohort=", "year="))]


def lookup(vint, firms, cuts, col):
    """Index value of firm at cut-off month (NaN if the firm has < MIN_N pre-cut-off ratings)."""
    key = pd.MultiIndex.from_arrays([np.asarray(firms), np.asarray(cuts, dtype=np.int64)])
    return vint[col].reindex(key).to_numpy()
