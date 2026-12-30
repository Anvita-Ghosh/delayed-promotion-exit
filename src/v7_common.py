"""Shared helpers for the v7 build (diagnose and fix b1 ~ -34 pp).

Reuses the v5/v6 estimation code unchanged: v5_reg.ols (dense OLS, CRV1 firm clusters, Stata small-sample factor,
t(G-1)), v5_reg.wild_bootstrap (WCR, Rademacher, null imposed), v5_data.load_base / make_sample (D0 sample), v6_common
helpers (terms, lincom, crv1, open_flag, merge_log). New here:
  * full-window mid-career extract (spell start 2010-01 .. 2024-05) for D1/D2 (data/processed/v7_mid_full.parquet);
  * a grouped person-month engine for D2 (exact: a spell's months collapse into (months-in-grade band x Delayed)
    segments with a month count n and an event count; OLS / CRV1 / WCR wild bootstrap are computed from per-firm
    cross-products, so ~30M person-months never have to be held in memory; validated against v5_reg.ols);
  * Excel writer (openpyxl) with the formatting rules of the v7 prompt.
Labels: b1 = Delayed, b2 = Delayed x UOI-hat, b3 = UOI main effect. Cells A/B/C/D = (a) firm x level x family,
(b) firm x level, (c) firm x family, (d) family x level."""
import os, sys, json, pickle, re, time
sys.path.insert(0, "src")
import numpy as np, pandas as pd
from scipy import stats, linalg
from v5_common import P, PANEL, BASE, RAW_USERS, CELLS, CELL_LABEL, SEED, STYLE, BLUE, ORANGE, GREY, RED, con, hdr
from v5_reg import ols, wild_bootstrap, p_one_sided_pos, CONTROL_GROUPS, FORBIDDEN
from v5_data import load_base, make_sample, REQUIRED, FIRM_VARS
from v6_common import terms, lincom, crv1, open_flag, merge_log, coef, CELL_DESC, COLS, COL_LABEL, AS_OF

np.random.seed(SEED)
OUT = "outputs/v7"; TAB = f"{OUT}/tables"; FIG = f"{OUT}/figures"; DAT = f"{OUT}/data"; LOG = f"{OUT}/logs"
SHEETS = f"{DAT}/sheets"
for d in (TAB, FIG, DAT, LOG, SHEETS):
    os.makedirs(d, exist_ok=True)
EXPECTED_CLUSTERS_D0 = {"A": 115, "B": 108, "C": 105, "D": 122}
FULL = f"{P}/v7_mid_full.parquet"
MAIN_LO, MAIN_HI = pd.Timestamp("2017-01-01"), pd.Timestamp("2024-12-31")   # v7 main window (no overlap with 2010-16)
QS7 = [50, 75, 90]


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


def savefig(fig, name):
    path = f"{FIG}/{name}"
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight"); print("saved figure", path)


def month_index(s):
    s = pd.to_datetime(s)
    return s.dt.year * 12 + s.dt.month - 1


def month_diff(a, b):
    """Calendar-month difference b - a (DuckDB DATE_DIFF('month') semantics: month boundaries crossed)."""
    return month_index(b) - month_index(a)


# ================================================================================================ extract
STAY_FIX = f"{P}/v7_stay_exit_corrected.parquet"


def build_stay_fix(force=False):
    """Corrected stay exit (v7). v4 (src/v4_stage1a_base.py) built stay_end = ARG_MAX(enddate, ord_in_user) and
    stay_next_startdate = ARG_MAX(next_startdate_global, ord_in_user). DuckDB ARG_MAX skips NULL arguments, so when the
    stay's LAST spell is still open, stay_end returns an EARLIER spell's end date (an internal-move date) and
    stay_next_startdate returns the start of the next spell INSIDE the same stay -> stay_has_next = True and
    firm_exit = 1 for every multi-spell stay. Corrected rule: the stay ends iff its last spell (max ord_in_user) has an
    end date or is followed by a job elsewhere; exit date = latest end date in the stay if the last spell is closed,
    else the start of the next job elsewhere."""
    if os.path.exists(STAY_FIX) and not force:
        return STAY_FIX
    c = con("8GB")
    c.sql(f"""COPY (
      WITH s AS (SELECT user_id, stay_no, MAX(ord_in_user) last_ord, MAX(enddate) max_end, COUNT(*) n_sp,
                    ANY_VALUE(stay_end) stay_end_v4, ANY_VALUE(stay_next_startdate) stay_next_v4, ANY_VALUE(stay_has_next) has_next_v4
                 FROM '{BASE}' WHERE firm_key IS NOT NULL GROUP BY 1, 2),
           l AS (SELECT b.user_id, b.stay_no, b.enddate last_end, b.next_startdate_global last_next
                 FROM '{BASE}' b JOIN s ON b.user_id = s.user_id AND b.stay_no = s.stay_no AND b.ord_in_user = s.last_ord)
      SELECT s.user_id, s.stay_no, s.n_sp AS stay_n_spells_c, l.last_end IS NULL AS stay_last_open,
             CAST(l.last_end IS NOT NULL OR l.last_next IS NOT NULL AS INTEGER) AS firm_exit_c,
             CASE WHEN l.last_end IS NOT NULL THEN s.max_end ELSE l.last_next END AS firm_exit_date_c,
             CAST(s.stay_end_v4 IS NOT NULL OR s.has_next_v4 AS INTEGER) AS firm_exit_v4,
             COALESCE(s.stay_end_v4, s.stay_next_v4) AS firm_exit_date_v4
      FROM s JOIN l USING (user_id, stay_no)) TO '{STAY_FIX}' (FORMAT PARQUET)""")
    n_s, n_l = c.sql(f"SELECT COUNT(*), COUNT(DISTINCT (user_id, stay_no)) FROM '{STAY_FIX}'").fetchone()
    assert n_s == n_l, "duplicate stays in corrected stay table"
    print(f"saved {STAY_FIX}: {n_s:,} stays")
    return STAY_FIX


def build_full(force=False):
    """Mid-career spells starting 2010-01-01 .. 2024-05-01 from the v5cond panel (unchanged thresholds / at-risk flags),
    plus stay fields from spell_base, the corrected stay exit (v7), the threshold date t for every cell and quantile,
    and v7 at-risk / exit flags built from the corrected exit date with the same rule as v4 (at the firm at t,
    t + 24 <= 2026-05-01; exit = stay ends in (t, t + 24])."""
    if os.path.exists(FULL) and not force:
        return FULL
    build_stay_fix()
    flags, tdates, v7f = [], [], []
    for d in CELLS:
        for q in QS7:
            flags += [f"p.delayed_{d}_q{q}", f"p.tq_{d}_q{q}", f"p.in_{d}_q{q}_h24", f"p.exit_{d}_q{q}_h24"]
            td = f"(p.startdate + TO_MONTHS(CAST(p.tq_{d}_q{q} AS INTEGER)))"
            tdates.append(f"CASE WHEN p.tq_{d}_q{q} IS NULL THEN NULL ELSE {td} END AS t_{d}_q{q}")
            ins = f"(p.tq_{d}_q{q} IS NOT NULL AND (x.firm_exit_date_c IS NULL OR x.firm_exit_date_c > {td}) AND {td} + TO_MONTHS(24) <= DATE '2026-05-01')"
            v7f += [f"CAST({ins} AS TINYINT) in7_{d}_q{q}",
                    f"CAST(CASE WHEN NOT {ins} THEN NULL WHEN x.firm_exit_c = 1 AND x.firm_exit_date_c <= {td} + TO_MONTHS(24) THEN 1 ELSE 0 END AS TINYINT) exit7_{d}_q{q}"]
    c = con("8GB")
    c.sql(f"""COPY (SELECT p.spell_id, p.user_id, p.firm_key AS firm_key_spell, p.naics2 AS naics2_spell, p.seniority,
                 p.job_family, p.spell_category, p.startdate, p.enddate, p.spell_end, p.career_start, p.experience_at_spell,
                 p.time_in_grade_months, p.firm_exit, p.firm_exit_date, p.title_raw, p.mid_career, p.calibration, p.estimation,
                 b.ord_in_user, b.stay_no, b.stay_last_ord, b.stay_start, b.stay_n_spells, b.stay_has_next,
                 b.next_startdate_firm, b.next_startdate_global, b.next_firm_key_global, b.stay_next_startdate,
                 x.stay_last_open, x.firm_exit_c, x.firm_exit_date_c,
                 {', '.join(flags)}, {', '.join(tdates)}, {', '.join(v7f)}
              FROM '{PANEL}' p LEFT JOIN '{BASE}' b USING (spell_id)
              LEFT JOIN '{STAY_FIX}' x ON b.user_id = x.user_id AND b.stay_no = x.stay_no
              WHERE p.mid_career = 1 AND p.startdate BETWEEN DATE '2010-01-01' AND DATE '2024-05-01') TO '{FULL}' (FORMAT PARQUET)""")
    n_p = c.sql(f"SELECT COUNT(*) FROM '{PANEL}' WHERE mid_career = 1 AND startdate BETWEEN DATE '2010-01-01' AND DATE '2024-05-01'").fetchone()[0]
    n_f, n_b, n_x = c.sql(f"SELECT COUNT(*), COUNT(ord_in_user), COUNT(firm_exit_c) FROM '{FULL}'").fetchone()
    print(f"[merge] panel mid-career 2010-01..2024-05: {n_p:,} rows; + spell_base + corrected stay exit -> {n_f:,} rows "
          f"({n_b:,} with spell_base stay fields, {n_x:,} with corrected exit)")
    assert n_p == n_f, "join duplicated rows"
    return FULL


def load_full():
    """Full-window analogue of v5_data.load_base (same firm variables, same derived columns)."""
    b = pd.read_parquet(build_full()).rename(columns={"firm_key_spell": "firm_key"})
    fv = pd.read_csv(f"{P}/uoi_v5.csv")[FIRM_VARS].copy()
    fv["UOI_v3"] = (fv.UOI_v3 - fv.UOI_v3.mean()) / fv.UOI_v3.std(ddof=1)
    fv["naics2"] = fv.naics2.astype(str)
    n0 = len(b)
    b = merge_log(b, fv, "left", "firm_key", "full extract <- firm variables (uoi_v5.csv)")
    assert len(b) == n0
    b["experience_sq"] = b.experience_at_spell ** 2
    b["cohort"] = pd.to_datetime(b.startdate).dt.year
    for c in ["startdate", "enddate", "spell_end", "firm_exit_date", "firm_exit_date_c", "next_startdate_firm", "next_startdate_global",
              "stay_next_startdate"] + [c for c in b.columns if c.startswith("t_")]:
        b[c] = pd.to_datetime(b[c])
    b["open_v6"] = open_flag(b)                                  # v6 definition (enddate missing, spell_end = cut-off)
    b["open_current"] = b.enddate.isna() & b.next_startdate_global.isna()   # no end date and no later job anywhere
    b["last_in_stay"] = b.ord_in_user == b.stay_last_ord
    return b


# ================================================================================================ D1 sample
def make_d1(full, cell="A", q=75, window="main", drop_open=True, uoi="UOI_hat"):
    """D1 landmark design. At risk at t (person at the firm at t by the CORRECTED stay exit, t + 24 <= 2026-05-01),
    Delayed = still in the same grade at t, exit window starts at t; open spells dropped; main window t in 2017-2024."""
    d = full[full[f"in7_{cell}_q{q}"] == 1]
    if window == "main":
        t = d[f"t_{cell}_q{q}"]
        d = d[(t >= MAIN_LO) & (t <= MAIN_HI)]
    d = make_sample(d, cell, q, 24, uoi, exit_col=f"exit7_{cell}_q{q}", at_risk=False)
    if drop_open:
        d = d[~d.open_v6]
    d = d.copy()
    d["t"] = d[f"t_{cell}_q{q}"]
    msm = month_diff(d.spell_end, d.t).clip(lower=0)
    d["months_since_move"] = np.where(d.delayed == 0, msm, 0.0)
    return d


# ================================================================================================ person-month engine
BAND_EDGES = [(1, 6), (7, 12), (13, 24), (25, 36), (37, 48), (49, 60), (61, 72), (73, 96), (97, 120), (121, 10_000)]
BAND_LABEL = [f"m{lo}-{hi}" if hi < 10_000 else f"m{lo}+" for lo, hi in BAND_EDGES]


def spell_frame_d2(full, cell="A", q=75, uoi="UOI_hat"):
    """Spell-level inputs for the discrete-time hazard. Event = the person's stay at the firm ends with this spell
    (last spell of the stay and corrected firm_exit_c = 1), dated firm_exit_date_c. Otherwise the spell is censored at its end:
    an internal move (next spell at the same firm) or the data cut-off (2026-05-01). T = months in grade at the end."""
    s = full.dropna(subset=REQUIRED + [f"tq_{cell}_q{q}"]).copy()
    s["event"] = (s.last_in_stay & (s.firm_exit_c == 1)).astype(int)        # corrected stay exit (v7)
    end = np.where(s.event == 1, s.firm_exit_date_c, s.spell_end)
    s["end"] = pd.to_datetime(end)
    s["T"] = month_diff(s.startdate, s.end)
    bad = (s["T"] < 0) | s["end"].isna()
    s = s[~bad].copy()
    s["T"] = s["T"].clip(lower=1)                     # exit / move inside the first calendar month -> month 1
    s["s0"] = month_index(s.startdate)
    s["tq"] = s[f"tq_{cell}_q{q}"].astype(int)
    s["uoi"] = s[uoi].astype(float)
    s.attrs["dropped_bad_dates"] = int(bad.sum())
    return s


def segments(s, window="main"):
    """Collapse each spell's person-months into (band, Delayed) segments. Window: 'main' = calendar months 2017-01..2024-12,
    'full' = 2010-01..2026-04. Months in grade m = 1..T; calendar month of m = s0 + m - 1; Delayed_m = 1{m > tq}.
    Returns row arrays: spell row index, band k, delayed d, n months, events."""
    if isinstance(window, tuple):
        lo_cal, hi_cal = window
    else:
        lo_cal, hi_cal = (2017 * 12 + 0, 2024 * 12 + 11) if window == "main" else (2010 * 12 + 0, 2026 * 12 + 3)
    T = s["T"].to_numpy(); s0 = s["s0"].to_numpy(); tq = s["tq"].to_numpy(); ev = s["event"].to_numpy()
    mlo = np.maximum(1, lo_cal - s0 + 1); mhi = np.minimum(T, hi_cal - s0 + 1)
    out = []
    idx = np.arange(len(s))
    for k, (blo, bhi) in enumerate(BAND_EDGES):
        for dd in (0, 1):
            lo = np.maximum.reduce([np.full_like(T, blo), mlo, (tq + 1) if dd else np.ones_like(T)])
            hi = np.minimum.reduce([np.full_like(T, bhi), mhi, np.full_like(T, 10_000) if dd else tq])
            n = hi - lo + 1
            ok = n > 0
            e = (ev == 1) & (T >= lo) & (T <= hi) & ok
            out.append(pd.DataFrame({"i": idx[ok], "band": k, "d": dd, "n": n[ok], "ev": e[ok].astype(np.int64)}))
    r = pd.concat(out, ignore_index=True)
    return r


class Design:
    """Non-firm design columns for grouped rows (firm FE handled analytically per cluster)."""
    def __init__(self, s):
        self.sen = sorted(s.seniority.dropna().unique()); self.fam = sorted(s.job_family.dropna().astype(str).unique())
        self.nai = sorted(s.naics2.dropna().astype(str).unique())
        self.cols = (["const", "delayed", "delayed_x_uoi", "uoi", "delayed_x_uoi2", "uoi2", "delayed_x_uoi4", "uoi4",
                      "experience_at_spell", "experience_sq", "log_firm_size", "log_review_volume"]
                     + [f"seniority={v}" for v in self.sen[1:]] + [f"job_family={v}" for v in self.fam[1:]]
                     + [f"naics2={v}" for v in self.nai[1:]] + [f"band={b}" for b in BAND_LABEL[1:]])
        self.pos = {c: i for i, c in enumerate(self.cols)}

    def W(self, s, r, extra=None):
        """Rows r (DataFrame with i, band, d) of spell frame s -> dense (len(r) x K0) matrix."""
        sp = s.iloc[r["i"].to_numpy()]
        n = len(r); W = np.zeros((n, len(self.cols)))
        d = r["d"].to_numpy(float)
        W[:, 0] = 1; W[:, 1] = d
        for nm, src in (("uoi", "uoi"), ("uoi2", "UOI2"), ("uoi4", "UOI4")):
            v = sp[src].to_numpy(float)
            W[:, self.pos[nm]] = v; W[:, self.pos[f"delayed_x_{nm}"]] = d * v
        for c in ["experience_at_spell", "experience_sq", "log_firm_size", "log_review_volume"]:
            W[:, self.pos[c]] = sp[c].to_numpy(float)
        for pref, vals, col in (("seniority", self.sen, "seniority"), ("job_family", self.fam, "job_family"),
                                ("naics2", self.nai, "naics2")):
            v = sp[col].astype(str).to_numpy() if col != "seniority" else sp[col].to_numpy()
            for x in vals[1:]:
                W[:, self.pos[f"{pref}={x}"]] = (v == x)
        b = r["band"].to_numpy()
        for k in range(1, len(BAND_LABEL)):
            W[:, self.pos[f"band={BAND_LABEL[k]}"]] = (b == k)
        return W


class Grouped:
    """Per-cluster sufficient statistics for weighted (grouped) least squares: R_g = sum n w w', q_g = sum ysum w,
    yy_g = sum y2sum, plus per-cluster totals. Built in chunks over clusters."""
    def __init__(self, s, r, des, cluster="firm_key", scale=100.0):
        self.des = des; self.K0 = len(des.cols)
        g = s[cluster].to_numpy()[r["i"].to_numpy()]
        gi, self.levels = pd.factorize(g)          # first-appearance order, as v5_reg.ols (same bootstrap draws)
        self.levels = np.asarray(self.levels); self.G = len(self.levels)
        self.R = np.zeros((self.G, self.K0, self.K0)); self.q = np.zeros((self.G, self.K0))
        self.yy = np.zeros(self.G); self.ys = np.zeros(self.G); self.nn = np.zeros(self.G)
        self.wD1 = np.zeros((self.G, self.K0)); self.nD1 = np.zeros(self.G)       # sums over Delayed = 1 rows
        n = r["n"].to_numpy(float); ev = r["ev"].to_numpy(float)
        ysum = scale * ev; y2 = scale ** 2 * ev
        order = np.argsort(gi, kind="stable"); bounds = np.r_[0, np.flatnonzero(np.diff(gi[order])) + 1, len(gi)]
        CH = 1_500_000
        for a, bnd in zip(bounds[:-1], bounds[1:]):
            rows = order[a:bnd]; k = gi[rows[0]]
            for c0 in range(0, len(rows), CH):
                rr = rows[c0:c0 + CH]
                W = des.W(s, r.iloc[rr])
                self.R[k] += W.T @ (W * n[rr, None]); self.q[k] += W.T @ ysum[rr]
                self.yy[k] += y2[rr].sum(); self.ys[k] += ysum[rr].sum(); self.nn[k] += n[rr].sum()
                m1 = r["d"].to_numpy()[rr] == 1
                self.wD1[k] += (W[m1] * n[rr][m1, None]).sum(0); self.nD1[k] += n[rr][m1].sum()
        self.N = self.nn.sum(); self.events = self.ys.sum() / scale

    def blocks(self, names, firm_fe):
        """Per-cluster X_g'X_g (G x K x K), X_g'y_g (G x K) for the selected columns (+ firm dummies, first dropped)."""
        idx = [self.des.pos[c] for c in names]
        k = len(idx); Kf = (self.G - 1) if firm_fe else 0; K = k + Kf
        XX = np.zeros((self.G, K, K)); Xy = np.zeros((self.G, K))
        XX[:, :k, :k] = self.R[:, idx][:, :, idx]; Xy[:, :k] = self.q[:, idx]
        if firm_fe:
            for g in range(1, self.G):
                j = k + g - 1
                XX[g, j, :k] = self.R[g, 0, idx]; XX[g, :k, j] = self.R[g, 0, idx]; XX[g, j, j] = self.nn[g]
                Xy[g, j] = self.ys[g]
        labels = list(names) + [f"firm={self.levels[g]}" for g in range(1, self.G)] if firm_fe else list(names)
        return XX, Xy, labels


class GFit:
    pass


def gols(gr, names, firm_fe=False, tol=1e-10):
    """Weighted OLS from grouped stats; CRV1 by cluster with the v5 small-sample factor; drops exact collinearity."""
    XX, Xy, labels = gr.blocks(names, firm_fe)
    XtX = XX.sum(0); Xty = Xy.sum(0)
    dg = np.sqrt(np.clip(np.diag(XtX), 0, None)); live = dg > 0
    sc = np.where(live, 1 / np.where(live, dg, 1), 0)
    A = XtX * sc[:, None] * sc[None, :]
    _, rr, piv = linalg.qr(A, pivoting=True)
    dd = np.abs(np.diag(rr)); keep = np.sort(piv[dd > tol * dd.max()])
    keep = np.array([j for j in keep if live[j]])
    dropped = [labels[j] for j in range(len(labels)) if j not in set(keep)]
    XX = XX[:, keep][:, :, keep]; Xy = Xy[:, keep]; labels = [labels[j] for j in keep]
    XtX = XX.sum(0); Xty = Xy.sum(0); XtXi = np.linalg.inv(XtX)
    b = XtXi @ Xty
    S = Xy - np.einsum("gij,j->gi", XX, b)
    n, K, G = gr.N, len(labels), gr.G
    ssc = G / (G - 1) * (n - 1) / (n - K)
    V = ssc * XtXi @ (S.T @ S) @ XtXi
    f = GFit(); f.b = pd.Series(b, labels); f.V = pd.DataFrame(V, labels, labels); f.se = pd.Series(np.sqrt(np.diag(V)), labels)
    f.t = f.b / f.se; f.df = G - 1; f.p = pd.Series(2 * stats.t.sf(np.abs(f.t), f.df), labels)
    f.n, f.K, f.G, f.names, f.dropped = n, K, G, labels, dropped
    yy = gr.yy.sum(); ys = gr.ys.sum()
    ssr = yy - 2 * b @ Xty + b @ XtX @ b; sst = yy - ys ** 2 / n
    f.r2 = 1 - ssr / sst; f.ymean = ys / n
    f._XX, f._Xy, f._XtXi, f._ssc, f._yyg = XX, Xy, XtXi, ssc, gr.yy
    # mean fitted value over Delayed = 1 rows (for the implied 24-month translation)
    lab_nf = [l for l in labels if not l.startswith("firm=")]
    xb1 = sum(gr.wD1[:, gr.des.pos[l]].sum() * f.b[l] for l in lab_nf)
    for l in labels:
        if l.startswith("firm="):
            g = int(np.where(gr.levels == l[5:])[0][0]); xb1 += gr.nD1[g] * f.b[l]
    f.mean_fit_D1 = xb1 / gr.nD1.sum() if gr.nD1.sum() > 0 else np.nan
    f.delayed_share = gr.nD1.sum() / gr.N
    f.names_kept = labels
    return f


def gwild(f, term, reps=9999, seed=SEED, side="two"):
    """WCR wild-cluster bootstrap (Rademacher, H0: beta_term = 0 imposed) from per-cluster cross-products.
    Algebraically identical to v5_reg.wild_bootstrap (validated on the D0 sample)."""
    XX, Xy = f._XX, f._Xy
    j = f.names.index(term); Zi = [k for k in range(len(f.names)) if k != j]
    XtX = XX.sum(0); Xty = Xy.sum(0)
    ZZ = XtX[np.ix_(Zi, Zi)]; ZZi = np.linalg.inv(ZZ)
    gam = ZZi @ Xty[Zi]; pi = ZZi @ XtX[Zi, j]
    xy_g = Xy[:, j]; xZ_g = XX[:, j, :][:, Zi]; Zy_g = Xy[:, Zi]; ZZ_g = XX[:, Zi][:, :, Zi]
    a = xy_g - xZ_g @ gam - Zy_g @ pi + np.einsum("i,gij,j->g", pi, ZZ_g, gam)
    B = XX[:, :, j] - XX[:, :, Zi] @ pi
    C = Xy - XX[:, :, Zi] @ gam
    Pm = C @ f._XtXi @ B.T
    G = XX.shape[0]
    rng = np.random.default_rng(seed)
    W = rng.choice(np.array([-1.0, 1.0]), size=(reps, G))
    num = W @ a
    Sc = W * a[None, :] - W @ Pm
    tstar = num / np.sqrt(f._ssc * (Sc ** 2).sum(1))
    t0 = f.t[term]
    return float(np.mean(np.abs(tstar) >= abs(t0))) if side == "two" else float(np.mean(tstar >= t0))


def gonesided(f, term):
    return float(stats.t.sf(f.t[term], f.df))


def implied24(h0, b1, b2=None, V=None):
    """Constant-hazard translation of monthly hazard effects (pp/month) into 24-month cumulative exit differences (pp).
    g(h) = 1 - (1 - h)^24. b1_24 = g(h0 + b1) - g(h0); b2_24 = [g(h0+b1+b2) - g(h0+b2... )] see notes: the change in the
    24-month delay effect when UOI rises by 1 SD, holding the baseline at h0. Delta-method SEs from V (b1, b2)."""
    g = lambda h: 100 * (1 - (1 - np.clip(h / 100, 0, 1)) ** 24)
    f1 = lambda x: g(h0 + x[0]) - g(h0)
    f2 = lambda x: (g(h0 + x[0] + x[1]) - g(h0)) - (g(h0 + x[0]) - g(h0))
    x = np.array([b1, 0.0 if b2 is None else b2])
    out = {"b1_24": f1(x), "b2_24": f2(x) if b2 is not None else np.nan}
    if V is not None:
        eps = 1e-5
        for nm, fn in (("b1_24", f1), ("b2_24", f2)):
            grad = np.array([(fn(x + eps * np.eye(2)[k]) - fn(x - eps * np.eye(2)[k])) / (2 * eps) for k in range(2)])
            out[f"se_{nm}"] = float(np.sqrt(grad @ V @ grad))
    return out


# ================================================================================================ grouped logit
def glogit(s, r, des, names, firm_fe=False, maxit=30, tol=1e-8):
    """Binomial logit on grouped person-month rows (n trials, ev events), firm FE as dummies (analytic per cluster),
    Newton-Raphson; cluster-robust sandwich by firm with G/(G-1); AME of Delayed (D 0 -> 1, D x UOI with it)."""
    g = s["firm_key"].to_numpy()[r["i"].to_numpy()]
    levels, gi = np.unique(g, return_inverse=True); G = len(levels)
    n = r["n"].to_numpy(float); ev = r["ev"].to_numpy(float)
    # drop firms without events under firm FE (separation)
    if firm_fe:
        evg = np.bincount(gi, weights=ev, minlength=G)
        okf = evg[gi] > 0
        r = r[okf]; n, ev, gi = n[okf], ev[okf], gi[okf]
        levels_k = levels[evg > 0]; remap = -np.ones(G, int); remap[evg > 0] = np.arange((evg > 0).sum())
        gi = remap[gi]; levels = levels_k; G = len(levels)
    idx = [des.pos[c] for c in names]; k = len(idx); Kf = G - 1 if firm_fe else 0; K = k + Kf
    W = des.W(s, r)[:, idx]
    pbar = ev.sum() / n.sum()
    beta = np.zeros(K); beta[0] = np.log(pbar / (1 - pbar))

    def xb_of(beta):
        xb = W @ beta[:k]
        if firm_fe:
            fe = np.r_[0.0, beta[k:]]; xb = xb + fe[gi]
        return xb

    def ll_of(beta):
        xb = xb_of(beta)
        return float(np.sum(ev * xb - n * np.logaddexp(0, xb)))

    ll_old = ll_of(beta)
    for it in range(maxit):
        xb = xb_of(beta); pr = 1 / (1 + np.exp(-xb)); w = n * pr * (1 - pr); u = ev - n * pr
        H = np.zeros((K, K)); sc = np.zeros(K)
        H[:k, :k] = W.T @ (W * w[:, None]); sc[:k] = W.T @ u
        if firm_fe:
            Wg = np.zeros((G, k)); np.add.at(Wg, gi, W * w[:, None])
            wg = np.bincount(gi, weights=w, minlength=G); ug = np.bincount(gi, weights=u, minlength=G)
            H[k:, :k] = Wg[1:]; H[:k, k:] = Wg[1:].T; H[k:, k:][np.diag_indices(G - 1)] = wg[1:]; sc[k:] = ug[1:]
        step = np.linalg.solve(H, sc)
        lam = 1.0
        while True:
            nb = beta + lam * step; ll_new = ll_of(nb)
            if ll_new >= ll_old - 1e-9 or lam < 1e-4:
                break
            lam /= 2
        beta = nb
        if abs(ll_new - ll_old) < tol * (1 + abs(ll_old)):
            ll_old = ll_new; break
        ll_old = ll_new
    xb = xb_of(beta); pr = 1 / (1 + np.exp(-xb)); w = n * pr * (1 - pr); u = ev - n * pr
    H = np.zeros((K, K)); H[:k, :k] = W.T @ (W * w[:, None])
    Sg = np.zeros((G, K)); np.add.at(Sg[:, :k], gi, W * u[:, None])
    if firm_fe:
        Wg = np.zeros((G, k)); np.add.at(Wg, gi, W * w[:, None])
        wg = np.bincount(gi, weights=w, minlength=G); ug = np.bincount(gi, weights=u, minlength=G)
        H[k:, :k] = Wg[1:]; H[:k, k:] = Wg[1:].T; H[k:, k:][np.diag_indices(G - 1)] = wg[1:]
        for gg in range(1, G):
            Sg[gg, k + gg - 1] = ug[gg]
    Hi = np.linalg.inv(H)
    V = G / (G - 1) * Hi @ (Sg.T @ Sg) @ Hi
    labels = list(names) + ([f"firm={levels[g]}" for g in range(1, G)] if firm_fe else [])
    f = GFit(); f.b = pd.Series(beta, labels); f.V = pd.DataFrame(V, labels, labels); f.se = pd.Series(np.sqrt(np.diag(V)), labels)
    f.t = f.b / f.se; f.df = G - 1; f.p = pd.Series(2 * stats.norm.sf(np.abs(f.t)), labels)
    f.n, f.G, f.names, f.iters = n.sum(), G, labels, it + 1
    ll0 = float(ev.sum() * np.log(pbar) + (n.sum() - ev.sum()) * np.log(1 - pbar))
    f.ll = ll_old; f.pseudo_r2 = 1 - ll_old / ll0; f.ymean = 100 * pbar
    # AME of Delayed: switch D 0 -> 1 (with D x UOI = UOI) for every person-month, weighted by n
    jD, jX = names.index("delayed"), names.index("delayed_x_uoi")
    uo = s["uoi"].to_numpy(float)[r["i"].to_numpy()]
    base = xb - beta[jD] * W[:, jD] - beta[jX] * W[:, jX]
    x1 = base + beta[jD] + beta[jX] * uo; p1 = 1 / (1 + np.exp(-x1)); p0 = 1 / (1 + np.exp(-base))
    ame = float(np.sum(n * (p1 - p0)) / n.sum())
    # gradient: d AME / d beta
    Wd1 = W.copy(); Wd1[:, jD] = 1; Wd1[:, jX] = uo
    Wd0 = W.copy(); Wd0[:, jD] = 0; Wd0[:, jX] = 0
    l1 = p1 * (1 - p1); l0 = p0 * (1 - p0)
    gr = np.zeros(K); gr[:k] = (Wd1.T @ (n * l1) - Wd0.T @ (n * l0)) / n.sum()
    if firm_fe:
        dg = np.bincount(gi, weights=n * (l1 - l0), minlength=G) / n.sum(); gr[k:] = dg[1:]
    f.ame_delayed = 100 * ame; f.se_ame_delayed = 100 * float(np.sqrt(gr @ V @ gr)); f.h0_ame = 100 * float(np.sum(n * p0) / n.sum())
    return f


# ================================================================================================ Excel
P_PAT = re.compile(r"(^p$|^p_|_p$|^p\(|p-value|pval|wild|spearman_p|pearson_p)", re.I)
N_PAT = re.compile(r"(^n$|^n_|_n$|^N\b|firms|spells|persons|people|count|clusters|^rows|person.months|^events|months_obs)", re.I)
S_PAT = re.compile(r"(share|r2|rho|pearson_r|corr|pseudo|lambda|^r$|rate_frac)", re.I)


def _fmt_col(col):
    c = str(col)
    if P_PAT.search(c): return "0.000"
    if N_PAT.search(c): return "#,##0"
    if S_PAT.search(c): return "0.000"
    return "0.0"


def _fmt_row(label):
    l = str(label).strip()
    if l == "" or l.startswith("(SE") or l.lower().startswith("se "): return '"("0.0")"'
    if l.startswith("p(") or l.lower().startswith("p ") or "p-value" in l.lower(): return "0.000"
    if re.match(r"^(N\b|Firms|Spells|Person-months|Clusters|Events|People)", l): return "#,##0"
    if re.match(r"^(R2|R-squared|Pseudo|Delayed share|Share)", l): return "0.000"
    return "0.0"


def write_book(path, sheets, readme):
    """sheets: list of (name, df, kind) with kind in {'table','reg'}; 'reg' tables are formatted by row label.
    Also pickles each sheet to outputs/v7/data/sheets/ so the combined workbook can be rebuilt."""
    from openpyxl import Workbook
    from openpyxl.styles import Font, Alignment
    from openpyxl.utils import get_column_letter
    book = os.path.splitext(os.path.basename(path))[0]
    wb = Workbook(); ws = wb.active; ws.title = "README"
    lines = readme.strip().split("\n") + ["", "Sheets:"] + [f"  {nm}: {(df.attrs.get('desc') or '')}" for nm, df, _ in sheets]
    for i, line in enumerate(lines, 1):
        ws.cell(row=i, column=1, value=line)
    ws["A1"].font = Font(bold=True); ws.column_dimensions["A"].width = 130
    reg = []
    for nm, df, kind in sheets:
        assert len(nm) <= 31, nm
        _write_sheet(wb, nm, df, kind, df.attrs.get("row_formats"))
        with open(f"{SHEETS}/{book}__{nm}.pkl", "wb") as fh:
            pickle.dump({"book": book, "name": nm, "kind": kind, "df": df, "desc": df.attrs.get("desc", ""),
                         "row_formats": df.attrs.get("row_formats")}, fh)
        reg.append(nm)
    wb.save(path); print(f"saved {path} ({len(sheets)} sheets + README)")


def _write_sheet(wb, nm, df, kind, row_formats=None):
    from openpyxl.styles import Font, Alignment
    from openpyxl.utils import get_column_letter
    ws = wb.create_sheet(nm)
    df = df.reset_index(drop=True) if kind == "table" else df
    cols = list(df.columns)
    for j, c in enumerate(cols, 1):
        cell = ws.cell(row=1, column=j, value=str(c)); cell.font = Font(bold=True)
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    for i, row in enumerate(df.itertuples(index=False), 2):
        for j, v in enumerate(row, 1):
            if isinstance(v, (np.floating, float)) and not np.isfinite(v):
                v = None
            elif isinstance(v, np.integer):
                v = int(v)
            elif isinstance(v, np.floating):
                v = float(v)
            elif isinstance(v, (pd.Timestamp,)):
                v = v.to_pydatetime()
            cell = ws.cell(row=i, column=j, value=v)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                if row_formats is not None and j > 1:
                    cell.number_format = row_formats[i - 2]
                else:
                    cell.number_format = _fmt_row(row[0]) if (kind == "reg" and j > 1) else _fmt_col(cols[j - 1])
                if kind == "table" and isinstance(v, int) and _fmt_col(cols[j - 1]) == "0.0":
                    cell.number_format = "#,##0" if abs(v) >= 1000 or "year" not in str(cols[j - 1]).lower() else "0"
    ws.freeze_panes = "B2"
    for j, c in enumerate(cols, 1):
        vals = [str(c)] + [str(x) for x in df.iloc[:200, j - 1].tolist()]
        w = min(max(len(x) for x in vals) + 2, 60)
        ws.column_dimensions[get_column_letter(j)].width = max(w, 9) if j > 1 else min(max(w, 12), 60)


def combine_books(path, order):
    """Group13_v7_results.xlsx: every sheet of every v7 workbook (prefixed to stay unique) + an Index sheet."""
    from openpyxl import Workbook
    from openpyxl.styles import Font
    items = []
    for book in order:
        for fn in sorted(os.listdir(SHEETS)):
            if fn.startswith(book + "__"):
                items.append(pickle.load(open(f"{SHEETS}/{fn}", "rb")))
    wb = Workbook(); ws = wb.active; ws.title = "Index"
    hdrs = ["sheet", "source workbook", "original sheet", "description"]
    for j, h in enumerate(hdrs, 1):
        ws.cell(row=1, column=j, value=h).font = Font(bold=True)
    used = set()
    for i, it in enumerate(items, 2):
        pre = it["book"].split("_")[1]                       # v7_A_diagnostics -> A
        nm = f"{pre}_{it['name']}"[:31]
        while nm in used:
            nm = nm[:29] + f"{len(used) % 100:02d}"
        used.add(nm)
        _write_sheet(wb, nm, it["df"], it["kind"], it.get("row_formats"))
        for j, v in enumerate([nm, it["book"] + ".xlsx", it["name"], it["desc"]], 1):
            ws.cell(row=i, column=j, value=v)
    ws.freeze_panes = "A2"
    for col, w in zip("ABCD", (32, 30, 32, 120)):
        ws.column_dimensions[col].width = w
    wb.save(path); print(f"saved {path}: {len(items)} sheets + Index")


def verdict(b2, p_pos):
    if pd.isna(b2):
        return ""
    if b2 > 0 and p_pos < 0.05:
        return "complements"
    if b2 < 0 and (1 - p_pos) < 0.05:
        return "substitutes"
    return "not distinguishable from additive"
