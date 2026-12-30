"""Shared helpers for the v6 build. Reuses the v5 estimation code (v5_reg: design matrices, CRV1 firm-clustered SEs,
wild-cluster bootstrap; v5_data: estimation sample and same-sample rule) so every v6 number is comparable with v5.
Labels: b1 = Delayed, b2 = Delayed x UOI, b3 = UOI. i = spell, j = firm, k = industry (naics2), f = job family,
l = seniority level, t = threshold date. Cells A/B/C/D = (a) firm x level x family, (b) firm x level,
(c) firm x family, (d) family x level."""
import os, sys
sys.path.insert(0, "src")
import numpy as np, pandas as pd
from scipy import stats
from v5_common import (P, PANEL, BASE, RAW_REV, RAW_USERS, CELLS, CELL_LABEL, QS, HS, SEED, STYLE, BLUE, ORANGE, GREY, RED,
                       con, z, hdr)
from v5_reg import ols, design, wild_bootstrap, p_one_sided_pos, CONTROL_GROUPS, SPECS, formula_terms, FORBIDDEN
from v5_data import load_base, make_sample

np.random.seed(SEED)
OUT = "outputs/v6"; TAB = f"{OUT}/tables"; FIG = f"{OUT}/figures"; DAT = f"{OUT}/data"; LOG = f"{OUT}/logs"
for d in (TAB, FIG, DAT, LOG):
    os.makedirs(d, exist_ok=True)
CELL_DESC = {"A": "firm x level x family", "B": "firm x level", "C": "firm x family", "D": "family x level"}
EXPECTED_CLUSTERS = {"A": 115, "B": 108, "C": 105, "D": 122}   # what the P75/H24 at-risk data actually has (F2)
COLS = ["col1", "col2", "col3", "col4", "col5", "col6"]
COL_LABEL = {"col1": "(1) baseline", "col2": "(2) + indiv & job", "col3": "(3) + firm ctrls", "col4": "(4) + industry FE",
             "col5": "(5) + firm FE", "col6": "(6) UOI-2"}
AS_OF = pd.Timestamp("2026-05-01")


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
    CHECKS.append({"check": name, "result": "PASS" if ok else "FAIL", "detail": detail})
    print(f"CHECK [{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    return ok


def save_checks(stage):
    pd.DataFrame(CHECKS).to_csv(f"{LOG}/checks_{stage}.csv", index=False)


def savefig(fig, name):
    path = f"{FIG}/{name}"
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight"); print("saved figure", path)


def merge_log(left, right, how, on, label):
    out = left.merge(right, how=how, on=on)
    print(f"[merge] {label}: left {len(left):,} rows, right {len(right):,} rows -> {len(out):,} rows ({how} on {on})")
    return out


def open_flag(d):
    """Spell still open at the data's as-of date (2026-05-01): Delayed by construction, almost never records an exit."""
    return d.enddate.isna() & (pd.to_datetime(d.spell_end) >= AS_OF)


def terms(groups, fe=(), uoi=True, extra=()):
    """Generic term list: delayed, delayed_x_uoi, [uoi], controls, FE. Asserts spell_category is never used."""
    t = ["delayed", "delayed_x_uoi"] + (["uoi"] if uoi else [])
    for g in groups:
        t += CONTROL_GROUPS[g]
    t += [f"C({f})" for f in fe] + list(extra)
    for x in t:
        assert not any(fb in x for fb in FORBIDDEN), x
    return t


def crv1(fit, labels):
    """CRV1 covariance of an existing fit for arbitrary cluster labels (Stata small-sample factor)."""
    X, y = fit._X, fit._y
    e = y - X @ fit.b.values
    g = pd.factorize(pd.Series(labels))[0]; G = g.max() + 1
    o = np.argsort(g, kind="stable"); st = np.r_[0, np.flatnonzero(np.diff(g[o])) + 1]
    S = np.add.reduceat(X[o] * e[o, None], st, axis=0)
    n, K = X.shape
    V = G / (G - 1) * (n - 1) / (n - K) * fit._XtXi @ (S.T @ S) @ fit._XtXi
    return pd.DataFrame(V, fit.names, fit.names), G


def twoway(fit, a, b):
    """Cameron-Gelbach-Miller two-way clustering: V_a + V_b - V_ab; negative eigenvalues clipped to 0 if not PSD."""
    Va, Ga = crv1(fit, a); Vb, Gb = crv1(fit, b)
    ab = pd.Series(a).astype(str).values + "|" + pd.Series(b).astype(str).values
    Vab, _ = crv1(fit, ab)
    V = Va + Vb - Vab
    w, Q = np.linalg.eigh(V.values)
    clipped = (w < 0).sum()
    if clipped:
        V = pd.DataFrame(Q @ np.diag(np.clip(w, 0, None)) @ Q.T, V.index, V.columns)
    return V, min(Ga, Gb), int(clipped)


def lincom(fit, w, V=None, df=None):
    """Linear combination sum_k w_k b_k with cluster SE. Returns est, se, t, p_two, p_one_pos (H1: > 0)."""
    V = fit.V if V is None else V; df = fit.df if df is None else df
    names = [k for k in w if k in fit.b.index]
    if len(names) < len(w):
        return dict(est=np.nan, se=np.nan, t=np.nan, p_two=np.nan, p_one_pos=np.nan)
    c = np.array([w[k] for k in names])
    est = float(c @ fit.b[names].values); se = float(np.sqrt(c @ V.loc[names, names].values @ c))
    t = est / se
    return dict(est=est, se=se, t=t, p_two=float(2 * stats.t.sf(abs(t), df)), p_one_pos=float(stats.t.sf(t, df)))


def coef(fit, name):
    if name in fit.b.index:
        return fit.b[name], fit.se[name], fit.p[name]
    return np.nan, np.nan, np.nan


def stars(p):
    return "" if pd.isna(p) else "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def to_latex(df, path, caption, note):
    n = df.shape[1] - 1
    L = ["\\begin{table}[htbp]\\centering\\small", f"\\caption{{{caption}}}", f"\\begin{{tabular}}{{l{'c' * n}}}", "\\toprule",
         " & ".join([""] + [f"({i+1})" for i in range(n)]) + " \\\\",
         " & ".join([""] + [str(h).replace("&", "\\&").replace("_", "\\_") for h in df.columns[1:]]) + " \\\\", "\\midrule"]
    for i, row in df.iterrows():
        if i == 6 or row.iloc[0] in ("p(b1 = 0), clustered", "N (spells)"):
            L.append("\\midrule")
        cells = [str(x).replace("&", "\\&").replace("_", "\\_").replace("<=", "$\\le$").replace(" x ", " $\\times$ ")
                 .replace("R2", "$R^2$").replace("✓", "\\checkmark") for x in row]
        L.append(" & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", f"\\par\\vspace{{2pt}}\\parbox{{0.95\\linewidth}}{{\\footnotesize {note}}}",
          "\\end{table}"]
    open(path, "w").write("\n".join(L) + "\n"); print("saved", path)
