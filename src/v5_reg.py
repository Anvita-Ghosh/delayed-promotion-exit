"""v5 regression engine: dense OLS/LPM with firm-clustered CRV1 SEs, cluster Wald tests, and a fast
wild-cluster restricted (WCR) bootstrap (Rademacher, null imposed). All FE here are low-dimensional
(127 firms, ~15 naics2, ~12 job families, 7 seniority levels, ~8 cohorts), so dummies are built explicitly.

Coefficient labels (v5): b1 = Delayed, b2 = Delayed x UOI, b3 = UOI main effect.
Index notation: i = spell, j = firm, t = time, k = industry (naics2), f = job family, c = cohort (spell-start year).
"""
import warnings
import numpy as np, pandas as pd
from scipy import stats
# macOS Accelerate BLAS emits spurious 'divide by zero / overflow encountered in matmul' warnings with numpy>=2;
# verified harmless: estimates/SEs match statsmodels exactly (see data_notes v5, engine validation).
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

SEED = 42
FORBIDDEN = ["spell_category"]

# ------------------------------------------------------------------------------------------------ specs
# control groups by level; each spec lists which groups / FE are switched on
CONTROL_GROUPS = {
    "individual": ["experience_at_spell", "experience_sq"],
    "job": ["C(seniority)", "C(job_family)"],
    "firm": ["log_firm_size", "log_review_volume"],
    "industry": ["C(naics2)"],
}
SPECS = {  # column -> dict
    "col1": dict(groups=[], fe=[], uoi="UOI_hat"),
    "col2": dict(groups=["individual", "job"], fe=[], uoi="UOI_hat"),
    "col3": dict(groups=["individual", "job", "firm"], fe=[], uoi="UOI_hat"),
    "col4": dict(groups=["individual", "job", "firm", "industry"], fe=[], uoi="UOI_hat"),
    "col5": dict(groups=["individual", "job"], fe=["firm_key"], uoi="UOI_hat"),   # firm FE absorbs UOI, firm controls, naics2
    "col6": dict(groups=["individual", "job", "firm", "industry"], fe=[], uoi="UOI2"),
    "col7": dict(groups=["individual", "job"], fe=["firm_key", "cohort"], uoi="UOI_hat"),  # optional: + cohort c (f already in job)
    "col8": dict(groups=["individual", "job", "firm", "industry"], fe=[], uoi="UOI4"),     # optional: UOI-4
    "col9": dict(groups=["individual", "job", "firm", "industry"], fe=[], uoi="UOI2_g"),   # optional: group-level UOI_g
}
SPEC_LABEL = {"col1": "(1) base", "col2": "(2) +indiv/job", "col3": "(3) +firm ctrls", "col4": "(4) +industry FE",
              "col5": "(5) +firm FE", "col6": "(6) col4, UOI-2", "col7": "(7) col5 + cohort FE",
              "col8": "(8) col4, UOI-4", "col9": "(9) col4, group UOI_g"}


def formula_terms(spec, extra=()):
    s = SPECS[spec] if isinstance(spec, str) else spec
    terms = ["delayed", "delayed_x_uoi"]
    if not s["fe"] or "firm_key" not in s["fe"]:
        terms.append("uoi")
    for g in s["groups"]:
        terms += CONTROL_GROUPS[g]
    terms += [f"C({f})" for f in s["fe"]]
    terms += list(extra)
    for t in terms:
        assert not any(fb in t for fb in FORBIDDEN), f"forbidden term {t} in formula"
    return terms


def formula_string(spec, extra=()):
    return "exit ~ " + " + ".join(formula_terms(spec, extra))


# ------------------------------------------------------------------------------------------------ design
def design(df, terms):
    cols, names = [np.ones(len(df))], ["const"]
    for t in terms:
        if t.startswith("C("):
            v = t[2:-1]
            d = pd.get_dummies(df[v].astype(str), prefix=v, prefix_sep="=", dtype=float)
            d = d.iloc[:, 1:]  # drop first (reference) level
            cols += [d.values[:, i] for i in range(d.shape[1])]; names += list(d.columns)
        else:
            cols.append(df[t].to_numpy(dtype=float)); names.append(t)
    X = np.column_stack(cols)
    return X, names


def _drop_collinear(X, names, tol=1e-9):
    # pivoted QR to drop exactly collinear columns (e.g. naics2 dummies under firm FE)
    q, r, piv = __import__("scipy.linalg", fromlist=["qr"]).qr(X, mode="economic", pivoting=True)
    d = np.abs(np.diag(r)); keep = np.sort(piv[d > tol * d.max()])
    dropped = [names[i] for i in range(len(names)) if i not in set(keep)]
    return X[:, keep], [names[i] for i in keep], dropped


class Fit:
    pass


def ols(df, terms, y="exit", cluster="firm_key", drop_collinear=True):
    X, names = design(df, terms)
    dropped = []
    if drop_collinear:
        X, names, dropped = _drop_collinear(X, names)
    yv = df[y].to_numpy(dtype=float)
    XtX = X.T @ X; XtXi = np.linalg.inv(XtX)
    b = XtXi @ (X.T @ yv); e = yv - X @ b
    g = pd.factorize(df[cluster])[0]; G = g.max() + 1
    order = np.argsort(g, kind="stable"); gs = g[order]
    starts = np.r_[0, np.flatnonzero(np.diff(gs)) + 1]
    S = np.add.reduceat(X[order] * e[order, None], starts, axis=0)  # G x K scores
    n, K = X.shape
    ssc = G / (G - 1) * (n - 1) / (n - K)
    V = ssc * XtXi @ (S.T @ S) @ XtXi
    f = Fit(); f.b = pd.Series(b, names); f.V = pd.DataFrame(V, names, names); f.se = np.sqrt(np.diag(V))
    f.se = pd.Series(f.se, names); f.t = f.b / f.se
    f.df = G - 1
    f.p = pd.Series(2 * stats.t.sf(np.abs(f.t), f.df), names)
    f.n, f.K, f.G = n, K, G
    f.r2 = 1 - (e @ e) / ((yv - yv.mean()) @ (yv - yv.mean()))
    f.ymean = yv.mean(); f.names = names; f.dropped = dropped
    f._X, f._y, f._g, f._XtXi, f._ssc = X, yv, g, XtXi, ssc
    return f


def p_one_sided_pos(fit, term):
    return float(stats.t.sf(fit.t[term], fit.df))


def wald(fit, terms):
    terms = [t for t in terms if t in fit.b.index]
    bb = fit.b[terms].values; VV = fit.V.loc[terms, terms].values
    W = float(bb @ np.linalg.solve(VV, bb)); q = len(terms)
    F = W / q
    return F, float(stats.f.sf(F, q, fit.df)), q


def wild_bootstrap(fit, term, reps=9999, seed=SEED, side="two"):
    """WCR bootstrap, Rademacher weights at firm level, H0: beta_term = 0 imposed. Returns p-value.
    side='two' -> P(|t*| >= |t|); side='pos' -> P(t* >= t) (H1: beta > 0)."""
    X, y, g, ssc = fit._X, fit._y, fit._g, fit._ssc
    j = fit.names.index(term)
    Z = np.delete(X, j, axis=1); x = X[:, j]
    ZtZi = np.linalg.inv(Z.T @ Z)
    gam = ZtZi @ (Z.T @ y); ur = y - Z @ gam
    xt = x - Z @ (ZtZi @ (Z.T @ x))
    G = g.max() + 1
    order = np.argsort(g, kind="stable"); gs = g[order]; starts = np.r_[0, np.flatnonzero(np.diff(gs)) + 1]
    a = np.add.reduceat(xt[order] * ur[order], starts)                 # G
    B = np.add.reduceat(X[order] * xt[order, None], starts, axis=0)    # G x K   (X_g' xt_g)
    C = np.add.reduceat(X[order] * ur[order, None], starts, axis=0)    # G x K   (X_g' ur_g)
    Pm = C @ fit._XtXi @ B.T                                           # G x G : [h, g]
    rng = np.random.default_rng(seed)
    W = rng.choice(np.array([-1.0, 1.0]), size=(reps, G))
    num = W @ a                                                        # xt' y*   (beta* * xt'xt)
    Sc = W * a[None, :] - W @ Pm                                       # reps x G  cluster scores xt_g' e*_g
    tstar = num / np.sqrt(ssc * (Sc ** 2).sum(1))
    t0 = fit.t[term]
    if side == "two":
        return float(np.mean(np.abs(tstar) >= abs(t0)))
    return float(np.mean(tstar >= t0))


def me_curve(fit, uoi_vals, b1="delayed", b2="delayed_x_uoi", level=0.95):
    v1, v2, c12 = fit.V.loc[b1, b1], fit.V.loc[b2, b2], fit.V.loc[b1, b2]
    me = fit.b[b1] + fit.b[b2] * uoi_vals
    se = np.sqrt(v1 + uoi_vals ** 2 * v2 + 2 * uoi_vals * c12)
    crit = stats.t.ppf(0.5 + level / 2, fit.df)
    return me, se, me - crit * se, me + crit * se, 2 * stats.t.sf(np.abs(me / se), fit.df)


def summary_row(fit, label, extra=None):
    r = {"model": label, "N": fit.n, "n_firms": fit.G, "r2": fit.r2, "mean_exit": fit.ymean}
    for nm, t in (("b1", "delayed"), ("b2", "delayed_x_uoi"), ("b3", "uoi")):
        if t in fit.b.index:
            r[nm] = fit.b[t]; r[f"se_{nm}"] = fit.se[t]; r[f"t_{nm}"] = fit.t[t]; r[f"p_{nm}"] = fit.p[t]
        else:
            r[nm] = np.nan; r[f"se_{nm}"] = np.nan; r[f"t_{nm}"] = np.nan; r[f"p_{nm}"] = np.nan
    r["p_b2_onesided"] = p_one_sided_pos(fit, "delayed_x_uoi") if "delayed_x_uoi" in fit.b.index else np.nan
    r["cov_b1_b2"] = fit.V.loc["delayed", "delayed_x_uoi"] if "delayed_x_uoi" in fit.b.index else np.nan
    if extra: r.update(extra)
    return r
