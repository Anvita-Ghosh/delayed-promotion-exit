"""v12: implements the reviewer's action items on top of the latest version (the presentation-based report, report_deck:
UOI-hat, corrected stay-based exit, spell design of v7 / D0c and hazard design D2).

Run from the project root:  python v12/code/v12_analysis.py
Reads data/processed and outputs/v7 (read only); writes only to v12/outputs and v12/report/generated.

 A  Where the threshold date falls: histogram of t + 24 months for all mid-career spells, by seniority level
 B  Current vs rebuilt sample: the rebuilt sample selects spells by threshold date t (2017-01 .. 2024-05) instead of by
    spell start (>= 2017-01); funnel, composition table, and the existing spell-design regressions on it
 C  Comparison group split: on-time spells split into promoted / moved sideways / moved down (next spell at the same
    firm has a higher / equal / lower seniority level); main comparison = Delayed vs promoted on time
 D  Index diagnostics: (left) firm up-or-out gap vs UOI-hat and UOI-2; (right) firm exit rate 2010-16 vs 2017-24
"""
import os, sys, json, time
sys.path.insert(0, "src")
import numpy as np, pandas as pd, duckdb
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from v7_common import load_full, month_index
from v5_data import make_sample
from v5_reg import ols, wild_bootstrap, p_one_sided_pos, formula_terms, SPECS
from v5_common import BLUE, ORANGE, RED, GREY, STYLE

V = "v12"; OUT = f"{V}/outputs"; FIG = f"{OUT}/figures"; TAB = f"{OUT}/tables"; GEN = f"{V}/report/generated"
for d in (FIG, TAB, GEN, f"{OUT}/logs"):
    os.makedirs(d, exist_ok=True)
plt.rcParams.update(STYLE)
LOG = open(f"{OUT}/logs/v12_analysis.log", "w")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

SEED, REPS = 42, 9999
T0, CUT = pd.Timestamp("2017-01-01"), pd.Timestamp("2026-05-01")
CELLS = {"A": "a", "B": "b", "C": "c", "D": "d"}
DESC = {"a": "firm $\\times$ level $\\times$ family", "b": "firm $\\times$ level", "c": "firm $\\times$ family", "d": "family $\\times$ level"}
COLS = ["col1", "col2", "col3", "col4", "col5", "col6"]
SECTOR = {"54": "Prof., scientific \\& technical (IT services)", "51": "Information", "52": "Finance \\& insurance",
          "31": "Manufacturing", "32": "Manufacturing", "33": "Manufacturing"}
t00 = time.time()

# ------------------------------------------------------------------------------------------------ data
full = load_full()
nxt = duckdb.sql("SELECT spell_id, next_seniority_firm FROM 'data/processed/spell_base_v5.parquet'").df()
full = full.merge(nxt, on="spell_id", how="left"); assert full.spell_id.is_unique
full["next_seniority_firm"] = pd.to_numeric(full.next_seniority_firm, errors="coerce").astype(float)
full["seniority"] = pd.to_numeric(full.seniority, errors="coerce").astype(float)
mv = np.select([(full.next_seniority_firm > full.seniority).to_numpy(), (full.next_seniority_firm == full.seniority).to_numpy(),
                (full.next_seniority_firm < full.seniority).to_numpy()], ["promoted", "sideways", "down"], "other")
full["move"] = mv
full["sector"] = full.naics2.astype(str).map(SECTOR).fillna("Other sectors")
log(f"mid-career spells (starts 2010-01..2024-05): {len(full):,}; firms {full.firm_key.nunique()}")


def sample(cl, rule, uoi="UOI_hat"):
    b = full[full[f"in7_{cl}_q75"] == 1]
    if rule == "current":
        b = b[b.estimation == 1]                                   # spell start >= 2017-01 (v7 / presentation rule)
    else:
        b = b[pd.to_datetime(b[f"t_{cl}_q75"]) >= T0]              # threshold date t >= 2017-01 (any start year)
    d = make_sample(b, cl, 75, 24, uoi, exit_col=f"exit7_{cl}_q75", at_risk=False)
    d["group"] = np.where(d.delayed == 1, "delayed", d.move)
    return d


# ------------------------------------------------------------------------------------------------ A histogram
log("=== A: threshold dates")
a = full[full.tq_A_q75.notna()].copy()
a["t24"] = pd.to_datetime(a.t_A_q75) + pd.DateOffset(months=24)
a["start17"] = pd.to_datetime(a.startdate) >= T0
levels = [l for l in sorted(a.seniority.dropna().unique()) if (a.seniority == l).sum() >= 1000]
fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), sharex=True)
bins = pd.date_range("2012-01-01", "2040-01-01", freq="6MS")
hrows = []
for ax, l in zip(axes.flat, levels):
    g = a[a.seniority == l]
    ax.hist([g[~g.start17].t24, g[g.start17].t24], bins=bins, stacked=True, color=[GREY, BLUE],
            label=["spell started 2010-16", "spell started 2017 or later"])
    ax.axvline(CUT, color=RED, lw=1.5, ls="--")
    late = (g.t24 > CUT)
    ax.set_title(f"Level {int(l)}: {len(g):,} spells; {100 * late.mean():.0f}% beyond May 2026", loc="left", fontsize=10)
    hrows.append({"level": int(l), "spells_with_benchmark": len(g), "median_P75_months": g.tq_A_q75.median(),
                  "share_t24_after_cutoff": late.mean(), "share_t24_after_cutoff_start2017": (g[g.start17].t24 > CUT).mean(),
                  "share_t24_after_cutoff_start2010_16": (g[~g.start17].t24 > CUT).mean()})
for ax in axes.flat[len(levels):]:
    ax.axis("off")
axes.flat[0].legend(frameon=False, fontsize=8, loc="upper right")
for ax in axes[1]:
    ax.set_xlabel("t + 24 months (definition (a))")
for ax in axes[:, 0]:
    ax.set_ylabel("Mid-career spells")
fig.suptitle("Where the 24-month follow-up ends: t + 24 months for all mid-career spells, by seniority level (red line = data end, May 2026)",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout(); fig.savefig(f"{FIG}/v12_t24_histogram_by_level.png", dpi=200, facecolor="white"); plt.close(fig)
H = pd.DataFrame(hrows); log(H.round(3).to_string(index=False))

# ------------------------------------------------------------------------------------------------ B funnel + composition
log("=== B: current vs rebuilt sample")
cl = "A"; t = pd.to_datetime(full.t_A_q75); xd = pd.to_datetime(full.firm_exit_date_c)
has = full.tq_A_q75.notna(); left = has & xd.notna() & (xd <= t)
f_rows = []
for rule, base in (("current", full[full.estimation == 1]), ("rebuilt", full)):
    tt = pd.to_datetime(base.t_A_q75); xx = pd.to_datetime(base.firm_exit_date_c); hh = base.tq_A_q75.notna()
    stay = hh & ~(xx.notna() & (xx <= tt))
    obs = stay & (tt + pd.DateOffset(months=24) <= CUT)
    win = obs & ((base.estimation == 1) if rule == "current" else (tt >= T0))
    f_rows.append({"rule": rule, "mid-career spells": len(base), "with a usable P75 benchmark": int(hh.sum()),
                   "still at the firm at t": int(stay.sum()), "24 months after t observed (t <= 2024-05)": int(obs.sum()),
                   "window rule (start >= 2017 / t >= 2017)": int(win.sum()), "final N": len(sample(cl, rule))})
FUN = pd.DataFrame(f_rows).set_index("rule").T; log(FUN.to_string())

pop = full.copy()
cur, reb = sample("A", "current"), sample("A", "rebuilt")
assert len(cur) == 14715, len(cur)
def comp(d, outcome=True):
    r = {"Spells": len(d), "Firms": d.firm_key.nunique(), "Persons": d.user_id.nunique()}
    for l in range(1, 8):
        r[f"Level {l} (\\%)"] = 100 * (d.seniority == l).mean()
    for s in ["Prof., scientific \\& technical (IT services)", "Information", "Finance \\& insurance", "Manufacturing", "Other sectors"]:
        r[f"{s} (\\%)"] = 100 * (d.sector == s).mean()
    r["Mean P75 wait (months)"] = d.tq_A_q75.mean(); r["Median P75 wait (months)"] = d.tq_A_q75.median()
    r["Max P75 wait (months)"] = d.tq_A_q75.max()
    r["Spells at PSU firms (\\%)"] = 100 * (d.psu_flag == 1).mean(); r["Mean UOI-hat (spell-weighted)"] = d.UOI_hat.mean()
    r["Start year 2010--16 (\\%)"] = 100 * (pd.to_datetime(d.startdate).dt.year <= 2016).mean()
    if outcome:
        r["Share Delayed (\\%)"] = 100 * d.delayed.mean(); r["Mean exit within 24 months (pp)"] = d.exit.mean()
    return r
C = pd.DataFrame({"All mid-career spells": comp(pop, False), "Current sample (start $\\ge$ 2017)": comp(cur),
                  "Rebuilt sample ($t \\ge$ 2017)": comp(reb)})
log(C.round(2).to_string())
# firm-level P75 vs UOI-hat: do slow-ladder firms have low UOI?
fp = full[full.tq_A_q75.notna()].groupby("firm_key").agg(p75=("tq_A_q75", "mean"), uoi=("UOI_hat", "first"))
r_p75_uoi = stats.pearsonr(fp.p75, fp.uoi); log(f"firm mean P75 vs UOI-hat: r = {r_p75_uoi[0]:.3f} (p {r_p75_uoi[1]:.3f}), {len(fp)} firms")


# ------------------------------------------------------------------------------------------------ regressions
def run(d, col, comparison, rule, cell):
    tt = formula_terms(col); f = ols(d, tt)
    fe = "firm_key" in SPECS[col]["fe"]
    g = lambda n: (f.b[n], f.se[n], f.p[n]) if n in f.b.index else (np.nan, np.nan, np.nan)
    b1, s1, p1 = g("delayed"); b2, s2, p2 = g("delayed_x_uoi"); b3, s3, p3 = g("uoi")
    return {"sample": rule, "comparison": comparison, "cell": cell, "col": col, "uoi": "UOI-2" if col == "col6" else "UOI-hat",
            "b1": b1, "se_b1": s1, "p_b1": p1, "b2": b2, "se_b2": s2, "p_b2_onesided": p_one_sided_pos(f, "delayed_x_uoi"),
            "p_b2_wild_onesided": wild_bootstrap(f, "delayed_x_uoi", REPS, SEED, "pos"), "b3": b3, "se_b3": s3, "p_b3": p3,
            "N": f.n, "firms": f.G, "r2": f.r2, "delayed_share": d.delayed.mean(), "mean_exit": d.exit.mean()}

COMPS = {"all on-time": None, "promoted": ["promoted"], "sideways": ["sideways"], "down": ["down"]}
res = []
for CL, c in CELLS.items():
    for rule in ("current", "rebuilt"):
        D = {u: sample(CL, rule, u) for u in ("UOI_hat", "UOI2")}
        for comp_name, keep in COMPS.items():
            if rule == "current" and comp_name in ("sideways", "down"):
                continue
            cols = COLS if (rule == "rebuilt" and comp_name in ("all on-time", "promoted")) else ["col1", "col4", "col5"]
            if comp_name in ("sideways", "down"):
                cols = ["col4", "col5"]
            for col in cols:
                d = D["UOI2" if col == "col6" else "UOI_hat"]
                if keep is not None:
                    d = d[(d.group == "delayed") | d.group.isin(keep)]
                res.append(run(d, col, comp_name, rule, c))
            r5 = [x for x in res if x["cell"] == c and x["sample"] == rule and x["comparison"] == comp_name and x["col"] == "col5"][0]
            log(f"({c}) {rule:8s} vs {comp_name:12s} col5: b1 {r5['b1']:+.2f} ({r5['se_b1']:.2f}) b2 {r5['b2']:+.2f} ({r5['se_b2']:.2f}) "
                f"p1 {r5['p_b2_onesided']:.3f} wild {r5['p_b2_wild_onesided']:.3f} N {r5['N']:,} firms {r5['firms']}")
RES = pd.DataFrame(res)
chk = RES[(RES["sample"] == "current") & (RES.comparison == "all on-time") & (RES.cell == "a") & (RES.col == "col5")].iloc[0]
assert abs(chk.b2 - 1.148) < 0.01, chk.b2                          # reproduces the presentation's Table 6, column 5

# group shares and raw exit by group
gs = []
for CL, c in CELLS.items():
    for rule in ("current", "rebuilt"):
        d = sample(CL, rule)
        for gname, g in d.groupby("group"):
            gs.append({"cell": c, "sample": rule, "group": gname, "spells": len(g), "share_of_sample": len(g) / len(d),
                       "exit_24m_pp": g.exit.mean()})
GS = pd.DataFrame(gs); log(GS[GS.cell == "a"].round(3).to_string(index=False))

# ------------------------------------------------------------------------------------------------ D index diagnostics
log("=== D: index diagnostics")
firm = pd.read_csv("data/processed/uoi_v5.csv").set_index("firm_key")
z = lambda x: (x - x.mean()) / x.std()
firm["UOI2z"] = z(firm.UOI2)
g = reb.assign(notprom=(reb.group != "promoted").astype(int))
fg = g.groupby(["firm_key", "notprom"]).agg(n=("exit", "size"), ex=("exit", "mean")).unstack()
fg = fg[(fg[("n", 0)] >= 20) & (fg[("n", 1)] >= 20)]
gap = (fg[("ex", 1)] - fg[("ex", 0)]).rename("gap").to_frame().join(firm[["UOI_hat", "UOI2z"]])
gap["n"] = fg[("n", 0)] + fg[("n", 1)]
r_hat = stats.pearsonr(gap.UOI_hat, gap.gap); r_two = stats.pearsonr(gap.UOI2z, gap.gap)
log(f"firm gap vs UOI-hat r = {r_hat[0]:.3f} (p {r_hat[1]:.3f}); vs UOI-2 r = {r_two[0]:.3f} (p {r_two[1]:.3f}); {len(gap)} firms")

# firm annual exit rates (all stays at the 127 firms; corrected stay exit), 2010-16 vs 2017-24
c = duckdb.connect(); c.sql("SET memory_limit='8GB'")
stays = c.sql("""SELECT b.firm_key, b.user_id, b.stay_no, MIN(b.startdate) stay_start, ANY_VALUE(x.firm_exit_c) ex, ANY_VALUE(x.firm_exit_date_c) exd
                 FROM 'data/processed/spell_base_v5.parquet' b JOIN 'data/processed/v7_stay_exit_corrected.parquet' x USING (user_id, stay_no)
                 WHERE b.firm_key IS NOT NULL GROUP BY 1, 2, 3""").df()
stays["stay_start"] = pd.to_datetime(stays.stay_start); stays["exd"] = pd.to_datetime(stays.exd)
yr = []
for y in range(2010, 2025):
    j0, j1 = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y + 1}-01-01")
    act = (stays.stay_start < j0) & (stays.exd.isna() | (stays.exd >= j0))
    exy = act & (stays.ex == 1) & (stays.exd < j1)
    yr.append(pd.DataFrame({"firm_key": stays.firm_key, "y": y, "active": act.astype(int), "exit": exy.astype(int)}).groupby(["firm_key", "y"]).sum())
YR = pd.concat(yr).reset_index()
YR["period"] = np.where(YR.y <= 2016, "2010-16", "2017-24")
PR = YR.groupby(["firm_key", "period"])[["active", "exit"]].sum()
PR["rate"] = 100 * PR.exit / PR.active
PR = PR.rate.unstack().dropna().join(firm[["UOI_hat", "UOI2z", "psu_flag"]])
r_per = stats.pearsonr(PR["2010-16"], PR["2017-24"]); s_per = stats.spearmanr(PR["2010-16"], PR["2017-24"])[0]
r_u1 = stats.pearsonr(PR.UOI_hat, PR["2010-16"]); r_u2 = stats.pearsonr(PR.UOI_hat, PR["2017-24"])
log(f"firm annual exit rate 2010-16 vs 2017-24: r = {r_per[0]:.3f} (p {r_per[1]:.4f}), Spearman {s_per:.3f}, {len(PR)} firms")
log(f"UOI-hat vs exit rate 2010-16: r = {r_u1[0]:.3f} (p {r_u1[1]:.3f}); vs 2017-24: r = {r_u2[0]:.3f} (p {r_u2[1]:.3f})")

fig, (l, r) = plt.subplots(1, 2, figsize=(13, 5.4))
sz = 10 + 60 * np.sqrt(gap.n / gap.n.max())
l.scatter(gap.UOI_hat, gap.gap, s=sz, color=BLUE, alpha=.7, label=f"UOI-hat: r = {r_hat[0]:.2f} (p = {r_hat[1]:.2f})")
l.scatter(gap.UOI2z, gap.gap, s=sz, color=ORANGE, alpha=.6, marker="s", label=f"UOI-2: r = {r_two[0]:.2f} (p = {r_two[1]:.2f})")
for u, colr in (("UOI_hat", BLUE), ("UOI2z", ORANGE)):
    bb = np.polyfit(gap[u], gap.gap, 1); xx = np.linspace(gap[u].min(), gap[u].max(), 20); l.plot(xx, np.polyval(bb, xx), color=colr, lw=1.5)
l.axhline(0, color="black", lw=.6)
l.set_xlabel("Index (SD units across 127 firms)"); l.set_ylabel("Up-or-out gap (pp): exit if not promoted by t\nminus exit if promoted by t")
l.set_title(f"Firm up-or-out gap vs the index ({len(gap)} firms with $\\geq$20 spells per group)", loc="left", fontsize=10)
l.legend(frameon=False, fontsize=9)
r.scatter(PR["2010-16"], PR["2017-24"], s=18, color=BLUE, alpha=.75)
mx = max(PR["2010-16"].max(), PR["2017-24"].max()); r.plot([0, mx], [0, mx], color=GREY, ls=":", lw=1)
bb = np.polyfit(PR["2010-16"], PR["2017-24"], 1); xx = np.linspace(PR["2010-16"].min(), PR["2010-16"].max(), 20); r.plot(xx, np.polyval(bb, xx), color=RED, lw=1.5)
r.set_xlabel("Firm annual exit rate, 2010-16 (%)"); r.set_ylabel("Firm annual exit rate, 2017-24 (%)")
r.set_title(f"Persistence of firm exit rates ({len(PR)} firms): r = {r_per[0]:.2f}, Spearman = {s_per:.2f}", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(f"{FIG}/v12_index_diagnostics.png", dpi=200, facecolor="white"); plt.close(fig)

# ------------------------------------------------------------------------------------------------ save
with pd.ExcelWriter(f"{TAB}/v12_results.xlsx") as xw:
    H.to_excel(xw, sheet_name="A_t24_by_level", index=False)
    FUN.to_excel(xw, sheet_name="B_funnel"); C.to_excel(xw, sheet_name="B_composition")
    RES.to_excel(xw, sheet_name="B_C_regressions", index=False); GS.to_excel(xw, sheet_name="C_groups", index=False)
    gap.reset_index().to_excel(xw, sheet_name="D_firm_gap", index=False); PR.reset_index().to_excel(xw, sheet_name="D_exit_persistence", index=False)
pd.to_pickle({"H": H, "FUN": FUN, "C": C, "RES": RES, "GS": GS, "gap": gap, "PR": PR,
              "stats": {"r_hat": r_hat, "r_two": r_two, "r_per": r_per, "s_per": s_per, "r_u1": r_u1, "r_u2": r_u2, "r_p75_uoi": r_p75_uoi}},
             f"{OUT}/v12_results.pkl")
log(f"done ({time.time() - t00:.0f}s)")
