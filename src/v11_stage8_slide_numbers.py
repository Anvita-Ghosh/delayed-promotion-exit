"""v8 Stage 8: extra slide-ready numbers for updating the endsem deck to the final (v8) results.
Reads only v8 outputs and the processed inputs. Writes outputs_v11/tables/v8_slide_numbers.xlsx and
outputs_v11/figures/v8_exit_by_delay_uoi_tercile.png.
  * seniority-level table for the cell (a) spell sample (deck Table 4 / Table A5)
  * worked example: Bosch and Asian Paints, level 2, operations/BPO peer groups (deck slide 6)
  * raw 24-month exit by Delayed x UOI tercile, cell (a) (deck Figure A2)
  * firm-level r(UOI, share Delayed) in the at-risk regression samples (deck Table A10, lower block)"""
import sys
sys.path.insert(0, "src")
from v11_common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from v5_common import STYLE, BLUE, ORANGE

plt.rcParams.update(STYLE)
S = pd.read_parquet(f"{DAT}/spell_samples_v8.parquet")
R = pd.read_csv(f"{DAT}/uoi8_final_firm_rating.csv").set_index("firm_key")
kb = pd.read_csv(f"{P}/km_benchmarks_v5cond.csv")
out = {}

a = S[S.definition == "a"]
lev = a.groupby("seniority").agg(spells=("spell_id", "size"), median_experience_yrs=("experience_at_spell", "median"),
                                 share_delayed_pct=("delayed", lambda x: 100 * x.mean()), exit_24m_pp=("exit_24m_pp", "mean")).reset_index()
out["seniority_cell_a"] = lev.round(1); print(lev.round(1).to_string(index=False))

ex = kb[(kb.level == "firm_sen_fam") & (kb.seniority == 2) & (kb.job_family == "operations_bpo") & kb.firm_key.isin(["Bosch", "Asian Paints"])]
out["worked_example"] = ex[["firm_key", "seniority", "job_family", "n_spells", "n_events", "t50", "t75", "t90", "usable"]]
print(out["worked_example"].to_string(index=False))

# terciles over all rated firms (firm-level cut), as in the deck
R["tercile"] = pd.qcut(R.UOI, 3, labels=["low", "mid", "high"])
a = a.assign(tercile=R.tercile.reindex(a.firm_key).to_numpy())
tt = a.groupby(["tercile", "delayed"], observed=True).agg(spells=("spell_id", "size"), exit_24m_pct=("exit_24m_pp", "mean")).reset_index()
tt["delayed"] = tt.delayed.map({0.0: "on time", 1.0: "Delayed"})
wide = tt.pivot(index="tercile", columns="delayed", values=["exit_24m_pct", "spells"])
gap = (wide[("exit_24m_pct", "Delayed")] - wide[("exit_24m_pct", "on time")]).rename("gap_delayed_minus_ontime_pp")
out["tercile"] = tt.round(1); out["tercile_gap"] = gap.round(1).reset_index()
cuts = R.groupby("tercile", observed=True).UOI.agg(["min", "max", "size"]).round(2)
out["tercile_cuts"] = cuts.reset_index()
print(tt.round(1).to_string(index=False)); print(gap.round(1)); print(cuts)

fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(3); w = 0.36
for k, (lab, col) in enumerate((("on time", BLUE), ("Delayed", ORANGE))):
    v = [float(tt[(tt.tercile == t) & (tt.delayed == lab)].exit_24m_pct.iloc[0]) for t in ["low", "mid", "high"]]
    b = ax.bar(x + (k - .5) * w, v, w, color=col, label=lab if lab == "on time" else "Delayed (P75)")
    for xi, vi in zip(x + (k - .5) * w, v):
        ax.text(xi, vi + 0.8, f"{vi:.1f}", ha="center", fontsize=10)
ax.set_xticks(x); ax.set_xticklabels(["Low UOI", "Mid UOI", "High UOI"]); ax.set_ylabel("Exit within 24 months (%)")
ax.set_title(f"Exit within 24 months by Delayed and UOI tercile; definition (a), P75; {len(a):,} spells at {a.firm_key.nunique()} firms", loc="left", fontsize=11)
ax.legend(frameon=False)
savefig(fig, "v8_exit_by_delay_uoi_tercile.png"); plt.close(fig)

rows = []
for c in "abcd":
    d = S[S.definition == c].groupby("firm_key").delayed.mean().to_frame("share").join(R.UOI).dropna()
    r_, p_ = stats.pearsonr(d.UOI, d.share)
    rows.append({"cell": c, "sample": "at-risk regression sample", "n_firms": len(d), "pearson_r": round(r_, 3), "p": round(p_, 3)})
S5 = pd.read_pickle(f"{DAT}/stage5.pkl")
for _, r in S5["uoi_delay"].iterrows():
    rows.append({"cell": r.cell, "sample": "all mid-career spells (estimation window)", "n_firms": int(r.n_firms), "pearson_r": round(r.pearson_r, 3), "p": round(r.p, 3)})
out["uoi_vs_delay"] = pd.DataFrame(rows); print(out["uoi_vs_delay"].to_string(index=False))

with pd.ExcelWriter(f"{TAB}/v8_slide_numbers.xlsx") as xw:
    for k, v in out.items():
        v.to_excel(xw, sheet_name=k[:31], index=False)
print("saved", f"{TAB}/v8_slide_numbers.xlsx")
