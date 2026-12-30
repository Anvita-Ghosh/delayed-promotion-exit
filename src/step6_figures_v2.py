"""Step 6 v2: EDA figures (v2 suffix) + one new figure + a descriptive regression."""
import duckdb
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import statsmodels.formula.api as smf

OUT_DIR = "data/processed"
FIG_DIR = "outputs/figures"
REV_DIR = "data/raw/Dataset for PE - Employee Reviews"

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"
)
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.edgecolor": BASELINE, "axes.labelcolor": INK_SECONDARY,
    "xtick.color": INK_MUTED, "ytick.color": INK_MUTED, "grid.color": GRIDLINE,
    "font.family": "sans-serif", "font.size": 10, "axes.titlesize": 13,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
})

con = duckdb.connect()
naics_labels = pd.read_csv(f"{OUT_DIR}/naics2_labels.csv", dtype={"naics2": str})
def short_label(row):
    desc = row["naics_description"]
    desc = desc if len(desc) <= 38 else desc[:38].rsplit(" ", 1)[0] + "…"
    return f'{row["naics2"]} – {desc}'
naics_labels["label"] = naics_labels.apply(short_label, axis=1)
label_map = dict(zip(naics_labels.naics2, naics_labels.label))

velocity = con.sql(f"SELECT * FROM read_parquet('{OUT_DIR}/promotion_velocity_v2.parquet')").df()
velocity["naics2"] = velocity["naics2"].astype(str)
velocity["sector_label"] = velocity["naics2"].map(label_map).fillna(velocity["naics2"])
print(f"velocity_v2 rows loaded: {len(velocity)}")

# =========================================================
# Figure 1 v2: promotion-velocity distribution by NAICS sector (log-z, ALL categories)
# =========================================================
sector_counts = velocity.groupby("sector_label")["velocity_z"].count()
keep_sectors = sector_counts[sector_counts >= 30].index
plot_df = velocity[velocity.sector_label.isin(keep_sectors)].copy()
order = plot_df.groupby("sector_label")["velocity_z"].median().sort_values().index

fig, ax = plt.subplots(figsize=(11.5, 6.5))
box_data = [plot_df.loc[plot_df.sector_label == s, "velocity_z"].clip(-3, 4) for s in order]
ax.boxplot(box_data, vert=False, patch_artist=True, widths=0.6,
           medianprops=dict(color=INK, linewidth=2),
           boxprops=dict(facecolor=BLUE, edgecolor=BLUE, alpha=0.55, linewidth=1.2),
           whiskerprops=dict(color=INK_MUTED, linewidth=1), capprops=dict(color=INK_MUTED, linewidth=1),
           flierprops=dict(marker="o", markersize=2, markerfacecolor=INK_MUTED, markeredgecolor="none", alpha=0.3))
ax.set_yticks(range(1, len(order) + 1))
ax.set_yticklabels(order, fontsize=9)
ax.axvline(0, color=BASELINE, linewidth=1)
ax.axvline(1, color=RED, linewidth=1, linestyle="--", alpha=0.7)
ax.set_xlabel("Promotion-velocity z-score (log time-in-grade vs. NAICS2 × seniority benchmark)")
ax.set_xlim(-3, 4)
fig.suptitle("Promotion velocity by sector (v2)", x=0.02, y=0.97, ha="left", fontsize=14, fontweight="bold")
ax.set_title("Sectors with ≥30 spells at the 26 crosswalk-v2 firms, ALL spell categories, "
              "startdate ≥ 2010 · red dashed = z=1 cutoff",
              loc="left", fontsize=9.5, fontweight="normal", color=INK_SECONDARY, pad=14)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(f"{FIG_DIR}/promotion_velocity_by_sector_v2.png", dpi=200)
plt.close(fig)
print("saved promotion_velocity_by_sector_v2.png")

# =========================================================
# Figure 2 v2: share delayed by sector
# =========================================================
delayed_by_sector = plot_df.groupby("sector_label").agg(n=("delayed", "size"), share_delayed=("delayed", "mean")).reset_index()
delayed_by_sector = delayed_by_sector.sort_values("share_delayed")
overall_share = plot_df["delayed"].mean()

fig, ax = plt.subplots(figsize=(11.5, 6.5))
bars = ax.barh(delayed_by_sector.sector_label, delayed_by_sector.share_delayed, color=BLUE, height=0.6)
ax.set_xlim(0, delayed_by_sector.share_delayed.max() * 1.18)
ax.axvline(overall_share, color=RED, linewidth=1, linestyle="--")
for bar, n in zip(bars, delayed_by_sector.n):
    ax.text(bar.get_width() + ax.get_xlim()[1] * 0.008, bar.get_y() + bar.get_height() / 2, f"n={n:,}",
            va="center", fontsize=7.5, color=INK_MUTED)
ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
ax.set_xlabel("Share of spells flagged Delayed (log z > 1)")
fig.suptitle("Delayed-promotion share by sector (v2)", x=0.02, y=0.97, ha="left", fontsize=14, fontweight="bold")
ax.set_title(f"Sectors with ≥30 spells at the 26 crosswalk-v2 firms · "
             f"red dashed = overall average ({overall_share:.0%})",
              loc="left", fontsize=9.5, fontweight="normal", color=INK_SECONDARY, pad=14)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(f"{FIG_DIR}/delayed_share_by_sector_v2.png", dpi=200)
plt.close(fig)
print("saved delayed_share_by_sector_v2.png")

# =========================================================
# Figure 3 v2: UOI distribution across firms (26 firms)
# =========================================================
uoi = pd.read_csv(f"{OUT_DIR}/uoi_by_firm_v2.csv").sort_values("UOI_v2")
colors = [RED if v > 0 else BLUE for v in uoi.UOI_v2]

fig, ax = plt.subplots(figsize=(11, 8))
ax.barh(uoi.company_name, uoi.UOI_v2, color=colors, height=0.6)
ax.axvline(0, color=BASELINE, linewidth=1)
ax.set_xlabel("UOI v2 (standardized, mean 0 / sd 1 across the 26 firms)")
fig.suptitle("Up-or-Out Index across the 26 crosswalk-v2 firms", x=0.02, y=0.975,
             ha="left", fontsize=14, fontweight="bold")
ax.set_title("Higher = more promotion pressure/forced-exit signal + higher non-promoted exit rate",
              loc="left", fontsize=9.5, fontweight="normal", color=INK_SECONDARY, pad=14)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(f"{FIG_DIR}/uoi_distribution_by_firm_v2.png", dpi=200)
plt.close(fig)
print("saved uoi_distribution_by_firm_v2.png")

# =========================================================
# Figure 4 v2: exit rate by delayed x UOI tercile (mid-career only, time-varying)
# =========================================================
uoi["uoi_tercile"] = pd.qcut(uoi.UOI_v2, 3, labels=["Low", "Mid", "High"])
uoi_tercile_map = dict(zip(uoi.company_id, uoi.uoi_tercile))

vel_mid = velocity[velocity.mid_career == 1].copy()
vel_mid["uoi_tercile"] = vel_mid.company_id.map(uoi_tercile_map)
print(f"velocity rows: {len(velocity)}, mid-career subset: {len(vel_mid)}")

grp = vel_mid.groupby(["uoi_tercile", "delayed"], observed=True).agg(
    n=("exit", "size"), exit_rate=("exit", "mean")
).reset_index()
print(grp)

tercile_order = ["Low", "Mid", "High"]
fig, ax = plt.subplots(figsize=(7.5, 5.5))
x = np.arange(len(tercile_order))
width = 0.35
for i, d in enumerate([0, 1]):
    vals = [grp.loc[(grp.uoi_tercile == t) & (grp.delayed == d), "exit_rate"].values for t in tercile_order]
    vals = [v[0] if len(v) else np.nan for v in vals]
    ns = [grp.loc[(grp.uoi_tercile == t) & (grp.delayed == d), "n"].values for t in tercile_order]
    ns = [v[0] if len(v) else 0 for v in ns]
    color = BLUE if d == 0 else ORANGE
    bars = ax.bar(x + (i - 0.5) * width, vals, width, label=f"Delayed = {d}", color=color)
    for b, n in zip(bars, ns):
        if not np.isnan(b.get_height()):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005, f"n={n:,}",
                    ha="center", fontsize=7.5, color=INK_MUTED)
ax.set_xticks(x)
ax.set_xticklabels([f"{t} UOI" for t in tercile_order])
ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
ax.set_ylabel("Exit rate")
ax.set_title("Exit rate by Delayed × UOI tercile (mid-career, v2)", loc="left")
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/exit_rate_delayed_x_uoi_tercile_v2.png", dpi=200)
plt.close(fig)
print("saved exit_rate_delayed_x_uoi_tercile_v2.png")

# =========================================================
# Figure 5 v2: review-volume-over-time (26 crosswalk-v2 firms)
# =========================================================
crosswalk = pd.read_csv(f"{OUT_DIR}/crosswalk_v2.csv")
cw_ids = tuple(crosswalk.company_id.tolist())
vol = con.sql(f"""
    SELECT date_trunc('quarter', review_date) AS quarter, COUNT(*) AS n_reviews
    FROM read_csv_auto('{REV_DIR}/All_rev_combined.csv')
    WHERE company_id IN {cw_ids}
    GROUP BY 1 ORDER BY 1
""").df()

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(vol.quarter, vol.n_reviews, color=BLUE, linewidth=2)
ax.fill_between(vol.quarter, vol.n_reviews, color=BLUE, alpha=0.08)
ax.set_ylabel("Reviews per quarter")
ax.set_title("Review volume over time — 26 crosswalk-v2 firms", loc="left")
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/review_volume_over_time_v2.png", dpi=200)
plt.close(fig)
print("saved review_volume_over_time_v2.png")

# =========================================================
# Figure 6 (NEW): exit rate by delayed x spell_category (mid-career only)
# =========================================================
grp2 = vel_mid.groupby(["spell_category", "delayed"], observed=True).agg(
    n=("exit", "size"), exit_rate=("exit", "mean")
).reset_index()
print(grp2)

cat_order = ["promoted", "lateral_or_demotion", "open", "ended_no_promotion"]
fig, ax = plt.subplots(figsize=(9, 5.5))
x = np.arange(len(cat_order))
width = 0.35
for i, d in enumerate([0, 1]):
    vals = [grp2.loc[(grp2.spell_category == c) & (grp2.delayed == d), "exit_rate"].values for c in cat_order]
    vals = [v[0] if len(v) else np.nan for v in vals]
    ns = [grp2.loc[(grp2.spell_category == c) & (grp2.delayed == d), "n"].values for c in cat_order]
    ns = [v[0] if len(v) else 0 for v in ns]
    color = BLUE if d == 0 else ORANGE
    bars = ax.bar(x + (i - 0.5) * width, vals, width, label=f"Delayed = {d}", color=color)
    for b, n in zip(bars, ns):
        if not np.isnan(b.get_height()):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"n={n:,}",
                    ha="center", fontsize=7, color=INK_MUTED)
ax.set_xticks(x)
ax.set_xticklabels(cat_order, fontsize=9)
ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
ax.set_ylabel("Exit rate")
fig.suptitle("Exit rate by Delayed × spell category (mid-career only)", x=0.02, y=0.97,
             ha="left", fontsize=14, fontweight="bold")
ax.set_title("ended_no_promotion ≈ 100% exit by construction — shown for completeness only",
              loc="left", fontsize=9.5, fontweight="normal", color=INK_SECONDARY, pad=14)
ax.legend(frameon=False, loc="upper left")
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(f"{FIG_DIR}/exit_rate_delayed_x_spell_category_v2.png", dpi=200)
plt.close(fig)
print("saved exit_rate_delayed_x_spell_category_v2.png")

# =========================================================
# Descriptive regression (sanity check, NOT a result)
# exit ~ delayed + delayed:uoi_z + spell_category + seniority + firm FE + NAICS2 FE
# OLS, firm-clustered SEs, mid-career spells only.
# NOTE: mid_career is dropped -- the sample IS mid-career spells only, so it has
# zero within-sample variation and would be collinear with the intercept.
# =====================================================================
uoi_lookup = uoi.set_index("company_id")["UOI_v2"]
reg_df = vel_mid.copy()
reg_df["uoi_z"] = reg_df.company_id.map(uoi_lookup)
reg_df["naics2"] = reg_df["naics2"].astype(str)
reg_df["company_id"] = reg_df["company_id"].astype(str)
reg_df["spell_category"] = pd.Categorical(reg_df.spell_category,
                                           categories=["lateral_or_demotion", "promoted", "open", "ended_no_promotion"])
n_reg = len(reg_df)
print(f"\nregression sample (mid-career spells): {n_reg}")

# NOTE: uoi_z is firm-invariant (one value per company_id) so a standalone
# uoi_z main effect is perfectly collinear with the firm FE and gets absorbed
# by it -- only the delayed:uoi_z interaction retains within-firm variation
# (delayed still varies spell-to-spell within a firm). Formula matches the
# requested "delayed + delayed:uoi_z" exactly, omitting the redundant bare
# uoi_z term rather than letting `*` silently add it back in and produce a
# degenerate (rank-deficient) fit.
model = smf.ols(
    "exit ~ delayed + delayed:uoi_z + C(spell_category) + seniority + C(company_id) + C(naics2)",
    data=reg_df
)
result = model.fit(cov_type="cluster", cov_kwds={"groups": reg_df["company_id"]})

# print only the substantive coefficients (suppress the firm/NAICS2 FE dummies)
coef_table = result.summary2().tables[1]
keep_rows = [r for r in coef_table.index if not r.startswith("C(company_id)") and not r.startswith("C(naics2)")]
substantive = coef_table.loc[keep_rows]
print("\n=== Descriptive regression: exit ~ delayed*uoi_z + spell_category + seniority + firm FE + NAICS2 FE ===")
print("(OLS, firm-clustered SEs, mid-career spells only -- SANITY CHECK, NOT a final result)")
print(f"N = {int(result.nobs)}, R2 = {result.rsquared:.4f}, firm FE: 26 levels, NAICS2 FE: {reg_df.naics2.nunique()} levels")
print(substantive.to_string())

substantive.to_csv(f"{OUT_DIR}/descriptive_regression_v2_coefs.csv")
with open(f"{OUT_DIR}/descriptive_regression_v2_summary.txt", "w") as f:
    f.write(str(result.summary()))
print(f"saved {OUT_DIR}/descriptive_regression_v2_coefs.csv and _summary.txt")
