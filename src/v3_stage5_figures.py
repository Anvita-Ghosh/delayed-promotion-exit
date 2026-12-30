"""v3 Stage 5: deck-ready figures, outputs/figures/v3/.
Style: white background, one accent colour (blue; orange only for the
delayed-vs-on-time contrast in charts 7-8), 16:9-friendly, font>=12, 200dpi,
sample size stated in every subtitle.
"""
import duckdb
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

OUT_DIR = "data/processed"
FIG_DIR = "outputs/figures/v3"
REV_DIR = "data/raw/Dataset for PE - Employee Reviews"
IT_DIR = "data/raw/data for PE Course - IT"

BLUE, ORANGE = "#2a78d6", "#eb6834"
WHITE = "#ffffff"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"
RED = "#e34948"

plt.rcParams.update({
    "figure.facecolor": WHITE, "axes.facecolor": WHITE, "savefig.facecolor": WHITE,
    "text.color": INK, "axes.edgecolor": BASELINE, "axes.labelcolor": INK_SECONDARY,
    "xtick.color": INK_MUTED, "ytick.color": INK_MUTED, "grid.color": GRIDLINE,
    "font.family": "sans-serif", "font.size": 12, "axes.titlesize": 16,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
})

def subtitle(fig, ax, title, sub):
    fig.suptitle(title, x=0.02, y=0.97, ha="left", fontsize=16, fontweight="bold")
    ax.set_title(sub, loc="left", fontsize=12, fontweight="normal", color=INK_SECONDARY, pad=12)

con = duckdb.connect()
spells = pd.read_parquet(f"{OUT_DIR}/spells_v3.parquet")
uoi = pd.read_csv(f"{OUT_DIR}/uoi_v3.csv")
crosswalk = pd.read_csv(f"{OUT_DIR}/crosswalk_v3.csv")
firm_totals = crosswalk.groupby(["firm_key", "review_name", "review_count"], as_index=False).n_users.sum()
mid = pd.read_parquet(f"{OUT_DIR}/analysis_sample_v3.parquet")

# =========================================================
# 1. sample_funnel.png
# =========================================================
n_total_spells = 41837076
n_analysis_firms = con.sql(f"""
    SELECT COUNT(*) FROM '{IT_DIR}/06c_it_positions.parquet' p
    JOIN read_csv_auto('{OUT_DIR}/crosswalk_v3.csv') c ON p.rcid = c.rcid
""").fetchone()[0]
n_2010_2024 = con.sql(f"""
    SELECT COUNT(*) FROM '{IT_DIR}/06c_it_positions.parquet' p
    JOIN read_csv_auto('{OUT_DIR}/crosswalk_v3.csv') c ON p.rcid = c.rcid
    WHERE TRY_CAST(p.startdate AS DATE) >= DATE '2010-01-01' AND TRY_CAST(p.startdate AS DATE) <= DATE '2024-05-01'
""").fetchone()[0]
n_valid_tig = len(spells)
n_mid = len(mid)

funnel = [
    ("All IT-panel spells", n_total_spells),
    ("At analysis-set firms (127)", n_analysis_firms),
    ("2010-01-01 to 2024-05-01 window", n_2010_2024),
    ("Valid time-in-grade (>=1 month)", n_valid_tig),
    ("Mid-career (6-15 yrs experience)", n_mid),
]
print("sample funnel:", funnel)

fig, ax = plt.subplots(figsize=(12.8, 7.2))
labels = [f[0] for f in funnel][::-1]
values = [f[1] for f in funnel][::-1]
bars = ax.barh(labels, values, color=BLUE, height=0.55)
for b, v in zip(bars, values):
    ax.text(b.get_width() * 1.01, b.get_y() + b.get_height() / 2, f"{v:,}", va="center", fontsize=12, color=INK)
ax.set_xscale("log")
ax.set_xlabel("Spells (log scale)")
subtitle(fig, ax, "Sample construction funnel",
         f"From {n_total_spells:,} raw IT-panel spells to {n_mid:,} mid-career analysis spells")
fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig(f"{FIG_DIR}/sample_funnel.png", dpi=200)
plt.close(fig)
print("saved sample_funnel.png")

# =========================================================
# 2. firms_by_users.png
# =========================================================
top25 = firm_totals.sort_values("n_users", ascending=False).head(25).sort_values("n_users")
fig, ax = plt.subplots(figsize=(12.8, 7.2))
bars = ax.barh(top25.firm_key, top25.n_users, color=BLUE, height=0.6)
for b, rc in zip(bars, top25.review_count):
    ax.text(b.get_width() * 1.01, b.get_y() + b.get_height() / 2, f"{rc:,} reviews",
            va="center", fontsize=10.5, color=INK_MUTED)
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1e6:.1f}M" if x >= 1e6 else f"{x/1e3:.0f}K"))
ax.set_xlabel("IT-panel users")
subtitle(fig, ax, "Top 25 firms by headcount",
         f"{len(firm_totals)} analysis-set firms total, {firm_totals.n_users.sum():,} users covered")
fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig(f"{FIG_DIR}/firms_by_users.png", dpi=200)
plt.close(fig)
print("saved firms_by_users.png")

# =========================================================
# 3. time_in_grade_by_seniority.png
# =========================================================
tig_stats = spells.groupby("seniority")["time_in_grade_months"].agg(
    median="median", q25=lambda s: s.quantile(0.25), q75=lambda s: s.quantile(0.75), n="count"
).reset_index()
print(tig_stats)

fig, ax = plt.subplots(figsize=(12.8, 7.2))
ax.fill_between(tig_stats.seniority, tig_stats.q25, tig_stats.q75, color=BLUE, alpha=0.18, label="IQR")
ax.plot(tig_stats.seniority, tig_stats["median"], color=BLUE, linewidth=2.5, marker="o", markersize=7)
for _, r in tig_stats.iterrows():
    ax.text(r.seniority, r["median"] + 1.5, f"{r['median']:.0f}mo", ha="center", fontsize=10.5, color=INK)
ax.set_xlabel("Seniority level")
ax.set_ylabel("Months (time-in-grade)")
ax.set_xticks(tig_stats.seniority)
subtitle(fig, ax, "Time-in-grade by seniority level",
         f"Median with IQR band, N={len(spells):,} scored spells")
fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig(f"{FIG_DIR}/time_in_grade_by_seniority.png", dpi=200)
plt.close(fig)
print("saved time_in_grade_by_seniority.png")

# =========================================================
# 4. velocity_by_firm.png
# =========================================================
top15_firms = firm_totals.sort_values("n_users", ascending=False).head(15).firm_key.tolist()
plot_df = spells[spells.firm_key.isin(top15_firms)].copy()
order = [f for f in top15_firms if f in plot_df.firm_key.unique()]
order = plot_df.groupby("firm_key")["velocity_z"].median().reindex(order).sort_values().index

fig, ax = plt.subplots(figsize=(12.8, 7.2))
box_data = [plot_df.loc[plot_df.firm_key == f, "velocity_z"].clip(-3, 4) for f in order]
ax.boxplot(box_data, vert=False, patch_artist=True, widths=0.6,
           medianprops=dict(color=INK, linewidth=2),
           boxprops=dict(facecolor=BLUE, edgecolor=BLUE, alpha=0.55, linewidth=1.2),
           whiskerprops=dict(color=INK_MUTED, linewidth=1), capprops=dict(color=INK_MUTED, linewidth=1),
           flierprops=dict(marker="o", markersize=2, markerfacecolor=INK_MUTED, markeredgecolor="none", alpha=0.3))
ax.set_yticks(range(1, len(order) + 1))
ax.set_yticklabels(order, fontsize=11)
ax.axvline(0, color=BASELINE, linewidth=1)
ax.axvline(1, color=RED, linewidth=1, linestyle="--", alpha=0.7)
ax.set_xlabel("Promotion-velocity z-score")
subtitle(fig, ax, "Promotion velocity across the 15 largest firms",
         f"Red dashed = delayed cutoff (z=1); N={len(plot_df):,} spells")
fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig(f"{FIG_DIR}/velocity_by_firm.png", dpi=200)
plt.close(fig)
print("saved velocity_by_firm.png")

# =========================================================
# 5. delayed_share_by_firm.png
# =========================================================
firm_delayed = spells.groupby("firm_key").agg(n=("delayed", "size"), share_delayed=("delayed", "mean")).reset_index()
firm_delayed = firm_delayed[firm_delayed.n >= 200].sort_values("share_delayed")
overall_mean = spells["delayed"].mean()

fig, ax = plt.subplots(figsize=(12.8, 18))
bars = ax.barh(firm_delayed.firm_key, firm_delayed.share_delayed, color=BLUE, height=0.65)
ax.axvline(overall_mean, color=RED, linewidth=1.2, linestyle="--")
ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
ax.set_xlabel("Share of spells flagged Delayed (z > 1)")
ax.tick_params(axis="y", labelsize=9)
subtitle(fig, ax, "Delayed-promotion share by firm",
         f"Firms with >=200 scored spells ({len(firm_delayed)}); red dashed = overall mean ({overall_mean:.0%})")
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(f"{FIG_DIR}/delayed_share_by_firm.png", dpi=200)
plt.close(fig)
print("saved delayed_share_by_firm.png")

# =========================================================
# 6. uoi_ranking.png
# =========================================================
uoi_sorted = uoi.sort_values("UOI")
colors = [RED if v > 0 else BLUE for v in uoi_sorted.UOI]

fig, ax = plt.subplots(figsize=(12.8, 22))
ax.barh(uoi_sorted.firm_key, uoi_sorted.UOI, color=colors, height=0.6, alpha=0.85, zorder=2)
comp_cols = ["z_neg_promo_rating", "z_neg_job_security", "z_dislike_keyword_share", "z_nonpromoted_exit_rate"]
comp_labels = ["Promotion rating (neg)", "Job security rating (neg)", "Dislike keywords", "Non-promoted exit rate"]
markers = ["o", "s", "^", "D"]
for col, lab, mk in zip(comp_cols, comp_labels, markers):
    ax.scatter(uoi_sorted[col], uoi_sorted.firm_key, marker=mk, s=18, color=INK, alpha=0.5, zorder=3, label=lab)
ax.axvline(0, color=BASELINE, linewidth=1, zorder=1)
ax.set_xlabel("UOI (standardized) and its 4 components")
ax.tick_params(axis="y", labelsize=8.5)
ax.legend(frameon=False, loc="lower right", fontsize=9.5, markerscale=1.3)
subtitle(fig, ax, "Up-or-Out Index ranking across 127 firms",
         "Bars = UOI (equal-weight mean); markers = the 4 standardized components")
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(f"{FIG_DIR}/uoi_ranking.png", dpi=200)
plt.close(fig)
print("saved uoi_ranking.png")

# =========================================================
# 7. exit_by_delayed_x_uoi.png
# =========================================================
grp = mid.groupby(["uoi_tercile", "delayed"], observed=True).agg(
    n=("exit_24m", "size"), rate=("exit_24m", "mean")
).reset_index()
print(grp)
tercile_order = ["Low", "Mid", "High"]
fig, ax = plt.subplots(figsize=(12.8, 7.2))
x = np.arange(len(tercile_order))
width = 0.35
for i, d in enumerate([0, 1]):
    vals = [grp.loc[(grp.uoi_tercile == t) & (grp.delayed == d), "rate"].values for t in tercile_order]
    vals = [v[0] if len(v) else np.nan for v in vals]
    ns = [grp.loc[(grp.uoi_tercile == t) & (grp.delayed == d), "n"].values for t in tercile_order]
    ns = [v[0] if len(v) else 0 for v in ns]
    color = BLUE if d == 0 else ORANGE
    bars = ax.bar(x + (i - 0.5) * width, vals, width, label="On-time" if d == 0 else "Delayed", color=color)
    for b, n in zip(bars, ns):
        if not np.isnan(b.get_height()):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.002, f"n={n:,}",
                    ha="center", fontsize=10, color=INK_MUTED)
ax.set_xticks(x)
ax.set_xticklabels([f"{t} UOI" for t in tercile_order])
ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
ax.set_ylabel("Exit-within-24-months rate")
ax.legend(frameon=False, loc="upper left")
subtitle(fig, ax, "Exit (24-month window) by Delayed x UOI tercile",
         f"Mid-career spells only, N={len(mid):,}")
fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig(f"{FIG_DIR}/exit_by_delayed_x_uoi.png", dpi=200)
plt.close(fig)
print("saved exit_by_delayed_x_uoi.png")

# =========================================================
# 8. exit_by_delayed_x_category.png
# =========================================================
grp2 = mid.groupby(["spell_category", "delayed"], observed=True).agg(
    n=("exit_24m", "size"), rate=("exit_24m", "mean")
).reset_index()
print(grp2)
cat_order = ["promoted", "lateral_or_demotion", "open", "ended_no_promotion"]
fig, ax = plt.subplots(figsize=(12.8, 7.2))
x = np.arange(len(cat_order))
for i, d in enumerate([0, 1]):
    vals = [grp2.loc[(grp2.spell_category == c) & (grp2.delayed == d), "rate"].values for c in cat_order]
    vals = [v[0] if len(v) else np.nan for v in vals]
    ns = [grp2.loc[(grp2.spell_category == c) & (grp2.delayed == d), "n"].values for c in cat_order]
    ns = [v[0] if len(v) else 0 for v in ns]
    color = BLUE if d == 0 else ORANGE
    bars = ax.bar(x + (i - 0.5) * width, vals, width, label="On-time" if d == 0 else "Delayed", color=color)
    for b, n in zip(bars, ns):
        if not np.isnan(b.get_height()):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005, f"n={n:,}",
                    ha="center", fontsize=9.5, color=INK_MUTED)
ax.set_xticks(x)
ax.set_xticklabels(cat_order, fontsize=11)
ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
ax.set_ylabel("Exit-within-24-months rate")
ax.legend(frameon=False, loc="upper left")
subtitle(fig, ax, "Exit (24-month window) by Delayed x spell category",
         f"Mid-career spells only, N={len(mid):,}")
fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig(f"{FIG_DIR}/exit_by_delayed_x_category.png", dpi=200)
plt.close(fig)
print("saved exit_by_delayed_x_category.png")

# =========================================================
# 9. review_volume_by_year.png
# =========================================================
cw_ids = tuple(pd.read_csv(f"{OUT_DIR}/crosswalk_v3.csv").company_id.unique().tolist())
vol = con.sql(f"""
    SELECT EXTRACT(year FROM review_date) AS year, COUNT(*) AS n_reviews
    FROM read_csv_auto('{REV_DIR}/All_rev_combined.csv')
    WHERE company_id IN {cw_ids}
    GROUP BY 1 ORDER BY 1
""").df()
print(vol)

fig, ax = plt.subplots(figsize=(12.8, 7.2))
ax.bar(vol.year, vol.n_reviews, color=BLUE, width=0.65)
ax.set_ylabel("Reviews per year")
ax.set_xticks(vol.year)
subtitle(fig, ax, "Review volume by year", f"Across the 127 analysis-set firms, total N={vol.n_reviews.sum():,}")
fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig(f"{FIG_DIR}/review_volume_by_year.png", dpi=200)
plt.close(fig)
print("saved review_volume_by_year.png")

# =========================================================
# 10. rating_promotions_dist.png
# =========================================================
top5_firms = firm_totals.sort_values("n_users", ascending=False).head(5)
# NOTE: crosswalk_v3.csv is rcid-level (many rcids share one company_id, e.g. TCS
# has 149 rcid rows) -- joining reviews directly against it fans out every review
# once per matching rcid row. Join against a DISTINCT company_id list instead,
# and key on review_id (not company_id+rating) so no real review gets collapsed.
ratings = con.sql(f"""
    SELECT r.review_id, r.company_id, r.rating_promotions
    FROM read_csv_auto('{REV_DIR}/All_rev_combined.csv') r
    JOIN (SELECT DISTINCT company_id FROM read_csv_auto('{OUT_DIR}/crosswalk_v3.csv')) c
      ON r.company_id = c.company_id
    WHERE r.rating_promotions != 0
""").df()
pooled = ratings.rating_promotions
print(f"pooled rating_promotions (excl 0): n={len(pooled)}, mean={pooled.mean():.2f}")

fig, axes = plt.subplots(1, 2, figsize=(12.8, 7.2))
bins = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
axes[0].hist(pooled, bins=bins, color=BLUE, rwidth=0.8)
axes[0].set_xticks([1, 2, 3, 4, 5])
axes[0].set_xlabel("rating_promotions")
axes[0].set_ylabel("Reviews")
axes[0].set_title(f"Pooled, all 127 firms (N={len(pooled):,})", loc="left", fontsize=12, color=INK_SECONDARY)

for _, r in top5_firms.iterrows():
    cid = crosswalk.loc[crosswalk.firm_key == r.firm_key, "company_id"].iloc[0]
    sub = ratings[ratings.company_id == cid].rating_promotions
    axes[1].hist(sub, bins=bins, histtype="step", linewidth=2, label=f"{r.firm_key} (n={len(sub):,})")
axes[1].set_xticks([1, 2, 3, 4, 5])
axes[1].set_xlabel("rating_promotions")
axes[1].legend(frameon=False, fontsize=9)
axes[1].set_title("Top-5 firms by headcount", loc="left", fontsize=12, color=INK_SECONDARY)

fig.suptitle("Distribution of rating_promotions (0 excluded)", x=0.02, y=0.99, ha="left", fontsize=16, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig(f"{FIG_DIR}/rating_promotions_dist.png", dpi=200)
plt.close(fig)
print("saved rating_promotions_dist.png")
