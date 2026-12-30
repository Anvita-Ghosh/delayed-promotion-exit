"""Step 6: EDA figures for the mid-sem deck, saved to outputs/figures/ at 200 dpi."""
import duckdb
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

OUT_DIR = "data/processed"
FIG_DIR = "outputs/figures"
REV_DIR = "data/raw/Dataset for PE - Employee Reviews"

# ---- palette (dataviz skill reference instance, light mode) ----
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"
)
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"
NEUTRAL_MID = "#f0efec"

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "text.color": INK,
    "axes.edgecolor": BASELINE,
    "axes.labelcolor": INK_SECONDARY,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "grid.color": GRIDLINE,
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

con = duckdb.connect()
naics_labels = pd.read_csv(f"{OUT_DIR}/naics2_labels.csv", dtype={"naics2": str})
def short_label(row):
    desc = row["naics_description"]
    desc = desc if len(desc) <= 38 else desc[:38].rsplit(" ", 1)[0] + "…"
    return f'{row["naics2"]} – {desc}'

naics_labels["label"] = naics_labels.apply(short_label, axis=1)
label_map = dict(zip(naics_labels.naics2, naics_labels.label))

velocity = con.sql(f"SELECT * FROM read_parquet('{OUT_DIR}/promotion_velocity.parquet')").df()
velocity["naics2"] = velocity["naics2"].astype(str)
velocity["sector_label"] = velocity["naics2"].map(label_map).fillna(velocity["naics2"])

# =========================================================
# Figure 1: promotion-velocity distribution by NAICS sector
# =========================================================
sector_counts = velocity.groupby("sector_label")["velocity_z"].count()
keep_sectors = sector_counts[sector_counts >= 30].index
plot_df = velocity[velocity.sector_label.isin(keep_sectors)].copy()
order = plot_df.groupby("sector_label")["velocity_z"].median().sort_values().index

fig, ax = plt.subplots(figsize=(11.5, 6.5))
box_data = [plot_df.loc[plot_df.sector_label == s, "velocity_z"].clip(-3, 6) for s in order]
bp = ax.boxplot(box_data, vert=False, patch_artist=True, widths=0.6,
                 medianprops=dict(color=INK, linewidth=2),
                 boxprops=dict(facecolor=BLUE, edgecolor=BLUE, alpha=0.55, linewidth=1.2),
                 whiskerprops=dict(color=INK_MUTED, linewidth=1),
                 capprops=dict(color=INK_MUTED, linewidth=1),
                 flierprops=dict(marker="o", markersize=2, markerfacecolor=INK_MUTED,
                                  markeredgecolor="none", alpha=0.3))
ax.set_yticks(range(1, len(order) + 1))
ax.set_yticklabels(order, fontsize=9)
ax.axvline(0, color=BASELINE, linewidth=1, linestyle="-")
ax.axvline(1, color=RED, linewidth=1, linestyle="--", alpha=0.7)
ax.set_xlabel("Promotion-velocity z-score (time-to-promotion vs. NAICS2 × seniority benchmark)")
ax.set_xlim(-3, 6)
fig.suptitle("Promotion velocity by sector", x=0.02, y=0.97, ha="left", fontsize=14, fontweight="bold")
ax.set_title("Sectors with ≥30 promoted/open spells at the 14 crosswalk-matched firms · "
              "red dashed line = z=1 delayed cutoff",
              loc="left", fontsize=9.5, fontweight="normal", color=INK_SECONDARY, pad=14)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(f"{FIG_DIR}/promotion_velocity_by_sector.png", dpi=200)
plt.close(fig)
print("saved promotion_velocity_by_sector.png")

# =========================================================
# Figure 2: share delayed by sector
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
ax.set_xlabel("Share of spells flagged Delayed (z > 1)")
fig.suptitle("Delayed-promotion share by sector", x=0.02, y=0.97, ha="left", fontsize=14, fontweight="bold")
ax.set_title(f"Sectors with ≥30 promoted/open spells at the 14 crosswalk-matched firms · "
              f"red dashed line = overall average ({overall_share:.0%})",
              loc="left", fontsize=9.5, fontweight="normal", color=INK_SECONDARY, pad=14)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(f"{FIG_DIR}/delayed_share_by_sector.png", dpi=200)
plt.close(fig)
print("saved delayed_share_by_sector.png")

# =========================================================
# Figure 3: UOI distribution across firms
# =========================================================
uoi = pd.read_csv(f"{OUT_DIR}/uoi_by_firm.csv").sort_values("UOI_v0")
colors = [RED if v > 0 else BLUE for v in uoi.UOI_v0]

fig, ax = plt.subplots(figsize=(11, 5.5))
ax.barh(uoi.company_name, uoi.UOI_v0, color=colors, height=0.6)
ax.axvline(0, color=BASELINE, linewidth=1)
ax.set_xlabel("UOI v0 (standardized, mean 0 / sd 1 across the 14 firms)")
fig.suptitle("Up-or-Out Index across the 14 crosswalk-matched firms", x=0.02, y=0.97,
             ha="left", fontsize=14, fontweight="bold")
ax.set_title("Higher = more promotion-pressure/forced-exit signal in reviews + higher non-promoted exit rate",
              loc="left", fontsize=9.5, fontweight="normal", color=INK_SECONDARY, pad=14)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(f"{FIG_DIR}/uoi_distribution_by_firm.png", dpi=200)
plt.close(fig)
print("saved uoi_distribution_by_firm.png")

# =========================================================
# Figure 4: exit rate by delayed x UOI tercile (mid-career only)
# =========================================================
midcareer = pd.read_csv(f"{OUT_DIR}/midcareer.csv")
mid_users = set(midcareer.loc[midcareer.mid_career == 1, "user_id"])

uoi["uoi_tercile"] = pd.qcut(uoi.UOI_v0, 3, labels=["Low", "Mid", "High"])
uoi_tercile_map = dict(zip(uoi.company_id, uoi.uoi_tercile))

vel_mid = velocity[velocity.user_id.isin(mid_users)].copy()
vel_mid["uoi_tercile"] = vel_mid.company_id.map(uoi_tercile_map)
n_before = len(velocity)
n_mid = len(vel_mid)
print(f"velocity rows: {n_before}, mid-career subset: {n_mid}")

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
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"n={n:,}",
                    ha="center", fontsize=7.5, color=INK_MUTED)
ax.set_xticks(x)
ax.set_xticklabels([f"{t} UOI" for t in tercile_order])
ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
ax.set_ylabel("Exit rate")
ax.set_title("Exit rate by Delayed × UOI tercile (mid-career workers only)", loc="left")
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/exit_rate_delayed_x_uoi_tercile.png", dpi=200)
plt.close(fig)
print("saved exit_rate_delayed_x_uoi_tercile.png")

# =========================================================
# Figure 5: review-volume-over-time (14 crosswalk firms)
# =========================================================
crosswalk = pd.read_csv(f"{OUT_DIR}/crosswalk.csv")
cw_ids = tuple(crosswalk.company_id.tolist())
vol = con.sql(f"""
    SELECT date_trunc('quarter', review_date) AS quarter, COUNT(*) AS n_reviews
    FROM read_csv_auto('{REV_DIR}/All_rev_combined.csv')
    WHERE company_id IN {cw_ids}
    GROUP BY 1 ORDER BY 1
""").df()
print(vol.tail())

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(vol.quarter, vol.n_reviews, color=BLUE, linewidth=2)
ax.fill_between(vol.quarter, vol.n_reviews, color=BLUE, alpha=0.08)
ax.set_ylabel("Reviews per quarter")
ax.set_title("Review volume over time — 14 crosswalk-matched firms", loc="left")
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/review_volume_over_time.png", dpi=200)
plt.close(fig)
print("saved review_volume_over_time.png")
