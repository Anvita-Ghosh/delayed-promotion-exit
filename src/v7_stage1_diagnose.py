"""v7 Stage 1: reproduction check + diagnosis of b1 ~ -34 pp (A1-A7) + pre-registered primary-design rule.
Output: outputs/v7/tables/v7_A_diagnostics.xlsx, outputs/v7/logs/primary_design.json."""
import sys, time
sys.path.insert(0, "src")
from v7_common import *
from v5_reg import SPECS, formula_terms

Tee("stage1_diagnose")
t0 = time.time()
cdb = con("8GB")
REPS = 9999

# ================================================================================================ reproduction
hdr("0. Reproduction check: cell (a), P75, H = 24, columns 1-6 (v5/v6 code)")
base = load_base()
for _c in ["startdate", "enddate", "spell_end", "firm_exit_date", "career_start"]:
    base[_c] = pd.to_datetime(base[_c])
rep = []
for col in COLS:
    d = make_sample(base, "A", 75, 24, SPECS[col]["uoi"])
    f = ols(d, formula_terms(col))
    b1, s1, p1 = coef(f, "delayed"); b2, s2, _ = coef(f, "delayed_x_uoi"); b3, s3, p3 = coef(f, "uoi")
    rep.append({"column": COL_LABEL[col], "b1": b1, "se_b1": s1, "b2": b2, "se_b2": s2, "b3": b3, "N": f.n, "firms": f.G,
                "p_b2_onesided": p_one_sided_pos(f, "delayed_x_uoi")})
rep = pd.DataFrame(rep); print(rep.round(3).to_string(index=False))
c5 = rep.iloc[4]
ok = check("reproduction: column 5 cell (a) b1 = -33.678, b2 = +4.234, N = 10,275, 115 firms",
           round(c5.b1, 3) == -33.678 and round(c5.b2, 3) == 4.234 and c5.N == 10275 and c5.firms == 115,
           f"b1 = {c5.b1:.3f}, b2 = {c5.b2:+.3f}, N = {c5.N:,}, firms = {c5.firms}")
if not ok:
    sys.exit("reproduction failed - stop")
rep.attrs["desc"] = "Reproduction of v6 cell (a), P75, H = 24, columns 1-6 (v5/v6 estimation code, unchanged)."

# ================================================================================================ sample + extras
full = load_full()
d0 = make_sample(base, "A", 75, 24, "UOI_hat")
n0 = len(d0)
extra = full[["spell_id", "spell_category", "next_startdate_global", "next_startdate_firm", "stay_next_startdate", "ord_in_user",
              "stay_no", "stay_last_ord", "last_in_stay", "open_v6", "open_current", "t_A_q75"]]
d = merge_log(d0, extra, "left", "spell_id", "D0 sample (a) <- full-extract stay fields")
assert len(d) == n0 and d.t_A_q75.notna().all()
d["t"] = d.t_A_q75
users = cdb.sql(f"SELECT user_id, numconnections FROM '{RAW_USERS}'").df()
d = merge_log(d, users, "left", "user_id", "D0 sample <- users.numconnections")
cdb.register("smp_users", d[["user_id"]].drop_duplicates())
last = cdb.sql(f"SELECT b.user_id, MAX(b.startdate) last_record_start FROM '{BASE}' b JOIN smp_users USING (user_id) GROUP BY 1").df()
d = merge_log(d, last, "left", "user_id", "D0 sample <- latest position start per user (any employer)")
assert len(d) == n0
d["last_record_start"] = pd.to_datetime(d.last_record_start)
d["prior_positions"] = d.ord_in_user - 1
d["prior_stays"] = d.stay_no - 1
d["months_since_move"] = np.where(d.delayed == 0, month_diff(d.spell_end, d.t).clip(lower=0), 0.0)

# exit types: v6 stage-1 logic (internal move = a later spell in the same stay starting in (t, t + 24])
smp = d[["spell_id", "user_id", "startdate", "tq_A_q75", "stay_no"]].copy()
cdb.register("smp", smp)
inner = cdb.sql(f"""WITH u AS (SELECT DISTINCT user_id FROM smp)
   SELECT s.spell_id, MAX(CASE WHEN o.startdate > s.startdate + TO_MONTHS(CAST(s.tq_A_q75 AS INTEGER))
          AND o.startdate <= s.startdate + TO_MONTHS(CAST(s.tq_A_q75 AS INTEGER) + 24) THEN 1 ELSE 0 END) internal_move
   FROM smp s LEFT JOIN (SELECT b.user_id, b.stay_no, b.startdate FROM '{BASE}' b JOIN u USING (user_id) WHERE b.firm_key IS NOT NULL) o
     ON o.user_id = s.user_id AND o.stay_no = s.stay_no GROUP BY 1""").df()
d = merge_log(d, inner, "left", "spell_id", "D0 sample <- internal moves in (t, t+24]")
assert len(d) == n0
ex = d.exit > 0
fx = d.firm_exit_date; nx = d.stay_next_startdate
d["type"] = np.select([ex & nx.notna() & (nx <= fx + pd.DateOffset(months=6)), ex, (~ex) & (d.internal_move == 1)],
                      ["exit_to_other_employer_within_6m", "exit_with_gap_or_no_next_job", "stayed_with_internal_move"], "stayed_no_move")
TYPES = ["exit_to_other_employer_within_6m", "exit_with_gap_or_no_next_job", "stayed_with_internal_move", "stayed_no_move"]
d["cat"] = d.spell_category.map({"open": "open", "promoted": "promoted", "lateral_or_demotion": "lateral",
                                 "ended_no_promotion": "ended without promotion"})
d.loc[(d.cat == "open") & ~d.open_current, "cat"] = "open (no end date, later job elsewhere)"
d.loc[(d.cat == "open") & d.open_current, "cat"] = "open (current at cut-off)"

# ================================================================================================ A1
hdr("A1. Sample anatomy, cell (a) at-risk sample: Delayed x spell category")
def anat(g):
    r = {"N": len(g), "share_of_sample": len(g) / len(d), "mean_exit_pp": g.exit.mean()}
    for ty in TYPES:
        r[f"share_{ty}"] = (g.type == ty).mean()
    r["median_months_start_to_t"] = g.tq_A_q75.median(); r["mean_months_start_to_t"] = g.tq_A_q75.mean()
    mt = month_diff(g.spell_end, g.t)
    r["median_months_spell_end_to_t"] = mt.median(); r["mean_months_spell_end_to_t"] = mt.mean()
    r["median_numconnections"] = g.numconnections.median()
    r["share_with_later_position_record"] = (g.last_record_start > g.startdate).mean()
    r["median_prior_positions"] = g.prior_positions.median()
    return pd.Series(r)
A1 = d.groupby(["delayed", "cat"]).apply(anat).reset_index()
A1 = pd.concat([A1, d.groupby("delayed").apply(anat).reset_index().assign(cat="all"),
                anat(d).to_frame().T.assign(delayed="all", cat="all")], ignore_index=True)
A1["delayed"] = A1.delayed.astype(str).str.replace(".0", "", regex=False)
print(A1[["delayed", "cat", "N", "share_of_sample", "mean_exit_pp", "median_months_start_to_t", "median_months_spell_end_to_t",
          "median_numconnections"]].round(2).to_string(index=False))
A1.attrs["desc"] = ("Rows = Delayed (0/1) x spell category (v4 spell_category; 'open' split by whether a later job exists). Months from spell end "
                    "to t: positive = spell ended before t (Delayed = 0), negative = ended after t. Exit types follow v6 exit_type_shares.csv.")
o = d[d.cat == "open (current at cut-off)"]
check("open spells (current at cut-off) are all Delayed = 1", (o.delayed == 1).all(), f"n = {len(o):,}")
n_open_exit = int((o.exit > 0).sum())
check("open spells (current at cut-off): Exit = 0 for >= 99% (prompt: 'all Exit = 0 by construction')", (o.exit == 0).mean() >= 0.99,
      f"{n_open_exit} of {len(o):,} carry an exit via another spell of the same stay (v4 stay construction, see A3_stay_exit_bug)")

# ================================================================================================ A2
hdr("A2. Right-censoring: b1 and b2 under sample restrictions (columns 4 and 5)")
COLX = {"col4": "(4) + industry FE", "col5": "(5) + firm FE"}
def est(dd, variant, extra=(), cols=("col4", "col5"), wild=True, group=""):
    rows = []
    for col in cols:
        if len(dd) < 200 or dd.firm_key.nunique() < 20 or dd.delayed.nunique() < 2:
            rows.append({"group": group, "variant": variant, "column": COLX[col], "N": len(dd), "firms": dd.firm_key.nunique(),
                         "status": "not estimated (N < 200, < 20 firms or no variation in Delayed)"}); continue
        f = ols(dd, formula_terms(col, extra))
        b1, s1, p1 = coef(f, "delayed"); b2, s2, _ = coef(f, "delayed_x_uoi")
        rows.append({"group": group, "variant": variant, "column": COLX[col], "N": f.n, "firms": f.G, "delayed_share": dd.delayed.mean(),
                     "mean_exit_pp": dd.exit.mean(), "b1": b1, "se_b1": s1, "p_b1": p1, "b2": b2, "se_b2": s2,
                     "p_b2_onesided": p_one_sided_pos(f, "delayed_x_uoi"),
                     "p_b2_wild_onesided": wild_bootstrap(f, "delayed_x_uoi", REPS, SEED, "pos") if wild else np.nan, "status": "ok"})
    return rows
A2 = []
A2 += est(d, "(i) full at-risk sample (D0)")
A2 += est(d[~d.open_v6], "(ii) excluding open spells (v6 flag: no end date, spell runs to cut-off)")
A2 += est(d[d.enddate.notna()], "(iii) closed spells with the spell end date observed (end date not missing / not imputed)")
for cat in ["promoted", "lateral"]:
    A2 += est(d[(d.delayed == 1) | (d.cat == cat)], f"(v) Delayed = 0 group restricted to '{cat}' spells (all Delayed = 1 kept)")
A2 += est(d[~d.open_current], "(vi) extra: excluding only spells current at the cut-off (no end date, no later job)")
stay_open = d.firm_exit == 0
A2 += est(d[~stay_open], "(vii) extra, symmetric: excluding every spell whose stay at the firm is still open at the cut-off (both groups)")
A2 += est(d, "(viii) extra: + months since the move at t (Delayed = 0 only)", extra=["months_since_move"])
A2 += est(d, "(ix) extra: + prior mobility (prior positions, prior employer stays; pre-determined)", extra=["prior_positions", "prior_stays"])
# ---- D0c: the v6 design (estimation-window spells, same thresholds, H = 24) with the CORRECTED stay exit (v7 bug fix)
fullE = full[full.estimation == 1]
dc = make_sample(fullE[fullE.in7_A_q75 == 1], "A", 75, 24, "UOI_hat", exit_col="exit7_A_q75", at_risk=False).copy()
dc["t"] = dc.t_A_q75
dc["months_since_move"] = np.where(dc.delayed == 0, month_diff(dc.spell_end, dc.t).clip(lower=0), 0.0)
dc["prior_positions"] = dc.ord_in_user - 1; dc["prior_stays"] = dc.stay_no - 1
check("D0c: no sample spell has a corrected exit date on or before t",
      not (dc.firm_exit_date_c.notna() & (dc.firm_exit_date_c <= dc.t)).any())
A2 += est(dc, "(x) D0c: v6 design with the corrected stay exit (v4 ARG_MAX bug fixed); same window, thresholds, at-risk rule")
A2 += est(dc, "(xi) D0c + months since the move at t", extra=["months_since_move"])
A2 += est(dc, "(xii) D0c + prior mobility", extra=["prior_positions", "prior_stays"])
A2 += est(dc[~dc.open_v6], "(xiii) D0c excluding open spells (outcome-conditioned, for comparison)")
A2 += est(d[d.t <= pd.Timestamp("2021-12-31")], "(xiv) D0 with t <= 2021-12 (exit window ends >= 28 months before the cut-off)")
A2 += est(dc[dc.t <= pd.Timestamp("2021-12-31")], "(xv) D0c with t <= 2021-12 (exit window ends >= 28 months before the cut-off)")
A2 = pd.DataFrame(A2)
print(A2[["variant", "column", "N", "firms", "b1", "se_b1", "b2", "p_b2_onesided", "p_b2_wild_onesided"]].round(3).to_string(index=False))
A2.attrs["desc"] = "D0 re-estimated under censoring / composition restrictions, cell (a), P75, H = 24, firm-clustered SE, wild = WCR 9,999 Rademacher."
A2y = []
d["t_year"] = d.t.dt.year
for y, g in d.groupby("t_year"):
    A2y += est(g, f"(iv) D0, threshold year {y}", wild=False, group=str(y))
dc["t_year"] = dc.t.dt.year
for y, g in dc.groupby("t_year"):
    A2y += est(g, f"(iv) D0c (corrected exit), threshold year {y}", wild=False, group=str(y))
A2y = pd.DataFrame(A2y); print(A2y[["variant", "column", "N", "firms", "b1", "b2", "status"]].round(3).to_string(index=False))
A2y.attrs["desc"] = "D0 and D0c (corrected stay exit) by calendar year of the threshold date t (wild bootstrap skipped; small cells not estimated)."
# the D = 1 & stay-open share by group, the asymmetry behind (ii)
asym = d.groupby("delayed").apply(lambda g: pd.Series({"N": len(g), "share_spell_open_v6": g.open_v6.mean(),
                                                         "share_stay_open_at_cutoff": (g.firm_exit == 0).mean(),
                                                         "mean_exit_pp": g.exit.mean()})).reset_index()
print(asym.round(3).to_string(index=False))
asym.attrs["desc"] = ("Who is dropped by 'excluding open spells': the v6 open flag only bites on Delayed = 1 (a Delayed = 0 spell ended before t). "
                      "Stayers among Delayed = 0 (whose post-move spell is open) are kept, so dropping open spells removes stayers from one arm only.")

# ================================================================================================ A3
hdr("A3. Timing audit")
n_exit_le_t = int((d.firm_exit_date.notna() & (d.firm_exit_date <= d.t)).sum())
check("A3(a) no sample spell has exit date on or before t", n_exit_le_t == 0, f"count = {n_exit_le_t}")
# ---- the v4 stay-exit bug
argmax_demo = cdb.sql("SELECT ARG_MAX(x, o) FROM (VALUES (DATE '2020-01-01', 1), (NULL, 2)) t(x, o)").fetchone()[0]
bug = cdb.sql(f"""SELECT CASE WHEN stay_n_spells_c > 1 THEN 'stay with >= 2 spells (internal move)' ELSE 'single-spell stay' END AS stay_type,
     CASE WHEN stay_last_open THEN 'last spell open (no end date)' ELSE 'last spell closed' END AS last_spell,
     COUNT(*) AS stays, AVG(firm_exit_v4) AS exit_share_v4, AVG(firm_exit_c) AS exit_share_corrected,
     AVG(CASE WHEN firm_exit_v4 = 1 AND firm_exit_c = 0 THEN 1 ELSE 0 END) AS share_false_exit_v4
  FROM '{STAY_FIX}' GROUP BY 1, 2 ORDER BY 1, 2""").df()
bug.attrs["desc"] = (f"v4 stay exit vs corrected, all stays at the 127 firms. DuckDB ARG_MAX skips NULLs: ARG_MAX(x, o) over (2020-01-01, 1), (NULL, 2) "
                     f"returns {argmax_demo}, not NULL. So a stay whose last spell is open gets an earlier spell's end date (an internal-move date) as "
                     "stay_end, and stay_has_next = True from a within-stay 'next start'.")
print(bug.round(3).to_string(index=False))
check("v4 bug reproduced: stays with an internal move and an open last spell are 100% 'exits' in v4",
      bug[(bug.stay_type.str.startswith("stay with")) & (bug.last_spell.str.startswith("last spell open"))].exit_share_v4.iloc[0] == 1.0)
dd_ = d.merge(full[["spell_id", "exit7_A_q75", "in7_A_q75"]], on="spell_id", how="left")
bugS = dd_.groupby("delayed").apply(lambda g: pd.Series({
    "N (D0 sample)": len(g), "Exit (v4), pp": g.exit.mean(), "Exit (corrected), pp": 100 * g.exit7_A_q75.mean(),
    "share with a false v4 exit in the window": ((g.exit > 0) & (g.exit7_A_q75 == 0)).mean(),
    "share not at risk under the corrected exit": (g.in7_A_q75 != 1).mean()})).reset_index()
popc = full[(full.estimation == 1)].dropna(subset=REQUIRED + ["tq_A_q75"])
bugX = popc[(popc.in7_A_q75 == 1) & (popc.in_A_q75_h24 != 1)]
bugS2 = bugX.groupby("delayed_A_q75").apply(lambda g: pd.Series({"spells excluded from D0 by a false pre-t exit": len(g),
                                                                 "of which corrected Exit within 24m (pp)": 100 * g.exit7_A_q75.mean()})).reset_index()
print(bugS.round(3).to_string(index=False)); print(bugS2.round(3).to_string(index=False))
bugS.attrs["desc"] = "Effect of the bug inside the D0 cell-(a) sample: v4 vs corrected 24-month exit, by Delayed."
bugS2.attrs["desc"] = ("Spells of the D0 population that D0 drops because v4 dates a (false) exit on or before t, but that are at the firm at t "
                       "under the corrected exit (by Delayed).")
n_b = int(((d.delayed == 0) & d.firm_exit_date.notna() & (d.spell_end == d.firm_exit_date)).sum())
check("A3(b) no Delayed = 0 spell is 'on time' only because its spell end is the stay's exit", n_b == 0, f"count = {n_b}")
def endsrc(g):
    return pd.Series({
        "N": len(g),
        "end observed (enddate present, used as spell end)": int((g.enddate.notna() & g.next_startdate_firm.isna()).sum()),
        "end = next same-firm spell start (enddate present)": int((g.enddate.notna() & g.next_startdate_firm.notna()).sum()),
        "end imputed from next same-firm spell (enddate missing)": int((g.enddate.isna() & g.next_startdate_firm.notna()).sum()),
        "enddate missing, later job elsewhere (exit date = next job start)": int((g.enddate.isna() & g.next_startdate_firm.isna() & g.next_startdate_global.notna()).sum()),
        "enddate missing, no later job (end set to cut-off 2026-05-01)": int((g.enddate.isna() & g.next_startdate_firm.isna() & g.next_startdate_global.isna()).sum())})
A3c = d.groupby("delayed").apply(endsrc).reset_index()
A3c["delayed"] = A3c.delayed.astype(int).astype(str)
A3c = pd.concat([A3c, endsrc(d).to_frame().T.assign(delayed="all")], ignore_index=True)
print(A3c.to_string(index=False))
A3c.attrs["desc"] = "A3(c) source of the spell end date by Delayed (counts of spells)."
exits = d[d.exit > 0].copy(); exits["m"] = month_diff(exits.t, exits.firm_exit_date)
A3d = exits.groupby("delayed").m.describe(percentiles=[.1, .25, .5, .75, .9]).reset_index()
A3d["delayed"] = A3d.delayed.astype(int)
bins = list(range(0, 27, 3)); exits["bin"] = pd.cut(exits.m, bins=bins, include_lowest=True, right=True)
A3dh = pd.crosstab(exits.bin, exits.delayed, normalize="columns").reset_index()
A3dh.columns = ["months from t to exit", "share of exits, Delayed = 0", "share of exits, Delayed = 1"]
A3dh["months from t to exit"] = A3dh["months from t to exit"].astype(str)
print(A3d.round(2).to_string(index=False)); print(A3dh.round(3).to_string(index=False))
A3d.attrs["desc"] = "A3(d) distribution of months from t to the exit date, exits only, by Delayed."
A3dh.attrs["desc"] = "A3(d) histogram (3-month bins) of months from t to exit, by Delayed."
d["role_tenure_at_t"] = np.where(d.delayed == 1, d.tq_A_q75, d.months_since_move)
clock = d.groupby("delayed").apply(lambda g: pd.Series({
    "N": len(g), "exit window starts at t (share)": 1.0, "spells whose exit window starts at a date other than t": 0,
    "share in a post-move role at t": (g.delayed == 0).mean() if g.delayed.iloc[0] == 0 else 0.0,
    "median months in current role at t": g.role_tenure_at_t.median(), "p25 months in current role at t": g.role_tenure_at_t.quantile(.25),
    "p75 months in current role at t": g.role_tenure_at_t.quantile(.75),
    "median months since spell start at t": g.tq_A_q75.median(),
    "share whose role at t is still open at cut-off": (g.firm_exit == 0).mean()})).reset_index()
print(clock.round(2).to_string(index=False))
clock.attrs["desc"] = ("A3(e) exit clock. Both groups' exit window is [t, t + 24]; Delayed = 0 spells are, by construction, in a new (post-move) "
                       "role at t, so the clock in the current role differs: months since the move vs months since spell start.")
med_gap = float(clock.loc[clock.delayed == 1, "median months in current role at t"].iloc[0] - clock.loc[clock.delayed == 0, "median months in current role at t"].iloc[0])

# ================================================================================================ A4
hdr("A4. Immortal time and selection: who can enter the at-risk sample")
pop = base.dropna(subset=REQUIRED + ["tq_A_q75"]).copy()
pop = merge_log(pop, full[["spell_id", "t_A_q75", "open_v6"]], "left", "spell_id", "D0 population <- t, open flag")
pop["t"] = pop.t_A_q75
left = pop.firm_exit_date.notna() & (pop.firm_exit_date <= pop.t)
cens = (~left) & (pop.t + pd.DateOffset(months=24) > AS_OF)
pop["class"] = np.select([pop.in_A_q75_h24 == 1, left, cens], ["included", "excluded: left the firm on or before t",
                         "excluded: t + 24 months after 2026-05-01"], "other")
pop.loc[(pop["class"] == "included") & (pop.delayed_A_q75 == 1), "class"] = "included, Delayed = 1"
pop.loc[pop["class"] == "included", "class"] = "included, Delayed = 0"
check("A4 population classes partition the population (no 'other')", (pop["class"] != "other").all(), f"other = {(pop['class']=='other').sum()}")
pop["exit24_from_start"] = 100 * ((pop.firm_exit == 1) & (pop.firm_exit_date <= pd.to_datetime(pop.startdate) + pd.DateOffset(months=24)))
A4 = pop.groupby("class").apply(lambda g: pd.Series({
    "N": len(g), "share_of_population": len(g) / len(pop), "exit rate months 0-24 after spell start (pp)": g.exit24_from_start.mean(),
    "median threshold tq (months)": g.tq_A_q75.median(), "median spell start year": pd.to_datetime(g.startdate).dt.year.median(),
    "share open (v6 flag)": g.open_v6.mean(), "firms": g.firm_key.nunique()})).reset_index()
print(A4.round(3).to_string(index=False))
A4.attrs["desc"] = ("A4 D0 population (estimation-window mid-career spells at the 127 firms with a cell-(a) P75 threshold) by inclusion class. "
                    "Exit 0-24 months after spell start shows who is filtered out before t.")
pop["tq_band"] = pd.cut(pop.tq_A_q75, [0, 24, 48, 72, 88, 100, 120, 200])
A4b = pop.groupby("tq_band", observed=True).apply(lambda g: pd.Series({"N": len(g), "share included": (g.in_A_q75_h24 == 1).mean(),
                                                                       "included N": int((g.in_A_q75_h24 == 1).sum())})).reset_index()
A4b["tq_band"] = A4b.tq_band.astype(str); print(A4b.round(3).to_string(index=False))
A4b.attrs["desc"] = "A4 inclusion in the D0 at-risk sample by the cell's P75 threshold (months); spells start >= 2017, so t + 24 <= 2026-05 needs tq <= ~88."
# realised-length dependence
dur = month_diff(d.startdate, d.spell_end)
agree = float(((dur > d.tq_A_q75).astype(int) == d.delayed.astype(int)).mean())
d1 = d[d.delayed == 1]
share_unobs = float((d1.enddate.isna() & d1.next_startdate_firm.isna() & d1.next_startdate_global.isna()).mean())
share_imp = float((d1.enddate.isna() & (d1.next_startdate_firm.notna() | d1.next_startdate_global.notna())).mean())
A4c = pd.DataFrame([
    {"quantity": "share of sample spells where Delayed = 1{realised months in grade > tq}", "value": agree},
    {"quantity": "share of Delayed = 1 spells whose end is unobserved (set to cut-off 2026-05-01)", "value": share_unobs},
    {"quantity": "share of Delayed = 1 spells whose end is imputed (end date missing, next job start used)", "value": share_imp},
    {"quantity": "median months in current role at t: Delayed = 1 minus Delayed = 0", "value": med_gap},
    {"quantity": "spells whose exit window starts at a date other than t", "value": 0.0}])
print(A4c.round(3).to_string(index=False))
A4c.attrs["desc"] = "A4 inputs to the pre-registered primary-design rule (see sheet Rule)."
# D1-style population for comparison (spell start 2010-2024, t in 2017-2024): how much larger the at-risk set is
popf = full.dropna(subset=REQUIRED + ["tq_A_q75"])
incl_d1 = (popf.in7_A_q75 == 1) & (popf.t_A_q75 >= MAIN_LO) & (popf.t_A_q75 <= MAIN_HI)
incl_d0c = (popf.estimation == 1) & (popf.in7_A_q75 == 1)
A4d = pd.DataFrame([{"population": "D0: spell start 2017-01..2024-05", "spells": len(pop), "at-risk spells": int((pop.in_A_q75_h24 == 1).sum())},
                    {"population": "D0c: D0 window with the corrected stay exit", "spells": int((popf.estimation == 1).sum()), "at-risk spells": int(incl_d0c.sum())},
                    {"population": "D1 main: spell start 2010-01..2024-05, t in 2017-2024, corrected exit", "spells": len(popf), "at-risk spells": int(incl_d1.sum())},
                    {"population": "D1 main after dropping open spells", "spells": len(popf), "at-risk spells": int((incl_d1 & ~popf.open_v6).sum())}])
print(A4d.to_string(index=False)); A4d.attrs["desc"] = "A4 size of the at-risk set under D0, D0c and the D1 window rule (cell (a), P75, H = 24); D0c/D1 use the corrected stay exit."

# ================================================================================================ A5
hdr("A5. Overlap audit: UOI-hat construction vs outcome windows")
rows = []
for cl in CELLS:
    dd = make_sample(base, cl, 75, 24, "UOI_hat").merge(full[["spell_id", f"t_{cl}_q75"]], on="spell_id", how="left")
    t = dd[f"t_{cl}_q75"]
    rows.append({"design / cell": f"D0 ({CELL_LABEL[cl]})", "N": len(dd), "share t in 2010-2016": float((t.dt.year <= 2016).mean()),
                 "share exit window [t, t+24] overlapping 2010-2016": float((t.dt.year <= 2016).mean()),
                 "min t": t.min().date(), "max t": t.max().date()})
    for w in ("main", "full"):
        dd = make_d1(full, cl, 75, w); t = dd.t
        rows.append({"design / cell": f"D1 {w} ({CELL_LABEL[cl]})", "N": len(dd), "share t in 2010-2016": float((t.dt.year <= 2016).mean()),
                     "share exit window [t, t+24] overlapping 2010-2016": float((t <= pd.Timestamp("2016-12-31")).mean()),
                     "min t": t.min().date(), "max t": t.max().date()})
A5 = pd.DataFrame(rows); print(A5.to_string(index=False))
A5.attrs["desc"] = "A5 share of sample thresholds t and exit windows in the UOI-hat calibration period (2010-2016)."
lk = pd.read_csv("outputs/v5/tables/leak_fix.csv").iloc[0]
A5i = pd.DataFrame([
    ("Review signals (3): promotions rating (reversed), job-security rating (reversed), complaint share", "All_rev_combined.csv, 990,317 reviews at 127 firms",
     "review_date 2017-01-07 .. 2026-08-06", "OVERLAPS the 2017-2026 outcome period (reviews are the only culture measure available)"),
    ("Step-1 dependent variable: calibration excess non-promoted exit rate", f"{int(lk.v5_n_spells):,} calibration spells (start 2010-16, resolved without promotion by 2016-12-31)",
     f"spell start {int(lk.v5_start_year_min)}-{int(lk.v5_start_year_max)}; exits counted only if firm_exit_date <= 2016-12-31 (exits after 2016: {int(lk.v5_exits_after_2016)})",
     "no overlap with 2017+ outcomes"),
    ("Step-1 coefficients (fixed): const 0.0308; z_neg_promotions 0.0223; z_neg_job_security 0.0334; z_complaint_share -0.0266",
     "firm-level WLS, 127 firms, weights = calibration non-promoted spells", "estimated once in v5 stage 1, never re-fitted", "fixed"),
    ("UOI-hat = step-1 fitted value from the review signals, standardised across 127 firms", "uoi_v5.csv", "v5 build", "used unchanged in D0-D3")],
    columns=["input", "source", "dates", "overlap with outcome windows"])
A5i.attrs["desc"] = "A5 UOI-hat construction inputs and dates (from v5 stage 1 log and outputs/v5/tables/leak_fix.csv)."
fe = d.groupby("firm_key").agg(exit_rate_at_risk=("exit", "mean"), n=("exit", "size")).reset_index()
est_pop = base.dropna(subset=["UOI_hat"])
fe2 = est_pop.assign(e24=100 * ((est_pop.firm_exit == 1) & (pd.to_datetime(est_pop.firm_exit_date) <= pd.to_datetime(est_pop.startdate) + pd.DateOffset(months=24)))) \
    .groupby("firm_key").agg(exit24_all_spells=("e24", "mean"), n_all=("e24", "size")).reset_index()
fv = pd.read_csv(f"{P}/uoi_v5.csv")[["firm_key", "UOI_hat", "nonpromoted_exit_rate_calib"]].merge(fe, on="firm_key", how="left").merge(fe2, on="firm_key", how="left")
A5c = []
for v, lab in (("exit_rate_at_risk", "estimation-period exit rate, D0 at-risk sample (a)"), ("exit24_all_spells", "estimation-period 24-month exit rate from spell start, all mid-career spells"),
               ("nonpromoted_exit_rate_calib", "calibration non-promoted exit rate (2010-16)")):
    m = fv.dropna(subset=[v])
    pr, pp = stats.pearsonr(m.UOI_hat, m[v]); sr, sp = stats.spearmanr(m.UOI_hat, m[v])
    A5c.append({"variable": lab, "firms": len(m), "pearson_r": pr, "pearson_p": pp, "spearman_rho": sr, "spearman_p": sp})
cal = cdb.sql(f"""SELECT p.firm_key, COUNT(*) n_np_calib,
       AVG(CASE WHEN p.firm_exit = 1 AND p.firm_exit_date <= DATE '2016-12-31' THEN 1 ELSE 0 END) rate_v5,
       AVG(CASE WHEN x.firm_exit_c = 1 AND x.firm_exit_date_c <= DATE '2016-12-31' THEN 1 ELSE 0 END) rate_corrected
   FROM '{PANEL}' p JOIN '{BASE}' b USING (spell_id) JOIN '{STAY_FIX}' x ON b.user_id = x.user_id AND b.stay_no = x.stay_no
   WHERE p.calibration = 1 AND p.spell_category IN ('lateral_or_demotion', 'ended_no_promotion') AND p.spell_end <= DATE '2016-12-31'
   GROUP BY 1""").df()
pr, pp = stats.pearsonr(cal.rate_v5, cal.rate_corrected); sr, sp = stats.spearmanr(cal.rate_v5, cal.rate_corrected)
A5c.append({"variable": "calibration non-promoted exit rate: v5 (bug) vs corrected exit, across firms", "firms": len(cal), "pearson_r": pr,
            "pearson_p": pp, "spearman_rho": sr, "spearman_p": sp})
wv5 = float(np.average(cal.rate_v5, weights=cal.n_np_calib)); wc = float(np.average(cal.rate_corrected, weights=cal.n_np_calib))
print(f"calibration non-promoted exit rate (spell-weighted): v5 {wv5:.3f} vs corrected {wc:.3f}")
cal.to_csv(f"{DAT}/calibration_exit_rate_corrected.csv", index=False)
A5c = pd.DataFrame(A5c); print(A5c.round(3).to_string(index=False))
A5c.attrs["desc"] = (f"A5 correlation of UOI-hat with firm exit rates across firms. Last row: the step-1 dependent variable is affected by the v4 stay "
                     f"bug (spell-weighted calibration non-promoted exit rate {wv5:.3f} with the bug vs {wc:.3f} corrected); UOI-hat is NOT rebuilt in v7.")

# ================================================================================================ A6
hdr("A6. Control audit")
CTRL = {"experience_at_spell": ("individual", "years from career start to spell start", "no", "pre-determined at spell start"),
        "experience_sq": ("individual", "experience squared", "no", "pre-determined"),
        "C(seniority)": ("job", "seniority level of the spell", "no", "fixed at spell start"),
        "C(job_family)": ("job", "job family from the spell title", "no", "fixed at spell start"),
        "log_firm_size": ("firm", "log crosswalk users at the firm (all years)", "no (firm-level, not spell-specific)", "counts users of all years incl. after t; firm-level, not a function of this spell's end"),
        "log_review_volume": ("firm", "log reviews at the firm (2017-2026)", "no (firm-level)", "firm-level"),
        "C(naics2)": ("industry", "industry dummies", "no", "firm-level"),
        "C(firm_key)": ("firm FE", "firm dummies", "no", "firm-level")}
used = {}
for col in ["col2", "col3", "col4", "col5", "col6"]:
    for tt in formula_terms(col):
        if tt in CTRL:
            used.setdefault(tt, []).append(col[-1])
A6 = pd.DataFrame([{"control": k, "level": v[0], "construction": v[1], "function of outcome / spell end?": v[2], "note": v[3],
                    "used in columns": ",".join(used.get(k, []))} for k, v in CTRL.items()])
END_LINKED = ["spell_category", "time_in_grade_months", "spell_end", "enddate", "firm_exit_date", "stay_has_next", "next_startdate_firm",
              "next_startdate_global", "stay_end", "open_v6", "open_current"]
allterms = sum([formula_terms(c) for c in ["col1", "col2", "col3", "col4", "col5", "col6"]], [])
bad = [t for t in allterms if any(x in t for x in END_LINKED)]
check("A6 no outcome- or end-linked variable in columns 1-6 (spell category, duration, next job, end dates)", not bad, f"found: {bad}")
A6 = pd.concat([A6, pd.DataFrame([{"control": x, "level": "-", "construction": "end- or outcome-linked variable", "function of outcome / spell end?": "yes",
                                   "note": "NOT used in any D0-D3 formula (asserted)", "used in columns": ""} for x in END_LINKED])], ignore_index=True)
print(A6.to_string(index=False))
A6.attrs["desc"] = "A6 every control in columns 2-6 and the end-linked variables that are kept out of all formulas."

# ================================================================================================ rule
hdr("Pre-registered primary-design rule (fixed before any D1/D2/D3 regression)")
R1 = (share_unobs + share_imp) > 0.05
R2 = (A4c.value.iloc[4] > 0) or (abs(med_gap) > 12)
primary = "D2" if (R1 or R2) else "D1"
rule = {"rule": "Primary = D2 if (R1) Delayed depends on realised spell length, i.e. > 5% of Delayed = 1 spells have their status resting on an "
                "unobserved (cut-off) or imputed spell end, OR (R2) the groups face different exit clocks, i.e. any exit window not starting at t, "
                "or the median months in the current role at t differs by > 12 months between Delayed = 1 and Delayed = 0. Otherwise D1.",
        "R1_share_D1_end_unobserved": share_unobs, "R1_share_D1_end_imputed": share_imp, "R1": bool(R1),
        "R2_windows_not_at_t": 0, "R2_median_role_tenure_gap_months": med_gap, "R2": bool(R2),
        "primary": primary, "decided_at": time.strftime("%Y-%m-%d %H:%M:%S"), "regressions_run_before": "only D0 diagnostics (A2)"}
json.dump(rule, open(f"{LOG}/primary_design.json", "w"), indent=2)
print(json.dumps(rule, indent=2))
RULE = pd.DataFrame([{"item": k, "value": str(v)} for k, v in rule.items()])
RULE.attrs["desc"] = "Pre-registered primary-design rule, its inputs and the resulting choice (written before stage 2 runs)."

# ================================================================================================ A7
hdr("A7. Diagnosis")
def g5(variant):
    r = A2[(A2.variant.str.startswith(variant)) & (A2.column == COLX["col5"])].iloc[0]
    return r.b1, r.b2, r.N
B0, B20, _ = g5("(i)")
cands = []
b1, b2, n = g5("(x)")
fx_d0 = bugS.set_index("delayed")
cands.append({"cause": "v4 stay-exit construction bug (ARG_MAX skips NULL end dates): internal movers whose last spell is open are recorded as firm exits",
              "evidence": (f"A3_stay_exit_bug: 100% of multi-spell stays with an open last spell are v4 'exits' (corrected: "
                           f"{bug[(bug.stay_type.str.startswith('stay with')) & bug.last_spell.str.startswith('last spell open')].exit_share_corrected.iloc[0]:.1%}). "
                           f"A3_bug_in_sample: false in-window exits {fx_d0.loc[0, 'share with a false v4 exit in the window']:.1%} of Delayed = 0 vs "
                           f"{fx_d0.loc[1, 'share with a false v4 exit in the window']:.1%} of Delayed = 1; A3_bug_excluded: {len(bugX):,} spells wrongly dropped "
                           "(true Delayed = 0 stayers get a false exit at their move date, before t). A2_censoring (x)."),
              "b1 after removing": b1, "b2 after removing": b2, "N after": n,
              "classification": "GENUINE FLAW (data construction bug in src/v4_stage1a_base.py). Fixed in all v7 designs (D1, D2, D3) and in the diagnostic D0c."})
b1, b2, n = g5("(xiv)")
b1c15 = g5("(xv)")[0]
cands.append({"cause": "Exit windows ending close to the data cut-off (profiles not yet updated / mechanical stayer share)",
              "evidence": ("A2_by_t_year: b1 falls steadily with the threshold year (D0 and D0c); A2_censoring (xiv)-(xv) keep only t <= 2021-12, "
                           f"a restriction on t (pre-determined), not on the outcome. With the bug also fixed (xv) b1 = {b1c15:.1f}; within D0c the year gradient is much flatter."),
              "b1 after removing": b1, "b2 after removing": b2, "N after": n,
              "classification": "Partly genuine (recording lag near the cut-off cannot be ruled out). Reported as robustness; the hazard design (D2) uses all months but censors properly."})
b1, b2, n = g5("(ii)")
o_n = int((d.cat == "open (current at cut-off)").sum()); o_ex = d[d.cat == "open (current at cut-off)"].exit.mean()
ss = asym.set_index("delayed")
cands.append({"cause": "Still-open spells: Delayed = 1 by construction and (almost) never Exit within 24 months",
              "evidence": (f"A1_anatomy: {int(d.open_v6.sum()):,} open spells ({d.open_v6.mean():.1%} of N), {o_n:,} current at the cut-off with mean Exit "
                           f"{o_ex:.1f} pp vs {d[~d.open_v6].exit.mean():.1f} pp for all other spells; A2_censoring (ii)."),
              "b1 after removing": b1, "b2 after removing": b2, "N after": n,
              "classification": ("Source of the number, but NOT a censoring bug: with t + 24 <= 2026-05 the 24-month outcome of an open spell is fully observed "
                                 "(the person is still there). Dropping them is selection on the outcome and only removes stayers from the Delayed = 1 arm "
                                 f"(A2_asymmetry: stay still open at cut-off {ss.loc[0,'share_stay_open_at_cutoff']:.1%} of Delayed = 0 vs "
                                 f"{ss.loc[1,'share_stay_open_at_cutoff']:.1%} of Delayed = 1; the Delayed = 0 stayers were already removed by the v4 bug), so the post-drop b1 "
                                 "is biased upward (with the bug fixed, dropping open spells gives b1 = +30.9, A2 (xiii)). Same spells as 'missing end date' (A3_end_source, A2 (iii)). "
                                 "Part may be stale profiles (positions never closed), which cannot be separated from true stayers in these data.")})
b1, b2, n = g5("(vii)")
cands.append({"cause": "Mechanical stayer asymmetry of the open-spell drop (check of the fix itself)",
              "evidence": "A2_censoring (vii): dropping every spell whose stay is open at the cut-off from BOTH groups (symmetric, also outcome-conditioned).",
              "b1 after removing": b1, "b2 after removing": b2, "N after": n,
              "classification": "Diagnostic only: conditions on eventual exit in both arms; shows how much of b1 is the stayer composition."})
b1, b2, n = g5("(viii)")
cands.append({"cause": "Different role-tenure clocks: Delayed = 0 spells are in a new post-move role at t",
              "evidence": f"A3_clock: median months in the current role at t {med_gap:+.0f} months apart (Delayed = 1 minus Delayed = 0); A2_censoring (viii).",
              "b1 after removing": b1, "b2 after removing": b2, "N after": n,
              "classification": "Genuine design issue (comparison of people at different points of the role-tenure hazard); addressed by D2's baseline hazard / D1's control."})
b1, b2, n = g5("(ix)")
cands.append({"cause": "Mover-stayer heterogeneity (people who record moves also record exits)",
              "evidence": "A1_anatomy median prior positions and numconnections by group; A2_censoring (ix) adds pre-determined prior mobility.",
              "b1 after removing": b1, "b2 after removing": b2, "N after": n,
              "classification": "Selection on a person trait; only partly measurable with pre-determined mobility counts."})
cands.append({"cause": "Sample window: spell start >= 2017 plus t + 24 <= 2026-05 admits only fast-threshold cells",
              "evidence": (f"A4_selection / A4_tq_bands: {A4.loc[A4['class'].str.startswith('included'), 'N'].sum():,.0f} of {len(pop):,} spells "
                           f"({A4.loc[A4['class'].str.startswith('included'), 'share_of_population'].sum():.1%}) are at risk; A4_window_size: D1's t-window admits {int(incl_d1.sum()):,}."),
              "b1 after removing": np.nan, "b2 after removing": np.nan, "N after": int(incl_d1.sum()),
              "classification": "Genuine design limitation (external validity, power), not by itself a sign flip; fixed in D1/D2 by using spells that start 2010-16 with t >= 2017."})
cands.append({"cause": "Timing leakage (exit on or before t; 'on time' because the spell ended in an exit)",
              "evidence": f"A3_timing: exits on or before t = {n_exit_le_t}; Delayed = 0 spells ending in the stay exit = {n_b}.",
              "b1 after removing": B0, "b2 after removing": B20, "N after": len(d), "classification": "Harmless: none found."})
cands.append({"cause": "Overlap of index construction with outcome windows",
              "evidence": "A5_overlap: 0% of D0 thresholds in 2010-16; calibration exits <= 2016. Review signals span 2017-2026 (A5_uoi_inputs).",
              "b1 after removing": B0, "b2 after removing": B20, "N after": len(d),
              "classification": "Harmless for b1 (UOI does not enter b1); review dates overlapping outcomes is a caveat for b2/b3 (reverse causality)."})
cands.append({"cause": "Outcome-linked controls", "evidence": "A6_controls: none of spell category, duration, next job, end dates is in any formula.",
              "b1 after removing": B0, "b2 after removing": B20, "N after": len(d), "classification": "Harmless: none used."})
A7 = pd.DataFrame(cands)
A7["change in b1 vs D0"] = A7["b1 after removing"] - B0; A7["change in b2 vs D0"] = A7["b2 after removing"] - B20
A7["removal is a valid fix (not conditioned on the outcome)"] = ~A7.cause.str.startswith(("Still-open", "Mechanical stayer"))
A7["_k"] = A7["change in b1 vs D0"].abs().fillna(-1)
A7 = A7.sort_values(["removal is a valid fix (not conditioned on the outcome)", "_k"], ascending=[False, False]).reset_index(drop=True)
A7["rank"] = np.arange(1, len(A7) + 1)
A7 = A7[["rank", "cause", "evidence", "b1 after removing", "change in b1 vs D0", "b2 after removing", "change in b2 vs D0", "N after",
         "removal is a valid fix (not conditioned on the outcome)", "classification"]]
still_neg = A2[(A2.column == COLX["col5"]) & A2.variant.str.match(r"\((viii|ix)\)")].b1
b1c = A2[A2.variant.str.startswith("(x)") & (A2.column == COLX["col5"])].b1.iloc[0]
A7.attrs["desc"] = ("A7 ranked causes of b1 = -33.7 (column 5, cell (a)): valid (not outcome-conditioned) removals first, each group by |change in b1|. 'After removing' = column 5 re-estimated with the cause "
                    f"removed (A2). After fixing the stay-exit bug (D0c) b1 = {b1c:.1f}. Non-outcome-based adjustments on D0 (months since move "
                    f"{still_neg.iloc[0]:.1f}, prior mobility {still_neg.iloc[1]:.1f}) leave b1 strongly negative; dropping open spells turns it positive "
                    "but conditions on the outcome.")
print(A7.drop(columns=["evidence", "classification"]).round(2).to_string(index=False))

# ================================================================================================ save
readme = f"""v7 A diagnostics: what produces b1 = -33.7 pp in the v6 design (D0), cell (a), P75, H = 24.
Sample: v6 at-risk regression sample (10,275 spells, 115 firms), unless a sheet says otherwise.
Labels: b1 = Delayed, b2 = Delayed x UOI-hat, b3 = UOI. SEs clustered by firm (CRV1); wild = WCR bootstrap, 9,999 Rademacher draws, seed 42.
Script: src/v7_stage1_diagnose.py. Log: outputs/v7/logs/stage1_diagnose.log. Primary-design rule: outputs/v7/logs/primary_design.json -> {primary}."""
write_book(f"{TAB}/v7_A_diagnostics.xlsx",
           [("Repro", rep, "table"), ("A1_anatomy", A1, "table"), ("A2_censoring", A2, "table"), ("A2_by_t_year", A2y, "table"),
            ("A2_asymmetry", asym, "table"), ("A3_stay_exit_bug", bug, "table"),
            ("A3_bug_in_sample", bugS, "table"), ("A3_bug_excluded", bugS2, "table"), ("A3_end_source", A3c, "table"), ("A3_exit_minus_t", A3d, "table"),
            ("A3_exit_minus_t_hist", A3dh, "table"), ("A3_clock", clock, "table"), ("A4_selection", A4, "table"), ("A4_tq_bands", A4b, "table"),
            ("A4_rule_inputs", A4c, "table"), ("A4_window_size", A4d, "table"), ("A5_overlap", A5, "table"), ("A5_uoi_inputs", A5i, "table"),
            ("A5_uoi_exit_corr", A5c, "table"), ("A6_controls", A6, "table"), ("A7_Diagnosis", A7, "table"), ("Rule", RULE, "table")], readme)
for nm, df in (("A1", A1), ("A2", A2), ("A2y", A2y), ("A4", A4), ("A7", A7), ("rep", rep), ("asym", asym), ("A3c", A3c), ("clock", clock),
               ("A5", A5), ("A5c", A5c), ("A4d", A4d), ("bug", bug), ("bugS", bugS), ("bugS2", bugS2)):
    df.to_pickle(f"{DAT}/stage1_{nm}.pkl")
pd.DataFrame([{"n_exit_le_t": n_exit_le_t, "n_on_time_by_exit": n_b}]).to_csv(f"{DAT}/stage1_timing_counts.csv", index=False)
save_checks("stage1")
print(f"stage 1 done ({time.time()-t0:.0f}s)")
