"""v6 Stage 1: reproduction check vs v5, unit of observation / exit definition (A1), person-level stats (A2),
person-level robustness (A3), level and control definitions (A4)."""
import sys, time
sys.path.insert(0, "src")
from v6_common import *

Tee("stage1_unit")
t0 = time.time()
base = load_base()
print(f"estimation-window mid-career base: {len(base):,} spells; spell panel: {PANEL}")

# ------------------------------------------------------------------------------------------------ reproduction
hdr("Reproduction check: cell (a), P75, H24, columns 1-6 with v5 code")
rep = []
for s in COLS:
    d = make_sample(base, "A", 75, 24, SPECS[s]["uoi"])
    f = ols(d, formula_terms(s))
    b1, s1, p1 = coef(f, "delayed"); b2, s2, _ = coef(f, "delayed_x_uoi"); b3, s3, _ = coef(f, "uoi")
    rep.append({"column": s, "N": f.n, "firms": f.G, "b1": b1, "se_b1": s1, "b2": b2, "se_b2": s2, "b3": b3})
    print(f"{s}: N={f.n:,} firms={f.G} b1={b1:+.3f} ({s1:.3f}) b2={b2:+.3f} ({s2:.3f}) b3={b3:+.3f}")
rep = pd.DataFrame(rep); rep.to_csv(f"{TAB}/reproduction_check.csv", index=False)
v5 = pd.read_csv("outputs/v5/data/regression_results_v5.csv").set_index("model")
r5 = rep.set_index("column").loc["col5"]
ok = round(r5.b1, 3) == -33.678 and round(r5.b2, 3) == 4.234 and r5.N == 10275 and r5.firms == 115
check("reproduction: col5 cell (a) b1=-33.678, b2=+4.234, N=10,275, 115 firms", ok,
      f"b1={r5.b1:.3f} b2={r5.b2:.3f} N={int(r5.N)} firms={int(r5.firms)}")
diff = max(abs(rep.set_index("column").loc[c, "b1"] - v5.loc[c, "b1"]) + abs(rep.set_index("column").loc[c, "b2"] - v5.loc[c, "b2"]) for c in COLS)
check("columns 1-6 identical to v5 regression_results_v5.csv", diff < 1e-9, f"max |diff| = {diff:.2e}")
check("same N as v5 in columns 1-6", all(rep.set_index("column").loc[c, "N"] == v5.loc[c, "N"] for c in COLS))
if not ok:
    sys.exit("reproduction failed - stop")

# ------------------------------------------------------------------------------------------------ A1 exit types
hdr("A1. Unit of observation and exit definition")
d = make_sample(base, "A", 75, 24, "UOI_hat")
c = con("8GB")
smp = d[["spell_id", "user_id", "startdate", "tq_A_q75"]].copy(); smp["startdate"] = pd.to_datetime(smp.startdate)
c.register("smp", smp)
mv = c.sql(f"""SELECT b.spell_id, b.stay_no, b.stay_next_startdate, b.stay_next_firm_key, b.stay_end
               FROM '{BASE}' b JOIN smp USING (spell_id)""").df()
c.register("mv", mv)
inner = c.sql(f"""WITH u AS (SELECT DISTINCT user_id FROM smp)
   SELECT s.spell_id, MAX(CASE WHEN o.startdate > s.startdate + TO_MONTHS(CAST(s.tq_A_q75 AS INTEGER))
          AND o.startdate <= s.startdate + TO_MONTHS(CAST(s.tq_A_q75 AS INTEGER) + 24) THEN 1 ELSE 0 END) internal_move
   FROM smp s JOIN mv m USING (spell_id)
   LEFT JOIN (SELECT b.user_id, b.stay_no, b.startdate FROM '{BASE}' b JOIN u USING (user_id) WHERE b.firm_key IS NOT NULL) o
     ON o.user_id = s.user_id AND o.stay_no = m.stay_no GROUP BY 1""").df()
n0 = len(d)
d = merge_log(d, mv, "left", "spell_id", "sample <- spell_base stay fields")
d = merge_log(d, inner, "left", "spell_id", "sample <- internal moves in window")
assert len(d) == n0
ex = d.exit > 0
fx = pd.to_datetime(d.firm_exit_date); nx = pd.to_datetime(d.stay_next_startdate)
d["type"] = np.select([ex & nx.notna() & (nx <= fx + pd.DateOffset(months=6)), ex, (~ex) & (d.internal_move == 1)],
                      ["exit_to_other_employer_within_6m", "exit_with_gap_or_no_next_job", "stayed_with_internal_move"],
                      "stayed_no_move")
d["open"] = open_flag(d)
ty = d.groupby("type").agg(spells=("spell_id", "size")).assign(share=lambda x: x.spells / x.spells.sum())
print(ty.round(4).to_string()); ty.to_csv(f"{TAB}/exit_type_shares.csv")
sh = ty.share.to_dict()
md = f"""# Unit of observation and exit definition (v6)

**One row = one job spell** of one person (`user_id`) at firm *j*: one title and seniority level, from `06c_it_positions`. The regression sample (cell (a), P75, H = 24) has {len(d):,} spells from {d.user_id.nunique():,} people at {d.firm_key.nunique()} firms.

**Delayed** = 1 if the spell is still running at its threshold date *t* = spell start + the conditional Kaplan–Meier P75 wait for its benchmark cell.

**At risk**: the person is still at the firm at *t*, and *t* + 24 months is no later than 1 May 2026.

**Exit** = 1 if the person's stay at firm *j* ends within 24 months after *t*. A stay is a run of consecutive spells at the same firm. Internal moves (promotions, laterals) continue the stay and are **not** exits. The exit date is the end date of the stay's last spell, or the start of the next job if no end date is recorded (`firm_exit_date`, `src/v4_stage3_outcome.py`).

Outcome types in the sample: exit to another employer within 6 months {sh.get('exit_to_other_employer_within_6m', 0):.1%}; exit with a gap or no next job {sh.get('exit_with_gap_or_no_next_job', 0):.1%}; stayed with an internal move {sh.get('stayed_with_internal_move', 0):.1%}; stayed without a move {sh.get('stayed_no_move', 0):.1%}. Spells still open in May 2026: {d.open.mean():.1%}.

**Firm-level** (same for every spell at *j*): UOI_j, log firm size, log review volume, firm FE, industry *k*. **Individual-level**: Delayed, Exit, experience, seniority level *l*, job family *f*.
"""
open(f"{OUT}/unit_of_observation.md", "w").write(md)
print(md); print("words:", len(md.split()))
check("unit_of_observation.md under 250 words", len(md.split()) < 250, f"{len(md.split())} words")

# ------------------------------------------------------------------------------------------------ A2
hdr("A2. Person-level statistics (regression sample)")
pp = d.groupby("user_id").agg(spells=("spell_id", "size"), firms=("firm_key", "nunique"))
st = pd.DataFrame([{"rows": len(d), "distinct_user_id": d.user_id.nunique(), "spells_per_person_mean": pp.spells.mean(),
                    "spells_per_person_max": int(pp.spells.max()), "share_persons_with_gt1_spell": (pp.spells > 1).mean(),
                    "share_persons_at_gt1_firm": (pp.firms > 1).mean(), "firms": d.firm_key.nunique()}])
print(st.T.to_string()); st.to_csv(f"{TAB}/person_level_stats.csv", index=False)

# ------------------------------------------------------------------------------------------------ A3
hdr("A3. Person-level robustness (columns 4 and 5, cell (a))")
rows = []
first = d.sort_values(["user_id", "startdate", "spell_id"]).groupby("user_id").head(1)
print(f"one spell per person (earliest at-risk spell): {len(first):,} of {len(d):,}")
for s in ["col4", "col5"]:
    T = formula_terms(s)
    f = ols(d, T)
    wb1 = wild_bootstrap(f, "delayed", 9999, SEED, "two"); wb2 = wild_bootstrap(f, "delayed_x_uoi", 9999, SEED, "pos")
    def add(variant, fit, V, G, df, wp1=np.nan, wp2=np.nan, note=""):
        for nm, t_ in (("b1", "delayed"), ("b2", "delayed_x_uoi")):
            r = lincom(fit, {t_: 1}, V, df)
            rows.append({"column": s, "variant": variant, "coef": nm, "estimate": r["est"], "se": r["se"],
                         "p_two_sided": r["p_two"], "p_one_sided_pos": r["p_one_pos"], "p_wild": wp1 if nm == "b1" else wp2,
                         "N": fit.n, "clusters": G, "note": note})
    add("(iv) main: firm-clustered", f, f.V, f.G, f.df, wb1, wb2, "wild p: b1 two-sided, b2 one-sided")
    Vp, Gp = crv1(f, d.user_id.values); add("(ii) clustered by person", f, Vp, Gp, Gp - 1)
    V2, Gmin, clip = twoway(f, d.firm_key.values, d.user_id.values)
    add("(iii) two-way firm x person", f, V2, Gmin, Gmin - 1, note=f"CGM; df = min(G)-1; {clip} negative eigenvalues clipped")
    f1 = ols(first, T)
    w1 = wild_bootstrap(f1, "delayed", 9999, SEED, "two"); w2 = wild_bootstrap(f1, "delayed_x_uoi", 9999, SEED, "pos")
    add("(i) one spell per person (earliest)", f1, f1.V, f1.G, f1.df, w1, w2, "firm-clustered")
plr = pd.DataFrame(rows); print(plr.round(4).to_string(index=False)); plr.to_csv(f"{TAB}/person_level_robustness.csv", index=False)

# ------------------------------------------------------------------------------------------------ A4
hdr("A4. Level and control definitions")
lv = []
d["title_l"] = d.title_raw.fillna("").str.strip().str.lower()
for l, g in d.groupby("seniority"):
    top = g.title_l.value_counts().head(5)
    lv.append({"level": int(l), "assignment_rule": "raw 06c_it_positions.seniority (1-7, vendor-coded per title spell); "
               "taken unchanged in src/v4_stage1a_base.py; promotion = next spell at the same firm has a higher level",
               "top5_titles": "; ".join(f"{t} ({n})" for t, n in top.items()), "n_spells": len(g),
               "median_experience_years": g.experience_at_spell.median(), "share_delayed": g.delayed.mean(), "mean_exit_pp": g.exit.mean()})
lv = pd.DataFrame(lv); print(lv.drop(columns="assignment_rule").round(3).to_string(index=False)); lv.to_csv(f"{TAB}/level_definitions.csv", index=False)
ctl = pd.DataFrame([
 ["experience_at_spell", "individual", "years from career start (earliest spell start >= 1990, any employer) to this spell's start", "06c_it_positions via spell_base", "never missing in mid-career sample (defines mid-career 6-15 yrs)"],
 ["experience_sq", "individual", "experience_at_spell squared", "derived", "as above"],
 ["C(seniority)", "job", "dummies for seniority level l (1-7), level 1 or lowest present = reference", "06c_it_positions.seniority", "spells without seniority not in panel"],
 ["C(job_family)", "job", "dummies for 11 job families from title rules + TF-IDF fallback (v4); reference = first level alphabetically", "job_family_map_v5 (v4 code)", "unmapped titles -> admin_legal_other"],
 ["log_firm_size", "firm", "log of crosswalk users at the firm (sum of n_users over its rcids)", "crosswalk_v3.csv", "none missing (127 firms)"],
 ["log_review_volume", "firm", "log of number of reviews at the firm", "All_rev_combined.csv", "none missing (all firms >= 200 reviews)"],
 ["C(naics2)", "industry", "industry dummies k: modal naics2 over the firm's spells", "06c_it_positions.naics_code", "NA category if no code (none in sample)"]],
 columns=["control", "level", "construction", "source", "missing_value_coding"])
ctl["used_in_columns"] = ["2-6", "2-6", "2-6", "2-6", "3,4,6 (absorbed in 5)", "3,4,6 (absorbed in 5)", "4,6 (absorbed in 5)"]
ctl.to_csv(f"{TAB}/control_definitions.csv", index=False); print(ctl[["control", "level", "used_in_columns"]].to_string(index=False))
check("A-stage regression sample N equals v5 (10,275)", len(d) == 10275)
save_checks("stage1")
print(f"stage 1 done ({time.time()-t0:.0f}s)")
