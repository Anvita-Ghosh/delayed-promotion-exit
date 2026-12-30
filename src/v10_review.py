"""v10 review of the main coefficients (beta_1, beta_2, beta_3). Read-only on all earlier outputs; writes only to
outputs_v10_review/. Same research design as v8 (same index, samples, Delayed, exit, columns, clustering).
  R1 UOI direction and scaling (firm-weighted vs spell-weighted moments)
  R2 Delayed switch-on, threshold timing vs index window vs exit window
  R3 hazard sample: duplicate person-months from overlapping spells at the same firm
  R4 open spells: how many Delayed spells are open (exit = 0 by construction), and whether that differs by UOI
  R5 sample sizes / descriptives vs the extract; persons with several spells
  R6 time effects: the project specification (CLAUDE.md) includes a cohort effect alpha_cohort, absent from the v8
     columns; re-estimate columns 4 and 5 with cohort (spell-start year) effects, plus calendar-year effects in the
     hazard design and threshold-year effects in the spell design
  R7 functional form: logit versions of column 4 (scale check for the sign of beta_2)"""
import os, sys, json, time
sys.path.insert(0, "src")
from v8_common import *                       # reads v8 files; nothing below writes to outputs_v8
from v5_reg import ols, wild_bootstrap, p_one_sided_pos, formula_terms
import statsmodels.formula.api as smf

OUT = "outputs_v10_review"; os.makedirs(OUT, exist_ok=True)
LOGF = open(f"{OUT}/review_log.txt", "w")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOGF.write(s + "\n"); LOGF.flush()
FIND = []
def finding(code, item, result, verdict, detail=""):
    FIND.append({"check": code, "item": item, "result": result, "verdict": verdict, "detail": detail}); log(f"[{verdict}] {code} {item}: {result} {detail}")

t0 = time.time()
CH = json.load(open("outputs_v8/logs/index_choice.json")); CHOSEN, ALT, FIX = CH["chosen"], CH["alternative"], int(CH["fixed_cut"])
S8 = pd.read_parquet("outputs_v8/data/spell_samples_v8.parquet")
R = pd.read_csv("outputs_v8/data/uoi8_final_firm_rating.csv").set_index("firm_key")
ST3 = pd.read_pickle("outputs_v8/data/stage3.pkl"); SP, HZ = ST3["SP"], ST3["HZ"]
full = load_full()

# ------------------------------------------------------------------------------------------------ R1
log("=== R1 UOI direction and scaling")
r_p = R[["UOI", "mean_promotions_rating"]].corr().iloc[0, 1]; r_s = R[["UOI", "mean_job_security_rating"]].corr().iloc[0, 1]
finding("R1", "direction", f"r(UOI, promotions) {r_p:.2f}, r(UOI, job security) {r_s:.2f}", "OK" if r_p < 0 and r_s < 0 else "ERROR")
for c in "abcd":
    u = S8[S8.definition == c].UOI
    finding("R1", f"scaling ({c})", f"firm-weighted mean 0 / SD 1; spell-weighted mean {u.mean():+.2f}, SD {u.std():.2f}", "NOTE",
            "beta_1 is the delay effect at the average FIRM (UOI = 0); beta_2 is per firm-level SD")

# ------------------------------------------------------------------------------------------------ R2
log("=== R2 timing")
for c in "abcd":
    d = S8[S8.definition == c]
    tmin, tmax = pd.to_datetime(d.t).min(), pd.to_datetime(d.t).max()
    finding("R2", f"timing ({c})", f"index reviews < {cut_label(FIX)}; t in {tmin.date()}..{tmax.date()}; exit window (t, t+24]", "OK" if tmin >= pd.Timestamp(cut_label(FIX)) else "ERROR")

# ------------------------------------------------------------------------------------------------ R3
log("=== R3 overlapping spells in the hazard sample")
ov_rows = []
for cl in CELLS:
    s = spell_frame_d2(full, cl, 75); s = s[(s.s0 + s.tq) >= FIX & s.firm_key.isin(R.index)] if False else s[((s.s0 + s.tq) >= FIX) & s.firm_key.isin(R.index)]
    lo = np.maximum(s.s0.to_numpy(), FIX); hi = np.minimum(s.s0.to_numpy() + s["T"].to_numpy() - 1, 2024 * 12 + 11)
    iv = pd.DataFrame({"user": s.user_id.to_numpy(), "firm": s.firm_key.to_numpy(), "lo": lo, "hi": hi})
    iv = iv[iv.hi >= iv.lo].sort_values(["user", "firm", "lo"])
    tot = (iv.hi - iv.lo + 1).sum()
    # union length per (user, firm): merge intervals
    prev_hi = iv.groupby(["user", "firm"]).hi.transform(lambda x: x.shift().cummax())
    over = np.clip(np.minimum(prev_hi.fillna(-1).to_numpy(), iv.hi.to_numpy()) - iv.lo.to_numpy() + 1, 0, None)
    ov_rows.append({"cell": CELL_LABEL[cl], "person_months": int(tot), "overlapping_person_months": int(over.sum()), "share": over.sum() / tot})
    finding("R3", f"duplicate person-months ({CELL_LABEL[cl]})", f"{int(over.sum()):,} of {int(tot):,} ({100 * over.sum() / tot:.2f}%)",
            "OK" if over.sum() / tot < 0.01 else "ISSUE")
OV = pd.DataFrame(ov_rows)

# ------------------------------------------------------------------------------------------------ R4
log("=== R4 open spells")
fl = full.set_index("spell_id")[["open_current", "open_v6"]]
op_rows = []
for c in "abcd":
    d = S8[S8.definition == c].join(fl, on="spell_id")
    d["tercile"] = pd.qcut(R.UOI, 3, labels=["low", "mid", "high"]).reindex(d.firm_key).to_numpy()
    g = d.groupby(["tercile", "delayed"], observed=True).agg(spells=("spell_id", "size"), share_open=("open_current", "mean"),
                                                              exit_pp=("exit_24m_pp", "mean")).reset_index()
    g["cell"] = c; op_rows.append(g)
    o = d[d.open_current]
    finding("R4", f"open spells ({c})", f"{len(o):,} of {len(d):,} spells open; {100 * o.delayed.mean():.0f}% of them Delayed; exit among open = {o.exit_24m_pp.mean():.1f} pp",
            "NOTE", "open spells are Delayed by construction and almost never exit; share by tercile in review_open_spells.csv")
OP = pd.concat(op_rows)

# ------------------------------------------------------------------------------------------------ R5
log("=== R5 sample sizes and descriptives")
fun = pd.read_excel("outputs_v8/tables/v8_report_inputs.xlsx", sheet_name="funnel").set_index("cell")
for cl in CELLS:
    c = CELL_LABEL[cl]; d = S8[S8.definition == c]
    a = full[(full.estimation == 1) & (full[f"in7_{cl}_q75"] == 1)]
    finding("R5", f"N ({c})", f"extract at-risk {len(a):,}; t>=cut & rated & complete -> {len(d):,}; report {int(fun.loc[c, 'final N (complete controls)']):,}; "
            f"share Delayed {d.delayed.mean():.3f}; mean exit {d.exit_24m_pp.mean():.1f} pp; persons {d.user_id.nunique():,}",
            "OK" if len(d) == int(fun.loc[c, "final N (complete controls)"]) else "ERROR",
            f"{(d.groupby('user_id').size() > 1).mean() * 100:.1f}% of persons contribute >1 spell (clustering by firm covers this)")

# ------------------------------------------------------------------------------------------------ R6 time effects
log("=== R6 time effects (cohort / calendar year), columns 4 and 5")
rows = []
for cl in CELLS:
    c = CELL_LABEL[cl]
    d = S8[S8.definition == c].rename(columns={"exit_24m_pp": "exit", "UOI": "uoi"}).copy()
    d["delayed_x_uoi"] = d.delayed * d.uoi; d["naics2"] = d.naics2.astype(str); d["tyear"] = pd.to_datetime(d.t).dt.year
    for col in ("col4", "col5"):
        base = formula_terms(col)
        for lab, extra in (("v8 (no time effects)", []), ("+ cohort (spell-start year) FE", ["C(cohort)"]),
                           ("+ cohort FE + threshold-year FE", ["C(cohort)", "C(tyear)"])):
            f = ols(d, base + extra)
            rows.append({"design": "spell (pp, 24m)", "cell": c, "column": COL_LABEL[col], "time_effects": lab, "b1": f.b["delayed"], "se_b1": f.se["delayed"],
                         "p_b1": f.p["delayed"], "b2": f.b["delayed_x_uoi"], "se_b2": f.se["delayed_x_uoi"], "p_b2_two": f.p["delayed_x_uoi"],
                         "p_b2_onesided": p_one_sided_pos(f, "delayed_x_uoi"),
                         "p_b2_wild_two": wild_bootstrap(f, "delayed_x_uoi", REPS, SEED, "two"),
                         "b3": f.b.get("uoi", np.nan), "se_b3": f.se.get("uoi", np.nan), "N": f.n, "firms": f.G})
            log(f"  spell ({c}) {COL_LABEL[col]:18s} {lab:34s} b1={f.b['delayed']:+.2f} ({f.se['delayed']:.2f}) b2={f.b['delayed_x_uoi']:+.2f} ({f.se['delayed_x_uoi']:.2f})")


class DesignT(Design8):
    """Design8 plus calendar-year and cohort dummies (row-level year; spell-level cohort)."""
    def __init__(self, s, years):
        super().__init__(s)
        self.years = years; self.coh = sorted(s.cohort.dropna().unique())
        self.cols = self.cols + [f"year={y}" for y in years[1:]] + [f"cohort={c}" for c in self.coh[1:]]
        self.pos = {c: i for i, c in enumerate(self.cols)}
    def W(self, s, r, extra=None):
        base = super().W(s, r)
        k0 = base.shape[1]
        W = np.zeros((len(r), len(self.cols))); W[:, :k0] = base
        yv = r["year"].to_numpy()
        for y in self.years[1:]:
            W[:, self.pos[f"year={y}"]] = (yv == y)
        cv = s.cohort.to_numpy()[r["i"].to_numpy()]
        for c in self.coh[1:]:
            W[:, self.pos[f"cohort={c}"]] = (cv == c)
        return W


def hz_names(des, col, extra):
    fe = col == "col5"
    nm = ["const", "delayed", "delayed_x_uoi"] + ([] if fe else ["uoi"]) + ["experience_at_spell", "experience_sq"]
    nm += [x for x in des.cols if x.startswith(("seniority=", "job_family="))]
    if not fe:
        nm += ["log_firm_size", "log_review_volume"] + [x for x in des.cols if x.startswith("naics2=")]
    nm += [x for x in des.cols if x.startswith("band=")]
    for e in extra:
        nm += [x for x in des.cols if x.startswith(e + "=")]
    return nm, fe


for cl in CELLS:
    c = CELL_LABEL[cl]
    s = spell_frame_d2(full, cl, 75); s = s[(s.s0 + s.tq) >= FIX].reset_index(drop=True)
    r = segments8(s, lo_cal=FIX); r["cut"] = FIX
    fk = s.firm_key.to_numpy()[r.i.to_numpy()]
    r["u"] = R.UOI.reindex(fk).to_numpy(); r["ua"] = R.UOI_alt_pc1.reindex(fk).to_numpy(); r["lrv"] = R.log_review_volume_pre.reindex(fk).to_numpy()
    r = r.dropna(subset=["u"]).reset_index(drop=True)
    des = DesignT(s, sorted(r.year.unique())); gr = Grouped(s, r, des)
    for col in ("col4", "col5"):
        for lab, extra in (("v8 (no time effects)", []), ("+ cohort (spell-start year) FE", ["cohort"]),
                           ("+ calendar-year FE", ["year"]), ("+ cohort FE + calendar-year FE", ["cohort", "year"])):
            nm, fe = hz_names(des, col, extra)
            f = gols(gr, nm, fe)
            rows.append({"design": "hazard (pp/month)", "cell": c, "column": COL_LABEL[col], "time_effects": lab, "b1": f.b["delayed"], "se_b1": f.se["delayed"],
                         "p_b1": f.p["delayed"], "b2": f.b["delayed_x_uoi"], "se_b2": f.se["delayed_x_uoi"], "p_b2_two": f.p["delayed_x_uoi"],
                         "p_b2_onesided": gonesided(f, "delayed_x_uoi"), "p_b2_wild_two": gwild(f, "delayed_x_uoi", REPS, SEED, "two"),
                         "b3": f.b.get("uoi", np.nan), "se_b3": f.se.get("uoi", np.nan), "N": f.n, "firms": f.G})
            log(f"  hazard ({c}) {COL_LABEL[col]:18s} {lab:34s} b1={f.b['delayed']:+.3f} ({f.se['delayed']:.3f}) b2={f.b['delayed_x_uoi']:+.3f} ({f.se['delayed_x_uoi']:.3f})")
    if cl == "A":
        # R7 logit, column 4, hazard (scale check)
        nm, fe = hz_names(des, "col4", [])
        s["uoi"] = R.UOI.reindex(s.firm_key).to_numpy()
        lg = V7.glogit(s, r, des, nm, firm_fe=False)
        LOGIT_HZ = {"b2_logodds": lg.b["delayed_x_uoi"], "se": lg.se["delayed_x_uoi"], "p_two": lg.p["delayed_x_uoi"], "b1_logodds": lg.b["delayed"], "ame_delayed_pp": lg.ame_delayed}
        log(f"  R7 hazard logit (a) col4: b2 = {lg.b['delayed_x_uoi']:+.4f} log-odds (SE {lg.se['delayed_x_uoi']:.4f}, p {lg.p['delayed_x_uoi']:.3f}); b1 = {lg.b['delayed']:+.3f}")
    del gr, r
T = pd.DataFrame(rows)
T.to_csv(f"{OUT}/review_time_effects.csv", index=False)

# R7 spell-design logit, column 4
log("=== R7 logit (column 4): proportional scale check")
lg_rows = []
for c in "abcd":
    d = S8[S8.definition == c].copy(); d["y"] = (d.exit_24m_pp > 0).astype(int); d["dxu"] = d.delayed * d.UOI; d["naics2"] = d.naics2.astype(str)
    small = d.naics2.map(d.naics2.value_counts()) < 20          # logit only: tiny sectors with no exits separate perfectly
    d.loc[small, "naics2"] = "other"
    m = smf.logit("y ~ delayed + dxu + UOI + experience_at_spell + experience_sq + C(seniority) + C(job_family) + log_firm_size + log_review_volume + C(naics2)",
                  d).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(d.firm_key)[0]})
    lg_rows.append({"design": "spell logit, col 4", "cell": c, "b2_logodds": m.params["dxu"], "se": m.bse["dxu"], "p_two": m.pvalues["dxu"], "b1_logodds": m.params["delayed"]})
    log(f"  spell logit ({c}): b2 = {m.params['dxu']:+.3f} log-odds (SE {m.bse['dxu']:.3f}, p {m.pvalues['dxu']:.3f})")
lg_rows.append({"design": "hazard logit, col 4", "cell": "a", **LOGIT_HZ})
LG = pd.DataFrame(lg_rows)

FI = pd.DataFrame(FIND)
FI.to_csv(f"{OUT}/review_findings.csv", index=False); T.to_csv(f"{OUT}/review_time_effects.csv", index=False)
OV.to_csv(f"{OUT}/review_overlap.csv", index=False); OP.to_csv(f"{OUT}/review_open_spells.csv", index=False); LG.to_csv(f"{OUT}/review_logit.csv", index=False)
pd.to_pickle({"FIND": FI, "T": T, "OV": OV, "OP": OP, "LG": LG}, f"{OUT}/review.pkl")
log(f"done ({time.time() - t0:.0f}s)")
