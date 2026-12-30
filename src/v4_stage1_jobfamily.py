"""v4 Stage 1: job_family from title_raw (rules + optional TF-IDF/LR fallback)."""
import sys, duckdb, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "src"); from v4_jobfamily_rules import normalise, map_titles, RESIDUAL
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
SEED = 42; P = "data/processed"
con = duckdb.connect(); con.sql("SET memory_limit='4GB'")
B = f"{P}/spell_base_v4.parquet"
t = con.sql(f"""SELECT title_raw, COUNT(*) n_spells_127,
   SUM(CASE WHEN startdate BETWEEN DATE '2010-01-01' AND DATE '2024-05-01' THEN 1 ELSE 0 END) n_spells_window
   FROM '{B}' WHERE firm_key IS NOT NULL GROUP BY 1""").df()
print(f"127-firm spells: {t.n_spells_127.sum():,}; distinct raw titles: {len(t):,}")
t["title_norm"] = normalise(t.title_raw)
g = t.groupby("title_norm", as_index=False)[["n_spells_127"]].sum().sort_values("n_spells_127", ascending=False)
print(f"distinct normalised titles: {len(g):,}")
g["job_family"], g["rule_index"] = map_titles(g.title_norm)
g["family_source"] = np.where(g.rule_index >= 0, "rule", "default")
tot = g.n_spells_127.sum()
print(f"rule pass: strict coverage (not {RESIDUAL}) = {1 - g.loc[g.job_family==RESIDUAL,'n_spells_127'].sum()/tot:.4f}")
print("top 40 unmapped normalised titles after final rules:")
print(g[g.rule_index < 0].head(40)[["title_norm", "n_spells_127"]].to_string(index=False))

# ---- optional model fallback: TF-IDF (char 2-4 + word 1-2) + multinomial LR on rule-mapped titles
lab = g[(g.rule_index >= 0) & (g.title_norm != "")]
Xtr_t, Xte_t, ytr, yte, wtr, wte = train_test_split(lab.title_norm, lab.job_family, np.log1p(lab.n_spells_127),
                                                    test_size=0.2, random_state=SEED, stratify=lab.job_family)
from sklearn.pipeline import make_union
vec = make_union(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, sublinear_tf=True),
                 TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True))
Xtr = vec.fit_transform(Xtr_t); Xte = vec.transform(Xte_t)
clf = LogisticRegression(max_iter=300, C=5.0, random_state=SEED)
clf.fit(Xtr, ytr, sample_weight=wtr)
acc = (clf.predict(Xte) == yte).mean(); accw = np.average(clf.predict(Xte) == yte, weights=wte)
pte = clf.predict_proba(Xte).max(1); hi = pte >= 0.7
print(f"model holdout accuracy vs rules: {acc:.3f} (log-count weighted {accw:.3f}); "
      f"at prob>=0.7: coverage {hi.mean():.3f}, accuracy {(clf.predict(Xte)[hi]==yte.values[hi]).mean():.3f}")
un = g[(g.rule_index < 0) & (g.title_norm != "")]
pr = clf.predict_proba(vec.transform(un.title_norm))
pred = clf.classes_[pr.argmax(1)]; pmax = pr.max(1)
take = (pmax >= 0.7) & (pred != RESIDUAL)
g["model_prob"] = np.nan
g.loc[un.index, "model_prob"] = pmax
g.loc[un.index[take], "job_family"] = pred[take]
g.loc[un.index[take], "family_source"] = "model"
print(f"model fallback assigned {take.sum():,} normalised titles = {un.n_spells_127.values[take].sum():,} spells")
print("largest model-assigned titles:")
print(g[g.family_source=="model"].head(25)[["title_norm","job_family","model_prob","n_spells_127"]].to_string(index=False))

# ---- map file (keyed by title_raw) ----
m = t.merge(g[["title_norm", "job_family", "family_source", "rule_index", "model_prob"]], on="title_norm", how="left")
m.sort_values("n_spells_127", ascending=False).to_csv(f"{P}/job_family_map_v4.csv", index=False)
print(f"saved job_family_map_v4.csv ({len(m):,} raw titles)")

def shares(col):
    s = m.groupby("job_family")[col].sum(); return (s / s.sum()).sort_values(ascending=False)
sh_all, sh_win = shares("n_spells_127"), shares("n_spells_window")
cov_all, cov_win = 1 - sh_all[RESIDUAL], 1 - sh_win[RESIDUAL]
src = m.groupby("family_source").n_spells_window.sum() / m.n_spells_window.sum()
print("\nfamily share of spells (all 127-firm spells | KM window 2010-01..2024-05):")
print(pd.DataFrame({"share_all": sh_all.round(4), "share_window": sh_win.round(4)}).to_string())
print("family_source share (window):", src.round(4).to_dict())
print(f"CHECK coverage >= 85% (non-{RESIDUAL}): all={cov_all:.4f}, window={cov_win:.4f} -> "
      f"{'PASS' if min(cov_all, cov_win) >= 0.85 else 'FAIL'}")
pd.DataFrame({"share_all": sh_all, "share_window": sh_win}).to_csv("outputs/validation/jobfamily_shares_v4.csv")

# ---- validation sample: 300 spells, equal allocation across families, KM window ----
fams = sorted(m.job_family.unique()); k = len(fams); per = [300 // k + (1 if i < 300 % k else 0) for i in range(k)]
con.register("jfm", m[["title_raw", "job_family", "family_source", "title_norm"]])
sp = con.sql(f"""SELECT b.spell_id, b.firm_key, b.seniority, b.startdate, b.title_raw, j.title_norm,
       j.job_family AS predicted_family, j.family_source
   FROM '{B}' b JOIN jfm j USING (title_raw)
   WHERE b.firm_key IS NOT NULL AND b.startdate BETWEEN DATE '2010-01-01' AND DATE '2024-05-01'
   USING SAMPLE reservoir(400000 ROWS) REPEATABLE ({SEED})""").df()
rng = np.random.default_rng(SEED); parts = []
for f, nper in zip(fams, per):
    pool = sp[sp.predicted_family == f]
    parts.append(pool.sample(n=min(nper, len(pool)), random_state=SEED))
vs = pd.concat(parts).sample(frac=1, random_state=SEED); vs["true_family"] = ""
vs.to_csv("outputs/validation/jobfamily_label_sample.csv", index=False)
print(f"saved outputs/validation/jobfamily_label_sample.csv ({len(vs)} rows; per family {dict(vs.predicted_family.value_counts())})")

# ---- figure ----
plt.rcParams.update({"font.size": 12})
d = sh_win.sort_values()
fig, ax = plt.subplots(figsize=(12.8, 7.2), facecolor="white")
ax.barh(d.index, d.values * 100, color="#2a78d6", height=0.6)
for y, v in enumerate(d.values * 100): ax.text(v + 0.4, y, f"{v:.1f}%", va="center", fontsize=11, color="#333")
ax.set_xlabel("Share of spells (%)")
nwin = int(m.n_spells_window.sum())
ax.set_title(f"Job family distribution (title-based, v4)\nSpells at 127 analysis firms, start 2010-01 to 2024-05, N = {nwin:,}; "
             f"non-residual coverage {cov_win:.1%}", loc="left")
for s in ["top", "right"]: ax.spines[s].set_visible(False)
ax.grid(axis="x", color="#e5e5e5"); ax.set_axisbelow(True)
plt.tight_layout(); fig.savefig("outputs/figures/v4/jobfamily_distribution.png", dpi=200); print("saved figure")
