"""Stage 5: one ridge model per country vs a permutation null -> fig3, country_skill*.csv, raw_correlations.csv"""
import numpy as np, pandas as pd, helpers as h
from sklearn.linear_model import RidgeCV

plt = h.pyplot()
df = pd.read_csv(h.PROCESSED / "tea_panel.csv").sort_values(["country", "year"])
df["d_log"] = df.groupby("country").yield_t_ha.transform(lambda s: np.log(s).diff()) #robustn target
F = [c for c in df if c.startswith("oni_") or c.endswith(("_z", "_z_prev"))]
print(len(F), "features:", ", ".join(F))

#raw correlations: best |r| per country vs the same on shuffled targets
d = df.dropna(subset=["yield_anom"])
best = lambda g: g[F].corrwith(g.yield_anom).abs().max()
real = d.groupby("country").apply(best, include_groups=False)
rng0 = np.random.default_rng(h.SEED)
null = pd.DataFrame({b: d.assign(yield_anom=d.groupby("country").yield_anom.transform(
    lambda s: rng0.permutation(s.to_numpy()))).groupby("country").apply(best, include_groups=False) for b in range(200)})
raw = pd.DataFrame({"best_abs_r": real, "null_median": null.median(axis=1), "null_95": null.quantile(.95, axis=1)})
raw["above_null_95"] = raw.best_abs_r > raw.null_95
print(f"median best |r|: {real.median():.2f} real vs {null.median().median():.2f} shuffled; "
      f"{(real > .3).sum()} countries above 0.3, {raw.above_null_95.sum()} above their shuffled 95th percentile")

# per-country ridge (penalty re-chosen in every training fold), 200 shuffles
RIDGE = RidgeCV(alphas=np.logspace(-2, 4, 25))

def test_country(g, target, rng):
    g = g.dropna(subset=[target])
    X, y = g[F].fillna(g[F].median()).to_numpy(), g[target].to_numpy()
    return pd.concat([pd.Series({"n": len(y)}), h.perm_test(RIDGE, X, y, rng)])

rng = np.random.default_rng(h.SEED)
out = pd.concat({c: test_country(g, "yield_anom", rng) for c, g in df.groupby("country")}, axis=1).T
out = out.join(df.groupby("country").region.first()).sort_values("skill", ascending=False)
out["responsive"] = out.p < .05
print(f"{out.responsive.sum()} of {len(out)} countries beat the null at p < 0.05\n", out)

#robustness: same test on the yoy change in log yield
alt = pd.concat({c: test_country(g, "d_log", rng) for c, g in df.groupby("country")}, axis=1).T
comp = out[["skill", "p"]].join(alt[["skill", "p"]], rsuffix="_dlog")
comp["both"] = (comp.p < .05) & (comp.p_dlog < .05)
print(f"{comp.both.sum()} countries significant under both targets\n", comp[out.responsive | comp.both])

#strongest ridge coefficients of the responsive countries
for c in out[out.responsive].index:
    g = d[d.country == c]
    coef = pd.Series(RIDGE.fit(g[F].fillna(g[F].median()), g.yield_anom).coef_, index=F)
    print(c, coef[coef.abs().nlargest(3).index].round(3).to_dict())

# fig3 (axis cut at -1 so one extreme country does not squash the rest)
fig, ax = plt.subplots(figsize=(6.6, 5.4))
o, lo = out.sort_values("skill"), -1.0
ax.barh(o.index, o.skill.clip(lower=lo), color=np.where(o.responsive, "#4C78A8", "#BBBBBB"))
for c, v in o.skill[o.skill < lo].items():
    ax.text(lo + .02, c, f"{v:.2f} (axis cut)", va="center", fontsize=7)
ax.plot(o.null_95, o.index, "k.", ms=4, label="95th percentile of the shuffled null")
ax.axvline(0, color="k", lw=.6)
ax.set(xlim=(lo, None), xlabel="Cross-validated skill against the training-fold mean", ylabel="",
       title="Only some countries' yields respond to weather")
ax.legend(frameon=False, fontsize=8, loc="lower right")
ax.tick_params(labelsize=8)
h.save(fig, "fig3_country_skill.png")

out.to_csv(h.RESULTS / "country_skill.csv")
raw.to_csv(h.RESULTS / "raw_correlations.csv")
comp.to_csv(h.RESULTS / "country_skill_robustness.csv")
