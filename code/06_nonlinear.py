"""Stage 6: tree, forest, boosting and neural network, pooled and per country -> fig4, *_models.csv"""
import warnings
import numpy as np, pandas as pd, helpers as h
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold, KFold
from sklearn.base import clone

warnings.filterwarnings("ignore", category=UserWarning) #small network doesn't converge
plt = h.pyplot()
df = pd.read_csv(h.PROCESSED / "tea_panel.csv").dropna(subset=["yield_anom"]).reset_index(drop=True)
F = [c for c in df if c.startswith("oni_") or c.endswith(("_z", "_z_prev"))]
X, y, g, yr = df[F].fillna(df[F].median()), df.yield_anom, df.country, df.year
MODELS = {
    "Ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25))),
    "Decision tree": DecisionTreeRegressor(max_depth=3, min_samples_leaf=5, random_state=h.SEED),
    "Random forest": RandomForestRegressor(n_estimators=60, min_samples_leaf=3, random_state=h.SEED),
    "Gradient boosting": HistGradientBoostingRegressor(max_depth=2, learning_rate=.1, max_iter=120,
                                                      min_samples_leaf=5, random_state=h.SEED),
    "Neural network": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(16,), alpha=1.0,
                                                                   max_iter=600, random_state=h.SEED)),
}
CTRY = {c: (gg[F].fillna(gg[F].median()).to_numpy(), gg.yield_anom.to_numpy()) for c, gg in df.groupby("country")}


def pooled(model):
    """Out-of-sample R2 of the pooled panel under the three validation schemes."""
    out = {}
    for label, splits in [("k-fold", KFold(5, shuffle=True, random_state=h.SEED).split(X)),
                          ("country-out", GroupKFold(5).split(X, groups=g)),
                          ("expanding", h.year_splits(yr))]:
        p = np.full(len(X), np.nan)
        for tr, te in splits:
            p[te] = clone(model).fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
        m = np.isfinite(p)
        out[label] = 1 - ((y[m] - p[m]) ** 2).sum() / ((y[m] - y[m].mean()) ** 2).sum()
    return out


pooled_res = pd.DataFrame({k: pooled(v) for k, v in MODELS.items()}).T
print(pooled_res)

#per country: screen all models, then nulls (50 shuffles) for at most six candidates above 0.2
skills = pd.DataFrame({k: {c: h.cv_skill(m, *CTRY[c]) for c in CTRY} for k, m in MODELS.items()})
skills["best"] = skills.max(axis=1)
skills["best model"] = skills[list(MODELS)].idxmax(axis=1)
print(skills.sort_values("best", ascending=False).head(10))
rng = np.random.default_rng(h.SEED)
cand = skills.nlargest(6, "best").query("best > .2")
print(pd.DataFrame({c: h.perm_test(MODELS[r["best model"]], *CTRY[c], rng, 50)
                    for c, r in cand.iterrows()}).T.join(cand["best model"]))

#Kenya: every model with 200 shuffles, and permutation importance of the best one
kenya = pd.DataFrame({k: h.perm_test(m, *CTRY["Kenya"], np.random.default_rng(h.SEED), 200)
                      for k, m in MODELS.items()}).T
print(kenya)
bm = kenya.skill.idxmax()
imp = permutation_importance(clone(MODELS[bm]).fit(*CTRY["Kenya"]), *CTRY["Kenya"], n_repeats=50,
                             random_state=h.SEED, scoring="r2")
print(f"importance ({bm}, in-sample):\n", pd.Series(imp.importances_mean, index=F).nlargest(6))

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
pooled_res.plot.bar(ax=ax[0], rot=20, width=.8)
ax[0].axhline(0, color="k", lw=.6)
ax[0].set(ylabel="R-squared", title="Pooled: no model has skill", xlabel="")
ax[0].legend(fontsize=7, frameon=False)
kenya.skill.plot.bar(ax=ax[1], rot=20, color="#4C78A8", width=.7)
ax[1].plot(range(len(kenya)), kenya.null_95, "k.", ms=6, label="95th percentile of the null")
ax[1].axhline(0, color="k", lw=.6)
ax[1].set(ylabel="Skill vs the average year", title="Kenya: the signal is there, and it bends", xlabel="")
ax[1].legend(fontsize=7, frameon=False)
h.save(fig, "fig4_models.png")

pooled_res.to_csv(h.RESULTS / "pooled_models.csv")
skills.to_csv(h.RESULTS / "country_model_skills.csv")
kenya.to_csv(h.RESULTS / "kenya_models.csv")
