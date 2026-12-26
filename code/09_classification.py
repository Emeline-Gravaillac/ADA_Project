"""Stage 9: classify bad years (anomaly < 0), Kenya and all countries -> fig7, kenya_classif*.csv, year_ahead_screen.csv"""
import warnings
import numpy as np, pandas as pd, helpers as h
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from sklearn.model_selection import (StratifiedKFold, RepeatedStratifiedKFold, GroupKFold, cross_val_score,
                                     cross_val_predict, permutation_test_score)
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix, classification_report

warnings.filterwarnings("ignore")
plt = h.pyplot()
df = pd.read_csv(h.PROCESSED / "tea_panel.csv").sort_values(["country", "year"])
df["yield_anom_prev"] = df.groupby("country").yield_anom.shift()  # last year's result, known ahead
df = df.dropna(subset=["yield_anom"]).assign(bad=lambda d: (d.yield_anom < 0).astype(int))
F = [c for c in df if c.startswith("oni_") or c.endswith(("_z", "_z_prev"))]
AHEAD = ["oni_peak_prev", "rain_dry3_z_prev", "rain_q4_z_prev"]
SETS = {"same season (heat)": ["tmax"], "a year ahead": AHEAD, "everything": F}
ke = df[df.country == "Kenya"]
Xk = lambda cols: ke[cols].fillna(ke[cols].median())
sc = lambda m: make_pipeline(StandardScaler(), m)
print(f"bad years: {df.bad.mean():.0%} of all country-years; Kenya {ke.bad.sum()} of {len(ke)}")

# pooled, leave-country-out
Xp = df[F].fillna(df[F].median())
auc_pooled = cross_val_score(sc(LogisticRegression(C=.1, max_iter=2000)), Xp, df.bad, cv=GroupKFold(5),
                             groups=df.country, scoring="roc_auc").mean()
print(f"pooled logistic regression, leave-country-out ROC AUC: {auc_pooled:.3f}")

# Kenya: five classifiers x three information sets, repeated stratified CV
CLF = {"Logistic regression": sc(LogisticRegression()),
       "k-nearest neighbours": sc(KNeighborsClassifier(7)),
       "Naive Bayes": sc(GaussianNB()),
       "Decision tree": DecisionTreeClassifier(max_depth=2, min_samples_leaf=4, random_state=h.SEED),
       "GP classifier": sc(GaussianProcessClassifier(C(1.0) * RBF(1.0), random_state=h.SEED))}
rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=h.SEED)
auc = pd.DataFrame({s: {k: cross_val_score(m, Xk(c), ke.bad, cv=rcv, scoring="roc_auc").mean()
                        for k, m in CLF.items()} for s, c in SETS.items()})
print(auc)

#logistic regresion against a shuffled null
cv5 = StratifiedKFold(5, shuffle=True, random_state=h.SEED)


def ptest(cols, y=ke.bad, X=None, n=200):
    s, null, p = permutation_test_score(sc(LogisticRegression()), Xk(cols) if X is None else X, y, cv=cv5,
                                        scoring="roc_auc", n_permutations=n, random_state=h.SEED)
    return pd.Series({"AUC": s, "p": p, "null_95": np.quantile(null, .95)})


tests = pd.DataFrame({k: ptest(c) for k, c in {**SETS, "El Nino peak only": ["oni_peak_prev"],
                                                "last year's yield only": ["yield_anom_prev"]}.items()}).T
print(tests)
print("year ahead as a regression:\n", h.perm_test(sc(RidgeCV(alphas=np.logspace(-2, 4, 25))), Xk(AHEAD).to_numpy(),
                                                   ke.yield_anom.to_numpy(), np.random.default_rng(h.SEED), 200))

# out-of-fold probabilities, confusion matrices
prob = {k: cross_val_predict(sc(LogisticRegression()), Xk(c), ke.bad, cv=cv5, method="predict_proba")[:, 1]
        for k, c in SETS.items()}
for k in ["same season (heat)", "a year ahead"]:
    print(f"--- {k}: AUC {roc_auc_score(ke.bad, prob[k]):.3f}")
    print(pd.DataFrame(confusion_matrix(ke.bad, prob[k] > .5), index=["actual good", "actual bad"],
                       columns=["predicted good", "predicted bad"]))
    print(classification_report(ke.bad, prob[k] > .5, target_names=["good", "bad"], digits=2))

# effects from logistic regressions fitted on all years
heat = sc(LogisticRegression()).fit(Xk(["tmax"]), ke.bad)
grid = np.linspace(ke.tmax.min(), ke.tmax.max(), 400)
p_grid = heat.predict_proba(pd.DataFrame({"tmax": grid}))[:, 1]
print(f"P(bad year) passes 50% when the hottest day exceeds {grid[np.argmax(p_grid > .5)]:.1f} °C")
ahead = sc(LogisticRegression()).fit(Xk(AHEAD), ke.bad)
print("year-ahead coefficients (per 1 SD):", pd.Series(ahead[-1].coef_[0], index=AHEAD).round(2).to_dict())

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k, ls in zip(SETS, ["-", "--", ":"]):
    fpr, tpr, _ = roc_curve(ke.bad, prob[k])
    ax[0].plot(fpr, tpr, ls, lw=2, label=f"{k} (AUC {roc_auc_score(ke.bad, prob[k]):.2f})")
ax[0].plot([0, 1], [0, 1], color="grey", lw=.8)
ax[0].set(xlabel="False-alarm rate", ylabel="Share of bad years caught", title="Kenya: flagging bad tea years")
ax[0].legend(frameon=False, fontsize=8, loc="lower right")
ax[1].plot(grid, p_grid, color="#4C78A8", lw=2, label="logistic regression")
ax[1].scatter(ke.tmax, ke.bad + np.random.default_rng(h.SEED).uniform(-.03, .03, len(ke)), s=18, color="k",
              zorder=3, label="observed (1 = bad year)")
ax[1].axhline(.5, color="grey", lw=.6, ls="--")
ax[1].set(xlabel="Hottest day of the year (°C, NASA POWER)", ylabel="P(bad year)",
          title="The hotter the dry-season peak, the likelier a bad year")
ax[1].legend(frameon=False, fontsize=8)
h.save(fig, "fig7_classification_kenya.png")

#year-ahead screen of every country with >= 5 good and 5 bad years (100 shuffles)
screen = pd.DataFrame({c: ptest(AHEAD, g.bad, g[AHEAD].fillna(g[AHEAD].median()), n=100)
                       for c, g in df.groupby("country") if min(g.bad.sum(), (1 - g.bad).sum()) >= 5}).T
screen = screen.join(df.groupby("country").region.first()).sort_values("AUC", ascending=False)
print(f"{len(screen)} countries tested; {(screen.p < .05).sum()} beat the null at p < 0.05\n", screen.head(8))

auc.to_csv(h.RESULTS / "kenya_classifiers_auc.csv")
tests.to_csv(h.RESULTS / "kenya_classification_tests.csv")
screen.to_csv(h.RESULTS / "year_ahead_screen.csv")
