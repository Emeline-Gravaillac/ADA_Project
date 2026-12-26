"""Stage 4: pooled linear baselines (OLS, ridge, lasso) -> results/linear_models.csv, lasso_coefficients.csv"""
import numpy as np, pandas as pd, helpers as h
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import r2_score

df = pd.read_csv(h.PROCESSED / "tea_panel.csv").dropna(subset=["yield_anom"]).reset_index(drop=True)
ONI = [c for c in df if c.startswith("oni_")]
WX = [c for c in df if c.endswith(("_z", "_z_prev"))]
SETS = {"ENSO only": ONI, "Weather only": WX, "Both": ONI + WX}
y, g, yr = df.yield_anom, df.country, df.year
print(f"{len(df)} rows, {g.nunique()} countries, {yr.min()}-{yr.max()}; {len(ONI)} ENSO, {len(WX)} weather features")


def evaluate(name, model, cols):
    """Out-of-sample R2 under k-fold, leave-country-out and expanding-window splits."""
    X, out = df[cols], {"model": name, "features": len(cols)}
    for label, splits in [("k-fold", KFold(5, shuffle=True, random_state=h.SEED).split(df)),
                          ("country-out", GroupKFold(5).split(df, groups=g)),
                          ("expanding", h.year_splits(yr))]:
        p = np.full(len(X), np.nan) #exp window leaves early years untested
        for tr, te in splits:
            p[te] = model.fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
        m = np.isfinite(p)
        out[label] = r2_score(y[m], p[m])
    return out


pipe = lambda m: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), m)
ridge = lambda: pipe(RidgeCV(alphas=np.logspace(-2, 4, 25)))
CORE = ["tmax_z", "rain_dry3_z", "dry_months_z", "oni_peak_prev"]          # chosen a priori
poly = make_pipeline(SimpleImputer(strategy="median"), PolynomialFeatures(2, include_bias=False),
                     StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25)))
res = pd.DataFrame([evaluate(f"Ridge - {k}", ridge(), v) for k, v in SETS.items()]
                   + [evaluate("OLS - Both", pipe(LinearRegression()), SETS["Both"]),
                      evaluate("Ridge - 4 core features", ridge(), CORE),
                      evaluate("Ridge - core + squares and interactions", poly, CORE)])
print(res)

# lasso: which features survive?
las = pipe(LassoCV(cv=5, random_state=h.SEED, max_iter=5000)).fit(df[SETS["Both"]], y)
coef = pd.Series(las[-1].coef_, index=SETS["Both"])
print(f"lasso alpha = {las[-1].alpha_:.4f};  {(coef != 0).sum()} of {len(coef)} features kept")

# El Nino peak x macro-region
inter = pd.get_dummies(df.region, prefix="", prefix_sep="").mul(df.oni_peak_prev, axis=0)
m = make_pipeline(StandardScaler(), LinearRegression()).fit(inter, y)
print("yield anomaly per 1 SD of ONI x region:\n", pd.Series(m[-1].coef_, index=inter.columns).sort_values())

res.to_csv(h.RESULTS / "linear_models.csv", index=False)
coef.to_csv(h.RESULTS / "lasso_coefficients.csv")
