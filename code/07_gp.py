"""Stage 7: Gaussian process for Kenya: heat vs yield -> fig5, gp_kenya_*.csv"""
import warnings
import numpy as np, pandas as pd, helpers as h
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.model_selection import KFold
from sklearn.base import clone

warnings.filterwarnings("ignore") #kernel bound warnings on shuffled targets
plt = h.pyplot()
ke = pd.read_csv(h.PROCESSED / "tea_panel.csv").query("country == 'Kenya'").dropna(subset=["yield_anom"])
y = ke.yield_anom.to_numpy()
print(len(ke), "Kenyan years,", ke.year.min(), "-", ke.year.max())


def gp(d):
    """Signal variance x RBF with one length-scale per input (ARD) + white noise."""
    k = C(1.0) * RBF([1.0] * d, (1e-2, 1e2)) + WhiteKernel(1.0, (1e-5, 1e1))
    return make_pipeline(StandardScaler(), GaussianProcessRegressor(k, normalize_y=True, random_state=h.SEED))


#rain adds anything to heat?
rows = []
for name, cols in {"heat only": ["tmax"], "heat + Q1 rain": ["tmax", "rain_q1"],
                   "heat + Q1 + Q4 rain": ["tmax", "rain_q1", "rain_q4"]}.items():
    k = gp(len(cols)).fit(ke[cols], y)[-1].kernel_
    rows.append({"inputs": name, "skill": h.cv_skill(gp(len(cols)), ke[cols].to_numpy(), y),
                 "length-scales": ", ".join(f"{c} {l:.2f}" for c, l in zip(cols, np.atleast_1d(k.k1.k2.length_scale))),
                 "noise share": k.k2.noise_level / (k.k2.noise_level + k.k1.k1.constant_value)})
sel = pd.DataFrame(rows)
print(sel)

X1 = ke[["tmax"]].to_numpy()
res = h.perm_test(gp(1), X1, y, np.random.default_rng(h.SEED), 200)
print(res)

# fitted curve and out-of-fold predictions (same folds as the skill)
fit = gp(1).fit(X1, y)
grid = np.linspace(X1.min() - .3, X1.max() + .3, 200)[:, None]
mu, sd = fit.predict(grid, return_std=True)
oof = np.empty_like(y)
for tr, te in KFold(5, shuffle=True, random_state=h.SEED).split(X1):
    oof[te] = clone(gp(1)).fit(X1[tr], y[tr]).predict(X1[te])

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].fill_between(grid[:, 0], mu - 2 * sd, mu + 2 * sd, alpha=.2, color="#4C78A8", label="95% interval")
ax[0].plot(grid, mu, color="#4C78A8", lw=2, label="GP mean")
ax[0].scatter(X1, y, s=18, color="k", zorder=3, label="observed years")
ax[0].axhline(0, color="k", lw=.6)
ax[0].set(xlabel="Hottest day of the year (°C, NASA POWER)", ylabel="Log yield anomaly",
          title="Kenya: yields fall in hot years")
ax[0].legend(frameon=False, fontsize=8)
ax[1].plot(ke.year, y, "k.-", lw=1, label="observed")
ax[1].plot(ke.year, oof, color="#4C78A8", lw=1.5, label="GP, out-of-fold")
ax[1].axhline(0, color="k", lw=.6)
ax[1].set(xlabel="Year", ylabel="Log yield anomaly", title=f"Out-of-fold fit (skill {res.skill:.2f})")
ax[1].legend(frameon=False, fontsize=8)
h.save(fig, "fig5_gp_kenya.png")

#where the curve turns, and the coolest vs hottest year
slope = np.gradient(mu, grid[:, 0])
lo, hi = fit.predict([[X1.min()], [X1.max()]])
print(f"steepest decline at {grid[slope.argmin(), 0]:.2f} °C ({slope.min():.3f} log-yield per °C)")
print(f"coolest vs hottest year: {lo:+.3f} vs {hi:+.3f} ({np.expm1(hi - lo):+.1%} yield)")

# month of Kenya's hottest day, and correlation of its heat wiht the ENSO indices
reg = pd.read_csv(h.REGIONS).query("country == 'Kenya'")
m = pd.concat([h.read_power(h.RAW / "power" / f"{h.region_id(c, r)}.json") for c, r, *_ in reg.itertuples(index=False)])
m = m.groupby(["year", "month"]).T2M_MAX.mean().reset_index()
print("month of the hottest day:", m.loc[m.groupby("year").T2M_MAX.idxmax(), "month"].value_counts().to_dict())
print("corr. with heat anomaly:", ke[["oni_peak_prev", "oni_djf", "oni_jja", "oni_mean"]].corrwith(ke.tmax_z).round(2).to_dict())

sel.to_csv(h.RESULTS / "gp_kenya_inputs.csv", index=False)
res.to_csv(h.RESULTS / "gp_kenya_test.csv")
