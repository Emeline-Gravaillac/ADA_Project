"""Stage 8: PCA and clustering of countries' weather-response profiles -> fig6, country_pca.csv, skill_diagnosis.csv"""
import warnings
import numpy as np, pandas as pd, helpers as h
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, adjusted_rand_score
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
plt = h.pyplot()
df = pd.read_csv(h.PROCESSED / "tea_panel.csv").dropna(subset=["yield_anom"])
F = [c for c in df if c.startswith("oni_") or c.endswith(("_z", "_z_prev"))]
skill = pd.read_csv(h.RESULTS / "country_skill.csv", index_col=0)          # stage 5

#profile = correlation of yield anomaly with each feature, per country; null = shuffled targets
profile = lambda d: d.groupby("country")[["yield_anom"] + F].corr().unstack()["yield_anom"][F]
P = profile(df)
rng = np.random.default_rng(h.SEED)
shuffled = lambda: profile(df.assign(yield_anom=df.groupby("country").yield_anom.transform(
    lambda s: rng.permutation(s.to_numpy()))))

pca = PCA(random_state=h.SEED).fit(P)
ev = pca.explained_variance_ratio_
Z = pd.DataFrame(pca.transform(P)[:, :2], index=P.index, columns=["PC1", "PC2"])
null_ev = [PCA(1).fit(shuffled()).explained_variance_ratio_[0] for _ in range(200)]
print(f"PC1 {ev[0]:.1%} (shuffled 95th percentile {np.quantile(null_ev, .95):.1%}), PC2 {ev[1]:.1%}")
load = pd.DataFrame(pca.components_[:2].T, index=F, columns=["PC1", "PC2"])
print(load.loc[load.abs().max(axis=1).nlargest(8).index].round(2))

# k-means and Gaussian mixture on the first two PCs, silhouette vs shuffled
sil = {k: silhouette_score(Z, KMeans(k, n_init=20, random_state=h.SEED).fit_predict(Z)) for k in range(2, 7)}
bic = {k: GaussianMixture(k, n_init=5, random_state=h.SEED).fit(Z).bic(Z) for k in range(2, 7)}
best_k = max(sil, key=sil.get)
null_sil = [max(silhouette_score(z, KMeans(k, n_init=5, random_state=h.SEED).fit_predict(z)) for k in (2, 3))
            for z in (PCA(2).fit_transform(shuffled()) for _ in range(200))]
km = KMeans(best_k, n_init=20, random_state=h.SEED).fit_predict(Z)
gm = GaussianMixture(best_k, n_init=5, random_state=h.SEED).fit(Z).predict(Z)
print(pd.DataFrame({"silhouette": sil, "GMM BIC": bic}))
print(f"best k = {best_k}: silhouette {sil[best_k]:.3f} vs shuffled 95th percentile {np.quantile(null_sil, .95):.3f}; "
      f"k-means / GMM adjusted Rand {adjusted_rand_score(km, gm):.2f}")
Z["cluster"], Z["responsive"] = km, skill.responsive.reindex(Z.index)
print(Z.join(skill[["skill", "p"]]).sort_values("PC1", ascending=False).round(2))

#Spearman correlations with country characteristics
fao = pd.read_csv(h.RAW / "faostat_tea.csv", low_memory=False)
fao = fao[(fao.Year >= h.BREAK) & fao.Element.isin(["Production", "Area harvested"])]
reg = pd.read_csv(h.REGIONS)
X = pd.DataFrame({"official share": fao.groupby("Area").Flag.apply(lambda s: (s == "A").mean()),
                  "log tea area": np.log(df.groupby("country").area_ha.median()),
                  "volatility": df.groupby("country").yield_anom.std(),
                  "region points": reg.groupby("country").size(),
                  "abs latitude": reg.groupby("country").lat.mean().abs()}).reindex(P.index)
diag = pd.DataFrame({c: spearmanr(X[c], skill.skill.reindex(P.index)) for c in X}, index=["rho", "p"]).T
print(diag)

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(Z.PC1, Z.PC2, c=np.where(Z.responsive, "#E45756", "#4C78A8"), s=40, zorder=3)
short = {"China, mainland": "China", "China, Taiwan Province of": "Taiwan", "Iran (Islamic Republic of)": "Iran",
         "United Republic of Tanzania": "Tanzania", "Republic of Korea": "Korea", "Papua New Guinea": "PNG"}
for c, r in Z.iterrows():
    ax.annotate(short.get(c, c), (r.PC1, r.PC2), fontsize=7, textcoords="offset points",
                xytext=(3, -9) if c in ("Indonesia", "Malawi") else (3, 3))
ax.axhline(0, color="k", lw=.5)
ax.axvline(0, color="k", lw=.5)
ax.set(xlabel=f"PC1 ({ev[0]:.0%}): wet and cool years good, dry and hot years bad",
       ylabel=f"PC2 ({ev[1]:.0%}): El Nino and Q3 heat",
       title="Countries' weather-response profiles (red: beat the null in stage 5)")
h.save(fig, "fig6_pca_countries.png")
 
Z.to_csv(h.RESULTS / "country_pca.csv")
load.to_csv(h.RESULTS / "pca_loadings.csv")
diag.to_csv(h.RESULTS / "skill_diagnosis.csv")
