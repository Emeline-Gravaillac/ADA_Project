"""Stage 3: explore the panel -> figures fig1, fig2"""
import pandas as pd, helpers as h

plt = h.pyplot()
df = pd.read_csv(h.PROCESSED / "tea_panel.csv")

# a row = one country-year
print(f"{len(df):,} country-years, {df.country.nunique()} countries, {df.year.min()}-{df.year.max()}")
y24 = df[df.year == 2024]
print(y24.nlargest(10, "production_t")[["country", "region", "area_ha", "production_t", "yield_t_ha"]].round(2))
print(f"2024 production covered: {y24.production_t.sum() / 1e6:.2f} Mt")
print(df.groupby(["region", "country"]).agg(years=("year", "size"), area_ha=("area_ha", "median"),
                                            yield_t_ha=("yield_t_ha", "median")).round(2))

#missing values and largest yield jumps
print((df.isna().mean() * 100).round(1).loc[lambda s: s > 0].to_string() or "no missing values")
print(df.loc[df.yield_anom.abs().nlargest(8).index,
             ["country", "year", "yield_t_ha", "yield_anom", "rain_dry3_z", "oni_peak_prev"]].round(2))
print(df.yield_anom.describe())
print("most volatile:\n", df.groupby("country").yield_anom.std().nlargest(5))

# fig1 yields and anomalies of the six largest producers
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for c in df.groupby("country").production_t.median().nlargest(6).index:
    s = df[df.country == c]
    ax[0].plot(s.year, s.yield_t_ha, label=c, lw=1.2)
    ax[1].plot(s.year, s.yield_anom, lw=1.2)
ax[0].set(xlabel="Year", ylabel="Yield (t/ha)", title="Tea yield, six largest producers")
ax[0].legend(fontsize=7, frameon=False)
ax[1].axhline(0, color="k", lw=.6)
ax[1].set(xlabel="Year", ylabel="Log yield anomaly", title="After removing the five-year trend")
h.save(fig, "fig1_yields.png")

#ENSO phase from the previous winter's peak: El Nino >= +0.5, La Nina <= -0.5
df["enso"] = pd.cut(df.oni_peak_prev, [-9, -.5, .5, 9], labels=["La Nina", "Neutral", "El Nino"])
tab = df.pivot_table(index="region", columns="enso", values="yield_anom", aggfunc="mean", observed=True)
tab["El Nino - Neutral"] = tab["El Nino"] - tab.Neutral
print("years by phase:", df.groupby("enso", observed=True).year.nunique().to_dict())
print(tab)

fig, ax = plt.subplots(figsize=(6.5, 3.4))
tab["El Nino - Neutral"].sort_values().plot.barh(ax=ax, color="#4C78A8")
ax.axvline(0, color="k", lw=.6)
ax.set(xlabel="Mean log yield anomaly, El Nino minus neutral years", ylabel="",
       title="Who loses and who gains after an El Nino peak")
h.save(fig, "fig2_enso_by_region.png")

# correlations: yield vs El Nino peak by country; dry-season rain vs El Nino peak by region
d = df.dropna(subset=["yield_anom", "oni_peak_prev"])
print(d.groupby(["region", "country"]).apply(lambda g: g.yield_anom.corr(g.oni_peak_prev), include_groups=False)
      .sort_values().round(2))
print(df.groupby("region").apply(lambda g: g.rain_dry3_z.corr(g.oni_peak_prev), include_groups=False).round(2))