"""Stage 2: country x year panel -> data/processed/tea_panel.csv, results/cleaning_log.csv"""
import numpy as np, pandas as pd, helpers as h

log = []
fao = pd.read_csv(h.RAW / "faostat_tea.csv", low_memory=False)
log.append(("FAOSTAT tea records, all areas and elements, 1961-2024", len(fao)))
# countries only: codes >= 5000 are aggregates, "China" duplicates "China, mainland", USSR / Ethiopia PDR dissolved
fao = fao[(fao["Area Code"] < 5000) & ~fao.Area.isin(["China", "USSR", "Ethiopia PDR"]) & fao.Year.between(h.Y0, h.Y1)]
log.append(("records left without aggregates, duplicate China, dissolved states; 1981-2024", len(fao)))

# yield computed from production/area (FAOSTAT's own yield is mostly estimates)
print(fao.groupby("Element").Flag.value_counts(normalize=True).unstack(fill_value=0))
fao = fao[fao.Element.isin(["Production", "Area harvested"])]
p = (fao.pivot_table(index=["Area", "Year"], columns="Element", values="Value").reset_index().rename_axis(columns=None)
     .rename(columns={"Area": "country", "Year": "year", "Area harvested": "area_ha", "Production": "production_t"}))
p["yield_t_ha"] = p.production_t / p.area_ha
print(fao.Flag.value_counts(normalize=True), "\n(A official, E estimate, I imputed, M missing, X other source)")

#1991 break: production x4-6 with flat area (made tea->green leaf), earlier years dropped
print(p[p.country == "India"].set_index("year").production_t.loc[1988:1993])
p = p[p.year >= h.BREAK]
log.append((f"country-years from {h.BREAK} (after the made-tea / green-leaf break)", len(p)))
log.append(("... of which with both production and area", p[["production_t", "area_ha"]].notna().all(axis=1).sum()))

# producers kept: median area >= 1000 ha and a growing-region coordinate
regions = pd.read_csv(h.REGIONS)
big = p.groupby("country").area_ha.median().ge(1000)
big = set(big[big].index)
print("large producers without coordinates:", sorted(big - set(regions.country)))
print("coordinates not matching a FAOSTAT name:", sorted(set(regions.country) - set(p.country)))
keep = big & set(regions.country)
log.append((f"country-years in the {len(keep)} countries kept (>= 1,000 ha, with coordinates)", p.country.isin(keep).sum()))

# weather: mean of each country's regions, then annual / quarterly features
monthly = pd.concat([h.read_power(h.RAW / "power" / f"{h.region_id(c, r)}.json").assign(country=c)
                     for c, r, *_ in regions.itertuples(index=False)])
monthly = monthly.groupby(["country", "year", "month"], as_index=False).mean(numeric_only=True)
weather = pd.concat([h.annual_weather(g).assign(country=c) for c, g in monthly.groupby("country")]).reset_index()
print(weather.drop(columns="country").describe().round(1))

#z-scores against each country's 1991-2020 normal
W = [c for c in weather.columns if c not in ("country", "year")]
base = weather[weather.year.between(*h.CLIM)].groupby("country")[W]
z = (weather.set_index("country")[W] - base.mean()) / base.std()
weather = weather.join(z.set_axis(weather.index).add_suffix("_z"))
print(len(W), "weather variables:", ", ".join(W))

# El Nino: NDJ peak of year t-1 (known before the harvest), same-year DJF / JJA, annual mean
o = h.read_oni()
oni = pd.DataFrame({"oni_peak_prev": o.NDJ.shift(), "oni_djf": o.DJF, "oni_jja": o.JJA,
                    "oni_mean": o.mean(axis=1)}).rename_axis("year").reset_index()
print(oni[oni.year.between(h.Y0, h.Y1)].nlargest(6, "oni_djf").round(2).to_string(index=False))

#target: log yield minus the mean of the previous 5 years; lagged dry-season rain (perennial crop)
df = (p[p.country.isin(keep)].merge(weather, on=["country", "year"], how="left")
        .merge(oni, on="year", how="left").sort_values(["country", "year"]))
df["region"] = df.country.map(h.REGION_OF)
df["yield_anom"] = df.groupby("country").yield_t_ha.transform(lambda s: h.backward_anomaly(np.log(s)))
for c in ["rain_dry3_z", "rain_q4_z"]:
    df[c + "_prev"] = df.groupby("country")[c].shift()
log.append(("country-years with a usable target (>= 3 earlier years)", df.yield_anom.notna().sum()))

for d in (h.PROCESSED, h.RESULTS):
    d.mkdir(parents=True, exist_ok=True)
df.to_csv(h.PROCESSED / "tea_panel.csv", index=False)
log = pd.DataFrame(log, columns=["step", "rows"])
log.to_csv(h.RESULTS / "cleaning_log.csv", index=False)
print(log.to_string(index=False))
print("missing values (%):\n", (df.isna().mean() * 100).round(1).loc[lambda s: s > 0])
