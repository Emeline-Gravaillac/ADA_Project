"""Shared helpers for the tea & El Niño project"""
import io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

pd.set_option("display.float_format", "{:.3f}".format, "display.width", 160, "display.max_columns", None)

ROOT = Path(__file__).resolve().parents[1]
RAW, PROCESSED, FIGURES, RESULTS = (ROOT / p for p in ("data/raw", "data/processed", "figures", "results"))
REGIONS = ROOT / "data/tea_regions.csv"    # hand-made growing-region coordinates
Y0, Y1, SEED = 1981, 2024, 42              # NASA POWER monthly data start in 1981
CLIM = (1991, 2020)                        # WMO normal period used as the weather baseline
BREAK = 1991                               # FAOSTAT series jump in 1991 (made tea -> green leaf basis)

FAO_URL = "https://bulks-faostat.fao.org/production/Production_Crops_Livestock_E_All_Data_(Normalized).zip"
POWER_URL = "https://power.larc.nasa.gov/api/temporal/monthly/point"
ONI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"

#macro-regions: El Niño affects them differently (drought in South/SE Asia, rain in East Africa)
MACRO = {"South Asia": ["India", "Sri Lanka", "Bangladesh", "Nepal"],
         "East Africa": ["Kenya", "Uganda", "United Republic of Tanzania", "Rwanda", "Burundi", "Malawi",
                         "Mozambique", "Zimbabwe"],
         "East Asia": ["China, mainland", "China, Taiwan Province of", "Japan", "Republic of Korea"],
         "Southeast Asia": ["Viet Nam", "Indonesia", "Malaysia", "Myanmar", "Thailand", "Papua New Guinea"],
         "West Asia": ["Türkiye", "Iran (Islamic Republic of)", "Georgia"],
         "South America": ["Argentina", "Brazil"]}
REGION_OF = {c: r for r, cs in MACRO.items() for c in cs}


def region_id(country, region):
    """File-safe name of a growing region (also the POWER file name)."""
    return "".join(c if c.isalnum() else "_" for c in f"{country}_{region}").strip("_")


# downloads (stage 1 only)
def _get(url, **params):
    import requests
    r = requests.get(url, params=params, timeout=600, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    return r


def download_all():
    """Download FAOSTAT tea rows, NOAA ONI and NASA POWER monthly weather; skip files already present."""
    (RAW / "power").mkdir(parents=True, exist_ok=True)
    if not (f := RAW / "faostat_tea.csv").exists():
        z = zipfile.ZipFile(io.BytesIO(_get(FAO_URL).content))
        name = next(n for n in z.namelist() if "All_Data" in n and n.endswith(".csv"))
        df = pd.read_csv(z.open(name), encoding="latin-1", low_memory=False)
        df[df["Item Code"] == 667].to_csv(f, index=False)          # 667 = "Tea leaves"
    if not (f := RAW / "oni.txt").exists():
        f.write_text(_get(ONI_URL).text)
    for c, r, lat, lon in pd.read_csv(REGIONS).itertuples(index=False):
        if not (f := RAW / "power" / f"{region_id(c, r)}.json").exists():
            f.write_text(_get(POWER_URL, parameters="T2M,T2M_MAX,PRECTOTCORR,ALLSKY_SFC_SW_DWN", community="AG",
                              latitude=lat, longitude=lon, start=Y0, end=Y1, format="JSON").text)
            print("downloaded", f.name)


# readers
def read_power(path):
    """POWER JSON -> monthly table (year, month, parameters); -999 = missing, month 13 = annual (dropped)."""
    df = pd.DataFrame(json.loads(Path(path).read_text())["properties"]["parameter"]).replace(-999, np.nan)
    k = df.index.astype(int)
    return df[k % 100 <= 12].assign(year=k[k % 100 <= 12] // 100, month=k[k % 100 <= 12] % 100)


def read_oni(path=None):
    """ONI text file -> year x season table of SST anomalies (El Niño >= +0.5, La Niña <= -0.5)."""
    df = pd.read_csv(path or RAW / "oni.txt", sep=r"\s+")
    return df.pivot(index="YR", columns="SEAS", values="ANOM")


# features
def annual_weather(m):
    """Monthly weather of one country -> one row per year, annual and quarterly.

    temp        mean 2 m temperature (°C)
    tmax        hottest day of the year: POWER's monthly T2M_MAX is the month's highest daily maximum (°C)
    rain        annual rainfall (mm); rain_dry3 = rainfall of the three driest months
    dry_months  months with < 60 mm, a common dry-month threshold for tea
    temp_q*, rain_q*  the same by calendar quarter, because El Nino shifts rainfall season by season
    """
    m = m.assign(rain=m.PRECTOTCORR * pd.to_datetime(dict(year=m.year, month=m.month, day=1)).dt.days_in_month,
                 q=(m.month - 1) // 3 + 1)
    g = m.groupby("year")
    out = pd.DataFrame({"temp": g.T2M.mean(), "tmax": g.T2M_MAX.max(), "rain": g.rain.sum(),
                        "rain_dry3": g.rain.apply(lambda s: s.nsmallest(3).sum()),
                        "dry_months": g.rain.apply(lambda s: (s < 60).sum())})   # < 60 mm = dry month for tea
    q = m.pivot_table(index="year", columns="q", values=["rain", "T2M"], aggfunc={"rain": "sum", "T2M": "mean"})
    q.columns = [f"{'rain' if a == 'rain' else 'temp'}_q{b}" for a, b in q.columns]
    return out.join(q)


def backward_anomaly(s, w=5):
    """x_t minus the mean of the previous w values (needs >= 3): uses past data only, no leakage."""
    return s - s.shift().rolling(w, min_periods=3).mean()


# figures
def pyplot():
    """matplotlib with the project's figure style, imported only by the stages that draw."""
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .3})
    return plt


def save(fig, name):
    """Save a figure to figures/ and free its memory."""
    import matplotlib.pyplot as plt
    FIGURES.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / name, bbox_inches="tight")
    plt.close(fig)


#validation schemes
def year_splits(years, first_test=2005):
    """Expanding-window splits: train on every year before t, test on year t (time-ordered, no leakage)."""
    years = np.asarray(years)
    for t in range(first_test, years.max() + 1):
        tr, te = np.where(years < t)[0], np.where(years == t)[0]
        if len(te):
            yield tr, te


def cv_skill(model, X, y, seed=SEED, folds=5):
    """Cross-validated skill against the training-fold mean: 1 - SSE(model) / SSE(mean).

    Zero means the model adds nothing to knowing the average year; negative means it is worse than that.
    Everything the model needs is fitted inside the training fold, so no test information leaks in.
    """
    from sklearn.base import clone
    from sklearn.model_selection import KFold
    err = base = 0.0
    for tr, te in KFold(folds, shuffle=True, random_state=seed).split(X):
        pred = clone(model).fit(X[tr], y[tr]).predict(X[te])
        err += ((y[te] - pred) ** 2).sum()
        base += ((y[te] - y[tr].mean()) ** 2).sum()
    return 1 - err / base


def perm_test(model, X, y, rng, n_perm=200):
    """Skill, its p-value and the null's 95th percentile, from the same procedure on shuffled targets."""
    s = cv_skill(model, X, y)
    null = np.array([cv_skill(model, X, rng.permutation(y)) for _ in range(n_perm)])
    return pd.Series({"skill": s, "p": (np.sum(null >= s) + 1) / (n_perm + 1), "null_95": np.quantile(null, .95)})
