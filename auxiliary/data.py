"""Data for the replication: OECD Economic Outlook, Nov 2018 (paper) and Dec 2026 (extension)."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
path = RAW / "BMSS_replication" / "data" / "data_eo_nov_2018.xlsx"
path_eo120 = RAW / "oecd_eo120" / "oecd_eo120_brexit.csv"

# row labels for the tables
COVARIATE_LABELS = {
    "Consumption": "Consumption / GDP",
    "Investment": "Investment / GDP",
    "Exports": "Exports / GDP",
    "Imports": "Imports / GDP",
    "Productivity growth": "Labor productivity growth (q/q)",
    "Employment rate": "Employment / adult population",
}

# OECD codes -> names used in the 2018 file
EO120_NAMES = {
    "AUS": "Australia",
    "AUT": "Austria",
    "BEL": "Belgium",
    "CAN": "Canada",
    "CHE": "Switzerland",
    "DEU": "Germany",
    "ESP": "Spain",
    "FIN": "Finland",
    "FRA": "France",
    "GBR": "United Kingdom",
    "HUN": "Hungary",
    "IRL": "Ireland",
    "ISL": "Iceland",
    "ITA": "Italy",
    "JPN": "Japan",
    "KOR": "Korea",
    "LUX": "Luxembourg",
    "NLD": "Netherlands",
    "NOR": "Norway",
    "NZL": "New Zealand",
    "PRT": "Portugal",
    "SVK": "Slovak Republic",
    "SWE": "Sweden",
    "USA": "United States",
}


# --- 2018 data (paper) ---


def load_sheet(sheet):
    """One quarterly sheet of the Excel file as quarters x countries."""
    raw = pd.read_excel(path, sheet_name=sheet, header=None)
    countries = raw.iloc[4, 2:38].tolist()  # names in row 4

    body = raw.iloc[7:, [0] + list(range(2, 38))].copy()  # data start in row 7
    body.columns = ["time"] + countries
    body = body[body["time"].astype(str).str.match(r"^Q[1-4]-\d{4}$")]  # drop notes

    parts = body["time"].str.extract(r"Q([1-4])-(\d{4})")  # "Q1-1960"
    body.index = pd.PeriodIndex.from_fields(
        year=parts[1].astype(int), quarter=parts[0].astype(int), freq="Q"
    )
    return body.drop(columns="time").apply(
        pd.to_numeric, errors="coerce"
    )  # ".." -> NaN


def _annual_to_quarterly(pop_annual, index):
    """Annual value in Q4, quarters in between interpolated."""
    pop_q = pd.DataFrame(np.nan, index=index, columns=pop_annual.columns)
    for year, row in pop_annual.iterrows():
        pop_q.loc[pd.Period(f"{year}Q4", freq="Q")] = row.values
    return pop_q.interpolate(method="linear", limit_area="inside")


def load_population(index):
    """Population 15+, annual -> quarterly."""
    raw = pd.read_excel(path, sheet_name="pop_15p_a", header=None)
    countries = raw.iloc[4, 2:38].tolist()

    body = raw.iloc[7:, [0] + list(range(2, 38))].copy()
    body.columns = ["year"] + countries
    body = body[pd.to_numeric(body["year"], errors="coerce").notna()]
    body.index = body["year"].astype(float).astype(int)

    pop_annual = body.drop(columns="year").apply(pd.to_numeric, errors="coerce")
    return _annual_to_quarterly(pop_annual, index)


@lru_cache(maxsize=None)  # read the Excel file only once
def load_series():
    """All series from the 2018 file, in levels."""
    gdp = load_sheet("real_gdp")
    emp = load_sheet("total_emp_survey")  # people employed

    sheets = {
        "Consumption": "real_priv_cons",
        "Investment": "real_gfcf",
        "Exports": "real_exports",
        "Imports": "real_imports",
    }
    return {
        "gdp": gdp,
        "base_1995": gdp.loc["1995Q1":"1995Q4"].mean(),
        "levels": {name: load_sheet(sheet) for name, sheet in sheets.items()},
        "emp": emp,
        "lab_prod": gdp / emp,  # GDP per worker
        "pop_q": load_population(gdp.index),
    }


# --- 2026 data (extension) ---


@lru_cache(maxsize=None)
def load_series_eo120():
    """Same series from EO No. 120."""
    # population is only 15-74 here (2018: 15+), and Hungary has no quarterly data
    raw = pd.read_csv(path_eo120)
    raw["country"] = raw["country"].map(EO120_NAMES)

    def quarterly(measure):
        q = raw[(raw["measure"] == measure) & (raw["freq"] == "Q")]
        table = q.pivot(index="period", columns="country", values="value")
        table.index = pd.PeriodIndex(
            table.index.str.replace("-", ""), freq="Q"
        )  # "1994-Q1"
        return table.sort_index()

    emp = quarterly("ET")
    gdp = quarterly("GDPV").reindex(
        columns=emp.columns
    )  # Hungary -> NaN, dropped later

    levels = {
        "Consumption": quarterly("CPV"),
        "Investment": quarterly("ITV"),
        "Exports": quarterly("XGSV"),
        "Imports": quarterly("MGSV"),
    }
    levels = {k: v.reindex(columns=emp.columns) for k, v in levels.items()}

    pop = raw[(raw["measure"] == "POP1574") & (raw["freq"] == "A")]
    pop_annual = pop.pivot(index="period", columns="country", values="value")

    return {
        "gdp": gdp,
        "base_1995": gdp.loc["1995Q1":"1995Q4"].mean(),
        "levels": levels,
        "emp": emp,
        "lab_prod": gdp / emp,
        "pop_q": _annual_to_quarterly(pop_annual, emp.index),
    }


# --- inputs of the synthetic control ---


def build_scm_data(
    cov_start="1995Q1", cov_end="2016Q2", vintage="2018", sample_end="2020Q4"
):
    """Outcome, covariate means and dropped countries, as in SCM_Main.m."""
    s = load_series() if vintage == "2018" else load_series_eo120()
    gdp, emp, lab_prod, pop_q, levels = (
        s["gdp"],
        s["emp"],
        s["lab_prod"],
        s["pop_q"],
        s["levels"],
    )

    # outcome: log GDP relative to each country's 1995 average
    y = np.log(gdp / s["base_1995"])

    # covariates, averaged over the whole matching window (paper, footnote 10)
    window = slice(cov_start, cov_end)
    shares = pd.DataFrame(
        {
            name: (lev.loc[window] / gdp.loc[window]).mean()
            for name, lev in levels.items()
        }
    ).T
    prod_growth = (100 * np.log(lab_prod.loc[window]).diff()).mean()  # % per quarter
    emp_rate = (emp / pop_q).loc[window].mean()

    cov_means = pd.concat(
        [
            shares,
            prod_growth.to_frame("Productivity growth").T,
            emp_rate.to_frame("Employment rate").T,
        ]
    )

    # keep only countries with complete series up to sample_end
    sample = slice("1995Q1", sample_end)
    series = {
        "GDP": gdp,
        **levels,
        "Productivity growth": 100 * np.log(lab_prod).diff(),
        "Employment rate": emp / pop_q,
    }
    missing = pd.DataFrame(
        {name: x.loc[sample].isna().any() for name, x in series.items()}
    )
    keep = missing.index[~missing.any(axis=1)]
    dropped = list(missing.index[missing.any(axis=1)])

    return y.loc[sample, keep], cov_means[keep], dropped


# --- tables for Section 3 ---


def covariates_in_percent(cov_means):
    """Shares x 100. Productivity growth is already in percent."""
    pct = cov_means.copy()
    shares = pct.index != "Productivity growth"
    pct.loc[shares] = 100 * pct.loc[shares]
    return pct


def covariate_comparison(cov_means, treated="United Kingdom"):
    """UK covariates vs. donor mean, min, max and the UK's rank (in percent)."""
    pct = covariates_in_percent(cov_means)
    donors = pct.drop(columns=treated)

    table = pd.DataFrame(
        {
            "UK": pct[treated],
            "Donor mean": donors.mean(axis=1),
            "Donor min": donors.min(axis=1),
            "Donor max": donors.max(axis=1),
            f"UK rank (of {pct.shape[1]})": pct.rank(axis=1, ascending=False)[
                treated
            ].astype(int),
        }
    )
    return table.rename(index=COVARIATE_LABELS)


def compare_with_authors():
    """Data check: our series vs. the authors' saved MATLAB data."""
    mat = sio.loadmat(
        RAW / "BMSS_replication" / "data" / "brexit_data_raw_eo_nov2018.mat",
        squeeze_me=True,
    )
    quarters = pd.period_range("1960Q1", periods=len(mat["timeline"]), freq="Q")
    s = load_series()

    # label: (name in their file, our series)
    pairs = {
        "Real GDP": ("real_gdp_raw", s["gdp"]),
        "Private consumption": ("real_con_raw", s["levels"]["Consumption"]),
        "Investment": ("real_inv_raw", s["levels"]["Investment"]),
        "Exports": ("real_exp_raw", s["levels"]["Exports"]),
        "Imports": ("real_imp_raw", s["levels"]["Imports"]),
        "Employment": ("tot_emp_raw", s["emp"]),
        "Employment rate": ("tot_emp_pc_raw", s["emp"] / s["pop_q"]),
    }

    check = {}
    for label, (name, ours) in pairs.items():
        theirs = pd.DataFrame(mat[name], index=quarters, columns=mat["country_names"])
        ours = ours.reindex(index=theirs.index, columns=theirs.columns)
        check[label] = {
            "Max. relative difference": f"{((ours - theirs).abs() / theirs.abs()).max().max():.1e}",
            "Missing values that differ": int(
                (ours.isna() != theirs.isna()).sum().sum()
            ),
        }
    return pd.DataFrame(check).T
