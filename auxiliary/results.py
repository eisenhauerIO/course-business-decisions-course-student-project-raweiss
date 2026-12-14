"""All estimations of the notebook. Results are stored in data/processed/ and read back,
so the notebook runs in seconds. RECOMPUTE = True (or deleting the folder) estimates again."""

import json

import numpy as np
import pandas as pd
import scipy.io as sio

from auxiliary.data import COVARIATE_LABELS, ROOT, build_scm_data, covariates_in_percent
from auxiliary.scm import (
    _assemble,
    _optimise_v,
    build_matrices,
    country_placebos,
    covariate_balance,
    fit_ratios,
    fit_scm,
    scm_from_weights,
    solve_w,
    starting_values,
    v_from,
)

CACHE = ROOT / "data" / "processed"
PACKAGE = ROOT / "data" / "raw" / "BMSS_replication"

UK = "United Kingdom"
POSITIVE_DONORS = [
    "Germany",
    "Hungary",
    "Iceland",
    "Ireland",
    "Italy",
    "New Zealand",
    "United States",
]
NOT_WESTERN = [
    "Hungary",
    "Italy",
    "Portugal",
    "Slovak Republic",
    "Spain",
    "Luxembourg",
]  # App. B.3
NEAR_OPTIMAL = 1.10  # near-optimal = fit at most 10% worse than the best


# --- cache (plain CSV/JSON) ---


def _result_to_dict(r, treatment):
    return {
        "treated": r.treated.name,
        "treatment": treatment,
        "weights": r.weights.to_dict(),
        "v": None if r.v is None else list(map(float, r.v)),
        "loss": r.loss,
    }


def _result_from_dict(d, Y):
    w = pd.Series(d["weights"])
    v = None if d["v"] is None else np.array(d["v"])
    return _assemble(
        Y, d["treated"], d["treatment"], list(w.index), w.values, v, d["loss"]
    )


def _save_json(name, obj):
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / f"{name}.json").write_text(json.dumps(obj, indent=1))


def _load_json(name):
    path = CACHE / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def _save_frame(name, df):
    CACHE.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out.index = out.index.astype(str)
    out.to_csv(CACHE / f"{name}.csv")


def _load_frame(name):
    path = CACHE / f"{name}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, index_col=0)
    df.index = pd.PeriodIndex(df.index, freq="Q")
    return df


def _near_optimal_gaps(best, solutions):
    keep = [s for s in solutions if s.loss <= NEAR_OPTIMAL * best.loss]
    return pd.DataFrame({i: s.gap for i, s in enumerate(keep)})


# --- 5.1 main result ---


def main_result(Y, cov_means, recompute=False):
    """Baseline doppelganger (30 starts) and the gaps of all near-optimal solutions."""
    cached, near = _load_json("main_result"), _load_frame("main_near_optimal")
    if not recompute and cached is not None and near is not None:
        return _result_from_dict(cached, Y), near

    best, solutions = fit_scm(Y, cov_means, n_starts=30, return_all=True)
    near = _near_optimal_gaps(best, solutions)
    _save_json("main_result", _result_to_dict(best, "2016Q2"))
    _save_frame("main_near_optimal", near)
    return best, near


def authors_result(Y, cov_means, donors):
    """Authors' doppelganger, rebuilt from their saved weights."""
    bench = sio.loadmat(PACKAGE / "SCM" / "benchres_feb2019.mat", squeeze_me=True)
    res = scm_from_weights(Y, cov_means, pd.Series(bench["w"], index=donors))
    assert np.allclose(
        res.gap.values, bench["diff_mat"][:, 0]
    )  # same gap as their file
    return res


def weights_table(results, threshold=0.005, sort_by=None):
    """Donor weights side by side (only weights above 0.5%)."""
    table = pd.DataFrame({name: r.weights for name, r in results.items()})
    table = table[(table > threshold).any(axis=1)]
    return table.sort_values(sort_by or table.columns[0], ascending=False)


def balance_table(res, res_authors, cov_means):
    """Table 2 in percent, with the authors' doppelganger next to ours."""
    pct = covariates_in_percent(cov_means)
    theirs = covariate_balance(res_authors, pct)["Doppelganger"].rename(
        "Doppelganger (authors)"
    )
    table = covariate_balance(res, pct).join(theirs)
    return table.rename(index=COVARIATE_LABELS)


# --- 5.2 placebo tests ---


def time_placebos(Y, recompute=False, first="2010Q1", last="2016Q1"):
    """Doppelganger paths for fictitious vote dates first..last."""
    cached = _load_frame("time_placebos")
    if not recompute and cached is not None:
        return cached

    paths = {}
    for d in pd.period_range(first, last, freq="Q").astype(str):
        _, cov_d, _ = build_scm_data(cov_end=d)  # covariates only up to the fake vote
        paths[d] = fit_scm(Y, cov_d, treatment=d, n_starts=10).synthetic

    paths = pd.DataFrame(paths)
    _save_frame("time_placebos", paths)
    return paths


def placebo_gaps(Y, cov_means, res, recompute=False, name="country_placebos"):
    """Gaps of every donor with a fictitious vote in 2016Q2, plus the UK's own gap."""
    cached = _load_frame(name)
    if recompute or cached is None:
        donors = [c for c in Y.columns if c != UK]
        cached = country_placebos(Y, cov_means, donors, n_starts=10)
        _save_frame(name, cached)

    gaps = cached.copy()
    gaps[UK] = res.gap
    return gaps


def authors_placebos(Y):
    """Authors' saved placebo gaps (seven donors with positive weight + UK)."""
    pl = sio.loadmat(
        PACKAGE / "SCM" / "res_country_placebo_select.mat", squeeze_me=True
    )
    return pd.DataFrame(pl["diff_mat"], index=Y.index, columns=POSITIVE_DONORS + [UK])


# --- 5.2 end-of-sample test (Andrews 2003), as in SCM_Andrews.m ---


def _andrews_windows(Y, cov_means, n_post, drop, n_starts, seed=0):
    """Sum of squared gaps in every pre-vote window of n_post quarters."""
    # for each window: drop its first `drop` quarters from the matching, re-estimate,
    # then sum the squared gaps over the whole window (authors drop half the window)
    donors = [c for c in Y.columns if c != UK]
    X1, X0 = build_matrices(Y, cov_means, UK, "2016Q2", donors)
    n_pre = len(Y.loc[:"2016Q2"])
    rng = np.random.default_rng(seed)

    stats = {}
    for j in range(n_pre - n_post + 1):
        keep = np.r_[0:j, j + drop : len(X1)]
        x1, x0 = X1[keep], X0[keep]
        start = starting_values(x1, x0)

        best = None
        for k in range(n_starts):
            s = start if k == 0 else start + rng.normal(0, 3, len(start))
            r = _optimise_v(s, x1, x0, x1, x0)
            if best is None or r.fun < best.fun:
                best = r

        w = solve_w(x1, x0, v_from(best.x))
        gap = (Y[UK] - Y[donors] @ w).iloc[j : j + n_post]
        stats[str(Y.index[j])] = float((gap**2).sum())

    return stats


def andrews_test(Y, cov_means, res, recompute=False, post_end="2018Q4", n_starts=10):
    """UK statistic, pre-vote window statistics and p-value (half of each window dropped)."""
    cached = _load_json("andrews_test")
    if recompute or cached is None:
        post = res.gap.loc["2016Q3":post_end]
        n_post = len(post)
        cached = {
            "post_end": post_end,
            "n_post": n_post,
            "uk": float((post**2).sum()),
            "half": _andrews_windows(
                Y, cov_means, n_post, int(np.ceil(n_post / 2)), n_starts
            ),
        }
        _save_json("andrews_test", cached)

    out = dict(cached)
    s = pd.Series(cached["half"])
    out["half"] = s
    out["p_half"] = float((s >= cached["uk"]).mean())  # share of windows >= UK
    return out


# --- 5.3 donor pool ---


def donor_pools(donors):
    """Table 3 pools (drop each positive-weight donor) + Western pool."""
    pools = {
        f"w/o {c}": [d for d in donors if d != c]
        for c in POSITIVE_DONORS
        if c in donors
    }
    pools["Western pool (B.3)"] = [d for d in donors if d not in NOT_WESTERN]
    return pools


def restricted_pools(Y, cov_means, recompute=False):
    """Best solution per pool (30 starts) and the 2018Q4 range of near-optimal solutions."""
    cached = _load_json("restricted_pools")
    if not recompute and cached is not None:
        results = {k: _result_from_dict(v["result"], Y) for k, v in cached.items()}
        ranges = {k: v["near_range"] for k, v in cached.items()}
        return results, ranges

    donors = [c for c in Y.columns if c != UK]
    results, ranges, store = {}, {}, {}
    for name, pool in donor_pools(donors).items():
        best, solutions = fit_scm(
            Y, cov_means, donors=pool, n_starts=30, return_all=True
        )
        near = 100 * _near_optimal_gaps(best, solutions).loc["2018Q4"]

        results[name] = best
        ranges[name] = (round(near.min(), 2), round(near.max(), 2))
        store[name] = {
            "result": _result_to_dict(best, "2016Q2"),
            "near_range": ranges[name],
        }

    _save_json("restricted_pools", store)
    return results, ranges


def donor_pool_summary(restricted, near_range, res):
    """2018Q4 gap per pool, the paper's value, near-optimal range and pre-vote fit."""
    paper = {"w/o Hungary": -1.7, "Western pool (B.3)": -1.7}
    summary = pd.DataFrame(
        {
            "Gap 2018Q4 (%)": {k: 100 * r.gap["2018Q4"] for k, r in restricted.items()},
            "Paper (%)": paper,
            "Near-optimal range (%)": {
                k: f"{lo:.1f} to {hi:.1f}" for k, (lo, hi) in near_range.items()
            },
            "Pre-vote MSPE vs. baseline": {
                k: (r.pre_rmse / res.pre_rmse) ** 2 for k, r in restricted.items()
            },
        }
    )
    summary.loc["Baseline"] = [100 * res.gap["2018Q4"], -2.4, "", 1.0]
    return summary


# --- 6.1 extension: data until 2025 ---


def extension_result(Y_new, cov_new, recompute=False):
    """Doppelganger on the new data (30 starts) and near-optimal gaps."""
    cached, near = _load_json("extension_result"), _load_frame("extension_near_optimal")
    if not recompute and cached is not None and near is not None:
        return _result_from_dict(cached, Y_new), near

    best, solutions = fit_scm(Y_new, cov_new, n_starts=30, return_all=True)
    near = _near_optimal_gaps(best, solutions)
    _save_json("extension_result", _result_to_dict(best, "2016Q2"))
    _save_frame("extension_near_optimal", near)
    return best, near


def extension_pools(Y_new, cov_new, res_new, recompute=False):
    """Long-run gap without the largest donors and with the Western pool."""
    donors = [c for c in Y_new.columns if c != UK]
    pools = {
        "w/o United States": [d for d in donors if d != "United States"],
        "w/o Italy": [d for d in donors if d != "Italy"],
        "w/o New Zealand": [d for d in donors if d != "New Zealand"],
        "Western pool (B.3)": [d for d in donors if d not in NOT_WESTERN],
    }

    cached = _load_json("extension_pools")
    if recompute or cached is None:
        results = {
            k: fit_scm(Y_new, cov_new, donors=p, n_starts=30) for k, p in pools.items()
        }
        _save_json(
            "extension_pools",
            {k: _result_to_dict(r, "2016Q2") for k, r in results.items()},
        )
    else:
        results = {k: _result_from_dict(d, Y_new) for k, d in cached.items()}

    return {"Baseline (new data)": res_new, **results}


# --- 6.2 extension: other estimators (paper data) ---

ESTIMATORS = [
    "SCM with covariates (paper)",
    "SCM, GDP only",
    "ASCM, GDP only",
    "ASCM with covariates",
]


def _augsynth_gaps(
    Y, cov_means, treated, controls, use_covariates, end="2018Q4", treatment="2016Q2"
):
    """Augmented SCM (Ben-Michael et al. 2021, ridge) via pysyncon. Returns gap and weights."""
    from pysyncon import AugSynth, Dataprep  # only needed when recomputing

    # pysyncon wants long data with an integer time index
    Yp = Y.loc[:end, [treated] + controls]
    t_of = dict(zip(Yp.index, range(1, len(Yp) + 1)))
    T0 = t_of[pd.Period(treatment, freq="Q")]

    long = Yp.reset_index(names="quarter").melt(
        id_vars="quarter", var_name="country", value_name="y"
    )
    long["t"] = long["quarter"].map(t_of)
    covs = cov_means[[treated] + controls].T.reset_index(names="country")
    long = long.merge(covs, on="country")

    dp = Dataprep(
        foo=long,
        predictors=list(cov_means.index),
        predictors_op="mean",
        dependent="y",
        unit_variable="country",
        time_variable="t",
        treatment_identifier=treated,
        controls_identifier=controls,
        time_predictors_prior=range(1, T0 + 1),
        time_optimize_ssr=range(1, T0 + 1),
    )
    model = AugSynth()
    model.fit(dp, use_covariates=use_covariates)  # ridge penalty by cross-validation

    w = pd.Series(model.W, index=controls)
    return Y[treated] - Y[controls] @ w.values, w


def _estimate(spec, Y, cov_means, treated, controls, n_starts):
    if spec == "SCM, GDP only":
        r = fit_scm(
            Y, cov_means.iloc[0:0], treated=treated, donors=controls, n_starts=n_starts
        )
        return r.gap, r.weights
    if spec == "ASCM, GDP only":
        return _augsynth_gaps(Y, cov_means, treated, controls, use_covariates=False)
    if spec == "ASCM with covariates":
        return _augsynth_gaps(Y, cov_means, treated, controls, use_covariates=True)
    raise ValueError(spec)


def estimator_comparison(
    Y, cov_means, res, placebo_gaps, recompute=False, post_end="2018Q4"
):
    """UK gaps, weights and placebo RMSPE ratios for the paper's estimator and three others."""
    cached = _load_json("estimators")
    if recompute or cached is None:
        donors = [c for c in Y.columns if c != UK]
        gaps, weights, ratios = {}, {}, {}

        for spec in ESTIMATORS[1:]:
            g, w = _estimate(spec, Y, cov_means, UK, donors, n_starts=30)
            gaps[spec], weights[spec] = g, w

            # placebos: each donor treated, UK not in the pool (as in 5.2)
            pl = {UK: g}
            for c in donors:
                others = [d for d in donors if d != c]
                pl[c] = _estimate(spec, Y, cov_means, c, others, n_starts=10)[0]
            ratios[spec] = fit_ratios(pd.DataFrame(pl), post_end=post_end)[
                "RMSPE ratio"
            ]

        cached = {
            "gaps": {
                k: {str(q): float(v) for q, v in g.items()} for k, g in gaps.items()
            },
            "weights": {k: w.to_dict() for k, w in weights.items()},
            "ratios": {k: r.to_dict() for k, r in ratios.items()},
        }
        _save_json("estimators", cached)

    # add the paper's estimator as the first column
    gaps = pd.DataFrame(cached["gaps"])
    gaps.index = pd.PeriodIndex(gaps.index, freq="Q")
    gaps.insert(0, ESTIMATORS[0], res.gap)

    weights = pd.DataFrame(cached["weights"])
    weights.insert(0, ESTIMATORS[0], res.weights)

    ratios = pd.DataFrame(cached["ratios"])
    ratios.insert(
        0, ESTIMATORS[0], fit_ratios(placebo_gaps, post_end=post_end)["RMSPE ratio"]
    )

    return gaps, weights[ESTIMATORS], ratios[ESTIMATORS]


def estimator_summary(gaps, weights, ratios):
    """One row per estimator: gap, pre-vote fit, negative weights, UK's placebo rank."""
    pre = gaps.loc[:"2016Q1"]
    rank = (ratios >= ratios.loc[UK]).sum()
    return pd.DataFrame(
        {
            "Gap in 2018Q4 (%)": 100 * gaps.loc["2018Q4"],
            "Pre-vote s.d. of gap (%)": 100 * pre.std(ddof=0),
            "Sum of negative weights": weights.clip(upper=0).sum(),
            "UK RMSPE ratio (to 2018Q4)": ratios.loc[UK],
            "UK rank of 24": rank.astype(int),
        }
    )
