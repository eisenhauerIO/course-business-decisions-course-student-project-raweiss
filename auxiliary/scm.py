"""Synthetic control estimator, translated from the authors' MATLAB code."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls


@dataclass
class SCMResult:
    weights: pd.Series  # donor weights W
    v: np.ndarray  # predictor weights V
    loss: float  # outer loss at the optimum
    treated: pd.Series  # UK (or placebo country) GDP path
    synthetic: pd.Series  # doppelganger GDP path
    gap: pd.Series  # treated minus doppelganger
    pre_rmse: float  # s.d. of the pre-vote gap (= errstd in MATLAB)


# --- inner problem: donor weights W for a given V ---


def solve_w(X1, X0, v, penalty=1e4):
    """Donor weights for given predictor weights v (W >= 0, sum = 1)."""
    # sum(W) = 1 as a heavily weighted extra row -> plain NNLS
    # replaces quadprog in MATLAB
    sv = np.sqrt(v)
    scale = penalty * np.sqrt(np.sum(v))

    A = np.vstack([sv[:, None] * X0, scale * np.ones((1, X0.shape[1]))])
    b = np.concatenate([sv * X1, [scale]])

    w, _ = nnls(A, b, maxiter=50 * X0.shape[1])
    return w / w.sum()


def solve_w_qp(X1, X0, v):
    """Same problem as an explicit QP. Slower, only used to check solve_w."""
    H = X0.T @ (v[:, None] * X0)
    H = (H + H.T) / 2
    f = -(X1 * v) @ X0
    J = X0.shape[1]

    res = minimize(
        lambda w: w @ H @ w / 2 + f @ w,
        np.full(J, 1 / J),
        jac=lambda w: H @ w + f,
        method="SLSQP",
        bounds=[(0, 1)] * J,
        constraints=[
            {"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(J)}
        ],
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    w = np.clip(res.x, 0, None)
    return w / w.sum()


# --- outer problem: predictor weights V ---


def v_from(log_v):
    """v = [1, exp(log_v)]."""
    # clip so a big optimizer step can't overflow
    return np.concatenate([[1.0], np.exp(np.clip(log_v, -40, 40))])


def outer_loss(log_v, X1, X0, Z1, Z0):
    """Pre-vote fit error for given V."""
    w = solve_w(X1, X0, v_from(log_v))
    e = Z1 - Z0 @ w
    return e @ e


def starting_values(X1, X0):
    """MATLAB start: v_k = (s_1 / s_k)^2, s = s.d. of each predictor across countries."""
    s = np.std(np.column_stack([X1, X0]), axis=1, ddof=1)
    return np.log((s[0] / s[1:]) ** 2)


def _optimise_v(x0, X1, X0, Z1, Z0, maxiter=200):
    """Quasi-Newton first, then Nelder-Mead (like csminwel + fminsearch)."""
    args = (X1, X0, Z1, Z0)
    res = minimize(
        outer_loss, x0, args=args, method="L-BFGS-B", options={"maxiter": maxiter}
    )
    res = minimize(
        outer_loss,
        res.x,
        args=args,
        method="Nelder-Mead",
        options={"maxiter": 20 * len(x0), "xatol": 1e-3, "fatol": 1e-11},
    )
    return res


# --- putting it together ---


def _assemble(Y, treated, treatment, donors, w, v, loss):
    weights = pd.Series(w, index=donors, name="weight")
    synthetic = Y[donors] @ w
    gap = Y[treated] - synthetic

    # fit band: s.d. of the gap up to the quarter before the vote
    pre_rmse = float(np.std(gap.loc[: Y.loc[:treatment].index[-2]], ddof=0))
    return SCMResult(weights, v, float(loss), Y[treated], synthetic, gap, pre_rmse)


def build_matrices(Y, cov_means, treated, treatment, donors):
    """GDP path up to the vote, stacked on top of the covariate means."""
    pre = Y.loc[:treatment]
    X1 = np.concatenate([pre[treated].values, cov_means[treated].values])
    X0 = np.vstack([pre[donors].values, cov_means[donors].values])
    return X1, X0


def fit_scm(
    Y,
    cov_means,
    treated="United Kingdom",
    treatment="2016Q2",
    donors=None,
    n_starts=1,
    seed=0,
    return_all=False,
):
    """Synthetic control for one treated country, best of n_starts starting values."""
    if donors is None:
        donors = [c for c in Y.columns if c != treated]

    X1, X0 = build_matrices(Y, cov_means, treated, treatment, donors)
    Z1, Z0 = X1, X0  # outer loss over all predictors, as in the paper

    # start 0 = authors' start, the others are random variations of it
    x0 = starting_values(X1, X0)
    rng = np.random.default_rng(seed)

    best, solutions = None, []
    for k in range(n_starts):
        start = x0 if k == 0 else x0 + rng.normal(0, 3, len(x0))
        res = _optimise_v(start, X1, X0, Z1, Z0)

        if return_all:  # keep every solution, to see how flat the objective is
            v_k = v_from(res.x)
            w_k = solve_w(X1, X0, v_k)
            solutions.append(
                _assemble(Y, treated, treatment, donors, w_k, v_k, res.fun)
            )

        if best is None or res.fun < best.fun:
            best = res

    v = v_from(best.x)
    w = solve_w(X1, X0, v)
    result = _assemble(Y, treated, treatment, donors, w, v, best.fun)
    return (result, solutions) if return_all else result


def scm_from_weights(
    Y, cov_means, weights, treated="United Kingdom", treatment="2016Q2"
):
    """Doppelganger from given weights (e.g. the authors' saved ones)."""
    weights = pd.Series(weights)
    donors = list(weights.index)

    X1, X0 = build_matrices(Y, cov_means, treated, treatment, donors)
    e = X1 - X0 @ weights.values
    return _assemble(Y, treated, treatment, donors, weights.values, None, e @ e)


def covariate_balance(result, cov_means, treated="United Kingdom"):
    """Table 2: covariates of the UK vs. its doppelganger."""
    w = result.weights
    return pd.DataFrame(
        {
            treated: cov_means[treated],
            "Doppelganger": cov_means[w.index] @ w.values,
        }
    )


# --- inference ---


def country_placebos(
    Y, cov_means, units, treated="United Kingdom", treatment="2016Q2", n_starts=1
):
    """Fictitious vote for each country in `units`. Gaps as quarters x countries."""
    gaps = {}
    for unit in units:
        # UK is never a donor for a placebo country (as in the authors' code)
        donors = (
            [c for c in Y.columns if c not in (unit, treated)]
            if unit != treated
            else None
        )
        fit = fit_scm(
            Y,
            cov_means,
            treated=unit,
            treatment=treatment,
            donors=donors,
            n_starts=n_starts,
        )
        gaps[unit] = fit.gap
    return pd.DataFrame(gaps)


def fit_ratios(gaps, treatment="2016Q2", post_end=None, skip=None):
    """Post/pre RMSPE and MAPE ratios (eq. 2-5 of the paper)."""
    gaps = gaps.loc[:post_end]
    t0 = gaps.index.get_loc(pd.Period(treatment, freq="Q"))

    pre = gaps.iloc[:t0]
    post = (
        gaps.iloc[t0 + 1 :] - gaps.iloc[t0]
    )  # post gap measured from the vote quarter

    if skip is not None:  # e.g. leave out the pandemic quarters
        post = post.drop(post.loc[skip[0] : skip[1]].index)

    return pd.DataFrame(
        {
            "RMSPE ratio": np.sqrt((post**2).mean()) / np.sqrt((pre**2).mean()),
            "MAPE ratio": post.abs().max() / pre.abs().max(),
        }
    )


def standardise_gaps(gaps, center_year="2015", sd_end="2016Q1"):
    """Figure 3 (right): gaps minus their 2015 mean, divided by the pre-vote s.d."""
    centred = gaps - gaps.loc[f"{center_year}Q1" : f"{center_year}Q4"].mean()
    return centred / centred.loc[:sd_end].std()  # ddof = 1, like MATLAB
