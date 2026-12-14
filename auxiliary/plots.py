"""Figures of the notebook. Each figure function also saves a PNG to files/."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

FILES = Path(__file__).resolve().parents[1] / "files"

VOTE = pd.Period("2016Q2", freq="Q")
UK_COLOR, DOPPEL_COLOR = "#1f4e9c", "#c0392b"

# Brexit milestones for the plots up to 2025
EVENTS = {
    "2016Q2": "Vote",
    "2017Q1": "Article 50",
    "2020Q1": "UK leaves EU",
    "2021Q1": "Trade deal (TCA)",
}


# --- helpers ---


def _x(index):
    """Quarters -> mid-quarter dates for matplotlib."""
    return index.to_timestamp(how="start") + pd.Timedelta(days=45)


def x_axis(index):
    return _x(index)


def _vote_line(ax):
    ax.axvline(_x(pd.PeriodIndex([VOTE]))[0], color="k", ls=":", lw=1)


def _save(fig, name):
    FILES.mkdir(exist_ok=True)
    fig.savefig(FILES / name, dpi=200, bbox_inches="tight")
    return fig


def plot_doppelganger(
    ax,
    result,
    start,
    end="2018Q4",
    relative_to=None,
    band=True,
    label_vote=True,
    treated_label="UK",
):
    """UK vs. doppelganger in percent, grey band = +/- 1 s.d. of the pre-vote gap."""
    y1 = result.treated.loc[start:end]
    y0 = result.synthetic.loc[start:end]
    offset = (
        0 if relative_to is None else result.treated.loc[relative_to]
    )  # e.g. relative to 2016Q2
    x = _x(y1.index)

    if band:
        lower = 100 * (y0 - offset - result.pre_rmse)
        upper = 100 * (y0 - offset + result.pre_rmse)
        ax.fill_between(
            x, lower, upper, color="0.85", lw=0, label="±1 s.d. of pre-vote gap"
        )

    ax.plot(x, 100 * (y1 - offset), color=UK_COLOR, lw=1.8, label=treated_label)
    ax.plot(x, 100 * (y0 - offset), color=DOPPEL_COLOR, lw=1.8, label="Doppelganger")
    _vote_line(ax)

    if label_vote:
        ax.text(
            _x(pd.PeriodIndex([VOTE]))[0],
            ax.get_ylim()[1],
            " Brexit vote",
            va="top",
            fontsize=9,
        )

    if relative_to is None:  # large values -> log points, not %
        ax.set_ylabel("log GDP relative to 1995 (x 100)")
    else:
        ax.set_ylabel(f"deviation from {relative_to} (percent)")
    ax.grid(alpha=0.3)
    return ax


def plot_gap(ax, result, start="2015Q1", end="2018Q4", label=None, **kwargs):
    """UK minus doppelganger, in percent."""
    g = 100 * result.gap.loc[start:end]
    ax.plot(_x(g.index), g, label=label, **kwargs)
    ax.axhline(0, color="k", lw=0.8)
    _vote_line(ax)
    ax.set_ylabel("UK minus doppelganger (percent)")
    ax.grid(alpha=0.3)
    return ax


def mark_events(ax, events=EVENTS, covid=("2020Q1", "2021Q4")):
    """Brexit milestones as lines, pandemic as a shaded band."""
    if covid is not None:
        half_q = pd.Timedelta(days=45)
        ax.axvspan(
            _x(pd.PeriodIndex([covid[0]], freq="Q"))[0] - half_q,
            _x(pd.PeriodIndex([covid[1]], freq="Q"))[0] + half_q,
            color="#f3e3c3",
            alpha=0.6,
            lw=0,
            label="Pandemic (2020-21)",
        )

    top = ax.get_ylim()[1]
    for q, name in events.items():
        x = _x(pd.PeriodIndex([q], freq="Q"))[0]
        ax.axvline(x, color="k", ls=":", lw=1)
        ax.text(x, top, " " + name, va="top", fontsize=8, rotation=90)
    return ax


# --- Section 3 ---


def figure_gdp_paths(Y, treated="United Kingdom", end="2018Q4"):
    """GDP of all 24 countries relative to 1995, UK highlighted."""
    gdp = 100 * Y.loc[:end]
    x = _x(gdp.index)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(x, gdp.drop(columns=treated), color="0.75", lw=1)
    ax.plot([], [], color="0.75", lw=1, label=f"Donor countries ({gdp.shape[1] - 1})")
    ax.plot(x, gdp[treated], color=UK_COLOR, lw=2.2, label=treated)

    for name in ["Ireland", "Italy"]:  # highest and lowest path
        ax.annotate(
            name,
            (x[-1], gdp[name].iloc[-1]),
            xytext=(4, 0),
            textcoords="offset points",
            fontsize=8,
            va="center",
            color="0.4",
        )

    _vote_line(ax)
    ax.set_ylabel("log GDP relative to 1995 (x 100)")
    ax.set_title(f"Real GDP of the UK and the {gdp.shape[1] - 1} donor countries")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    return _save(fig, "figure_data_gdp_paths.png")


# --- Section 5 (paper figures) ---


def figure2(res, res_authors):
    """Figure 2: full period (left), zoom relative to 2016Q2 (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    plot_doppelganger(axes[0], res, start="1995Q1")
    axes[0].set_title("1995Q1–2018Q4")
    axes[0].legend(loc="upper left")

    plot_doppelganger(axes[1], res, start="2015Q1", relative_to="2016Q2")
    s = res_authors.synthetic.loc["2015Q1":"2018Q4"]
    axes[1].plot(
        _x(s.index),
        100 * (s - res.treated.loc["2016Q2"]),
        color=DOPPEL_COLOR,
        ls="--",
        lw=1,
        label="Doppelganger (authors' weights)",
    )
    axes[1].set_title("2015Q1–2018Q4, relative to 2016Q2")
    axes[1].legend(loc="lower left", fontsize=9)

    fig.tight_layout()
    return _save(fig, "figure2_replication.png")


def figure3(res, time_placebos, std_gaps, treated="United Kingdom"):
    """Figure 3: time placebos (left), standardized country placebos (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    window = slice("2015Q1", "2018Q4")
    uk = res.treated
    offset = uk.loc["2016Q2"]
    x = _x(uk.loc[window].index)

    ax = axes[0]
    ax.plot(x, 100 * (time_placebos.loc[window] - offset), color="0.75", lw=1)
    ax.plot([], [], color="0.75", lw=1, label="Time placebos (2010Q1–2016Q1)")
    ax.plot(x, 100 * (uk.loc[window] - offset), color=UK_COLOR, lw=2, label="UK")
    ax.plot(
        x,
        100 * (res.synthetic.loc[window] - offset),
        color=DOPPEL_COLOR,
        lw=2,
        label="Doppelganger",
    )
    _vote_line(ax)
    ax.set_ylabel("deviation from 2016Q2 (percent)")
    ax.set_title("Time placebos")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[1]
    s = std_gaps.loc[window]
    ax.plot(x, s.drop(columns=treated), color="0.75", lw=1)
    ax.plot([], [], color="0.75", lw=1, label="Donor countries (fictitious vote)")
    ax.plot(x, s[treated], color="k", lw=2.5, label="UK")
    _vote_line(ax)
    ax.set_ylabel("standardized doppelganger gap")
    ax.set_title("Country placebos")
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    return _save(fig, "figure3_placebos.png")


def figure4(ratios, treated="United Kingdom"):
    """Figure 4: post/pre ratios for all countries, UK in black."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.5))
    for ax, col in zip(axes, ["MAPE ratio", "RMSPE ratio"]):
        r = ratios[col].sort_values()
        colors = ["k" if c == treated else "0.6" for c in r.index]
        ax.scatter(r.values, range(len(r)), color=colors)
        ax.set_yticks(range(len(r)), r.index, fontsize=8)
        stat = col.split()[0]
        ax.set_xlabel(f"Post-period {stat} / pre-period {stat}")
        ax.grid(alpha=0.3)

    fig.tight_layout()
    return _save(fig, "figure4_ratios.png")


def figure_andrews(andrews):
    """End-of-sample test: pre-vote windows (bars) vs. the UK after the vote (line)."""
    s = andrews["half"]
    x = pd.PeriodIndex(s.index, freq="Q")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(
        _x(x),
        1e4 * s.values,
        width=70,
        color="0.7",
        label="Pre-vote windows (start quarter)",
    )
    ax.axhline(
        1e4 * andrews["uk"],
        color=UK_COLOR,
        lw=2,
        label=f"UK after the vote (2016Q3–{andrews['post_end']})",
    )

    ax.set_ylim(0, 1.3e4 * andrews["uk"])  # room for the legend above the UK line
    ax.set_title(f"End-of-sample test: p = {andrews['p_half']:.2f}")
    ax.set_ylabel("sum of squared gaps (×10⁴)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)
    return _save(fig, "figure_andrews.png")


def figure6(restricted, res):
    """Figure 6: baseline gap and the restricted donor pools."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for r in restricted.values():
        plot_gap(ax, r, color="0.7", lw=1)
    ax.plot([], [], color="0.7", lw=1, label="Restricted donor pools")

    plot_gap(ax, res, color="k", lw=2.5, label="Baseline")
    ax.legend(loc="lower left")
    return _save(fig, "figure6_donor_pools.png")


# --- Section 6 (extensions) ---


def figure_e1(Y, Y_new, treated="United Kingdom"):
    """Figure E1: UK GDP after the vote, old vs. new data."""
    fig, ax = plt.subplots(figsize=(8, 3.8))
    vintages = [(Y, "Nov 2018 vintage (paper)", "--"), (Y_new, "Dec 2026 vintage", "-")]
    for data, label, ls in vintages:
        s = 100 * (data[treated] - data[treated].loc["2016Q2"]).loc["2014Q1":"2018Q4"]
        ax.plot(_x(s.index), s, color=UK_COLOR, ls=ls, lw=2, label=label)

    _vote_line(ax)
    ax.set_ylabel("UK GDP, deviation from 2016Q2 (percent)")
    ax.legend()
    ax.grid(alpha=0.3)
    return _save(fig, "figureE1_revisions.png")


def figure_e2(res_new, near_new, res):
    """Figure E2: UK vs. doppelganger until 2025 (left), gap with near-optimal band (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))

    plot_doppelganger(
        axes[0],
        res_new,
        start="2010Q1",
        end="2025Q4",
        relative_to="2016Q2",
        label_vote=False,
    )
    mark_events(axes[0])
    axes[0].legend(loc="lower right", fontsize=8)
    axes[0].set_title("UK vs. doppelganger, relative to 2016Q2")

    ax = axes[1]
    g = 100 * near_new.loc["2015Q1":"2025Q4"]
    ax.fill_between(
        _x(g.index),
        g.min(axis=1),
        g.max(axis=1),
        color="0.85",
        lw=0,
        label="Near-optimal solutions (fit within 10%)",
    )
    plot_gap(
        ax,
        res_new,
        start="2015Q1",
        end="2025Q4",
        color="k",
        lw=2,
        label="Best solution",
    )
    plot_gap(
        ax,
        res,
        start="2015Q1",
        end="2018Q4",
        color=DOPPEL_COLOR,
        lw=1.5,
        ls="--",
        label="Paper data (5.1)",
    )
    mark_events(ax)
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title("Gap: UK minus doppelganger")

    fig.tight_layout()
    return _save(fig, "figureE2_update.png")


def figure_e3(std_gaps, treated="United Kingdom"):
    """Figure E3: standardized gaps of all countries until 2025."""
    s = std_gaps.loc["2015Q1":"2025Q4"]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(_x(s.index), s.drop(columns=treated), color="0.75", lw=1)
    ax.plot([], [], color="0.75", lw=1, label="Donor countries (fictitious vote)")
    ax.plot(_x(s.index), s[treated], color="k", lw=2.5, label="UK")
    ax.set_ylim(-25, 12)
    mark_events(ax)

    ax.set_ylabel("standardized doppelganger gap")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
    return _save(fig, "figureE3_placebos_2025.png")


def figure_e4(gaps, start="2014Q1", end="2018Q4"):
    """Figure E4: UK gap under the paper's estimator and three alternatives."""
    styles = {
        "SCM with covariates (paper)": dict(color="k", lw=2.2),
        "SCM, GDP only": dict(color=UK_COLOR, lw=1.8),
        "ASCM, GDP only": dict(color=UK_COLOR, lw=1.8, ls="--"),
        "ASCM with covariates": dict(color=DOPPEL_COLOR, lw=1.8),
    }
    g = 100 * gaps.loc[start:end]

    fig, ax = plt.subplots(figsize=(8, 4))
    for col, kw in styles.items():
        ax.plot(_x(g.index), g[col], label=col, **kw)

    ax.axhline(0, color="k", lw=0.8)
    _vote_line(ax)
    ax.set_ylabel("UK minus doppelganger (percent)")
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(alpha=0.3)
    return _save(fig, "figureE4_estimators.png")
