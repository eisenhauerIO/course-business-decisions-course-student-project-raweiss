"""DAGs for Section 2: A = the problem, B = what SCM does, C = threats."""

import functools

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

# math font only while a DAG is drawn
DAG_STYLE = {"mathtext.fontset": "cm", "font.family": "sans-serif"}

INK = "#222222"  # nodes and arrows
LABEL = "#444444"  # node names
BAND = "#F2F2F2"  # referendum column
THREAT = "#C8502A"  # threats (Figure C)
METHOD = "#1D9E75"  # SCM box and W*
R = 21  # node radius (canvas is 680 wide, y points down)


def _dag_style(func):
    """Draw with DAG_STYLE without touching the global settings."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with plt.rc_context(DAG_STYLE):
            return func(*args, **kwargs)

    return wrapper


# --- building blocks ---


def _canvas(height, title):
    """Empty figure with the three time columns."""
    fig, ax = plt.subplots(figsize=(10.5, 10.5 * height / 680), dpi=150)
    ax.set_xlim(0, 680)
    ax.set_ylim(height, 0)  # y points down, like the sketches
    ax.set_aspect("equal")
    ax.axis("off")
    bottom = height - 50
    ax.add_patch(
        Rectangle(
            (20, 20), 640, bottom - 20, fill=False, ec="#CCCCCC", lw=0.8, zorder=0
        )
    )
    ax.add_patch(Rectangle((300, 20), 110, bottom - 20, fc=BAND, ec="none", zorder=0))
    for x, name, dates in [
        (160, "Pre-vote", "1995Q1–2016Q2"),
        (355, "Referendum", "June 23, 2016"),
        (535, "Post-vote", "2016Q3–2018Q4"),
    ]:
        ax.text(x, 34, name, ha="center", va="center", fontsize=10, color=LABEL)
        ax.text(x, 50, dates, ha="center", va="center", fontsize=9, color="#777777")
    ax.set_title(title, fontsize=12, pad=8)
    return fig, ax


def _node(ax, x, y, tex, observed=True, color=INK, alpha=1.0, r=R, fill="white"):
    """Circle with a letter. Dashed = unobserved."""
    c = Circle(
        (x, y),
        r,
        fc=fill,
        ec=color,
        lw=1.3,
        ls="-" if observed else (0, (4, 3)),
        alpha=alpha,
        zorder=3,
    )
    ax.add_patch(c)
    ax.text(
        x,
        y,
        tex,
        ha="center",
        va="center",
        fontsize=15,
        color=color,
        alpha=alpha,
        zorder=4,
    )
    return c


def _label(ax, x, y, text, ha="center", alpha=1.0, color=LABEL, size=9.5):
    ax.text(
        x,
        y,
        text,
        ha=ha,
        va="center",
        fontsize=size,
        color=color,
        alpha=alpha,
        linespacing=1.25,
        zorder=4,
    )


def _arrow(ax, a, b, dashed=False, rad=0.0, color=INK, lw=1.1, alpha=1.0, head=True):
    """Arrow between two nodes/boxes (or points), stopping at the edge."""
    kw = {}
    pa, pb = a, b
    if not isinstance(a, tuple):
        kw["patchA"], pa = a, a.center if hasattr(a, "center") else _box_center(a)
    if not isinstance(b, tuple):
        kw["patchB"], pb = b, b.center if hasattr(b, "center") else _box_center(b)
    arrow = FancyArrowPatch(
        pa,
        pb,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>" if head else "-",
        mutation_scale=11,
        lw=lw,
        color=color,
        ls=(0, (5, 4)) if dashed else "-",
        shrinkA=2,
        shrinkB=2,
        alpha=alpha,
        zorder=2,
        **kw,
    )
    ax.add_patch(arrow)


def _box_center(box):
    return (box.get_x() + box.get_width() / 2, box.get_y() + box.get_height() / 2)


def _legend(ax, y, items):
    """items = [(kind, text)], kind: observed, unobserved, solid, dashed, thick, threat, grey."""
    x = 30
    for kind, text in items:
        if kind in ("observed", "unobserved"):
            ax.add_patch(
                Circle(
                    (x + 7, y),
                    7,
                    fc="white",
                    ec=INK,
                    lw=1.1,
                    ls="-" if kind == "observed" else (0, (3, 2)),
                    zorder=3,
                )
            )
            x += 20
        else:
            color = (
                THREAT if kind == "threat" else ("#BBBBBB" if kind == "grey" else INK)
            )
            ls = (0, (5, 4)) if kind in ("dashed", "threat") else "-"
            ax.plot(
                [x, x + 26],
                [y, y],
                color=color,
                lw=1.8 if kind in ("thick", "threat") else 1.1,
                ls=ls,
            )
            x += 33
        ax.text(x, y, text, va="center", fontsize=9, color=LABEL)
        x += 5.2 * len(text) + 22
    return x


def _method_box(ax, x, y, w, h, alpha=1.0):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0,rounding_size=4",
        fc="#E1F5EE",
        ec=METHOD,
        lw=1.0,
        alpha=alpha,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h / 2,
        "SCM",
        ha="center",
        va="center",
        fontsize=11,
        color="#085041",
        alpha=alpha,
        zorder=4,
    )
    return box


# --- Figure A ---


@_dag_style
def plot_dag_problem():
    """Figure A: D -> M -> Y_post, and why before/after doesn't work."""
    fig, ax = _canvas(460, "Figure A: The causal problem")

    U = _node(ax, 140, 110, r"$U$", observed=False)
    _label(ax, 172, 102, "Unobserved UK", ha="left")
    _label(ax, 172, 118, "characteristics", ha="left")
    Ypre = _node(ax, 140, 215, r"$Y_{pre}$")
    _label(ax, 172, 215, "GDP UK, pre", ha="left")
    D = _node(ax, 350, 215, r"$D$")
    _label(ax, 350, 258, "Brexit vote")
    M = _node(ax, 470, 215, r"$M$")
    _label(ax, 470, 262, "Uncertainty /\nforecast revision")
    Ypost = _node(ax, 580, 215, r"$Y_{post}$")
    _label(ax, 610, 215, "GDP UK,\npost", ha="left")
    Lpre = _node(ax, 140, 330, r"$\lambda_{pre}$", observed=False)
    _label(ax, 172, 330, "Common shocks", ha="left")
    Lpost = _node(ax, 580, 330, r"$\lambda_{post}$", observed=False)
    _label(ax, 548, 330, "Common shocks", ha="right")

    _arrow(ax, U, Ypre, dashed=True)
    _arrow(ax, U, D, dashed=True, rad=0.15)
    _arrow(ax, U, Ypost, dashed=True, rad=-0.35)
    _arrow(ax, D, M, lw=2.0)
    _arrow(ax, M, Ypost, lw=2.0)
    _arrow(ax, Lpre, Ypre, dashed=True)
    _arrow(ax, Lpost, Ypost, dashed=True)

    _legend(
        ax,
        432,
        [
            ("observed", "Observed"),
            ("unobserved", "Unobserved"),
            ("thick", "Effect of interest"),
            ("dashed", "Unobserved influence"),
        ],
    )
    fig.tight_layout()
    return fig


# --- Figures B and C (C = B greyed out + threats) ---


def _scm_graph(ax, faded=False):
    """SCM graph. faded=True greys out what the threats don't touch."""
    lo = 0.25 if faded else 1.0  # alpha for the untouched parts
    n = {}

    # UK row
    n["U"] = _node(ax, 140, 110, r"$U$", observed=False, alpha=lo)
    _label(ax, 172, 102, "Unobserved UK", ha="left", alpha=lo)
    _label(ax, 172, 118, "characteristics", ha="left", alpha=lo)
    n["Ypre"] = _node(ax, 140, 205, r"$Y_{pre}$")
    _label(ax, 107, 205, "GDP UK,\npre", ha="right")
    n["D"] = _node(ax, 355, 205, r"$D$")
    _label(ax, 355, 165, "Brexit vote")
    n["M"] = _node(ax, 470, 205, r"$M$", alpha=lo)
    _label(ax, 470, 250, "Uncertainty /\nforecast revision", alpha=lo)
    n["Ypost"] = _node(ax, 580, 205, r"$Y_{post}$")
    _label(ax, 610, 205, "GDP UK,\npost", ha="left")

    # Doppelganger row
    n["Spre"] = _node(ax, 250, 305, r"$\hat{Y}_{pre}$", alpha=lo)
    _label(ax, 280, 305, "Doppelganger, pre", ha="left", alpha=lo)
    n["Spost"] = _node(ax, 580, 305, r"$\hat{Y}_{post}$")
    _label(ax, 548, 305, "Doppelganger, post", ha="right")
    ax.plot(
        [156, 233], [221, 291], color=INK, lw=1.1, ls=(0, (1, 3)), alpha=lo, zorder=1
    )
    ax.text(
        184,
        268,
        r"$\approx$",
        fontsize=15,
        color=INK,
        alpha=lo,
        ha="center",
        va="center",
    )
    ax.plot(
        [580, 580], [228, 282], color=INK, lw=1.1, ls=(0, (2, 3)), alpha=lo, zorder=1
    )
    ax.text(
        568, 256, r"$\tau_t$", fontsize=14, color=INK, alpha=lo, va="center", ha="right"
    )

    # Method row
    n["SCM"] = _method_box(ax, 108, 388, 64, 30, alpha=lo)
    n["W"] = _node(ax, 250, 403, r"$W^{*}$", color=METHOD, fill="#E1F5EE")
    _label(ax, 250, 440, "balances unobservables", alpha=lo)
    n["Lpre"] = _node(ax, 52, 403, r"$\lambda_{pre}$", observed=False, alpha=lo, r=19)
    n["Lpost"] = _node(
        ax, 628, 403, r"$\lambda_{post}$", observed=False, alpha=lo, r=19
    )

    # Donor rows
    n["X"] = _node(ax, 215, 500, r"$X$", alpha=lo)
    _label(ax, 247, 500, "Covariates\n(UK, donors)", ha="left", alpha=lo)
    n["Jpre"] = _node(ax, 140, 585, r"$Y^{J}_{pre}$", alpha=lo)
    _label(ax, 172, 585, "Donor GDP, pre", ha="left", alpha=lo)
    n["Jpost"] = _node(ax, 580, 585, r"$Y^{J}_{post}$")
    _label(ax, 548, 585, "Donor GDP, post", ha="right")
    n["UJ"] = _node(ax, 140, 675, r"$U^{J}$", observed=False, alpha=lo)
    _label(ax, 172, 675, "Unobserved donor characteristics", ha="left", alpha=lo)

    # arrows (faded in Figure C unless a threat redraws them)
    _arrow(ax, n["U"], n["Ypre"], dashed=True, alpha=lo)
    _arrow(ax, n["U"], n["D"], dashed=True, rad=0.15, alpha=lo)
    _arrow(ax, n["U"], n["Ypost"], dashed=True, rad=-0.33, alpha=lo)
    _arrow(ax, n["D"], n["M"], alpha=lo)
    _arrow(ax, n["M"], n["Ypost"], alpha=lo)
    _arrow(ax, n["Ypre"], n["SCM"], alpha=lo)
    _arrow(ax, n["Jpre"], n["SCM"], alpha=lo)
    _arrow(ax, n["X"], n["SCM"], alpha=lo)
    _arrow(ax, n["SCM"], n["W"], alpha=lo)
    _arrow(ax, n["W"], n["Spre"], alpha=lo)
    _arrow(ax, n["Jpost"], n["Spost"], alpha=lo)
    _arrow(ax, n["Lpre"], n["Ypre"], dashed=True, alpha=lo)
    _arrow(ax, n["Lpre"], n["Jpre"], dashed=True, alpha=lo)
    _arrow(ax, n["Lpost"], n["Ypost"], dashed=True, alpha=lo)
    _arrow(ax, n["Lpost"], n["Jpost"], dashed=True, alpha=lo)
    _arrow(ax, n["UJ"], n["Jpre"], dashed=True, alpha=lo)
    _arrow(ax, n["UJ"], n["Jpost"], dashed=True, rad=0.25, alpha=lo)
    if not faded:
        _arrow(ax, n["W"], (578, 403))  # W* applied to donor GDP after the vote
    return n


@_dag_style
def plot_dag_scm():
    """Figure B: how SCM builds the doppelganger."""
    fig, ax = _canvas(760, "Figure B: What the synthetic control does")
    _scm_graph(ax)
    x = _legend(
        ax,
        732,
        [
            ("observed", "Observed"),
            ("unobserved", "Unobserved"),
            ("solid", "Causal / computed"),
            ("dashed", "Unobserved influence"),
        ],
    )
    ax.text(x, 732, r"$\lambda$ = common shocks", fontsize=9, color=LABEL, va="center")
    fig.tight_layout()
    return fig


def _threat_label(ax, x, y, text):
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=9,
        color=THREAT,
        zorder=6,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=THREAT, lw=0.8),
    )


@_dag_style
def plot_dag_threats():
    """Figure C: the four threats on top of Figure B."""
    fig, ax = _canvas(760, "Figure C: Threats to identification")
    n = _scm_graph(ax, faded=True)

    # anticipation: vote already hits GDP before 2016Q3
    _arrow(ax, n["D"], n["Ypre"], dashed=True, rad=-0.45, color=THREAT, lw=1.8)
    _threat_label(ax, 300, 262, "Anticipation")

    # spillovers to the donors
    _arrow(ax, n["D"], n["Jpost"], dashed=True, color=THREAT, lw=1.8)
    _threat_label(ax, 450, 505, "Spillovers")

    # some other UK-only shock
    nu = _node(ax, 620, 110, r"$\nu$", observed=False, color=THREAT, r=19)
    _arrow(ax, nu, n["Ypost"], dashed=True, color=THREAT, lw=1.8)
    _threat_label(ax, 540, 95, "UK-specific shock")

    # pre-vote weights must still fit after the vote
    _arrow(ax, n["W"], (578, 403), color=THREAT, lw=2.2)
    _threat_label(ax, 355, 380, "Stable relationship")

    _legend(ax, 732, [("threat", "Threat to identification"), ("grey", "Not affected")])
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    plot_dag_problem()
    plot_dag_scm()
    plot_dag_threats()
    plt.show()
