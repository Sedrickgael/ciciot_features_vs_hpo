#!/usr/bin/env python3
"""Figures of the English version of the article "Same Traffic, Different Truths".

This script only draws. It reads no dataset and trains no model: every plotted value comes from
results already computed by ciciot_features_vs_hpo_robust_iat.py, namely

    tables/         the result tables
    runs.csv        the 900 runs of the main design
    figure_data/    the values of figures 2, 8, S2, S10 and S13 that the main script plots
                    without writing them to a table

It writes figures 2, 4 to 10 and S1 to S19 to figures/, in PNG (600 dpi) and PDF, at their
printed size (13.9 cm wide at most). Figures 1 and 3 are draw.io diagrams, in diagrams/.

    python make_figures_en.py  # all the figures, in less than a minute
    python make_figures_en.py --only 9,S7  # only some of them
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.textpath import TextPath
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from scipy import stats

HERE = Path(__file__).resolve().parent
TABLES, DATA = HERE / "tables", HERE / "figure_data"

# ----------------------------------------------------------------------------- names
VERSIONS = ["A1", "A2", "B"]
PAIRS = [("A1", "A2"), ("A1", "B"), ("A2", "B")]
VERSION_NAME = {
    "A1": "A1, CICIoT2023, 46 features",
    "A2": "A2, CICIoT2023, per-capture CSV",
    "B": "B, CIC IoT-DIAD 2024",
}
MODELS = {"rf": "Random forest", "lgbm": "LightGBM", "logreg": "Logistic regression", "mlp": "MLP"}
IN_LABEL = {
    "rf": "random forest",
    "lgbm": "LightGBM",
    "logreg": "logistic regression",
    "mlp": "MLP",
}  # after another word
FAMILIES = ["Benign", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "BruteForce", "Web"]
FEATURES = {
    "F0_all": "all features",
    "F1_mi": "mutual information",
    "F2_embedded": "ExtraTrees",
    "F3_rfe": "RFE",
    "F4_aligned": "aligned notions",
}
FEATURES_SHORT = {"F0_all": "all", "F1_mi": "MI", "F2_embedded": "ExtraTrees", "F3_rfe": "RFE", "F4_aligned": "aligned"}
TUNING = {"H0_default": "default", "H1_random": "random", "H2_tpe": "TPE"}
TERMS = {"C(V)": "version", "C(M)": "model", "C(F)": "features", "C(H)": "tuning", "Residual": "residual"}
NOTIONS = {
    "proto": "Protocol",
    "pkt_rate": "Packet rate",
    "hdr_len": "Header length",
    "len_min": "Min length",
    "len_max": "Max length",
    "len_mean": "Mean length",
    "len_std": "Length SD",
    "len_var": "Length variance",
    "avg_pkt_size": "Average size",
    "iat_mean": "IAT",
    "fin_cnt": "FIN count",
    "syn_cnt": "SYN count",
    "rst_cnt": "RST count",
    "ack_cnt": "ACK count",
}


def term(t):
    """'C(V):C(F)' -> 'Version × features'."""
    s = " × ".join(TERMS[p] for p in t.split(":"))
    return s[0].upper() + s[1:]


# ----------------------------------------------------------------------------- style
WIDTH = 5.47  # 13.9 cm, width of the text column
INK, INK2, RULE, GRID = "#191919", "#404040", "#8a8a8a", "#e7e7e7"
COLOR = {"A1": "#257de0", "A2": "#f47230", "B": "#00b894"}  # one colour and one marker per version, in every figure
MARKER = {"A1": "o", "A2": "s", "B": "^"}
MODEL_COLOR = {"rf": "#ec4647", "lgbm": "#6a4ce2", "logreg": "#f2a600", "mlp": "#008a17"}
MODEL_MARKER = {"rf": "o", "lgbm": "s", "logreg": "D", "mlp": "^"}
SLATE, MUTED, RED, GREEN, BLUE = "#6b7785", "#a9b3bd", "#dc3c3d", "#008a17", "#257de0"
LONG_DASH, DASHED, DOTTED = (0, (5, 3)), (0, (4, 2)), (0, (1, 1.5))
BARS = {"elinewidth": 0.8, "capsize": 2, "capthick": 0.8}  # error bars
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "seq", ["#f5f9fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)
DIVERGING = LinearSegmentedColormap.from_list(
    "div", ["#0f4a96", "#257de0", "#9dc8f7", "#f2f2f2", "#f6b3b0", "#dc3c3d", "#8a1a1b"]
)

_fonts = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ("Arial", "Helvetica", "Liberation Sans") if f in _fonts), "DejaVu Sans")
plt.rcParams.update(
    {
        "font.family": FONT,
        "mathtext.fontset": "custom",
        "mathtext.rm": FONT,
        "mathtext.it": f"{FONT}:italic",
        "mathtext.bf": f"{FONT}:bold",
        "mathtext.cal": FONT,
        "font.size": 7,
        "axes.titlesize": 7.5,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2,
        "axes.edgecolor": RULE,
        "xtick.color": RULE,
        "ytick.color": RULE,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlepad": 5,
        "legend.frameon": False,
        "legend.handlelength": 1.8,
        "lines.linewidth": 1.2,
        "pdf.fonttype": 42,
        "axes.unicode_minus": True,
    }
)


def panels(rows, cols, height, width=WIDTH, **kw):
    return plt.subplots(rows, cols, figsize=(width, height), layout="constrained", **kw)


def no_ticks(ax, axis):
    ax.tick_params(axis=axis, length=0)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def plain_ticks(axis, values, decimals=None):
    """Numbers written in full, with a thousands separator from 10,000 as in the article."""

    def write(x, _):
        text = f"{x:,.0f}" if x >= 10_000 else f"{x:g}" if decimals is None else f"{x:.{decimals}f}"
        return text.replace("-", "\u2212")

    axis.set_major_locator(FixedLocator(values))
    axis.set_minor_locator(NullLocator())
    axis.set_major_formatter(FuncFormatter(write))


def power_ticks(axis, values):
    """0, 1 and powers of ten."""

    def write(x, _):
        return f"{x:g}" if x in (0, 1) else rf"$10^{{{round(np.log10(x))}}}$"

    axis.set_major_locator(FixedLocator(values))
    axis.set_minor_locator(NullLocator())
    axis.set_major_formatter(FuncFormatter(write))


def is_dark(colour):
    """Whether white text reads better than black text on this background (relative luminance)."""
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in colour[:3]]
    return np.dot(linear, (0.2126, 0.7152, 0.0722)) < 0.27


def heatmap(ax, values, xlabels, ylabels, cmap, norm, text=None, size=6.5, rotation=0):
    """Cells separated by a thin white line, with an optional value in black or white according to the background."""
    values = np.asarray(values, dtype=float)
    n, m = values.shape
    mesh = ax.pcolormesh(
        np.arange(m + 1) - 0.5, np.arange(n + 1) - 0.5, values, cmap=cmap, norm=norm, edgecolors="white", linewidth=0.6
    )
    ax.set_xlim(-0.5, m - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=2)
    ax.set_xticks(
        range(m),
        xlabels,
        rotation=rotation,
        ha="right" if 0 < rotation < 90 else "center",
        rotation_mode="anchor" if 0 < rotation < 90 else None,
    )
    ax.set_yticks(range(n), ylabels if ylabels is not None else [""] * n)
    if text:
        for (i, j), value in np.ndenumerate(values):
            color = "white" if is_dark(cmap(norm(value))) else INK
            ax.text(j, i, text(value), ha="center", va="center", fontsize=size, color=color)
    return mesh


def colorbar(fig, mesh, axes, label, **kw):
    bar = fig.colorbar(mesh, ax=axes, label=label, **{"aspect": 22, "pad": 0.02, **kw})
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2, pad=2)
    return bar


def place_labels(ax, x, y, names, size=6.0, avoid=()):
    """Writes the name of each point beside it, where it stays clearest of the other names, points and lines.
    A thin line links a name to its point when the link is not obvious."""
    fig = ax.figure
    fig.canvas.draw()
    px = fig.dpi / 72
    frame = ax.get_window_extent()
    pts = ax.transData.transform(np.column_stack([x, y]))
    n = len(pts)
    lines = [ax.transData.transform(line) for line in avoid]

    # candidate positions of each name: twelve directions, seven distances
    directions = [
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
        (0.8, 0.8),
        (-0.8, 0.8),
        (0.8, -0.8),
        (-0.8, -0.8),
        (1, 0.45),
        (-1, 0.45),
        (1, -0.45),
        (-1, -0.45),
    ]
    side, radius = np.tile(directions, (7, 1)), np.repeat([4.5, 8, 12, 17, 23, 30, 38], 12)
    font = font_manager.FontProperties(family=FONT)
    boxes = []
    for p, name in zip(pts, names):
        # width of the letter outlines: unlike the size on screen, it does not depend on the resolution
        w, h = TextPath((0, 0), name, size=size, prop=font).get_extents().width * px, 0.85 * size * px
        cx = p[0] + side[:, 0] * radius * px + np.sign(side[:, 0]) * w / 2
        cy = p[1] + side[:, 1] * radius * px + np.where(np.abs(side[:, 1]) > 0.5, np.sign(side[:, 1]), 0) * h / 2
        boxes.append(np.column_stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]))
    boxes = np.array(boxes)  # name × position × (left, bottom, right, top)

    def distance(box, q):
        return np.hypot(
            *(np.maximum(0, np.maximum(box[..., k] - q[..., k], q[..., k] - box[..., k + 2])) for k in (0, 1))
        )

    # cost of a position with respect to the points, the lines and the frame
    cost, link, path = (
        np.zeros(boxes.shape[:2]),
        np.zeros(boxes.shape[:2], dtype=bool),
        np.zeros(boxes.shape[:2] + (15, 2)),
    )
    for i, box in enumerate(boxes):
        others = np.delete(pts, i, axis=0)
        own, near = distance(box, pts[i]), distance(box[:, None], others)
        doubtful = (near < own[:, None] + 2 * px).any(1)
        link[i] = doubtful | (radius > 8)
        path[i] = pts[i] + np.linspace(0, 1, 15)[:, None] * (np.clip(pts[i], box[:, :2], box[:, 2:]) - pts[i])[:, None]
        outside = (
            (box[:, 0] < frame.x0 + px) | (box[:, 2] > frame.x1) | (box[:, 1] < frame.y0 + px) | (box[:, 3] > frame.y1)
        )
        cost[i] = (
            0.05 * radius + 0.001 * np.arange(len(radius)) + 0.8 * doubtful + 6 * outside + 5 * (near < 3 * px).sum(1)
        )
        cost[i] += 1.5 * (link[i] & (np.linalg.norm(path[i][:, :, None] - others, axis=-1) < 2 * px).any((1, 2)))
        for line in lines:
            cost[i] += 0.8 * (distance(box[:, None], line) == 0).any(1)

    def conflicts(i, pick):
        """For each position of name i: overlaps with the other names, and links that cross a name."""
        j = np.delete(np.arange(n), i)
        mine, theirs = boxes[i][:, None], boxes[j, pick[j]][None]
        shared = np.minimum(mine[..., 2:], theirs[..., 2:]) - np.maximum(mine[..., :2], theirs[..., :2])
        overlap = (shared > np.array([-2.5, -1.2]) * px).all(-1)
        crossed = link[i][:, None] & (distance(theirs[:, :, None], path[i][:, None]) == 0).any(-1)
        crossed |= link[j, pick[j]] & (distance(mine[:, :, None], path[j, pick[j]][None]) == 0).any(-1)
        return 6 * overlap.sum(1) + 3 * crossed.sum(1)

    # each name in turn takes its best position given the others, until nothing moves; best result of ten starts
    results = []
    for start in range(10):
        pick = np.random.default_rng(start).integers(len(radius), size=n) if start else cost.argmin(1)
        for _ in range(20):
            before = pick.copy()
            for i in range(n):
                pick[i] = (cost[i] + conflicts(i, pick)).argmin()
            if (pick == before).all():
                break
        results.append((sum(cost[i, pick[i]] + conflicts(i, pick)[pick[i]] / 2 for i in range(n)), start, pick))
    pick = min(results, key=lambda result: result[:2])[2]
    back = ax.transData.inverted()
    for i, k in enumerate(pick):
        if link[i, k]:
            segment = back.transform(path[i, k, [0, -1]])
            ax.plot(segment[:, 0], segment[:, 1], color=RULE, lw=0.4, zorder=1)
        # the text is anchored on the side of the point
        ha, edge = {1: ("left", 0), -1: ("right", 1), 0: ("center", 0.5)}[int(np.sign(side[k, 0]))]
        left, bottom, right, top = boxes[i, k]
        position = back.transform((left + edge * (right - left), (bottom + top) / 2))
        ax.text(*position, names[i], fontsize=size, ha=ha, va="center", color=INK2)


def dot(label, color, marker="o", **kw):
    """Legend entry: a marker."""
    return Line2D([], [], ls="none", marker=marker, ms=4, color=color, label=label, **kw)


def stroke(label, ls="-", color=INK2, **kw):
    """Legend entry: a line."""
    return Line2D([], [], lw=1, ls=ls, color=color, label=label, **kw)


def check(ok, what):
    """The files of figure_data/ must come from the same execution as the tables."""
    if not ok:
        print(f"   WARNING: {what}: figure_data/ and tables/ do not come from the same execution.")


def table(name, **kw):
    return pd.read_csv(TABLES / name, **kw)


def runs():
    return pd.read_csv(HERE / "runs.csv")


# ----------------------------------------------------------------------------- figures of the article
def figure_2():
    """IAT per attack. Source: figure_data/figure2_iat_points.csv."""
    d = pd.read_csv(DATA / "figure2_iat_points.csv")
    order = d.drop_duplicates("row").sort_values("row").attack
    fig, axes = panels(1, 3, 3.1, sharey=True)
    for ax, (v, kind, title) in zip(
        axes,
        (("A1", "all", "A1, all values"), ("A1", "zoom", "A1, zoom on large values"), ("A2", "all", "A2, all values")),
    ):
        g = d[(d.version == v) & (d.panel == kind)]
        ax.scatter(
            g.IAT / (1e7 if kind == "zoom" else 1),
            g.row + g.jitter,
            s=1.6,
            lw=0,
            alpha=0.45,
            color=COLOR[v],
            rasterized=True,
        )
        if kind == "all":
            ax.set_xscale("symlog", linthresh=1e-6)
            ax.set_xlim(-6e-7, 2e9)
            ax.set_xlabel("IAT (log scale)")
            power_ticks(ax.xaxis, [0, 1e-4, 1, 1e4, 1e8])
        else:
            ax.set_xlabel(r"IAT ($\times 10^{7}$, linear scale)")
            plain_ticks(ax.xaxis, [8.30, 8.32, 8.34, 8.36], decimals=2)
        ax.set_title(title)
        no_ticks(ax, "y")
        for y in np.arange(0.5, len(order) - 1):
            ax.axhline(y, color=GRID, lw=0.4, zorder=0)
    axes[0].set_yticks(range(len(order)), order, fontsize=6.2)
    axes[0].set_ylim(-0.6, len(order) - 0.4)
    return fig


def figure_4():
    """Shares of variance. Sources: T6c, T7b."""
    fig, (a, b) = panels(1, 2, 2.5, gridspec_kw={"width_ratios": [1.12, 1]})
    s = 100 * table("T6c_QR2_variance_shares.csv", index_col=0)["eta2"].sort_values()
    a.barh([term(t) for t in s.index], s.values, height=0.62, color=SLATE)
    for i, x in enumerate(s):
        a.text(x + 0.8, i, f"{x:.3f}" if x < 0.01 else f"{x:.2f}", va="center", fontsize=6.2)
    a.set_xlim(0, 61)
    a.set_xlabel("Share of the total variance (%)")
    a.set_title("All versions, 900 runs")
    no_ticks(a, "y")
    e = 100 * table("T7b_QR2_classical_eta2_by_version_model.csv").drop(columns="model").groupby("version").mean()
    for i, v in enumerate(VERSIONS):
        b.bar(np.arange(len(e.columns)) + (i - 1) * 0.27, e.loc[v], width=0.24, color=COLOR[v], label=v)
    b.set_xticks(range(len(e.columns)), [term(c).replace(" × ", " ×\n") for c in e.columns])
    no_ticks(b, "x")
    grid(b)
    b.set_ylabel("Share of the variance (%)")
    b.set_title("Within each version, mean over models")
    b.legend()
    return fig


def figure_5():
    """Cost of selection against gain from tuning. Source: T5."""
    t = (
        table("T5_QR2_raw_effects.csv")
        .groupby(["version", "model"])
        .agg(effect=("feature_effect", "max"), gain=("tunability", "mean"))
        * 100
    )
    fig, ax = panels(1, 1, 3.8, width=4.4)
    lim = (-0.7, 7.0)
    ax.plot(lim, lim, ls=LONG_DASH, lw=0.8, color=RULE, zorder=1)
    ax.axhline(0, color=GRID, lw=0.6, zorder=0)
    ax.axvline(0, color=GRID, lw=0.6, zorder=0)
    for v in VERSIONS:
        ax.scatter(
            t.loc[v].gain,
            -t.loc[v].effect,
            s=26,
            color=COLOR[v],
            marker=MARKER[v],
            edgecolor="white",
            lw=0.6,
            label=v,
            zorder=3,
        )
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Gain from H2 tuning, all features (Macro-F1 points)")
    ax.set_ylabel("Cost of the best selection regime (Macro-F1 points)")
    ax.text(5.55, 5.75, "cost = gain", rotation=45, rotation_mode="anchor", ha="center", fontsize=6.2, color=INK2)
    ax.legend(loc="lower right", handletextpad=0.3)
    line = np.linspace(*lim, 200)
    place_labels(
        ax,
        t.gain.to_numpy(),
        -t.effect.to_numpy(),
        [MODELS[m] for _, m in t.index],
        avoid=[np.column_stack([line, line])],
    )
    return fig


def figure_6():
    """Transfer between versions. Source: T12, one row per model, seed and pair."""
    t = table("T12_QR4_transfer_detail.csv").groupby(["scaling", "train", "test"])["macro_f1"].mean()
    fig, axes = panels(1, 2, 2.3)
    for ax, (s, title) in zip(
        axes, (("source", "Scaling fitted on the source"), ("domain", "Scaling fitted on each version"))
    ):
        m = heatmap(
            ax,
            t[s].unstack().loc[VERSIONS, VERSIONS],
            VERSIONS,
            VERSIONS,
            SEQUENTIAL,
            Normalize(0, 1),
            "{:.2f}".format,
            size=7.5,
        )
        ax.set_title(title)
        ax.set_xlabel("Test version")
    axes[0].set_ylabel("Training version")
    colorbar(fig, m, axes, "Mean Macro-F1")
    return fig


def figure_7():
    """Ablation of IAT, Number and Weight. Source: T13."""
    t = table("T13_leakage_ablation.csv").set_index(["version", "model", "feature_set"])
    rows = {
        "A1": {
            "without IAT": "Without IAT",
            "without Number": "Without Number",
            "without Weight": "Without Weight",
            "without suspects": "Without the three columns",
            "suspects only": "The three columns alone",
        },
        "A2": {
            "without IAT": "Without IAT",
            "without Number": "Without Number",
            "without suspects": "Without both columns",
            "suspects only": "The two columns alone",
        },
    }
    fig, axes = panels(2, 2, 2.75, sharex=True, gridspec_kw={"height_ratios": [5, 4]})
    for i, v in enumerate(rows):
        for ax, m in zip(axes[i], ("lgbm", "rf")):
            r = t.loc[(v, m)].loc[list(rows[v])]
            y = np.arange(len(r))
            ax.barh(y, r.delta_median, height=0.6, color=[RED if d < -1 else MUTED for d in r.delta_median])
            ax.errorbar(
                r.delta_median,
                y,
                xerr=[r.delta_median - r.delta_min, r.delta_max - r.delta_median],
                fmt="none",
                ecolor=INK,
                **BARS,
            )
            ax.axvline(0, color=INK2, lw=0.6)
            ax.set_ylim(len(r) - 0.5, -0.5)
            ax.set_title(f"{v}, {IN_LABEL[m]}")
            grid(ax, "x")
            ax.set_yticks(y, rows[v].values() if m == "lgbm" else [""] * len(r))
            no_ticks(ax, "y")
    fig.supxlabel("Macro-F1 difference from the full feature set (points)", fontsize=7)
    axes[1, 0].legend(
        handles=[Patch(color=RED, label="loss of more than 1 point"), Patch(color=MUTED, label="smaller difference")],
        loc="upper left",
        handlelength=1,
    )
    return fig


def figure_8():
    """Random split against split by capture. Source: figure_data/figure8_split_scores_by_seed.csv (means in R1)."""
    d = pd.read_csv(DATA / "figure8_split_scores_by_seed.csv")
    groups = [(v, m) for v in ("A2", "B") for m in ("lgbm", "rf")]
    r1 = table("R1_capture_vs_random_split.csv", header=[0, 1], index_col=[0, 1])["mean"]
    check(
        np.allclose(
            d.groupby(["version", "model", "split"]).macro_f1.mean().unstack().loc[groups, ["capture", "random"]],
            r1.loc[groups, ["capture", "random"]],
            atol=1e-5,
        ),
        "figure 8",
    )
    fig, (a, b) = panels(1, 2, 2.35, gridspec_kw={"width_ratios": [1, 1.5]})
    for i, (v, m) in enumerate(groups):
        for sp, dx in (("random", -0.17), ("capture", 0.17)):
            x = d[(d.version == v) & (d.model == m) & (d.split == sp)].macro_f1
            a.scatter(
                np.full(len(x), i + dx),
                x,
                s=11,
                facecolor=COLOR[v] if sp == "random" else "white",
                edgecolor=COLOR[v],
                lw=0.8,
                zorder=3,
            )
            a.errorbar(i + dx + 0.14, x.mean(), yerr=x.std(), fmt="_", ms=5, color=INK, **BARS, zorder=4)
    names = [f"{v}, {IN_LABEL[m]}" for v, m in groups]
    a.set_xticks(range(4), names, rotation=40, ha="right", rotation_mode="anchor")
    a.set_xlim(-0.5, 3.6)
    a.set_ylim(0.1, 0.82)
    a.set_ylabel("Test Macro-F1")
    no_ticks(a, "x")
    grid(a)
    a.set_title("Score of each seed")
    a.legend(
        handles=[dot("random split", SLATE), dot("split by capture", SLATE, mfc="white")],
        loc="lower left",
        bbox_to_anchor=(0, 0.2),
        handletextpad=0.2,
        borderaxespad=0.1,
    )
    rec = d.groupby(["split", "version", "model"])[[f"recall_{f}" for f in FAMILIES]].mean() * 100
    diff = rec.loc["random"].loc[groups] - rec.loc["capture"].loc[groups]
    top = float(np.abs(diff.to_numpy()).max())
    m = heatmap(
        b,
        diff,
        FAMILIES,
        names,
        DIVERGING,
        Normalize(-top, top),
        lambda x: "0" if abs(x) < 0.5 else f"{x:+.0f}".replace("-", "\u2212"),
        rotation=40,
    )
    b.set_title("Recall per family, random \u2212 capture")
    colorbar(fig, m, b, "Difference (points)")
    return fig


def figure_9():
    """Controlled composition. Source: R2."""
    t = (
        table("R2_controlled_composition.csv")
        .replace("B flux locaux", "B local flows")
        .set_index(["F", "model", "variant"])
    )
    steps = [
        ("A1", "A1"),
        ("A1 without IAT/Number/Weight", "A1\nwithout\nIAT,\nNumber,\nWeight"),
        ("A2", "A2"),
        ("A2 without IAT/Number/Weight", "A2\nwithout\nIAT,\nNumber"),
        ("B local flows", "B\nlocal\nflows\nonly"),
        ("B", "B"),
    ]
    fig, axes = panels(1, 2, 2.65, sharey=True)
    x = np.arange(len(steps))
    for ax, m in zip(axes, ("rf", "lgbm")):
        for f, ls, mk, c in (("F0_all", "-", "o", INK2), ("F4_aligned", DASHED, "s", RULE)):
            r = t.loc[(f, m)].loc[[k for k, _ in steps]]
            ax.errorbar(x, r["mean"], yerr=r["std"], ls=ls, lw=1, color=c, **BARS, zorder=2)
            for i, (k, _) in enumerate(steps):
                v = k.split(" ")[0]
                ax.scatter(
                    i,
                    r["mean"].iloc[i],
                    s=20,
                    marker=mk,
                    facecolor=COLOR[v] if f == "F0_all" else "white",
                    edgecolor=COLOR[v],
                    lw=1,
                    zorder=3,
                )
        ax.set_xticks(x, [n for _, n in steps], fontsize=6.2)
        ax.set_title(MODELS[m])
        no_ticks(ax, "x")
        grid(ax)
    axes[0].set_ylabel("Test Macro-F1")
    axes[1].legend(
        handles=[
            stroke("all features", marker="o", ms=4),
            stroke("14 aligned notions", DASHED, RULE, marker="s", ms=4, mfc="white", mec=INK2),
        ],
        loc="upper right",
        handlelength=2.6,
    )
    return fig


def figure_10():
    """Sensitivity to k. Source: R5."""
    t = table("R5_k_sensitivity.csv")
    size = t[t.selection == "all_features"].groupby("version").k.first()
    fig, axes = panels(2, 2, 4.2, sharey=True)
    for i, m in enumerate(("rf", "lgbm")):
        for ax, by in zip(axes[i], ("k", "fraction")):
            for v in VERSIONS:
                for sel, ls in (("F1_mi", "-"), ("F2_embedded", DASHED)):
                    r = t[(t.version == v) & (t.model == m) & (t.selection == sel)].sort_values("k")
                    x = r.k / (size[v] if by == "fraction" else 1)
                    ax.errorbar(
                        x,
                        r["mean"],
                        yerr=r["std"],
                        ls=ls,
                        color=COLOR[v],
                        marker=MARKER[v],
                        ms=3,
                        mfc=COLOR[v] if ls == "-" else "white",
                        mew=0.8,
                        lw=1,
                        **BARS,
                    )
                ax.axhline(
                    t[(t.version == v) & (t.model == m) & (t.selection == "all_features")]["mean"].iloc[0],
                    color=COLOR[v],
                    lw=0.8,
                    ls=DOTTED,
                    zorder=1,
                )
            if by == "k":
                ax.axvline(15, color=RULE, lw=0.7, zorder=0)
                ax.set_xscale("log")
                plain_ticks(ax.xaxis, [3, 5, 10, 15, 20, 30])
            ax.set_title(f"{MODELS[m]}, by {'number' if by == 'k' else 'fraction'} of features kept")
            grid(ax)
            if i:
                ax.set_xlabel(
                    "k, number of features kept (log scale)" if by == "k" else "Fraction of the features kept"
                )
        axes[i, 0].set_ylabel("Test Macro-F1")
    fig.legend(
        handles=[dot(v, COLOR[v], MARKER[v]) for v in VERSIONS]
        + [stroke("mutual information"), stroke("ExtraTrees", DASHED), stroke("all features", DOTTED)],
        loc="outside upper center",
        ncols=6,
        columnspacing=1.6,
    )
    return fig


# ----------------------------------------------------------------------------- figures of the supplement
def figure_S1():
    """Family distribution. Source: C1."""
    t = table("C1_class_distribution.csv", index_col=0).loc[FAMILIES]
    fig, ax = panels(1, 1, 3.3)
    y = np.arange(len(FAMILIES))
    for i, v in enumerate(VERSIONS):
        ax.barh(y + (i - 1) * 0.27, t[f"{v}_%"], height=0.24, color=COLOR[v], label=VERSION_NAME[v])
    ax.set_xscale("log")
    ax.set_yticks(y, FAMILIES)
    ax.invert_yaxis()
    no_ticks(ax, "y")
    plain_ticks(ax.xaxis, [0.01, 0.1, 1, 10, 100])
    ax.set_xlim(0.01, 130)
    grid(ax, "x")
    ax.set_xlabel("Share of the rows (%, log scale)")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncols=3, handlelength=1, columnspacing=1.6)
    return fig


def figure_S2():
    """PCA variance and variance inflation factors. Sources: figure_data/figureS2_pca_cumulative_variance.csv, C8."""
    d = pd.read_csv(DATA / "figureS2_pca_cumulative_variance.csv")
    c9 = table("C9_dimension_reduction_diagnostics.csv", index_col=0)["components_95%"]
    check(all((d[(d.version == v)].cumulative_variance_pct < 95).sum() + 1 == c9[v] for v in VERSIONS), "figure S2")
    fig, (a, b) = panels(1, 2, 2.35)
    for v in VERSIONS:
        g = d[d.version == v]
        a.plot(g.component, g.cumulative_variance_pct, color=COLOR[v], marker=MARKER[v], ms=2.4, lw=0.9, label=v)
        f = table(f"C8_KMO_VIF_by_feature_{v}.csv", index_col=0)["VIF"].sort_values(ascending=False)
        b.plot(np.arange(1, len(f) + 1), f.clip(1, 1e4), color=COLOR[v], marker=MARKER[v], ms=2.4, lw=0.9, label=v)
    for ax, y, name, x in ((a, 95, "95%", 70), (b, 10, "VIF = 10", 70)):
        ax.axhline(y, color=INK2, lw=0.7, ls=LONG_DASH, zorder=1)
        ax.annotate(
            name,
            (x, y),
            xytext=(0, 2 if ax is b else -2),
            textcoords="offset points",
            ha="right",
            va="bottom" if ax is b else "top",
            fontsize=6.2,
        )
    a.set_xlabel("Number of components")
    a.set_ylabel("Cumulative variance (%)")
    a.set_title("PCA")
    a.legend(loc="lower right")
    grid(a)
    b.set_yscale("log")
    plain_ticks(b.yaxis, [1, 10, 100, 1000, 10000])
    b.set_xlabel("Features, sorted by VIF")
    b.set_ylabel("VIF (log scale, truncated at 10,000)")
    b.set_title("Variance inflation factor")
    grid(b)
    return fig


def figure_S3():
    """Confusion matrices of the best configurations. Sources: T4b, T4c."""
    conf = table("T4c_per_class_report.csv").groupby("version").configuration.first()
    fig, axes = panels(1, 3, 2.35)
    for ax, v in zip(axes, VERSIONS):
        model, f, h = conf[v].split(" (")[0].split(" + ")
        m = table(f"T4b_confusion_{v}.csv", index_col=0)
        mesh = heatmap(
            ax,
            100 * m,
            m.columns,
            m.index if v == "A1" else None,
            SEQUENTIAL,
            Normalize(0, 100),
            "{:.0f}".format,
            size=5.8,
            rotation=45,
        )
        ax.set_title(f"{v}: {IN_LABEL[model]},\n{FEATURES[f]}, {h[:2]} tuning")
        ax.set_xlabel("Predicted family")
    axes[0].set_ylabel("True family")
    colorbar(fig, mesh, axes, "Share of the true family (%)")
    return fig


def figure_S4():
    """Recall per family, all features and default settings. Source: R8a."""
    t = (
        table("R8a_recall_by_family_F0H0.csv")
        .set_index(["version", "model"])
        .loc[[(v, m) for v in VERSIONS for m in MODELS], FAMILIES]
    )
    fig, ax = panels(1, 1, 3.1)
    m = heatmap(
        ax,
        t,
        FAMILIES,
        [f"{v}, {n}" for v in VERSIONS for n in IN_LABEL.values()],
        SEQUENTIAL,
        Normalize(0, 1),
        "{:.2f}".format,
    )
    for y in (3.5, 7.5):
        ax.axhline(y, color="white", lw=3)
    colorbar(fig, m, ax, "Test recall, mean over the seeds")
    return fig


def figure_S5():
    """Shares of variance on three scales. Source: R3c."""
    t = 100 * table("R3c_variance_shares_CI.csv", index_col=0)
    y = np.arange(len(t))
    fig, ax = panels(1, 1, 3.0)
    ax.barh(y - 0.17, t.macro_f1, height=0.38, color=MUTED, label="raw scale, with 95% interval")
    ax.errorbar(
        t.macro_f1,
        y - 0.17,
        xerr=[(t.macro_f1 - t.CI_low).clip(lower=0), (t.CI_high - t.macro_f1).clip(lower=0)],
        fmt="none",
        ecolor=INK,
        **BARS,
    )
    ax.scatter(t.logit_f1, y + 0.2, marker="D", s=13, color="#6a4ce2", lw=0, zorder=3, label="logit scale")
    ax.scatter(t.rank_f1, y + 0.2, marker="|", s=36, lw=1.3, color=INK, zorder=4, label="ranks")
    ax.set_yticks(y, [term(i) for i in t.index])
    ax.invert_yaxis()
    ax.set_xscale("symlog", linthresh=0.1)
    plain_ticks(ax.xaxis, [0, 0.1, 1, 10, 100])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of the total variance (%, linear below 0.1 and logarithmic above)")
    ax.legend(loc="lower right")
    no_ticks(ax, "y")
    grid(ax, "x")
    return fig


def figure_S6():
    """Mean Macro-F1 per feature regime and tuning regime. Source: runs.csv."""
    t = runs().groupby(["version", "F", "H"]).macro_f1.mean().unstack()
    fig, axes = panels(1, 3, 2.1)
    norm = Normalize(t.min().min(), t.max().max())
    for ax, v in zip(axes, VERSIONS):
        m = heatmap(
            ax,
            t.loc[v].loc[list(FEATURES), list(TUNING)],
            [f"{h[:2]}\n{n}" for h, n in TUNING.items()],
            [f"{f[:2]} {n}" for f, n in FEATURES.items()] if v == "A1" else None,
            SEQUENTIAL,
            norm,
            "{:.3f}".format,
        )
        ax.set_title(v)
    colorbar(fig, m, axes, "Mean Macro-F1")
    return fig


def figure_S7():
    """Equivalence of tuning with the default values. Source: R3d."""
    t = table("R3d_tuning_equivalence_TOST.csv")
    same = next(c for c in t.columns if c.startswith("equivalent"))
    rows = [(f, h) for f in FEATURES for h in ("H1_random", "H2_tpe")]
    t = t.set_index(["version", "F", "H"])
    fig, axes = panels(1, 3, 2.55, sharex=True, sharey=True)
    for ax, v in zip(axes, VERSIONS):
        r = t.loc[v].loc[rows]
        y = np.arange(len(rows))
        ok = r[same].astype(bool).to_numpy()
        ax.axvspan(-1, 1, color=GREEN, alpha=0.12, lw=0)
        ax.axvline(0, color=INK2, lw=0.6)
        ax.errorbar(
            r.delta_pts, y, xerr=[r.delta_pts - r.CI90_low, r.CI90_high - r.delta_pts], fmt="none", ecolor=INK2, **BARS
        )
        ax.scatter(r.delta_pts[ok], y[ok], s=18, color=GREEN, zorder=3)
        ax.scatter(r.delta_pts[~ok], y[~ok], s=15, facecolor="white", edgecolor=INK2, lw=0.9, zorder=3)
        ax.set_title(v)
        plain_ticks(ax.xaxis, [-1, 0, 1, 2, 3, 4])
        no_ticks(ax, "y")
    axes[0].set_yticks(y, [f"{f[:2]} {FEATURES[f]}, {h[:2]}" for f, h in rows])
    axes[0].invert_yaxis()
    fig.supxlabel("Gain over the default values (Macro-F1 points), with 90% interval", fontsize=7)
    fig.legend(
        handles=[
            dot("equivalent within ±1 point (TOST, Holm)", GREEN),
            dot("equivalence not established", INK2, mfc="white"),
        ],
        loc="outside upper center",
        ncols=2,
        handletextpad=0.2,
    )
    return fig


def figure_S8():
    """Mean ranks of the 15 configurations, with the Nemenyi critical distance. Source: runs.csv."""
    p = runs().pivot_table(index=["version", "model", "seed"], columns=["F", "H"], values="macro_f1")
    fig, axes = panels(1, 3, 3.0, sharex=True)
    for ax, v in zip(axes, VERSIONS):
        b = p.loc[v].dropna()
        r = b.rank(axis=1, ascending=False).mean().sort_values()
        k, y = len(r), np.arange(len(r))
        cd = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * len(b)))
        close = (r - r.iloc[0] <= cd).to_numpy()
        ax.axvspan(r.iloc[0], r.iloc[0] + cd, color=BLUE, alpha=0.10, lw=0)
        ax.scatter(r[close], y[close], s=16, color=BLUE, zorder=3)
        ax.scatter(r[~close], y[~close], s=16, color=MUTED, zorder=3)
        ax.set_yticks(y, [f"{f[:2]} {FEATURES_SHORT[f]}, {h[:2]}" for f, h in r.index], fontsize=6.2)
        ax.set_ylim(k - 0.4, -0.6)
        no_ticks(ax, "y")
        ax.set_xlabel("Mean rank (1 = best)")
        ax.set_title(v)
        ax.text(
            r.iloc[0] + cd / 2,
            10.3,
            f"critical distance {cd:.2f}",
            rotation=90,
            ha="center",
            va="center",
            fontsize=6.2,
            color=INK2,
        )
        plain_ticks(ax.xaxis, [1, 5, 10, 15])
        ax.set_xlim(0.5, 15.5)
    return fig


def figure_S9():
    """Information carried by the aligned notions, version against version. Sources: C4, C4b."""
    t, rho = (
        table("C4_common_features_across_versions.csv", index_col=0),
        table("C4b_pairwise_ranking_agreement.csv", index_col=0)["rank_rho_NMI"],
    )
    fig, axes = panels(2, 2, 5.2)
    line = np.linspace(0, 1, 200)
    for ax, (v, w) in zip(axes.flat, PAIRS):
        x, y = t[f"NMI_{w}"], t[f"NMI_{v}"]
        top = 1.12 * max(x.max(), y.max())
        ax.plot([0, top], [0, top], ls=LONG_DASH, lw=0.7, color=RULE, zorder=1)
        ax.scatter(x, y, s=11, color=INK2, edgecolor="white", lw=0.4, zorder=3)
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_box_aspect(1)
        ax.locator_params(nbins=5)
        ax.set_xlabel(f"NMI in {w}")
        ax.set_ylabel(f"NMI in {v}")
        ax.set_title(f"{v} and {w}, ρ = {rho[f'{v}-{w}']:.2f}")
    axes[1, 1].axis("off")
    axes[1, 1].text(
        0,
        0.5,
        "NMI: normalised mutual information between\nthe notion and the family\n\n"
        "ρ: Spearman correlation between the rankings\nof the 14 notions in the two versions\n\n"
        "Dashed line: same information in both versions",
        transform=axes[1, 1].transAxes,
        va="center",
        fontsize=6.5,
        color=INK2,
    )
    for ax, (v, w) in zip(axes.flat, PAIRS):
        place_labels(
            ax,
            t[f"NMI_{w}"].to_numpy(),
            t[f"NMI_{v}"].to_numpy(),
            [NOTIONS[n] for n in t.index],
            size=6.2,
            avoid=[np.column_stack([line, line])],
        )
    return fig


def figure_S10():
    """Correlations between the aligned notions. Sources: figure_data/figureS10_spearman_aligned_notions.csv, C10."""
    d = pd.read_csv(DATA / "figureS10_spearman_aligned_notions.csv").set_index(["version", "notion"])
    gap = table("C10_correlation_structure_gap.csv", index_col=0)["gap_mean"]
    off = ~np.eye(d.shape[1], dtype=bool)
    check(
        all(
            abs(np.abs(d.loc[v].to_numpy() - d.loc[w].to_numpy())[off].mean() - gap[f"{v}-{w}"]) < 1e-5
            for v, w in PAIRS
        ),
        "figure S10",
    )
    names = list(NOTIONS)
    fig, axes = panels(1, 3, 2.45)
    for ax, v in zip(axes, VERSIONS):
        m = heatmap(
            ax,
            d.loc[v].loc[names, names],
            NOTIONS.values(),
            NOTIONS.values() if v == "A1" else None,
            DIVERGING,
            Normalize(-1, 1),
            rotation=90,
        )
        ax.set_title(v)
        ax.tick_params(labelsize=6)
    colorbar(fig, m, axes, "Spearman correlation", ticks=[-1, -0.5, 0, 0.5, 1])
    return fig


def figure_S11():
    """Each notion against each family, one against all. Source: C5."""
    fig, axes = panels(1, 3, 2.6)
    for ax, v in zip(axes, VERSIONS):
        t = table(f"C5_one_vs_rest_{v}.csv", index_col=0).loc[list(NOTIONS), FAMILIES]
        m = heatmap(ax, t, FAMILIES, NOTIONS.values() if v == "A1" else None, DIVERGING, Normalize(-1, 1), rotation=45)
        ax.set_title(v)
    colorbar(fig, m, axes, "Spearman correlation", ticks=[-1, -0.5, 0, 0.5, 1])
    return fig


def figure_S12():
    """Most informative features specific to each version. Source: C6."""
    fig, axes = panels(2, 2, 3.7)
    top = 1.17 * max(table(f"C6_specific_features_{v}.csv").NMI.max() for v in VERSIONS)
    for ax, v in zip(axes.flat, VERSIONS):
        t = table(f"C6_specific_features_{v}.csv").sort_values("NMI", ascending=False).head(10)
        y = np.arange(len(t))
        ax.barh(y, t.NMI, height=0.62, color=[RED if r < 0.7 else MUTED for r in t.max_redundancy])
        for i, (n, r) in enumerate(zip(t.NMI, t.max_redundancy)):
            ax.text(n + 0.008, i, f"{r:.2f}", va="center", fontsize=6)
        ax.set_yticks(y, t.feature, fontsize=6.2)
        ax.invert_yaxis()
        ax.set_xlim(0, top)
        no_ticks(ax, "y")
        ax.set_title(f"Specific to {v}")
        ax.set_xlabel("NMI with the family")
        grid(ax, "x")
    axes[1, 1].axis("off")
    axes[1, 1].legend(
        handles=[
            Patch(color=RED, label="low redundancy (below 0.7)"),
            Patch(color=MUTED, label="redundancy of 0.7 or more"),
        ],
        loc="center left",
        handlelength=1,
        labelspacing=0.8,
        title="Number at the end of each bar:\nmaximum redundancy with\nthe aligned notions",
        title_fontsize=6.5,
        alignment="left",
    )
    return fig


def figure_S13():
    """Distance to the nearest fitting row. Sources: figure_data/figureS13_nearest_distances.csv, R6."""
    d = pd.read_csv(DATA / "figureS13_nearest_distances.csv")
    t = table("R6_nearest_neighbour.csv").set_index(["version", "split"])
    check(all(abs(d[f"{v}_{s}"].median() - r.median_distance) < 1e-6 for (v, s), r in t.iterrows()), "figure S13")
    fig, (a, b) = panels(1, 2, 2.4, gridspec_kw={"width_ratios": [1.35, 1]})
    solid, dashed = "-", DASHED
    for v, s in t.index:
        a.plot(
            np.sort(d[f"{v}_{s}"]) + 1e-6,
            np.linspace(0, 1, len(d)),
            color=COLOR[v],
            lw=1.1,
            ls=solid if s == "random" else dashed,
            label=f"{v}, {'random split' if s == 'random' else 'split by capture'}",
        )
    a.set_xscale("log")
    a.set_xlabel(r"Distance to the nearest fitting row + $10^{-6}$ (log scale)")
    a.set_ylabel("Cumulative share of the test rows")
    a.set_title("Distance to the nearest neighbour")
    a.legend(loc="upper left")
    grid(a)
    power_ticks(a.xaxis, [1e-6, 1e-4, 1e-2, 1])
    for i, (v, s) in enumerate(t.index):
        x = VERSIONS.index(v) + (0 if v == "A1" else -0.2 if s == "random" else 0.2)
        f = t.loc[(v, s), "macro_f1_1NN"]
        b.bar(
            x,
            f,
            width=0.36,
            facecolor=COLOR[v] if s == "random" else "white",
            edgecolor=COLOR[v],
            lw=1,
            ls=solid if s == "random" else dashed,
        )
        b.text(x, f + 0.012, f"{f:.2f}", ha="center", fontsize=6.2)
    b.set_xticks(range(3), VERSIONS)
    no_ticks(b, "x")
    b.set_ylim(0, 0.95)
    b.set_ylabel("Test Macro-F1")
    b.set_title("One-nearest-neighbour classifier")
    grid(b)
    b.legend(
        handles=[
            Patch(facecolor=SLATE, edgecolor=SLATE, label="random split"),
            Patch(facecolor="white", edgecolor=SLATE, ls=dashed, label="split by capture"),
        ],
        loc="upper right",
        handlelength=1.4,
    )
    return fig


def figure_S14():
    """Gaps between versions, main design and controlled composition. Source: R2c."""
    t = 100 * table("R2c_controlled_vs_uncontrolled_gaps.csv").set_index(["model", "pair"])
    y = np.arange(len(t))
    fig, ax = panels(1, 1, 2.3)
    ax.scatter(t.gap_uncontrolled, y, s=24, facecolor="white", edgecolor=SLATE, lw=1.1, zorder=3, label="main design")
    ax.errorbar(
        t.gap_controlled,
        y,
        xerr=[t.gap_controlled - t.CI_low, t.CI_high - t.gap_controlled],
        fmt="D",
        ms=4,
        color=INK,
        **BARS,
        label="controlled composition, with 95% interval",
    )
    ax.set_yticks(y, [MODELS[m] + ", " + p.replace("-", " \u2212 ") for m, p in t.index])
    ax.set_ylim(len(t) - 0.5, -0.5)
    ax.set_xlim(0, None)
    no_ticks(ax, "y")
    ax.set_xlabel("Macro-F1 gap between the versions (points)")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncols=2, handletextpad=0.5)
    grid(ax, "x")
    return fig


def figure_S15():
    """Learning curves. Source: R7."""
    t = table("R7_learning_curves.csv")
    fig, axes = panels(1, 2, 2.4, sharey=True)
    for ax, m in zip(axes, ("rf", "lgbm")):
        for v in VERSIONS:
            r = t[(t.version == v) & (t.model == m)].sort_values("n_fit")
            ax.fill_between(r.n_fit, r.macro_f1 - r["std"], r.macro_f1 + r["std"], color=COLOR[v], alpha=0.16, lw=0)
            ax.plot(r.n_fit, r.macro_f1, color=COLOR[v], marker=MARKER[v], ms=3.4, label=v)
        ax.set_xscale("log")
        plain_ticks(ax.xaxis, [5000, 20000, 50000, 200000])
        ax.set_title(MODELS[m])
        ax.set_xlabel("Fitting rows (log scale)")
        grid(ax)
    axes[0].set_ylabel("Test Macro-F1")
    axes[0].legend(loc="lower right")
    return fig


def figure_S16():
    """Scale of the tuning. Source: R4."""
    t = table("R4_tuning_scale.csv").set_index(["version", "tuning"])["mean"]
    steps = {
        "H0 defaults": "Default values\n(H0)",
        "H1 (subsample)": "H1, subsample of\n20,000 rows",
        "H2 (subsample)": "H2, subsample of\n20,000 rows",
        "H2 full train": "H2, full training set\n(20 trials)",
    }
    fig, ax = panels(1, 1, 2.6)
    x = np.arange(len(steps))
    for v in VERSIONS:
        y = t.loc[v].loc[list(steps)]
        ax.plot(x, y, color=COLOR[v], marker=MARKER[v], ms=4.2)
        ax.text(x[-1] + 0.1, y.iloc[-1], v, va="center", fontweight="bold")
        for i, n in enumerate(y):
            ax.text(i, n + 0.014, f"{n:.3f}", ha="center", fontsize=6.2, color=INK2)
    ax.set_xticks(x, steps.values())
    ax.set_xlim(-0.4, 3.4)
    ax.set_ylim(0.56, 0.95)
    ax.set_ylabel("Test Macro-F1 of LightGBM")
    no_ticks(ax, "x")
    grid(ax)
    return fig


def figure_S17():
    """Cost and performance of the 180 configurations. Source: runs.csv."""
    t = runs().groupby(["version", "model", "F", "H"])[["fit_s", "macro_f1"]].mean().reset_index()
    fig, axes = panels(1, 3, 2.45, sharey=True)
    for ax, v in zip(axes, VERSIONS):
        g = t[t.version == v]
        s = g.sort_values("fit_s")
        f = s[s.macro_f1 >= s.macro_f1.cummax()]
        ax.step(f.fit_s, f.macro_f1, where="post", color=INK, lw=0.8, zorder=2)
        for m in MODELS:
            r = g[g.model == m]
            ax.scatter(
                r.fit_s,
                r.macro_f1,
                s=11,
                marker=MODEL_MARKER[m],
                color=MODEL_COLOR[m],
                edgecolor="white",
                lw=0.3,
                zorder=3,
            )
        ax.set_xscale("log")
        ax.set_xlim(0.8, 1500)
        plain_ticks(ax.xaxis, [1, 10, 100, 1000])
        ax.set_title(v)
        grid(ax)
    axes[0].set_ylabel("Test Macro-F1")
    axes[1].set_xlabel("Fitting time (s, log scale)")
    fig.legend(
        handles=[dot(n, MODEL_COLOR[m], MODEL_MARKER[m]) for m, n in MODELS.items()]
        + [stroke("Pareto front", color=INK)],
        loc="outside upper center",
        ncols=5,
        handletextpad=0.4,
        columnspacing=1.6,
    )
    return fig


def figure_S18():
    """Validation against test. Source: runs.csv."""
    t = runs()
    lim = (t[["val_macro_f1", "macro_f1"]].min().min() - 0.02, t[["val_macro_f1", "macro_f1"]].max().max() + 0.02)
    fig, ax = panels(1, 1, 3.9, width=4.0)
    ax.plot(lim, lim, ls=LONG_DASH, lw=0.8, color=RULE, zorder=1)
    for v in VERSIONS:
        g = t[t.version == v]
        ax.scatter(g.val_macro_f1, g.macro_f1, s=8, marker=MARKER[v], color=COLOR[v], alpha=0.5, lw=0, label=v)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Validation Macro-F1")
    ax.set_ylabel("Test Macro-F1")
    legend = ax.legend(loc="upper left", markerscale=1.6, handletextpad=0.2)
    for h in legend.legend_handles:
        h.set_alpha(1)
    return fig


def figure_S19():
    """Variability across seeds, default settings. Source: runs.csv."""
    t = runs()
    t = t[t.H == "H0_default"].set_index(["version", "model", "F"]).macro_f1.sort_index()
    fig, axes = panels(3, 1, 4.3, sharex=True)
    pos = {(m, f): 5.7 * i + j for i, m in enumerate(MODELS) for j, f in enumerate(FEATURES)}
    for ax, v in zip(axes, VERSIONS):
        for (m, f), x in pos.items():
            y = t.loc[(v, m, f)]
            ax.boxplot(
                y,
                positions=[x],
                widths=0.62,
                showfliers=False,
                manage_ticks=False,
                boxprops={"color": RULE, "lw": 0.7},
                whiskerprops={"color": RULE, "lw": 0.7},
                capprops={"color": RULE, "lw": 0.7},
                medianprops={"color": INK, "lw": 1.1},
            )
            ax.scatter(np.full(len(y), x), y, s=6, color=COLOR[v], alpha=0.85, lw=0, zorder=3)
        ax.set_ylabel("Test Macro-F1")
        ax.set_title(v, loc="left", fontweight="bold")
        grid(ax)
        no_ticks(ax, "x")
    axes[-1].set_xticks(list(pos.values()), [f[:2] for _, f in pos])
    for i, n in enumerate(MODELS.values()):
        axes[-1].text(5.7 * i + 2, -0.2, n, transform=axes[-1].get_xaxis_transform(), ha="center", va="top", fontsize=7)
    axes[-1].set_xlabel(", ".join(f"{f[:2]} {n}" for f, n in FEATURES.items()), fontsize=6.5, labelpad=15)
    return fig


# ----------------------------------------------------------------------------- run
FIGURES = {n[7:]: f for n, f in list(globals().items()) if n.startswith("figure_") and callable(f)}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog="No model is trained: the figures are drawn from tables/, runs.csv and figure_data/.",
    )
    ap.add_argument("--only", default="", help="figures to draw, for example 9,S7 (default: all)")
    ap.add_argument("--out", type=Path, default=HERE / "figures", help="output folder (default: figures/)")
    ap.add_argument("--dpi", type=int, default=600, help="resolution of the PNG files (default: 600)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    wanted = [w.strip() for w in args.only.split(",") if w.strip()] or list(FIGURES)
    unknown = [w for w in wanted if w not in FIGURES]
    if unknown:
        ap.error(f"unknown figure(s): {', '.join(unknown)}. Available: {', '.join(FIGURES)}")
    print(
        f"No training: {len(wanted)} figure(s) drawn from tables/, runs.csv and figure_data/ ({FONT}, {args.dpi} dpi)"
    )
    for n in wanted:
        fig = FIGURES[n]()
        w, h = fig.get_size_inches() * 2.54
        fig.savefig(args.out / f"figure_{n}.png", dpi=args.dpi, metadata={"Software": None})
        fig.savefig(args.out / f"figure_{n}.pdf", dpi=args.dpi, metadata={"CreationDate": None})
        plt.close(fig)
        print(f"   figure_{n}: {w:.1f} × {h:.1f} cm   {FIGURES[n].__doc__.splitlines()[0]}")
