#!/usr/bin/env python
"""Results III figures for the final presentation: where the final model is right and wrong.

    ./.venv/bin/python scripts/plots/plot_final_presentation.py --tag xlmr_prev_gap_36k_rsv2 \
        --out docs/figures/chris/finalPresentation

Every scored position is sliced by its **gap bucket** (``punct_breakdown.gap_buckets``):
what lies between the decision word and the next language-bearing piece (mid-clause,
comma, sentence end, other gap, speaker turn). Two scores per cell:

* **switch F1** at the run's SwitchLingua-val tau, over all scored positions;
* **Short (1-6) vs Large (7+) duration macro-F1** at the true switch points whose class
  is known, with the val-tuned P(large) cut (``duration_binary_<TAG>.json``; the LinCE
  run's own ``duration_cut``).

The saved duration arrays carry no position. Duration points are the true switches with
a known class, emitted in the same order as the switch arrays, and the duration point's
``dlogit`` is the switch logit at that position, so each row's duration points are
matched in order to its ``y == 1`` positions. The script asserts that every point is
matched and that the pooled numbers reproduce the run JSONs.

Figures (``--out``):

    bucket_heatmap.png          15 pairs x buckets, switch F1 | duration F1 (SwitchLingua test)
    bucket_dots.png             pooled F1 per bucket (bar) with every pair as a dot, and the total
    bucket_dots_duration_split.png  the same, duration split into Short F1 and Large F1
    lince_heatmap.png           SwitchLingua vs LinCE tweets, Spanish and Hindi, same layout
    lince_dots.png              SwitchLingua vs LinCE bars per bucket, Spanish and Hindi
    lince_dots_split.png        LinCE in the bucket_dots_duration_split style: pooled bar, a dot per
                                language, a tick for SwitchLingua on the same two pairs
    sample_tweets.png           public LinCE Spanish tweets with the model's decisions
    sample_vs_switchlingua.png  a SwitchLingua row above a tweet (gated text: gitignored)

All plotted numbers go to ``buckets_<TAG>.json`` in the same folder.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from scripts.analysis.error_breakdown import load_lince, load_switchlingua  # noqa: E402
from scripts.analysis.punct_breakdown import BUCKETS  # noqa: E402
from src.anticipation import collapse_duration  # noqa: E402
from src.evaluation import PAIR_KEYS  # noqa: E402
from src.metrics import prf  # noqa: E402

MIN_SWITCHES = 30          # cells with fewer true switches are greyed out


def class_f1(t: np.ndarray, p: np.ndarray) -> list:
    """F1 of Short (0) and of Large (1); NaN for a class absent from truth and prediction."""
    f = []
    for c in (0, 1):
        tp = int(((t == c) & (p == c)).sum())
        fp = int(((t != c) & (p == c)).sum())
        fn = int(((t == c) & (p != c)).sum())
        f.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan"))
    return f


def macro_f1_2(t: np.ndarray, p: np.ndarray) -> float:
    """Macro-F1 over Short (0) / Large (1); a class absent from truth and prediction is skipped."""
    f = [x for x in class_f1(t, p) if x == x]
    return float(np.mean(f)) if f else float("nan")


def align_duration(rows, y, logit, drow, dlogit) -> np.ndarray:
    """Index into the switch arrays of each duration point (see the module docstring)."""
    order = np.argsort(rows, kind="stable")
    idx = np.full(len(drow), -1, np.int64)
    # switch-array indices of the true switches, grouped by row, in emission order
    sw = order[y[order].astype(bool)]
    sw_rows = rows[sw]
    starts = np.searchsorted(sw_rows, np.unique(sw_rows))
    bounds = {int(r): (int(s), int(e)) for r, s, e in
              zip(np.unique(sw_rows), starts, np.append(starts[1:], len(sw)))}
    dorder = np.argsort(drow, kind="stable")
    k = 0
    while k < len(dorder):
        r = int(drow[dorder[k]])
        j = k
        while j < len(dorder) and drow[dorder[j]] == r:
            j += 1
        s, e = bounds.get(r, (0, 0))
        cand = sw[s:e]
        c = 0
        for q in dorder[k:j]:
            while c < len(cand) and logit[cand[c]] != dlogit[q]:
                c += 1
            if c == len(cand):
                raise SystemExit(f"row {r}: duration point not matched to a switch position")
            idx[q] = cand[c]
            c += 1
        k = j
    return idx


def load(tag: str, lince: bool) -> dict:
    """Per-position and per-duration-point arrays with pair and bucket."""
    run = json.load(open(f"data/results/anticipation_{tag}.json"))
    ra = run["args"]
    from src.xlmr_model import BACKBONES
    from src.subword import blank_piece_ids
    backbone = ra.get("backbone") or BACKBONES[ra["model"]]
    scheme = "wordpiece" if "bert-base" in backbone and "roberta" not in backbone else "sentencepiece"
    blank_ids = blank_piece_ids(backbone)
    path = "data/subword.parquet" if "xlm" in backbone else "data/subword_mbert.parquet"
    if lince:
        z, lookup, _ = load_lince(tag, backbone, scheme, blank_ids)
        cut = json.load(open(f"data/results/lince_{tag}.json"))["duration_cut"]
    else:
        z, lookup, _ = load_switchlingua(tag, path, "data/tagged.parquet", scheme, blank_ids)
        cut = json.load(open(f"data/results/duration_binary_{tag}.json"))["two_class"]["cut"]
    tau = float(run["tau"])
    rows, pos, y = z["row"], z["pos"], z["y"].astype(bool)
    logit = z["logit"]
    pred = 1 / (1 + np.exp(-logit)) >= tau
    bucket = np.array([lookup[r][0][p] for r, p in zip(rows.tolist(), pos.tolist())], np.int8)
    pair = np.array(PAIR_KEYS)[z["pair"]]
    di = align_duration(rows, y, logit, z["drow"], z["dlogit"])
    assert (di >= 0).all() and y[di].all()
    dtrue = collapse_duration(z["dtrue"].astype(np.int64))
    dpred = (z["dprob"][:, 2] >= cut).astype(np.int64)
    return dict(tau=tau, cut=cut, y=y, pred=pred, bucket=bucket, pair=pair, rows=rows, pos=pos,
                logit=logit, dtrue=dtrue, dpred=dpred, dbucket=bucket[di], dpair=pair[di], di=di)


def cell(d: dict, pair, b: int | None) -> dict:
    """Scores over one pair (str), a set of pairs (list) or every pair (None), in bucket ``b``."""
    if pair is None:
        m, dm = np.ones(len(d["y"]), bool), np.ones(len(d["dtrue"]), bool)
    elif isinstance(pair, (list, tuple)):
        m, dm = np.isin(d["pair"], pair), np.isin(d["dpair"], pair)
    else:
        m, dm = d["pair"] == pair, d["dpair"] == pair
    if b is not None:
        m &= d["bucket"] == b
        dm &= d["dbucket"] == b
    s = prf(d["y"][m], d["pred"][m])
    return dict(switch_f1=s["f1"], switches=int(d["y"][m].sum()), n=int(m.sum()),
                base_rate=float(d["y"][m].mean()) if m.any() else float("nan"),
                dur_f1=macro_f1_2(d["dtrue"][dm], d["dpred"][dm]), dur_n=int(dm.sum()),
                dur_f1_short=class_f1(d["dtrue"][dm], d["dpred"][dm])[0],
                dur_f1_large=class_f1(d["dtrue"][dm], d["dpred"][dm])[1],
                dur_large_share=float(d["dtrue"][dm].mean()) if dm.any() else float("nan"),
                dur_accuracy=float((d["dtrue"][dm] == d["dpred"][dm]).mean()) if dm.any() else float("nan"))


def table(d: dict, pairs) -> dict:
    out = {}
    for p in list(pairs) + [None]:
        key = p or "ALL"
        out[key] = {"All": cell(d, p, None)}
        for j, b in enumerate(BUCKETS):
            out[key][b] = cell(d, p, j)
        tot = out[key]["All"]["switches"]
        for b in BUCKETS:
            out[key][b]["switch_share"] = out[key][b]["switches"] / tot if tot else 0.0
    return out


# =========================================================================== figures
# Chart chrome as plot_pair_f1.py; blue = SwitchLingua / XLM-R, orange = LinCE tweets.
SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE = "#e1e0d9", "#c3c2b7"
BLUE, BLUE_DARK, BLUE_PALE = "#2a78d6", "#184f95", "#b7d3f6"
ORANGE, ORANGE_PALE = "#eb6834", "#f6c2a8"
NA_FILL = "#ecebe6"
COLS = [("adjacent", "Mid-clause"), ("comma", "Comma"), ("sentence_end", "Sentence\nend"),
        ("other_gap", "Other\ngap"), ("turn", "Speaker\nturn"), ("All", "All\npositions")]
METRICS = [("switch_f1", "switches", "Switch F1"),
           ("dur_f1", "dur_n", "Duration F1 (Short 1–6 vs Large 7+)")]
PAIR_NAMES = {"Philippines": "Tagalog"}
SAMPLES_LINCE = [
    (10001111, "a · A one-word English insertion mid-clause is missed; the comma raises a false alarm"),
    (11004101, "b · Every sentence end looks like a switch point: two confident false alarms"),
    (11016262, "c · An all-English tweet: the model expects the English run to end"),
]
SAMPLE_SWITCHLINGUA = (222579, "SwitchLingua (Spanish→English test row): English arrives as tags after punctuation")
SAMPLE_VS_TWEET = (10001111, "LinCE tweet: English is a single word inside a Spanish clause")


def short_pair(p: str) -> str:
    l1, l2 = p.split("->")
    l1 = PAIR_NAMES.get(l1, l1)
    return l1 if l2 == "English" else f"{l1} → {l2}"


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 13,
                         "axes.edgecolor": BASELINE, "axes.labelcolor": INK_2,
                         "xtick.color": INK_2, "ytick.color": INK_2,
                         "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                         "savefig.facecolor": SURFACE})
    return plt


def _cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("f1", ["#f2f6fc", BLUE_PALE, "#5598e7", BLUE_DARK])


def _heat_panel(ax, grid, rows_meta, title, vmin=0.2, vmax=1.0):
    """``grid[i][j]`` = (value, n, note) or None (spacer row); draws one annotated heatmap."""
    import numpy as np
    cmap = _cmap()
    nr, nc = len(grid), len(COLS)
    for i, row in enumerate(grid):
        if row is None:
            continue
        for j, (v, n, note) in enumerate(row):
            ok = n >= MIN_SWITCHES and v == v
            colour = cmap((v - vmin) / (vmax - vmin)) if ok else NA_FILL
            ax.add_patch(__import__("matplotlib").patches.Rectangle(
                (j + (0.15 if j == nc - 1 else 0), i), 0.96, 0.92, color=colour, lw=0))
            if ok:
                dark = (v - vmin) / (vmax - vmin) > 0.55
                txt = f"{v:.2f}"
                ax.text(j + 0.48 + (0.15 if j == nc - 1 else 0), i + 0.46 - (0.12 if note else 0), txt,
                        ha="center", va="center", fontsize=13, color="white" if dark else INK,
                        fontweight="bold" if rows_meta[i].get("bold") or j == nc - 1 else "normal")
                if note:
                    ax.text(j + 0.48 + (0.15 if j == nc - 1 else 0), i + 0.74, note, ha="center",
                            va="center", fontsize=9.5, color="white" if dark else INK_2)
            else:
                ax.text(j + 0.48 + (0.15 if j == nc - 1 else 0), i + 0.46,
                        "no turns" if n == 0 and COLS[j][0] == "turn" else f"n<{MIN_SWITCHES}",
                        ha="center", va="center", fontsize=10, color=MUTED, style="italic")
    ax.set_xlim(-0.05, nc + 0.2)
    ax.set_ylim(nr, -0.1)
    ax.set_xticks([j + 0.48 + (0.15 if j == nc - 1 else 0) for j in range(nc)])
    ax.set_xticklabels([c[1] for c in COLS], fontsize=12, color=INK)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.set_yticks([i + 0.46 for i, r in enumerate(grid) if r is not None])
    labels = ax.set_yticklabels([rows_meta[i]["label"] for i, r in enumerate(grid) if r is not None],
                                fontsize=12.5, color=INK)
    for lab, meta in zip(labels, [m for m, r in zip(rows_meta, grid) if r is not None]):
        if meta.get("bold"):
            lab.set_fontweight("bold")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc="left", fontsize=15, color=INK, fontweight="bold", pad=44)


def fig_bucket_heatmap(res, out):
    plt = _style()
    sl = res["switchlingua"]
    pairs = sorted((p for p in sl if p != "ALL"), key=lambda p: -sl[p]["All"]["switch_f1"])
    keys = pairs + [None, "ALL"]
    meta = [{"label": short_pair(p)} if p not in (None, "ALL") else
            ({"label": "All pairs (pooled)", "bold": True} if p == "ALL" else {"label": ""}) for p in keys]
    fig = plt.figure(figsize=(19, 10))
    gs = fig.add_gridspec(1, 3, width_ratios=[6.2, 6.2, 1.6], wspace=0.08)
    for k, (key, nkey, title) in enumerate(METRICS):
        ax = fig.add_subplot(gs[0, k])
        grid = [None if p is None else [(sl[p][c][key], sl[p][c][nkey], None) for c, _ in COLS] for p in keys]
        _heat_panel(ax, grid, meta, title)
        if k:
            ax.set_yticklabels([])
    # mid-clause share of switches, the main reason the pairs rank as they do
    ax = fig.add_subplot(gs[0, 2])
    for i, p in enumerate(keys):
        if p is None:
            continue
        s = sl[p]["adjacent"]["switch_share"]
        ax.barh(i + 0.46, s, height=0.62, color=INK_2 if p == "ALL" else BASELINE)
        ax.text(s + 0.03, i + 0.46, f"{s:.0%}", va="center", fontsize=11.5, color=INK)
    ax.set_ylim(len(keys), -0.1)
    ax.set_xlim(0, 1.05)
    ax.set_yticks([])
    ax.set_xticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Mid-clause share\nof switches", loc="left", fontsize=12.5, color=INK, pad=30)
    fig.text(0.125, 0.035,
             "Final XLM-R, SwitchLingua test split, seed 0. Rows sorted by overall switch F1. Duration is scored at true "
             "switch points (val-tuned Short/Large cut). Within one bucket one duration class dominates, so a bucket's "
             f"macro-F1 can sit below the pooled score. Grey: fewer than {MIN_SWITCHES} switches.",
             fontsize=11, color=MUTED, wrap=True)
    fig.savefig(os.path.join(out, "bucket_heatmap.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def _dots_panel(ax, table_, key, nkey, title, show_labels=True):
    import numpy as np
    pairs = sorted(p for p in table_ if p != "ALL")
    offsets = {p: (-0.18, 0.0, 0.18)[i % 3] for i, p in enumerate(pairs)}   # fixed per pair
    ys = list(range(len(COLS)))
    ys[-1] += 0.5
    for y, (c, lab) in zip(ys, COLS):
        pooled = table_["ALL"][c][key]
        is_all = c == "All"
        ax.barh(y, pooled, height=0.66, color=BLUE if is_all else BLUE_PALE, zorder=1)
        ax.text(0.015, y, f"{pooled:.2f}", ha="left", va="center", fontsize=13.5, fontweight="bold",
                color="white" if is_all else INK, zorder=4)
        vals = [(table_[p][c][key], p) for p in pairs if table_[p][c][nkey] >= MIN_SWITCHES]
        ax.scatter([v for v, _ in vals], [y + offsets[p] for _, p in vals], s=48,
                   color=INK if is_all else BLUE_DARK, edgecolor=SURFACE, linewidth=0.9, zorder=3)
        if show_labels and vals:
            lo, hi = min(vals), max(vals)
            ax.text(lo[0] - 0.014, y + offsets[lo[1]], short_pair(lo[1]), ha="right", va="center",
                    fontsize=10.5, color=INK_2, zorder=4)
            ax.text(hi[0] + 0.014, y + offsets[hi[1]], short_pair(hi[1]), ha="left", va="center",
                    fontsize=10.5, color=INK_2, zorder=4)
    total = table_["ALL"]["All"][key]
    mean = float(np.mean([table_[p]["All"][key] for p in pairs]))
    ax.axvline(total, color=INK, ls="--", lw=1.2, zorder=2)
    ax.axvline(mean, color=MUTED, ls=":", lw=1.5, zorder=2)
    ax.set_yticks(ys)
    labs = ax.set_yticklabels([lab.replace("\n", " ") for _, lab in COLS], fontsize=13, color=INK)
    labs[-1].set_fontweight("bold")
    ax.set_ylim(ys[-1] + 0.6, -0.6)
    ax.set_xlim(0, 1.08)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    ax.tick_params(length=0)
    for s_ in ("top", "right", "left"):
        ax.spines[s_].set_visible(False)
    ax.set_title(title, loc="left", fontsize=15, color=INK, fontweight="bold", pad=30)
    ax.text(0, -0.85, f"dashed: pooled total {total:.2f}   ·   dotted: mean over the 15 pairs {mean:.2f}",
            fontsize=11.5, color=INK_2, va="bottom")
    return total, mean


def fig_bucket_dots(res, out):
    plt = _style()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(1, 2, figsize=(18, 7.2))
    for k, (ax, (key, nkey, title)) in enumerate(zip(axes, METRICS)):
        _dots_panel(ax, res["switchlingua"], key, nkey, title)
        if k:
            ax.set_yticklabels([])
    fig.legend(handles=[Patch(color=BLUE_PALE, label="pooled F1 in that bucket (all pairs)"),
                        Line2D([], [], marker="o", ls="", color=BLUE_DARK, markersize=8, label="one language pair"),
                        Line2D([], [], color=INK, ls="--", label="pooled total, all positions"),
                        Line2D([], [], color=MUTED, ls=":", label="mean over the 15 pairs")],
               loc="lower center", ncol=4, frameon=False, fontsize=12, bbox_to_anchor=(0.5, -0.04))
    fig.text(0.125, -0.085, duration_note(res["switchlingua"]), fontsize=11.5, color=INK_2)
    fig.text(0.125, -0.125, "Final XLM-R, SwitchLingua test split, seed 0. Pairs with fewer than "
             f"{MIN_SWITCHES} switches in a bucket are left out of that row. The pooled total sits below the mean "
             "over pairs because Cantonese, one of the hardest pairs, holds 55% of the switches.",
             fontsize=11, color=MUTED)
    fig.subplots_adjust(wspace=0.05)
    fig.savefig(os.path.join(out, "bucket_dots.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def duration_note(t) -> str:
    """One line on the duration panel: why each position sits below the pooled score."""
    se, tot = t["ALL"]["sentence_end"], t["ALL"]["All"]
    accs = [t["ALL"][c]["dur_accuracy"] for c, _ in COLS if c != "All"]
    return (f"Duration panel: macro-F1 is the mean of Short F1 and Large F1. Each position is dominated by one length "
            f"({se['dur_large_share']:.0%} Large after a sentence end), so its rare class pulls it below the pooled "
            f"{tot['dur_f1']:.2f}; accuracy is {min(accs):.2f}–{max(accs):.2f} at every position.")


SHORT_BAR, SHORT_DOT = "#ddd6c6", "#6b6457"


def _dur_split_panel(ax, table_, title):
    """Duration per position as two bars, Short F1 and Large F1, with every pair as a dot."""
    pairs = sorted(p for p in table_ if p != "ALL")
    ys = list(range(len(COLS)))
    ys[-1] += 0.5
    for y, (c, lab) in zip(ys, COLS):
        for off, key, bar, dot in ((-0.2, "dur_f1_short", SHORT_BAR, SHORT_DOT),
                                   (0.2, "dur_f1_large", BLUE_PALE, BLUE_DARK)):
            pooled = table_["ALL"][c][key]
            ax.barh(y + off, pooled, height=0.38, color=bar, zorder=1)
            ax.text(0.012, y + off, f"{pooled:.2f}", ha="left", va="center", fontsize=12,
                    fontweight="bold", color=INK, zorder=4,
                    bbox=dict(boxstyle="square,pad=0.15", fc=bar, ec="none"))
            vals = [(table_[p][c][key], p) for p in pairs
                    if table_[p][c]["dur_n"] >= MIN_SWITCHES and table_[p][c][key] == table_[p][c][key]]
            ax.scatter([v for v, _ in vals], [y + off] * len(vals), s=34, color=dot,
                       edgecolor=SURFACE, linewidth=0.8, zorder=3)
        share = table_["ALL"][c]["dur_large_share"]
        ax.text(1.215, y, f"{share:.0%}", ha="right", va="center", fontsize=12, color=INK_2)
    tot = table_["ALL"]["All"]
    ax.axvline(tot["dur_f1"], color=INK, ls="--", lw=1.2, zorder=2)
    ax.text(1.215, -0.75, "runs that\nare Large", ha="right", va="bottom", fontsize=10.5, color=MUTED)
    ax.set_yticks(ys)
    ax.set_yticklabels([])
    ax.set_ylim(ys[-1] + 0.6, -0.6)
    ax.set_xlim(0, 1.22)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    ax.tick_params(length=0)
    for s_ in ("top", "right", "left"):
        ax.spines[s_].set_visible(False)
    ax.set_title(title, loc="left", fontsize=15, color=INK, fontweight="bold", pad=30)
    ax.text(0, -0.85, f"dashed: pooled macro-F1 {tot['dur_f1']:.2f} (Short {tot['dur_f1_short']:.2f}, "
            f"Large {tot['dur_f1_large']:.2f})", fontsize=11.5, color=INK_2, va="bottom")


def fig_bucket_dots_split(res, out):
    """Second version of bucket_dots: the duration panel split into Short F1 and Large F1."""
    plt = _style()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(1, 2, figsize=(18, 7.6))
    key, nkey, title = METRICS[0]
    _dots_panel(axes[0], res["switchlingua"], key, nkey, title)
    _dur_split_panel(axes[1], res["switchlingua"], "Duration F1 by class (Short 1–6 · Large 7+)")
    fig.legend(handles=[Patch(color=BLUE_PALE, label="pooled F1 (switch; Large runs)"),
                        Patch(color=SHORT_BAR, label="pooled F1 (Short runs)"),
                        Line2D([], [], marker="o", ls="", color=INK_2, markersize=8, label="one language pair"),
                        Line2D([], [], color=INK, ls="--", label="pooled total, all positions"),
                        Line2D([], [], color=MUTED, ls=":", label="mean over the 15 pairs (switch)")],
               loc="lower center", ncol=5, frameon=False, fontsize=11.5, bbox_to_anchor=(0.5, -0.06))
    fig.text(0.125, -0.1, duration_note(res["switchlingua"]), fontsize=11.5, color=INK_2)
    fig.text(0.125, -0.14, "Final XLM-R, SwitchLingua test split, seed 0. Duration is scored at true switch points "
             "with the val-tuned Short/Large cut. Pairs with fewer than "
             f"{MIN_SWITCHES} scored points in a bucket are left out of that row.", fontsize=11, color=MUTED)
    fig.subplots_adjust(wspace=0.05)
    fig.savefig(os.path.join(out, "bucket_dots_duration_split.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


LINCE_PAIRS = ["Spanish->English", "Hindi->English"]


def fig_lince_heatmap(res, out):
    plt = _style()
    keys = []
    for p in LINCE_PAIRS:
        name = short_pair(p)
        keys += [("switchlingua", p, f"{name} · SwitchLingua"), ("lince", p, f"{name} · LinCE tweets"), None]
    keys += [("lince", "ALL", "Both · tweets (pooled)")]
    meta = [{"label": ""} if k is None else {"label": k[2], "bold": k[1] == "ALL"} for k in keys]
    fig, axes = plt.subplots(1, 2, figsize=(19, 5.6))
    for k, (ax, (key, nkey, title)) in enumerate(zip(axes, METRICS)):
        grid = []
        for kk in keys:
            if kk is None:
                grid.append(None)
                continue
            t = res[kk[0]][kk[1]]
            grid.append([(t[c][key], t[c][nkey],
                          (f"{t[c]['switch_share']:.0%} of switches" if c != "All" and k == 0 else None))
                         for c, _ in COLS])
        _heat_panel(ax, grid, meta, title, vmin=0.1)
        if k:
            ax.set_yticklabels([])
    fig.text(0.125, -0.02, "Final XLM-R, seed 0, own pieces. SwitchLingua: test split. LinCE: spaeng and hineng tweets "
             "with human tags (validation + train, never trained on), at the SwitchLingua-val threshold. "
             "Tweets have no speaker turns.", fontsize=11, color=MUTED)
    fig.subplots_adjust(wspace=0.06)
    fig.savefig(os.path.join(out, "lince_heatmap.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_lince_dots(res, out):
    plt = _style()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(2, 2, figsize=(18, 11))
    ys = list(range(len(COLS)))
    ys[-1] += 0.5
    for r_, (key, nkey, mtitle) in enumerate(METRICS):
        for c_, p in enumerate(LINCE_PAIRS):
            ax = axes[r_, c_]
            a, b = res["switchlingua"][p], res["lince"][p]
            for y, (c, lab) in zip(ys, COLS):
                for off, t, colour in ((-0.19, a, BLUE), (0.19, b, ORANGE)):
                    v, n = t[c][key], t[c][nkey]
                    if n >= MIN_SWITCHES and v == v:
                        ax.barh(y + off, v, height=0.36, color=colour, zorder=2)
                        lx = v
                        if key == "switch_f1" and t is b and b[c]["switches"]:
                            lx = max(v, 2 * b[c]["base_rate"] / (1 + b[c]["base_rate"]))
                        ax.text(lx + 0.014, y + off, f"{v:.2f}", va="center", fontsize=11, color=INK)
                    else:
                        ax.text(0.012, y + off, "no turns in tweets" if n == 0 else f"n<{MIN_SWITCHES}",
                                va="center", fontsize=10.5, color=MUTED, style="italic")
                if key == "switch_f1" and b[c]["switches"]:
                    br = b[c]["base_rate"]
                    ax.plot([2 * br / (1 + br)] * 2, [y + 0.02, y + 0.36], color=INK, lw=2, zorder=3)
                if key == "switch_f1" and c != "All":
                    ax.text(1.33, y, f"{a[c]['switch_share']:.0%} → {b[c]['switch_share']:.0%}",
                            ha="right", va="center", fontsize=11.5, color=INK_2)
            if key == "switch_f1":
                ax.text(1.33, -0.85, "share of switches", ha="right", fontsize=10.5, color=MUTED)
            ax.set_yticks(ys)
            labs = ax.set_yticklabels([lab.replace("\n", " ") for _, lab in COLS], fontsize=13, color=INK)
            labs[-1].set_fontweight("bold")
            if c_:
                ax.set_yticklabels([])
            ax.set_ylim(ys[-1] + 0.6, -1.1)
            ax.set_xlim(0, 1.34)
            ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
            ax.tick_params(length=0)
            for s in ("top", "right", "left"):
                ax.spines[s].set_visible(False)
            ax.set_title(f"{short_pair(p)}–English · {mtitle}", loc="left", fontsize=14.5, color=INK,
                         fontweight="bold", pad=10)
    fig.legend(handles=[Patch(color=BLUE, label="SwitchLingua test"),
                        Patch(color=ORANGE, label="LinCE tweets (human tags)"),
                        Line2D([], [], color=INK, lw=2, label="always-switch F1 on tweets")],
               loc="lower center", ncol=3, frameon=False, fontsize=12.5, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.125, -0.025, "Final XLM-R, seed 0, SwitchLingua-val threshold. Share of switches: how much of each "
             "domain's switching sits in that bucket (SwitchLingua → tweets). Duration: Short 1–6 vs Large 7+ "
             "macro-F1 at true switches.", fontsize=11, color=MUTED)
    fig.subplots_adjust(hspace=0.32, wspace=0.06, bottom=0.08)
    fig.savefig(os.path.join(out, "lince_dots.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


PAIR_MARKERS = {"Spanish->English": ("o", "Spanish"), "Hindi->English": ("D", "Hindi")}


def _lince_rows(ax, lince, ref, specs, label_turn=True):
    """One row per bucket: for each (key, off, bar, dot) a pooled LinCE bar, a dot per language
    and a black tick for SwitchLingua on the same pairs."""
    ys = list(range(len(COLS)))
    ys[-1] += 0.5
    for y, (c, lab) in zip(ys, COLS):
        if lince["ALL"][c]["switches"] == 0:
            ax.text(0.012, y, "no speaker turns in tweets", va="center", fontsize=12, color=MUTED, style="italic")
            for key, off, _, _, h in specs:
                v = ref[c][key]
                ax.plot([v, v], [y + off - h / 2, y + off + h / 2], color=INK, lw=2.4, zorder=4)
            continue
        for key, off, bar, dot, h in specs:
            if c == "All" and len(specs) == 1:
                bar = BLUE                                 # the All row in the darker blue, as in bucket_dots
            pooled = lince["ALL"][c][key]
            ax.barh(y + off, pooled, height=h, color=bar, zorder=1)
            ax.text(0.012, y + off, f"{pooled:.2f}", ha="left", va="center", fontsize=12.5 if h > 0.5 else 12,
                    fontweight="bold", color="white" if bar == BLUE else INK, zorder=5,
                    bbox=dict(boxstyle="square,pad=0.15", fc=bar, ec="none"))
            for p, (mk, _) in PAIR_MARKERS.items():
                v = lince[p][c][key]
                n = lince[p][c]["dur_n" if key.startswith("dur") else "switches"]
                if n >= MIN_SWITCHES and v == v:
                    ax.scatter([v], [y + off], marker=mk, s=60 if mk == "o" else 46, color=dot,
                               edgecolor=SURFACE, linewidth=0.9, zorder=3)
            v = ref[c][key]
            ax.plot([v, v], [y + off - h / 2, y + off + h / 2], color=INK, lw=2.4, zorder=4)
    return ys


def _finish_axis(ax, ys, title, subtitle, xmax=1.08):
    ax.set_yticks(ys)
    labs = ax.set_yticklabels([lab.replace("\n", " ") for _, lab in COLS], fontsize=13, color=INK)
    labs[-1].set_fontweight("bold")
    ax.set_ylim(ys[-1] + 0.6, -0.6)
    ax.set_xlim(0, xmax)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    ax.tick_params(length=0)
    for s_ in ("top", "right", "left"):
        ax.spines[s_].set_visible(False)
    ax.set_title(title, loc="left", fontsize=15, color=INK, fontweight="bold", pad=30)
    ax.text(0, -0.85, subtitle, fontsize=11.5, color=INK_2, va="bottom")


def fig_lince_dots_split(res, out):
    """LinCE tweets in the style of bucket_dots_duration_split.png."""
    plt = _style()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    lince, ref = res["lince"], res["switchlingua_lince_pairs"]
    fig, axes = plt.subplots(1, 2, figsize=(18, 7.6))

    ax = axes[0]
    ys = _lince_rows(ax, lince, ref, [("switch_f1", 0.0, BLUE_PALE, BLUE_DARK, 0.66)])
    tot = lince["ALL"]["All"]["switch_f1"]
    mean = float(np.mean([lince[p]["All"]["switch_f1"] for p in PAIR_MARKERS]))
    ax.axvline(tot, color=INK, ls="--", lw=1.2, zorder=2)
    ax.axvline(mean, color=MUTED, ls=":", lw=1.5, zorder=2)
    _finish_axis(ax, ys, "Switch F1 on LinCE tweets",
                 f"dashed: pooled total {tot:.2f}   ·   dotted: mean of the two pairs {mean:.2f}   ·   "
                 f"tick: SwitchLingua {ref['All']['switch_f1']:.2f}")

    ax = axes[1]
    ys = _lince_rows(ax, lince, ref, [("dur_f1_short", -0.2, SHORT_BAR, SHORT_DOT, 0.38),
                                      ("dur_f1_large", 0.2, BLUE_PALE, BLUE_DARK, 0.38)])
    for y, (c, _) in zip(ys, COLS):
        sh = lince["ALL"][c]["dur_large_share"]
        ax.text(1.215, y, "—" if sh != sh else f"{sh:.0%}", ha="right", va="center", fontsize=12, color=INK_2)
    ax.text(1.215, -0.75, "runs that\nare Large", ha="right", va="bottom", fontsize=10.5, color=MUTED)
    dt = lince["ALL"]["All"]
    ax.axvline(dt["dur_f1"], color=INK, ls="--", lw=1.2, zorder=2)
    _finish_axis(ax, ys, "Duration F1 by class (Short 1–6 · Large 7+)",
                 f"dashed: pooled macro-F1 {dt['dur_f1']:.2f} (Short {dt['dur_f1_short']:.2f}, "
                 f"Large {dt['dur_f1_large']:.2f})   ·   tick: SwitchLingua", xmax=1.22)
    ax.set_yticklabels([])

    fig.legend(handles=[Patch(color=BLUE_PALE, label="pooled F1, both tweet sets (switch; Large runs)"),
                        Patch(color=SHORT_BAR, label="pooled F1 (Short runs)"),
                        Line2D([], [], marker="o", ls="", color=INK_2, markersize=8, label="Spanish–English"),
                        Line2D([], [], marker="D", ls="", color=INK_2, markersize=7, label="Hindi–English"),
                        Line2D([], [], color=INK, lw=2.4, label="SwitchLingua test, same two pairs"),
                        Line2D([], [], color=INK, ls="--", label="pooled total, all positions")],
               loc="lower center", ncol=6, frameon=False, fontsize=11.5, bbox_to_anchor=(0.5, -0.06))
    fig.text(0.125, -0.1, "LinCE: spaeng and hineng tweets with human language tags (validation + train, never trained "
             "on), scored at the SwitchLingua-val threshold and Short/Large cut. Tweets have no speaker turns.",
             fontsize=11.5, color=INK_2)
    fig.text(0.125, -0.14, f"Final XLM-R, seed 0. A language is left out of a row with fewer than {MIN_SWITCHES} "
             "switches there. Dots and bars use the same colours as the SwitchLingua figure.",
             fontsize=11, color=MUTED)
    fig.subplots_adjust(wspace=0.05)
    fig.savefig(os.path.join(out, "lince_dots_split.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- sample texts
LANG_STYLE = {0: ("#f3e7cf", "#a77d22"), 1: ("#dbe8f8", BLUE)}       # L1 (Spanish), L2 (English)
FIRE, TRUE_SW, MISS = INK, "#c2410c", "#c2410c"


def _words(r: dict):
    """Display words: (text, lang, decision at the word's last piece or None)."""
    dec = {d["pos"]: d for d in r["decisions"]}
    words, cur = [], None
    for i, (p, lang) in enumerate(zip(r["pieces"], r["piece_lang"])):
        if cur is None or p.startswith(" "):
            cur = {"text": p.strip(), "langs": [], "last": i}
            words.append(cur)
        else:
            cur["text"] += p
        cur["langs"].append(lang)
        cur["last"] = i
    out = []
    for w in words:
        t = w["text"]
        if t.startswith("http"):
            continue
        if t.startswith("@") and len(t) > 1:
            t = "@user"
        lang = next((l for l in w["langs"] if l in (0, 1)), 2)
        out.append((t, lang, dec.get(w["last"])))
    return out


def _draw_example(ax, r: dict, title: str, width_px: float):
    """Word chips coloured by gold language, with a marker under each informative decision."""
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    x, y, line_h = 0.0, 0.0, 96.0
    last_right, last_y = -1e9, None
    ax.text(0, 18, title, fontsize=15, color=INK, fontweight="bold", va="bottom")
    y = 70.0
    for text, lang, d in _words(r):
        if lang in LANG_STYLE:
            fc, ec = LANG_STYLE[lang]
            box = dict(boxstyle="round,pad=0.32,rounding_size=0.25", fc=fc, ec=ec, lw=1.3)
            colour = INK
        else:
            box, colour = None, MUTED
        t = ax.text(x, y, text, fontsize=17, color=colour, va="center", ha="left", bbox=box)
        w = t.get_window_extent(rend).width + (16 if box else 4)
        if x + w > width_px and x > 0:
            t.remove()
            x, y = 0.0, y + line_h
            t = ax.text(x, y, text, fontsize=17, color=colour, va="center", ha="left", bbox=box)
        cx = x + w - 6
        if d is not None and (d["fired"] or d["y"]):
            my = y + 34
            if d["y"]:
                ax.scatter([cx], [my], s=210, facecolor="none", edgecolor=TRUE_SW, lw=2.2, zorder=4)
            if d["fired"]:
                ax.scatter([cx], [my], s=70, color=FIRE, zorder=5)
            label = {"TP": "caught", "FP": "false alarm", "FN": "missed"}[d["outcome"]]
            ly = my + 22
            lt = ax.text(cx, ly, f"{label} {d['p']:.2f}", ha="center", va="center", fontsize=11.5,
                         color=TRUE_SW if d["outcome"] != "TP" else BLUE_DARK, fontweight="bold")
            ext = lt.get_window_extent(rend)
            lw = ext.width
            if last_y == y and cx - lw / 2 < last_right + 8:
                lt.set_y(ly + 20)                      # stagger under a neighbouring label
            last_right, last_y = cx + lw / 2, y
        x += w + 10
    return y + line_h


def _legend_strip(fig):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(fc=LANG_STYLE[0][0], ec=LANG_STYLE[0][1], label="Spanish (L1)"),
                        Patch(fc=LANG_STYLE[1][0], ec=LANG_STYLE[1][1], label="English (L2)"),
                        Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor=TRUE_SW,
                               markersize=11, mew=2, label="a switch really comes next"),
                        Line2D([], [], marker="o", ls="", color=FIRE, markersize=7, label="model predicts a switch"),
                        ],
               loc="upper center", ncol=4, frameon=False, fontsize=12.5, bbox_to_anchor=(0.5, 1.0))


def _sample_figure(examples, out_file, note):
    plt = _style()
    from src.replay import Run, SavedPreds, replay_row
    width_in = 16.0
    rendered = []
    for ds, rid, title, tag_ in examples:
        run = Run.from_tag("XLM-R", tag_, dataset=ds)
        saved = SavedPreds(run.preds_path, run.pred_splits)
        rendered.append((replay_row(run, rid, saved=saved), title))

    def axes_at(fig, left, bottom, w, h):
        ax = fig.add_axes([left, bottom, w, h])
        bb = ax.get_window_extent()
        ax.set_xlim(0, bb.width)
        ax.set_ylim(bb.height, 0)
        ax.axis("off")
        return ax, bb.width

    # pass 1: measure each example's height in px (dpi 100) on a tall scratch canvas
    heights = []
    for r, title in rendered:
        f = plt.figure(figsize=(width_in, 8), dpi=100)
        ax, w = axes_at(f, 0.02, 0, 0.96, 1)
        heights.append(_draw_example(ax, r, title, w - 30) + 40)
        plt.close(f)
    head, foot = 70.0, 50.0
    total = head + sum(heights) + foot
    fig = plt.figure(figsize=(width_in, total / 100), dpi=100)
    _legend_strip(fig)
    top = total - head
    for (r, title), h in zip(rendered, heights):
        ax, w = axes_at(fig, 0.02, (top - h) / total, 0.96, h / total)
        _draw_example(ax, r, title, w - 30)
        top -= h
    fig.text(0.02, 18 / total, note, fontsize=11, color=MUTED)
    fig.savefig(out_file, dpi=200)
    plt.close(fig)


def render_all(res, args):
    out = args.out
    fig_bucket_heatmap(res, out)
    fig_bucket_dots(res, out)
    fig_bucket_dots_split(res, out)
    fig_lince_heatmap(res, out)
    fig_lince_dots(res, out)
    fig_lince_dots_split(res, out)
    tau = res["tau"]
    _sample_figure([("lince", rid, title, args.tag) for rid, title in SAMPLES_LINCE],
                   os.path.join(out, "sample_tweets.png"),
                   f"LinCE spaeng tweets (public, human language tags; @handles and links masked). Final XLM-R, "
                   f"decision after any punctuation, threshold τ = {tau:.2f} tuned on SwitchLingua val. "
                   "Numbers are P(switch).")
    _sample_figure([("switchlingua", SAMPLE_SWITCHLINGUA[0], SAMPLE_SWITCHLINGUA[1], args.tag),
                    ("lince", SAMPLE_VS_TWEET[0], SAMPLE_VS_TWEET[1], args.tag)],
                   os.path.join(out, "sample_vs_switchlingua.png"),
                   "Contains gated SwitchLingua text: not for git (see .gitignore). Final XLM-R, "
                   f"τ = {tau:.2f}. Numbers are P(switch).")
    for f in sorted(os.listdir(out)):
        print("wrote", os.path.join(out, f))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="xlmr_prev_gap_36k_rsv2")
    ap.add_argument("--out", default="docs/figures/chris/finalPresentation")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    sl = load(args.tag, lince=False)
    li = load(args.tag, lince=True)
    sl_pairs = sorted(set(sl["pair"].tolist()))
    res = {"tag": args.tag, "tau": sl["tau"], "cut_switchlingua": sl["cut"], "cut_lince": li["cut"],
           "switchlingua": table(sl, sl_pairs),
           "lince": table(li, sorted(set(li["pair"].tolist())))}
    # SwitchLingua pooled over the two LinCE pairs only: the in-domain reference for the tweets
    res["switchlingua_lince_pairs"] = {"All": cell(sl, LINCE_PAIRS, None),
                                       **{b: cell(sl, LINCE_PAIRS, j) for j, b in enumerate(BUCKETS)}}

    # ---- checks against the stored results
    eb = json.load(open(f"data/results/error_breakdown_{args.tag}.json"))
    lb = json.load(open(f"data/results/lince_breakdown_{args.tag}.json"))
    for src, ref in (("switchlingua", eb), ("lince", lb)):
        for p, r in ref["per_pair"].items():
            assert abs(res[src][p]["All"]["switch_f1"] - r["f1"]) < 1e-9, (src, p)
            for b in BUCKETS:
                if b in r["by_bucket"]:
                    assert abs(res[src][p][b]["switch_f1"] - r["by_bucket"][b]["f1"]) < 1e-9, (src, p, b)
    db = json.load(open(f"data/results/duration_binary_{args.tag}.json"))["two_class"]["macro_f1"]
    ld = json.load(open(f"data/results/lince_{args.tag}.json"))["all"]["duration_two_class"]["macro_f1"]
    got_sl, got_li = res["switchlingua"]["ALL"]["All"]["dur_f1"], res["lince"]["ALL"]["All"]["dur_f1"]
    print(f"duration Short/Large: SwitchLingua {got_sl:.4f} (json {db:.4f}), LinCE {got_li:.4f} (json {ld:.4f})")
    assert abs(got_sl - db) < 1e-6 and abs(got_li - ld) < 1e-6
    print(f"matched {len(sl['di'])} SwitchLingua and {len(li['di'])} LinCE duration points")

    dest = os.path.join(args.out, f"buckets_{args.tag}.json")
    json.dump(res, open(dest, "w"), indent=1, default=float)
    print("wrote", dest)

    render_all(res, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
