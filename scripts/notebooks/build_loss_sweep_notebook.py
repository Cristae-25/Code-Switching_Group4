#!/usr/bin/env python
"""Write kaggle/loss_sweep.ipynb: a small ablation over the duration-loss weight, with a
two-class (Short 1-6 / Large 7+) duration head.

    ./.venv/bin/python scripts/notebooks/build_loss_sweep_notebook.py

The loss is L = L_sw + lambda_dur * L_dur. Every run so far used lambda_dur = 0.3.
This notebook trains XLM-R (prev-lang, decide at the gap, v2 labels) for a short,
fixed number of steps at each lambda_dur, with ``--dur-classes 2``. It then ranks
the settings on val. One 3-class run at 0.3, merged after training into Short /
Large, is the same-length reference for "train the binary head directly".

It reuses build_pretrained_notebook.py's setup and label-building cells and embeds
the same src/ modules and training script, so re-run this after changing them.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from build_pretrained_notebook import DATA, MODULES, ROOT, SCRIPTS, SETUP, code, md  # noqa: E402

OUT = os.path.join(ROOT, "kaggle", "loss_sweep.ipynb")

INTRO = """
# Loss-weight sweep: how much should the duration loss count?

Every model so far trained on

$$L = L_{sw} + \\lambda_{dur}\\, L_{dur}, \\qquad \\lambda_{dur} = 0.3.$$

This notebook is a **small ablation** that varies $\\lambda_{dur}$ and keeps the switch weight at 1. Adam mostly ignores the overall scale of the loss, so only the ratio matters: (1, 0.3) and (0.3, 0.09) train almost the same model, and sweeping one weight covers the space.

**Duration is two classes here**, via `--dur-classes 2`:
- **Short:** 1–6 tokens (Small + Medium).
- **Large:** 7+ tokens.

The scored positions are unchanged: a run cut off by the end of the text is scored only once it is 7+. Until now, Short/Large numbers came from merging the 3-class head after training (`scripts/plots/plot_duration_binary.py`). The optional reference run repeats that merge at the same training length, so the two approaches can be compared directly.

| Setting | Value |
|---|---|
| Model | XLM-R base, `--prev-lang`, `--decide-at gap`, v2 labels, seed 0 |
| $\\lambda_{dur}$ | 0, 0.3, 0.5, 1.0, 2.0 (0 = switch only; the duration head stays untrained) |
| Length | 3,000 steps per setting (about 0.26 epoch, roughly 25 min each on a T4) |
| Choice of the best | on **val**: the mean of val switch F1 and val duration macro-F1 (val-tuned) |

**Read the ranks, not the levels.** In the 36k learning curve, switch F1 is mostly settled by about 6k steps, but duration macro-F1 stays noisy until about 21k. A 3k-step run is a smoke-scale ranking; confirm the winner with a full-length run.

## How to run
1. **Settings:** Accelerator **GPU T4**, Internet **on**. Add the secret **`HF_TOKEN`** (it must be able to read `CodeSwitchGroup4/switchlingua-tagged-final`).
2. Set `SMOKE = True` and **Run all** first (60 steps per setting, about 15 min in total), to check that everything runs.
3. Set `SMOKE = False` and run again. A setting whose result file already exists is skipped, so a session that was cut off resumes where it stopped.
4. **Collect:** `data/results/sweep/` (one json per setting, `loss_sweep_summary.json`, `loss_sweep.png`) and `data/preds/sweep/`.
"""

CONFIG = """
MODEL = "xlmr"                          # the sub-word labels below are built for this tokenizer
DUR_WEIGHTS = [0.0, 0.3, 0.5, 1.0, 2.0] # lambda_dur; the switch loss keeps weight 1
DUR_CLASSES = 2                         # Short 1-6 vs Large 7+
REFERENCE_3CLASS = True                 # + a 3-class run at 0.3, merged into Short / Large after training
STEPS = 3_000
BATCH = 16
WINDOW, STRIDE = 384, 288
LR, HEAD_LR = 2e-5, 1e-3
PREV_LANG = True
DECIDE_AT = "gap"
SEED = 0
EVAL_BATCHES = 0                        # 0 = score the whole val and test splits; e.g. 300 if time is short
EVAL_EVERY = 1_000                      # a small learning curve per setting (fixed val slice)
SMOKE = False                           # True: 60 steps per setting and a small evaluation
LABELS_REPO = "CodeSwitchGroup4/switchlingua-tagged-final"
"""

SWEEP = """
import json, os, time

steps, evalb = (60, 20) if SMOKE else (STEPS, EVAL_BATCHES)
os.makedirs("data/results/sweep", exist_ok=True)
os.makedirs("data/preds/sweep", exist_ok=True)


def run_tag(w, classes):
    kind = "bin" if classes == 2 else "3class"
    return f"xlmr_prev_gap_{kind}_dw{w:g}_{steps // 1000}k" + ("_smoke" if SMOKE else "")


def train(w, classes):
    tag = run_tag(w, classes)
    out = f"data/results/sweep/anticipation_{tag}.json"
    if os.path.exists(out):
        print(f"skip {tag}: {out} exists")
        return tag
    cmd = (f"python scripts/training/train_anticipation.py --model {MODEL} --unit subword "
           f"--path {PATH} --steps {steps} --batch-size {BATCH} --window {WINDOW} --stride {STRIDE} "
           f"--lr {LR} --head-lr {HEAD_LR} --eval-batches {evalb} --workers 2 --seed {SEED} "
           f"--decide-at {DECIDE_AT} --dur-weight {w} --dur-classes {classes}"
           + (" --prev-lang" if PREV_LANG else "")
           + (f" --eval-every {EVAL_EVERY}" if EVAL_EVERY and not SMOKE else "")
           + f" --out {out} --ckpt /tmp/sweep_ckpt.pt --save-preds data/preds/sweep/{tag}.npz")
    print(cmd, flush=True)
    t0 = time.time()
    get_ipython().system(f"{cmd} 2>&1 | tee logs/train_{tag}.log")
    if os.path.exists("/tmp/sweep_ckpt.pt"):     # ~1 GB each: keep the results, not the weights
        os.remove("/tmp/sweep_ckpt.pt")
    print(f"== {tag}: {(time.time() - t0) / 60:.1f} min", "" if os.path.exists(out) else "(FAILED: no json)")
    return tag


TAGS = {w: train(w, DUR_CLASSES) for w in DUR_WEIGHTS}
REF_TAG = train(0.3, 3) if REFERENCE_3CLASS else None
"""

SUMMARY = """
import numpy as np
import pandas as pd


def kappa(conf):
    c = np.asarray(conf, dtype=float)
    po, pe = np.trace(c) / c.sum(), (c.sum(0) * c.sum(1)).sum() / c.sum() ** 2
    return float((po - pe) / (1 - pe))


def f1s(y, p):
    return [2 * ((p == c) & (y == c)).sum() / max(int((p == c).sum() + (y == c).sum()), 1) for c in (0, 1)]


def binary_row(r):
    # A two-class run: the duration decision is val-tuned by the trainer (a class offset = a cut).
    t = r["duration_tuned"]
    d = t["report"]["duration"]
    return dict(val_dur_macro_f1=t["val_macro_f1"], test_dur_macro_f1=d["macro_f1"],
                test_dur_acc=d["accuracy"], short_f1=d["per_class_f1"][0], large_f1=d["per_class_f1"][1],
                kappa=kappa(d["confusion"]), confusion=d["confusion"])


def merged_row(tag):
    # The 3-class reference: P(Large) against a cut tuned on val for macro-F1 (as plot_duration_binary.py).
    z = np.load(f"data/preds/sweep/{tag}.npz")
    yv, yt = (z["val_dtrue"] == 2).astype(int), (z["test_dtrue"] == 2).astype(int)
    cuts = np.round(np.linspace(0.05, 0.95, 91), 2)
    vf = [np.mean(f1s(yv, (z["val_dprob"][:, 2] > c).astype(int))) for c in cuts]
    cut = float(cuts[int(np.argmax(vf))])
    pt = (z["test_dprob"][:, 2] > cut).astype(int)
    conf = [[int(((yt == i) & (pt == j)).sum()) for j in (0, 1)] for i in (0, 1)]
    f = f1s(yt, pt)
    return dict(val_dur_macro_f1=float(max(vf)), test_dur_macro_f1=float(np.mean(f)),
                test_dur_acc=float(np.mean(yt == pt)), short_f1=float(f[0]), large_f1=float(f[1]),
                kappa=kappa(conf), confusion=conf, cut=cut)


rows = []
for label, tag, w in [*((f"binary head, λ_dur={w:g}", TAGS[w], w) for w in DUR_WEIGHTS),
                      *([("3-class head merged, λ_dur=0.3", REF_TAG, 0.3)] if REF_TAG else [])]:
    f = f"data/results/sweep/anticipation_{tag}.json"
    if not os.path.exists(f):
        print("missing", f)
        continue
    r = json.load(open(f))
    curve = r.get("curve") or [{}]
    o = r["overall"]
    rows.append(dict(run=label, tag=tag, dur_weight=w, val_switch_f1=r["val_f1"],
                     test_switch_f1=o["f1"], test_switch_p=o["precision"], test_switch_r=o["recall"],
                     test_switch_macro_f1=r["macro_f1"],
                     val_switch_loss=curve[-1].get("val_switch_loss"), val_dur_loss=curve[-1].get("val_dur_loss"),
                     **(merged_row(tag) if tag == REF_TAG else binary_row(r))))

df = pd.DataFrame(rows)
df["val_score"] = (df.val_switch_f1 + df.val_dur_macro_f1) / 2     # chosen on val, never on test
binary = df[df.tag != REF_TAG]
best = binary.loc[binary.val_score.idxmax()]
cols = ["run", "val_switch_f1", "val_dur_macro_f1", "val_score", "test_switch_f1", "test_switch_macro_f1",
        "test_dur_macro_f1", "short_f1", "large_f1", "kappa", "val_switch_loss", "val_dur_loss"]
display(df[cols].set_index("run").round(4))
print(f"best on val: {best.run}  (val switch F1 {best.val_switch_f1:.4f}, val duration macro-F1 "
      f"{best.val_dur_macro_f1:.4f}) -> test switch F1 {best.test_switch_f1:.4f}, "
      f"test duration macro-F1 {best.test_dur_macro_f1:.4f}")
if REF_TAG and (df.tag == REF_TAG).any():
    ref = df[df.tag == REF_TAG].iloc[0]
    same = binary[binary.dur_weight == 0.3]
    if len(same):
        s = same.iloc[0]
        print(f"binary head vs 3-class merged, both at λ_dur=0.3: test duration macro-F1 "
              f"{s.test_dur_macro_f1:.4f} vs {ref.test_dur_macro_f1:.4f} ({s.test_dur_macro_f1 - ref.test_dur_macro_f1:+.4f}); "
              f"switch F1 {s.test_switch_f1:.4f} vs {ref.test_switch_f1:.4f}")

summary = dict(steps=steps, smoke=SMOKE, dur_classes=DUR_CLASSES, selection="mean of val switch F1 and "
               "val duration macro-F1", best=best.tag, rows=df.drop(columns=["confusion"]).to_dict("records"),
               confusions={r.tag: r.confusion for r in df.itertuples()})
json.dump(summary, open("data/results/sweep/loss_sweep_summary.json", "w"), indent=1, default=float)
print("wrote data/results/sweep/loss_sweep_summary.json")
"""

PLOT = """
import matplotlib.pyplot as plt

SW, DUR, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#898781", "#e1e0d9"
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
xs = binary.dur_weight.to_numpy()
for ax, cols_, title in ((axes[0], [("val_switch_f1", "val", "o-"), ("test_switch_f1", "test", "s--")], "Switch F1"),
                         (axes[1], [("val_dur_macro_f1", "val", "o-"), ("test_dur_macro_f1", "test", "s--")],
                          "Duration macro-F1, Short / Large (val-tuned)")):
    col = SW if ax is axes[0] else DUR
    for c, lab, style in cols_:
        ax.plot(xs, binary[c], style, color=col, alpha=1 if lab == "val" else 0.55, label=lab, lw=2, ms=6)
    if REF_TAG and (df.tag == REF_TAG).any():
        key = "test_switch_f1" if ax is axes[0] else "test_dur_macro_f1"
        ax.axhline(df[df.tag == REF_TAG][key].iloc[0], color=MUTED, ls=":", lw=1.2,
                   label="3-class merged, λ=0.3 (test)")
    ax.axvline(best.dur_weight, color=INK, lw=0.8, alpha=0.4)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel("λ_dur (switch weight = 1)")
    ax.set_xticks(xs)
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False, fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

ax = axes[2]                                   # learning curves (duration, fixed val slice)
for w, tag in TAGS.items():
    f = f"data/results/sweep/anticipation_{tag}.json"
    c = json.load(open(f)).get("curve") if os.path.exists(f) else None
    if c:
        ax.plot([p["step"] for p in c], [p["val_dur_macro_f1"] for p in c], "o-", lw=1.5, ms=4,
                label=f"λ={w:g}")
ax.set_title("Duration macro-F1 by step (val slice)", loc="left", fontweight="bold")
ax.set_xlabel("training step")
ax.grid(axis="y", color=GRID)
ax.legend(frameon=False, fontsize=8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.suptitle(f"Loss-weight sweep, XLM-R, {steps:,} steps per setting · best on val: λ_dur = {best.dur_weight:g}",
             x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
fig.savefig("data/results/sweep/loss_sweep.png", dpi=150)
plt.show()
"""

CLEANUP = """
if os.path.exists(PATH):                      # derived from the private labels: don't publish it
    os.remove(PATH)
print(sorted(os.listdir("data/results/sweep")))
"""


def main() -> int:
    cells = [md(INTRO), md("## Config"), code(CONFIG), md("## Setup"), code(SETUP),
             md("## Project code\nThe live `src/` modules and the training script, embedded verbatim.")]
    for name in MODULES:
        body = open(os.path.join(ROOT, "src", f"{name}.py")).read() or "# package marker\n"
        cells.append(code(f"%%writefile src/{name}.py\n{body}"))
    for name in SCRIPTS:
        body = open(os.path.join(ROOT, "scripts", *f"{name}.py".split("/"))).read()
        cells.append(code(f"%%writefile scripts/{name}.py\n{body}"))
    cells += [md("## Build the XLM-R sub-word labels"), code(DATA),
              md("## Sweep\nOne training run per λ_dur (and the 3-class reference). Each writes its json "
                 "and predictions; checkpoints are deleted."), code(SWEEP),
              md("## Summary\nRanked on val. Test numbers are shown, but they do not choose."), code(SUMMARY),
              md("## Plots"), code(PLOT),
              md("## Clean up\nRemoves the derived training file (it comes from private labels)."), code(CLEANUP)]
    nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}},
        "nbformat": 4, "nbformat_minor": 5}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(nb, open(OUT, "w"), indent=1, ensure_ascii=False)
    print(f"wrote {OUT} ({len(cells)} cells, {len(MODULES)} modules, {len(SCRIPTS)} script)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
