# Predictive Multitask Learning for Streaming Code-Switching

**Christopher Teh, Sanidhya Khandelwal, Sumitra Chhetri, Kanchana Belagam** · Northeastern University

📄 **Paper:** [`paper/Predictive_Multitask_Learning_for_Streaming_Code-Switching.pdf`](paper/Predictive_Multitask_Learning_for_Streaming_Code-Switching.pdf)

Can a model tell that a bilingual speaker is **about to switch language** before the switch happens, using only the text so far? And can it tell how long the switch will last? Most code-switching work is *detection*: label each word's language in a finished sentence. This project treats it as *anticipation*:

- **`y_sw`:** at every sub-word piece `t`, with only pieces `1..t` visible, predict whether piece `t+1` is in the other language.
- **`y_dur`:** if it is, predict whether the new run will be **Small** (1–2 pieces), **Medium** (3–6) or **Large** (7+).

We label all 234,172 conversations of [SwitchLingua](https://huggingface.co/datasets/Shelton1013/SwitchLingua_text) automatically. That is 15 language pairs: 14 first languages with English, plus German→French. We then fine-tune XLM-R and mBERT under a strictly causal attention mask.

## Results

The final models are XLM-R and mBERT. Both use the previous word's language as input, decide at the gap after punctuation, train for 36k steps with seed 0, and are scored on the test split of all 15 pairs (paper, Table "Final models"):

| | XLM-R | mBERT | Blind guess |
|---|---|---|---|
| Switch F1, pooled | **0.761** | **0.762** | 0.104 |
| Switch F1, mean over 15 pairs | 0.812 | 0.813 | |
| Switch F1, into L2 / back to L1 | 0.650 / 0.878 | 0.646 / 0.883 | |
| Duration macro-F1, 3 classes (val-tuned offsets) | 0.637 | 0.649 | 0.333 |
| LinCE human-annotated tweets (never trained on), switch F1 | **0.279** | 0.253 | 0.116 / 0.107 |

- **The two backbones are tied.** The paired 95% bootstrap interval of the pooled-F1 difference is [+0.000, +0.002].
- **They rank the pairs almost identically,** from Korean (0.90) down to Cantonese and Tagalog (0.72).
- **Their shared weak spots** are Medium-length runs and switches *into* the second language.
- **On real tweets, F1 falls to about 0.28.** Much of what the models learned is SwitchLingua's style: it is LLM-generated and switches mostly at sentence boundaries.

Every run, ablation and breakdown is recorded in [`docs/results/`](docs/results/). The cross-model scorecard is [`docs/model_comparison.md`](docs/model_comparison.md).

## Setup

```bash
python3.13 -m venv .venv
./.venv/bin/pip install -r requirements.txt
./.venv/bin/python -m pytest tests/ -q          # 433 tests; those that need corpus files skip without them
```

Run everything as `./.venv/bin/python …` from the repo root, because the scripts import `src.*`. The torch/transformers pins are deliberate: transformers 4.47.1 segfaults under torch 2.10.

**Data access.** SwitchLingua is a **gated** dataset, so this repository contains no corpus text and no derived labels.
1. Request access on its [Hugging Face page](https://huggingface.co/datasets/Shelton1013/SwitchLingua_text).
2. Create a read token and put it in `.env` (gitignored):
   ```
   HF_TOKEN=hf_...
   ```

LinCE (used for tagger selection and the transfer test) is public and downloads automatically.

Members of the project group can skip steps 1–2 below. They have access to the private label dataset `CodeSwitchGroup4/switchlingua-tagged-final`, and `scripts/labelling/download_labels.py --all` fetches the finished labels.

## Reproducing the paper

### 1. Labels (word level)

```bash
./.venv/bin/hf download Shelton1013/SwitchLingua_text --repo-type dataset --token "$HF_TOKEN"   # CSVs -> HF cache
./.venv/bin/python scripts/labelling/run_tagging.py      # -> data/tagged.parquet
```

`run_tagging.py` tags every token with its language:
- **Unicode script** for the script-disjoint pairs (Chinese, Cantonese, Japanese, Korean, Russian, Arabic). This is exact.
- **AnE-LID** for the other pairs with English.
- **dict-freq** for German→French.

It then applies the names policy and the lexical override (`docs/labelling_pipeline.md`). The two model passes (AnE-NER on every row, AnE-LID on the `ane` rows) are cached and resume if interrupted. They take a GPU and several hours. On Kaggle, use [`kaggle/label_switchlingua.ipynb`](kaggle/label_switchlingua.ipynb) (T4 ×2). Use `--limit 2000` for a quick check.

To measure label quality against human-annotated data (LinCE spaeng/hineng and Denglisch), run:

```bash
./.venv/bin/python scripts/labelling/eval_public.py
./.venv/bin/python scripts/labelling/consensus_corpus.py
```

### 2. Sub-word labels for each backbone

```bash
./.venv/bin/python scripts/labelling/build_subword.py                       # XLM-R pieces -> data/subword.parquet
./.venv/bin/python scripts/labelling/build_subword.py --tokenizer bert-base-multilingual-cased --dst data/subword_mbert.parquet
./.venv/bin/python scripts/labelling/shuffle_parquet.py                     # word level, for the from-scratch model
```

Each piece takes the language of the word its characters fall in. `y_sw`, `y_len` and `y_dur` follow from those languages:
- punctuation and digits are transparent;
- the final token is unlabelled;
- a run cut off by the end of the text counts for duration only once it is 7+.

### 3. Baselines and the from-scratch model (CPU)

```bash
./.venv/bin/python scripts/training/baseline_anticipation.py --unit subword          # never/always/random, naive_l2, hazard
./.venv/bin/python scripts/training/train_anticipation.py --unit subword --build-vocab --steps 6000 --seed 0
```

### 4. The final XLM-R and mBERT models (GPU)

You can train on Kaggle with [`kaggle/train_pretrained.ipynb`](kaggle/train_pretrained.ipynb). Its first cell lists every flag, and the final runs used:

```python
MODEL = "xlmr"          # or "mbert"
STEPS = 36_000
PREV_LANG = True
DECIDE_AT = "gap"
RESHUFFLE = True
EVAL_EVERY = 3000
SAVE_CHECKPOINT = True
SUFFIX = "v2"           # tag: <model>_prev_gap_36k_rsv2
```

The notebook reads `tagged.parquet` from the Hugging Face dataset named in `LABELS_REPO`. Upload the file you built in step 1 to a **private** dataset of your own, point `LABELS_REPO` at it, and add `HF_TOKEN` as a Kaggle secret. Training takes about 3–4 h per model on a T4.

The equivalent command on any GPU machine is:

```bash
./.venv/bin/python scripts/training/train_anticipation.py --model xlmr --unit subword \
    --path data/subword.parquet --steps 36000 --batch-size 16 --lr 2e-5 --head-lr 1e-3 --dur-weight 0.3 \
    --prev-lang --decide-at gap --reshuffle-epochs --eval-every 3000 --seed 0 \
    --out data/results/anticipation_xlmr_prev_gap_36k_rsv2.json \
    --ckpt models/anticipation_xlmr_prev_gap_36k_rsv2.pt --save-preds data/preds/xlmr_prev_gap_36k_rsv2.npz
# mBERT: --model mbert --path data/subword_mbert.parquet, and replace xlmr with mbert in the output names
```

`check_causality` runs before training. It replaces every future piece with a random one, asserts that no earlier output changes, and must print `PREFIX-ONLY OK`.

### 5. Evaluation, comparisons and figures

```bash
./.venv/bin/python scripts/analysis/compare_models.py                                   # -> docs/model_comparison.md
./.venv/bin/python scripts/analysis/bootstrap_preds.py xlmr_prev_gap_36k_rsv2 mbert_prev_gap_36k_rsv2   # paired 95% CIs
./.venv/bin/python scripts/analysis/error_breakdown.py xlmr_prev_gap_36k_rsv2           # by cs_type, gap, direction
./.venv/bin/python scripts/training/eval_lince.py --ckpt models/anticipation_xlmr_prev_gap_36k_rsv2.pt   # LinCE transfer
./.venv/bin/python scripts/plots/plot_final_presentation.py --tag xlmr_prev_gap_36k_rsv2 --out docs/figures/chris/finalPresentation
./.venv/bin/python scripts/analysis/replay_server.py         # local dashboard: replay predictions row by row (127.0.0.1:8001)
```

The result JSONs of every run we report are already in [`data/results/`](data/results/), so `compare_models.py` and the plotting scripts work without retraining.

## How models are evaluated

1. **Splits are by conversation.** `row_id % 10` gives 0–7 train, 8 val, 9 test, so a conversation never straddles two splits.
2. **Thresholds are tuned on val,** and test is scored once.
3. **The models read causally.** The mask is upper-triangular, only LayerNorm is used, and the inputs are shifted against the labels. `check_causality` verifies this.
4. **One report for everything** (`src/evaluation.py`):
   - **Switch scores:** positive-class P/R/F1 with Wilson intervals, per pair (German→French kept apart), macro-averaged over pairs, and per direction.
   - **Duration:** confusion at the true switch points whose class is certain.
   - **Never accuracy:** switches are only 10% of positions.
5. **Bootstrap** differences resample conversations, not positions.

## Repository layout

```
src/            library code
  tokenizer, routing, dispatch, *_tagger    labelling pipeline: tokenize -> route -> tag
  segments, persist, lexical_override       names policy, run-length encoding, parquet I/O, label fixes
  subword, token_labels, anticipation       word labels -> pieces; y_sw / y_len / y_dur
  streaming, causal_model, xlmr_model,      data loader, from-scratch causal transformer,
  models, lora, training                    pretrained encoders with a causal mask, train/eval loop
  evaluation, metrics                       the shared report
  lince, replay                             LinCE transfer test, replay dashboard
scripts/
  labelling/    tag the corpus, label-quality evals, sub-word build, export, HF up/download
  training/     train_anticipation, baseline_anticipation, eval_lince, eval_anticipation_pair
  analysis/     compare_models, bootstraps, error breakdowns, threshold tuning, replay_server
  plots/        figures in docs/figures/
  notebooks/    builders for kaggle/*.ipynb (they embed src/; rebuild after changing it)
tests/          pytest suite (433 tests)
kaggle/         label_switchlingua (re-label, GPU), train_pretrained (XLM-R / mBERT / RoBERTa, GPU),
                untrained_xlmr (linear probe), loss_sweep (lambda_dur), load_labels, mbert-pairs-1-6
notebooks/      switch_eda.ipynb: when switches happen and how long they last, per pair
docs/           labelling_pipeline.md, labelling_models.md, model_comparison.md,
                results/ (dated run records), pairs/ (per-pair pages), updates/ (group reports), figures/
data/results/   result JSONs of every reported run (everything else under data/ is local only)
paper/          the final paper (PDF)
```

## Further reading

1. [`docs/labelling_pipeline.md`](docs/labelling_pipeline.md): every tagger we tried, its accuracy, and why it was kept or rejected.
2. [`docs/labelling_models.md`](docs/labelling_models.md): which tagger labels which pair, and how names are handled.
3. [`docs/updates/groupUpdate1.md`](docs/updates/groupUpdate1.md) and [`groupUpdate2.md`](docs/updates/groupUpdate2.md): the task design, baselines and the decision-point change.
4. [`docs/results/README.md`](docs/results/README.md): the index of every run.

## Licence and data terms

- **Code:** MIT (see [`LICENSE`](LICENSE)).
- **SwitchLingua:** gated and **not** covered by this licence. Don't publish its text or labels derived from it, and keep any derived dataset private.
- **AnE-LID and AnE-NER** (`igorsterner/AnE-*`): licensed for academic use only.
- **LinCE:** subject to its own terms.

## Citation

```bibtex
@misc{teh2026predictive,
  title  = {Predictive Multitask Learning for Streaming Code-Switching},
  author = {Teh, Christopher and Khandelwal, Sanidhya and Chhetri, Sumitra and Belagam, Kanchana},
  year   = {2026},
  note   = {Northeastern University. \url{https://github.com/Cristae-25/Code-Switching_Group4}}
}
```
