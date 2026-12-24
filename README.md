# Phishing URL Classification with Random Forest

A reproducible binary classification project that distinguishes **Phishing (`-1`)** from **Legitimate (`1`)** websites using 30 web-characteristic features. The workflow adapts the reference script `regresi3.py` into a five-stage Python package (`src/phishing/`), a single TOML config, a CLI (`python -m phishing`), and a demo notebook that calls the same library.

> [!NOTE]
> A 3rd-semester Artificial Intelligence course project. The specification, success criteria, and guardrails are in [`PRD.md`](PRD.md); domain terms are in [`GLOSSARY.md`](GLOSSARY.md); architecture decisions are in [`docs/adr/`](docs/adr/).

## Key Results

The final workflow uses `seed=42`, feature-pattern deduplication, and a stratified 70/15/15 split. The 11,054 raw rows become 5,772 clean rows, and the locked test set holds 866 rows evaluated once.

Random Forest won model selection on validation and was evaluated on the locked test set:

| Model | Phishing F1 (validation) | Accuracy (validation) |
| --- | ---: | ---: |
| **Random Forest** (selected) | **0.9581** | **0.9573** |
| SVM (RBF) | 0.9562 | 0.9550 |
| Dummy baseline | 0.6799 | 0.5150 |

Final evaluation of the selected model (`n = 866`; 446 phishing / 420 legitimate):

| Metric | Value |
| --- | ---: |
| Accuracy | **95.73%** (Wilson 95% CI 94.17–96.88%) |
| Precision (phishing) | 96.16% |
| Recall (phishing) | 95.52% |
| F1 (phishing) | 95.84% |
| Macro F1 | 95.72% |
| Precision / recall / F1 (legitimate) | 95.27% / 95.95% / 95.61% |
| Confusion matrix (actual rows `[-1, 1]`, predicted columns `[-1, 1]`) | `[[426, 20], [17, 403]]` |
| 5-fold CV accuracy (train) | 95.77% ± 0.56% |
| 5-fold CV phishing F1 (train) | 95.87% ± 0.53% |
| ROC-AUC (phishing) | 0.9930 (RF) / 0.9931 (SVM) |
| Average precision (mAP, phishing) | 0.9910 (RF) / 0.9935 (SVM) |
| McNemar post-hoc RF vs SVM (phishing) | b=4, c=7, p=0.5465 |

The default acceptance thresholds (`min_accuracy = 0.90`, `min_f1_phishing = 0.95`) **pass**: accuracy is 95.73% vs 90%, and phishing F1 is 95.84% vs 95%. Details are in the `acceptance` block of `artifacts/evaluate_metrics.json`.

Top Random Forest feature importances: `HTTPS` (0.3238), `AnchorURL` (0.2430), `SubDomains` (0.0560). The top 10 features sum to 0.8590.

![Random Forest confusion matrix](output/confusion_matrix_best.png)

![Random Forest vs SVM accuracy comparison](output/model_comparison.png)

![Random Forest feature importance](output/feature_importance.png)

## Project Structure

```text
.
├── src/
│   ├── phishing/
│   │   ├── __init__.py      # package metadata
│   │   ├── __main__.py      # python -m phishing entry point
│   │   ├── cli.py           # CLI: per-stage subcommands + run
│   │   ├── config.py        # load & validate configs/train.toml
│   │   ├── artifacts.py     # atomic artifact I/O + SHA-256 fingerprints
│   │   ├── manifest.py      # run manifest
│   │   ├── history.py       # append-only run history (runs.jsonl)
│   │   ├── preprocess.py    # schema validation + feature-pattern dedupe
│   │   ├── split.py         # stratified 70/15/15 split
│   │   ├── train.py         # tuning, validation selection, refit
│   │   ├── evaluate.py      # locked-test evaluation + plots
│   │   ├── predict.py       # predict sample profiles from CSV
│   │   ├── run.py           # run orchestration + self-check
│   │   └── compare.py       # multi-seed comparison
│   └── demo.ipynb           # demo notebook using the phishing library
├── configs/
│   └── train.toml           # single source of workflow parameters
├── dataset/
│   └── phishing.csv         # read-only dataset (11,054 rows, 30 features)
├── samples/
│   └── profiles.csv         # 3 sample profiles for the predict stage
├── artifacts/               # stage artifacts + manifest (not committed)
├── output/                  # plots (.png); report is out of scope for dev
├── tests/                   # pytest: unit invariants + CLI e2e
├── docs/adr/                # architecture decisions 0001–0010
├── regresi3.py              # lecturer's reference script (read-only)
├── PRD.md
├── GLOSSARY.md
├── pyproject.toml
└── uv.lock
```

## Getting Started

### Prerequisites

- [uv](https://docs.astral.sh/uv/)
- Python `>=3.12,<3.13` (managed by uv)

### Run the Workflow

```bash
uv run python -m phishing run
```

Runs the five stages in order (`preprocess` → `split` → `train` → `evaluate` → `predict`), writes artifacts to `artifacts/`, plots to `output/`, updates `artifacts/manifest.json`, then runs a 15-check self-check. A successful run exits with code 0.

Stages can also run individually:

```bash
uv run python -m phishing preprocess
uv run python -m phishing split
uv run python -m phishing train
uv run python -m phishing evaluate
uv run python -m phishing predict
```

Each subcommand accepts `--config`/`-c` (default `configs/train.toml`) and reads the previous stage's artifacts from `artifacts/`.

### Multi-Seed Comparison

```bash
uv run python -m phishing compare --seeds 42,7,13
```

`compare` runs preprocessing once, then split/train/evaluate for each seed. It records one entry per seed in `artifacts/runs.jsonl`, prints per-seed metrics plus deltas (`current - previous`) against the previous entry, and writes a summary to `artifacts/compare_summary.json`. Prediction is not run.

### Run the Demo Notebook

```bash
uv run jupyter lab src/demo.ipynb
```

The notebook imports the same `phishing` library and reads the artifacts produced by `run`. If artifacts are missing, it runs the workflow automatically.

### Run the Tests

```bash
uv run pytest -q
```

Tests cover unit invariants (dedupe, split, config, prediction) and CLI e2e with small fixtures; no assertion targets a specific accuracy value.

> [!TIP]
> The official environment is uv (`uv.lock`). First-run Matplotlib/IPython cache warnings are non-fatal.

## Five-Stage Pipeline

All stages are called by `phishing.run.run_all(config)` and can be run individually via CLI.

1. **Preprocessing** (`phishing.preprocess.run_preprocess`) — validates the raw schema (required columns, 30 numeric features in `{-1, 0, 1}`, target `class` in `{-1, 1}`, no missing values), drops the `Index` column, then dedupes by feature pattern using majority vote and drops tied patterns. Raw data is never modified. Outputs: `artifacts/preprocessed.csv`, `artifacts/preprocess_summary.json`.
2. **Split** (`phishing.split.run_split`) — stratified, deterministic 70% train / 15% validation / 15% test with the configured seed, with no feature pattern shared across sets. The test set is locked until final evaluation. Outputs: `artifacts/train.csv`, `validation.csv`, `test.csv`, `split_summary.json`.
3. **Training** (`phishing.train.run_train`) — evaluates Dummy (`most_frequent`), Random Forest, and SVM RBF (`StandardScaler` inside a pipeline); runs 5-fold stratified `GridSearchCV` on train; selects by phishing F1 on validation (accuracy as tie-break); refits the best config on train+validation. Test is never read. Outputs: `model_rf.pkl`, `model_svm.pkl`, `model_selected.pkl`, `best_params.json`, `train_summary.json`.
4. **Evaluation** (`phishing.evaluate.run_evaluate`) — evaluates the selected model once on the locked test: accuracy, per-class precision/recall/F1, macro F1, classification report, confusion matrix, Wilson 95% CI; 5-fold CV on train, ROC-AUC, average precision (mAP) for selected/RF/SVM, McNemar post-hoc RF vs SVM, RF feature importance, and acceptance criteria. Outputs: `evaluate_metrics.json`, the three plots in `output/`, and a new line in `artifacts/runs.jsonl`.
5. **Prediction** (`phishing.predict.run_predict`) — reads at least 3 profiles from `samples/profiles.csv`, uses `model_selected.pkl`, and writes `predictions.csv` (columns `profile`, `true_class`, `predicted_code`, `predicted_label`, `correct`, `phishing_score`) and `predict_summary.json`.

`run` creates a new `artifacts/manifest.json` via `start_manifest`, records each stage via `record_stage`, and closes with `run_self_check` (15 checks: manifest identity, stage order, artifact fingerprints, test lock during training, metric completeness, acceptance block consistency, selected-model consistency, run-history consistency and unique run IDs, prediction validity, and data provenance). If any stage fails, later stages are skipped, the previous successful manifest is restored, and the CLI returns a non-zero exit code.

Each stage writes artifacts atomically and records the run in `artifacts/manifest.json`: manifest version, package version, Python version, seed, config path and hash, config contents, and per-stage completion time plus artifact list (path, SHA-256, size).

## Configuration

`configs/train.toml` is the single source of workflow parameters:

- `seed = 42`
- `[paths]`: `raw_data`, `artifacts_dir`, `output_dir`, `samples_csv`, `log_dir`
- `[split]`: `train = 0.70`, `validation = 0.15`, `test = 0.15`
- `[tuning]`: `cv_folds = 5`
- `[tuning.random_forest]`: `n_estimators = [100, 200]`, `max_depth = [10, 20, 30]`, `min_samples_leaf = [1, 2]`
- `[tuning.svm]`: `C = [0.1, 1.0, 10.0]`, `gamma = ["scale", 0.01]`
- `[acceptance]` (optional): `min_accuracy = 0.90`, `min_f1_phishing = 0.95`

Relative paths resolve against the working directory; run the CLI from the repository root. Best parameters from the last run: Random Forest `classifier__n_estimators=100`, `classifier__max_depth=20`, `classifier__min_samples_leaf=1`; SVM `classifier__C=10.0`, `classifier__gamma="scale"`.

### Evaluation Acceptance Criteria

Evaluation checks test results against two thresholds: accuracy at least `min_accuracy` (default `0.90`) and phishing-class F1 at least `min_f1_phishing` (default `0.95`). The `[acceptance]` table is optional; missing keys fall back to defaults. Values must be numbers in 0..1 (inclusive); out-of-range values, non-numbers, or booleans are rejected with a `ConfigError` naming the `acceptance.<name>` key and the allowed 0..1 range.

The result is written to the `acceptance` block of `artifacts/evaluate_metrics.json`: each criterion (`criteria.accuracy`, `criteria.f1_phishing`) contains `target`, `achieved`, `difference` defined as **`achieved - target`** (positive means above threshold / pass, negative means below / fail), and `pass`; the block also contains `passed`, `failed_criteria`, `config`, `difference_definition`, and `policy`. **Failing a criterion only sets `passed` to `false`; it does not fail evaluation or the run, and the exit code stays 0.** Self-check verifies that the `acceptance` block exists and is consistent with the config thresholds and test metrics.

## Artifacts and Outputs

`artifacts/` is not committed (see `.gitignore`) and can be rebuilt with a single `run`:

| File | Contents |
| --- | --- |
| `artifacts/preprocessed.csv` | clean data: 30 features + `class`, one row per feature pattern |
| `artifacts/preprocess_summary.json` | row/pattern counts, duplicates, conflict patterns, tied patterns, class distribution, raw data SHA-256 |
| `artifacts/train.csv`, `validation.csv`, `test.csv` | split sets |
| `artifacts/split_summary.json` | ratios, seed, row/class counts, source hash, test-locked status |
| `artifacts/model_rf.pkl`, `model_svm.pkl` | best candidate RF and SVM models (refit train+validation) |
| `artifacts/model_selected.pkl` | selected model for evaluation and prediction |
| `artifacts/best_params.json` | best parameters per candidate and the selected model |
| `artifacts/train_summary.json` | tuning and selection summary, `test_read=false` |
| `artifacts/evaluate_metrics.json` | test metrics, classification report, confusion matrix, CV, ROC-AUC, average precision, McNemar, feature importance, `acceptance` block |
| `artifacts/predictions.csv` | sample profile predictions, including `phishing_score` 0..1 |
| `artifacts/predict_summary.json` | input/model summary, phishing scores per profile, prediction correctness |
| `artifacts/manifest.json` | run manifest: config, seed, versions, artifact fingerprints |
| `artifacts/runs.jsonl` | append-only run history: one JSON line per evaluation |
| `artifacts/compare_summary.json` | multi-seed comparison summary (created by `compare`) |
| `output/confusion_matrix_best.png` | selected-model confusion matrix on test |
| `output/model_comparison.png` | RF vs SVM accuracy comparison |
| `output/feature_importance.png` | Random Forest feature importance |

### Run History (Append-Only)

Each evaluation appends one line to `artifacts/runs.jsonl` (JSON Lines) after metrics and the evaluation manifest are saved. The file is opened in append mode; old lines are never modified, overwritten, or reordered. Remove it manually only to start a fresh history.

Each line contains:

- a unique `run_id` with the completion timestamp (UTC, `YYYYMMDDTHHMMSSZ`) and seed, e.g. `20261224T100000Z-seed42`; duplicate second+seed combinations get suffix `-2`, `-3`, ...
- `finished_at` (ISO UTC), `seed`, `split`, `selected_model`, `hyperparameters`, `config_sha256`, `test_rows`
- `metrics`: `accuracy`, `precision_phishing`, `recall_phishing`, `f1_phishing`, `f1_macro`, `roc_auc`, `average_precision`, and phishing confusion-matrix `tp`, `fn`, `fp`, `tn`
- `acceptance_passed` and `acceptance` (`passed`, `failed_criteria`, `criteria`)

Entries are rebuilt from `evaluate_metrics.json` and `manifest.json` (see `phishing.history.build_run_entry`). Self-check verifies the latest entry exists, matches the evaluation artifact/manifest, and that all `run_id` values are unique. This history backs multi-seed comparison via `compare`.

## Dataset

`dataset/phishing.csv` is **read-only**. Characteristics:

- 11,054 rows, 30 discrete numeric features in `{-1, 0, 1}`, target `class` (`-1` Phishing / `1` Legitimate).
- 0 missing values; raw distribution 6,157 Legitimate (55.70%) and 4,897 Phishing (44.30%).
- 5,785 unique feature patterns; 5,269 rows (47.7%) share a pattern with other rows; 64 conflict patterns (357 rows) and 13 tied patterns.

After preprocessing: 5,772 clean rows (2,972 phishing / 2,800 legitimate). After split: 4,040 train (2,080 / 1,960), 866 validation (446 / 420), 866 test (446 / 420).

The dataset comes from the UCI Machine Learning Repository *Phishing Websites* ([DOI 10.24432/C51W2X](https://doi.org/10.24432/C51W2X), CC BY 4.0), distributed via Kaggle [`eswarchandt/phishing-website-detector`](https://www.kaggle.com/datasets/eswarchandt/phishing-website-detector) (version 3), which this repository's copy derives from.

## Predicting 3 Sample Profiles

`samples/profiles.csv` holds three profiles with full feature patterns; `class` is used as `true_class`.

| Profile | `true_class` | `predicted_code` | `predicted_label` | `correct` |
| --- | ---: | ---: | --- | --- |
| `Phising32Source` | `-1` | `-1` | Phishing | yes |
| `ISA` | `1` | `1` | Legitimate | yes |
| `phishunt` | `-1` | `1` | Legitimate | no |

The selected model predicts 2 of 3 correctly; `phishunt` is a borderline case misclassified as Legitimate. Each row in `artifacts/predictions.csv` also includes `phishing_score` in 0..1: higher means more confident the profile is phishing (probability of `-1` from `predict_proba`, or a sigmoid of `decision_function` oriented to `-1` for SVM). **Prediction only accepts CSV profiles with 30 features** (`samples/profiles.csv`); the model does not accept raw URLs or extract features in real time.

## Limitations and Notes

- The dataset contains duplicate patterns and conflicting labels (64 conflict patterns); after feature-pattern dedupe and a split without shared patterns, the 95.73% test accuracy is plausible generalization rather than pattern memorization.
- *Seen/unseen* diagnostics were deliberately removed: after dedupe, every test pattern is unseen by construction (ADR 0005).
- **Average precision (mAP)** summarizes the phishing-class precision–recall curve; it complements accuracy and ROC-AUC when classes are imbalanced.
- **Real-time prediction from URLs remains out of scope.** Prediction only receives 30-feature profiles already in a CSV.
- Deliberately scoped out: deep learning (TensorFlow/PyTorch) and web/GUI (Streamlit/Flask). Dependencies are in `pyproject.toml`, including `jupyterlab`, `ipykernel`, and `nbconvert` for the demo notebook; `pytest` is a dev dependency only.
- The legacy `src/pipeline.py` is retired; `src/phishing/` is the single execution path used by CLI, notebook, and tests (ADR 0009).
- `output/laporan.md` is the course report; the development workflow does not modify it unless explicitly asked.

## Documentation

- [`PRD.md`](PRD.md) — specification, success criteria, guardrails, checkpoints.
- [`GLOSSARY.md`](GLOSSARY.md) — domain terms.
- [`docs/adr/`](docs/adr/) — architecture decisions (ADR 0001–0010).
- [`context/project.md`](context/project.md) — project facts and results summary (on-demand).
- [`AGENTS.md`](AGENTS.md) — agent working rules and architecture-graph conventions.
- [`docs/agents/`](docs/agents/) — issue tracker, triage labels, and domain docs conventions.
