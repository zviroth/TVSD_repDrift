# RD_analysis

Code for the PV / TV / RDM representational-stability analysis. For the full
motivation, methodology write-up, and results, see
[`docs/stability_analysis.md`](../../docs/stability_analysis.md) — this
README is the practical "what lives where and how do I run it" reference for
this directory specifically.

## Setup: point this codebase at your own machine

Every path used anywhere in `RD_analysis` (data locations, output
directories, the raw TVSD dataset, etc.) is derived from a single file:
**`configs/paths.toml`**. To run this codebase on a new machine, edit only
that file's `project_root` to point at your own copy of the `TVSD_analysis`
project directory — nothing else in this codebase needs to change.
`project_root` is the **parent** of `MUA_analysis/` (this repo), not
`MUA_analysis/` itself. Every other path (`path_config.py`) is derived from
it, e.g. `data_root = {project_root}/Data`.

`project_root` needs to contain:

| Subdirectory | What it is | Files you need to put there |
|---|---|---|
| `MUA_analysis/` | This codebase | (what you were given/cloned) |
| `TVSD/` | Raw TVSD dataset release, from the lab's data share | `stim_imgs_info.mat`, `monkeyF/THINGS_normMUA_F.mat`, `monkeyN/THINGS_normMUA_N.mat` |
| `test_data/` | Raw per-trial MUA data, from the lab's data share (input to `preprocessing/data_loader_from_raw.py`, which also writes its outputs back here) | `monkey_F/test_trials_full_data_monkey_F.pkl`, `monkey_N/test_trials_full_data_monkey_N.pkl`, `monkey_F/1024chns_mapping_20220105.mat`, `monkey_N/1024chns_mapping_20220105.mat` |
| `Data/` | Analysis outputs (figures, result pickles, logs) | Nothing — created automatically by the analysis scripts |
| `Dimensionality-and-Connectivity-TVSD/` | *(optional)* external reference repo | Only needed to run 4 diagnostic scripts in `utils/` (`validate_day_confound.py`, `validate_prestim_artifact.py`, `analysis_within_day_drift.py`, `validate_perimage_leakage.py`) — everything else in `RD_analysis` is self-contained and doesn't need it |

See the comments at the top of `configs/paths.toml` for the same breakdown,
and `path_config.py` for how it's loaded (every script that needs a path
imports that module rather than hardcoding one).

## Directory structure

```
RD_analysis/
├── path_config.py        loads configs/paths.toml - the one file to edit for a new machine
├── pairwise_corr.py     core correlation primitives
├── permutation.py       PV/TV matrices + Mantel permutation test
├── holm_bonferroni.py   multiple-comparisons correction
├── rdm.py                all RDM computation + plotting
├── vec.py                all PV/TV computation + plotting
├── analysis_vec.py      entry point: runs the PV/TV pipeline end-to-end
├── analysis_rdm.py      entry point: runs the RDM pipeline end-to-end
├── analysis.sh           example shell commands for the full pipeline
├── configs/               paths.toml (machine setup) + run-mode TOML configs for analysis_vec.py / analysis_rdm.py
├── utils/                validation & diagnostic tools (see §3.4 of stability_analysis.md)
├── meta/                 ad-hoc/exploratory re-plotting & inspection scripts
└── preprocessing/        standalone data_loader_from_raw.py / make_dummy_mua.py + their trimmed dependencies
```

### Core computation & plotting

| File | Main functions | What it does |
|---|---|---|
| `pairwise_corr.py` | `_pairwise_corr`, `compute_gapwise_correlation_from_repetitions` | Pearson/Spearman/Euclidean correlation between two vectors; builds the gap-wise PV/TV matrices (`pv_mat`, `tuning_mat`) from a `(n_images, n_reps, n_channels)` array. |
| `permutation.py` | `_build_pv_tuning_matrices`, `_time_gap_matrix`, `_slope_from_matrices`, `compute_and_perm_test_vecs` | Builds the repetition-gap matrix and runs the Mantel-style permutation test (slope/Pearson/Spearman) for PV and TV. |
| `holm_bonferroni.py` | `holm_bonferroni_correction` | Step-down Holm–Bonferroni multiple-comparisons correction, given a list of p-values. |
| `rdm.py` | `build_rdms`, `compute_and_compare_rdm`, `permutation_test_on_rdm`, `RDM_analysis`, `correct_and_plot_rdm_analysis` | Everything RDM: builds per-repetition RDMs, compares them across repetitions (`sim_mat`), runs the permutation test, and produces the per-window and null-distribution plots. |
| `vec.py` | `PV_tuning_vec_analysis`, `correct_and_plot_vector_analysis`, plus `_compute_correlation_stats`/`_plot_correlation_analysis` (unused, kept for reference) | Everything PV/TV: computes gap-wise matrices via `pairwise_corr.py`, runs the permutation test via `permutation.py`, and produces the per-ROI PV+TV figure and null-distribution plots. |

### Entry points

| File | What it does |
|---|---|
| `analysis_vec.py` | Loads a sliding-window MUA pickle, applies per-ROI reliability masking, and runs `PV_tuning_vec_analysis` + `correct_and_plot_vector_analysis` for every window. Saves per-window figures plus `analyzed_vec_sum_*.pkl`. |
| `analysis_rdm.py` | Same skeleton as `analysis_vec.py`, but for `RDM_analysis` + `correct_and_plot_rdm_analysis`. Saves per-window figures plus `analyzed_rdm_sum_*.pkl`. |
| `analysis.sh` | Example invocation sequence for the whole pipeline (data build → PV/TV → RDM → synthetic validation → matrix heatmap). |

**Run-mode configuration:** `analysis_vec.py`/`analysis_rdm.py` no longer hardcode `processed_data_path` or any other run parameter. Every run selects a named profile from `configs/analysis_vec_modes.toml` / `configs/analysis_rdm_modes.toml` via `--mode <key>`:

```bash
python -m src.RD_analysis.analysis_vec --mode no_window       # or full_sliding_window, dummy1, dummy2
python -m src.RD_analysis.analysis_rdm --mode no_window       # or full_sliding_window, dummy1
```

Each mode is a self-contained TOML table specifying its own `processed_data_path`, save-path templates, and output-pickle path (all as Python `str.format()` templates) — nothing in the code branches on which mode you picked. Everything that used to apply regardless of which lines were commented in/out (ROIs, reliability threshold, correlation-mode settings, multiple-comparisons correction) now lives in the same TOML's `[global]` table (and `[[vec_settings]]`/`[[rdm_settings]]`), so it's editable without touching the script. Use `--config <path>` to point at a different TOML file entirely. See the comments at the top of each TOML file for the exact schema and available template placeholders.

### `utils/` — validation & diagnostic tools

These exist because the main pipeline initially reported strong "significant drift" even in the pre-stimulus baseline — a physical impossibility that triggered the investigation documented in `docs/stability_analysis.md` §3.4.

| File | What it does |
|---|---|
| `validate_prestim_artifact.py` | Reproduces the PV/TV/RDM permutation tests on raw unnormalized data vs. the real pipeline's normalized data, to check whether the pre-stimulus effect exists before any normalization is applied. |
| `validate_day_confound.py` | Checks whether repetition index is confounded with recording day (chronic-array recordings span multiple days). |
| `validate_perimage_leakage.py` | Demonstrates the now-retired `'per-image'` normalization mode leaking each trial's own evoked-response magnitude into its own normalized baseline. |
| `analysis_within_day_drift.py` | The main diagnostic tool: restricts PV/TV/RDM permutation testing to repetitions from a single recording day, with breakdowns by 64-channel electrode grid and by individual channel. Toggle which sub-analysis runs via the `STEPS_TO_RUN` list near the bottom of the file. |
| `plot_corr_matrix.py` | CLI tool: loads a saved `analyzed_vec_sum_*.pkl` and renders one window's raw `n_reps × n_reps` PV or TV matrix as a heatmap (`--vmin`/`--vmax` for a manual color range). |

### `meta/` — exploratory / ad-hoc scripts

Personal re-plotting and inspection tools built while investigating specific results (`re-plot-vec.py`, `re-plot-rdm.py`, `re-plot-vec-no-window.py`, `re-plot-rdm-no-window.py`, `inspect_single_window.py`, `inspect_day_purity.py`, `inspect_drifting_pairs.py`, `verify_normalization.py`). **These are not part of the reproducible pipeline** — each hardcodes its own input/output paths as module-level constants near the top of the file, meant to be hand-edited before each run rather than driven by CLI arguments. Treat them as scratch tools/examples, not maintained entry points.

One rough edge: `inspect_drifting_pairs.py` imports `pairwise_corr`/`permutation` via `from MUA_analysis.src.RD_analysis...` with no `sys.path` setup of its own — it only works if something else has already put `TVSD_analysis/` (the parent of `MUA_analysis/`) on `sys.path` (e.g. run via `python -m MUA_analysis.src.RD_analysis.meta.inspect_drifting_pairs` from that directory). It fails gracefully otherwise (prints a warning; only the heatmap function is unavailable), so it wasn't touched in this cleanup pass.

### `preprocessing/` — standalone raw-data preprocessing scripts

A self-contained copy of `data_loader_from_raw.py` and `make_dummy_mua.py` from the sibling `Dimensionality-and-Connectivity-TVSD` repo, together with trimmed copies of only the `core`/`data` dependencies they actually use (no train-mode support, no Semedo/RRR path builders, no unused normalization modes — see `preprocessing/README.md` for the full breakdown). Both scripts run as plain standalone scripts from any working directory (`python preprocessing/data_loader_from_raw.py`); no `sys.path` setup or package install needed. Verified end-to-end against the real project data: `data_loader_from_raw.py` reproduces the same output file `analysis_vec.py --mode no_window` already consumes, and `make_dummy_mua.py`'s ground-truth correlation recovery was confirmed exact (target 0.6 → recovered 0.6) after fixing one stale internal import (`src/train/utils/Spearman.py` → `RD_analysis/pairwise_corr.py`, from this project's earlier rename).

## How to run / reproduce each result

Two working directories are both supported for the files below (I added fallback imports so either works): run from **`MUA_analysis/`** (module paths start with `src.RD_analysis...`) or from its **parent directory** (module paths start with `MUA_analysis.src.RD_analysis...`). The examples below assume `MUA_analysis/` as the working directory, matching `analysis.sh`.

**1. Build the sliding-window normalized MUA data** (in the sibling `Dimensionality-and-Connectivity-TVSD` repo):
```bash
python Dimensionality-and-Connectivity-TVSD/data_loader_from_raw.py
```
Produces a pickle like `sliding_norm_ori_window_monkey_F_per-rep-baseline0-100_30_10.pkl`.

**2. Run the main PV/TV and RDM analyses:**
```bash
python -m src.RD_analysis.analysis_vec --mode no_window 2>&1 | tee <log path>
python -m src.RD_analysis.analysis_rdm --mode no_window 2>&1 | tee <log path>
```
`--mode` selects which named profile (and therefore which `processed_data_path`) to use — see "Run-mode configuration" above. Pick the mode matching the pickle you built in step 1 (or add a new mode to the TOML if it's a new data variant). Outputs: per-window PNGs plus `analyzed_vec_sum_*.pkl` / `analyzed_rdm_sum_*.pkl`, at whatever path that mode's `out_pkl` template resolves to.

**3. Reproduce the pre-stimulus-artifact validation** (§3.4 of `stability_analysis.md`):
```bash
python -m src.RD_analysis.utils.validate_prestim_artifact
python -m src.RD_analysis.utils.validate_day_confound
python -m src.RD_analysis.utils.analysis_within_day_drift   # edit STEPS_TO_RUN first to pick which sub-analysis
python src/RD_analysis/utils/validate_perimage_leakage.py   # no __main__ guard — runs everything at import time
```

**4. Synthetic ground-truth validation** (confirms the correlation/permutation-test code itself is correct):
```bash
python Dimensionality-and-Connectivity-TVSD/make_dummy_mua.py \
  --input <sliding-window pickle from step 1> \
  --output <dummy output path> \
  --mode signal_noise --profile --peak-time 70 --half-width 20 \
  --target-pv-corr 0.6 --target-tv-corr 0.6 --drift-strength 0.7 \
  --metric tv --plot-metric-view <path> --plot-corr <path>
```
The `dummy1`/`dummy2` modes in `configs/analysis_vec_modes.toml` (and `dummy1` in `configs/analysis_rdm_modes.toml`) already point at this kind of output by default — run with `--mode dummy1` / `--mode dummy2`, or edit that mode's `processed_data_path` in the TOML if you generated a differently-named dummy file.

**5. Inspect a specific window's raw correlation matrix:**
```bash
python -m src.RD_analysis.utils.plot_corr_matrix \
  --corr_data_path <analyzed_vec_sum_*.pkl from step 2> \
  --window_id 0 --roi V1 --metric pv --vmin 0 --vmax 0.08 \
  --save_path <output path>
```

All five steps (with the exact parameters used in the current investigation) are recorded in `analysis.sh`.

## Recent cleanup (organization + import fixes)

This directory recently absorbed a series of renames (`plot.py`→`vec.py` + RDM functions extracted into `rdm.py`; `Spearman.py`→`pairwise_corr.py`; `multiple_testing.py`→`holm_bonferroni.py`; validation scripts moved into `utils/`). A check of every file's imports found and fixed:

- `vec.py` imported a function (`spearman_trend_test`) that no longer exists after the `pairwise_corr.py` rename — this made the file completely unimportable. Fixed (the import was unused dead code).
- `analysis_vec.py`/`analysis_rdm.py` mixed two incompatible absolute-import conventions, so no single working directory satisfied both. Fixed with fallback imports.
- All four scripts in `utils/` (`analysis_within_day_drift.py`, `validate_day_confound.py`, `validate_perimage_leakage.py`, `validate_prestim_artifact.py`) inserted `MUA_analysis/` itself onto `sys.path`, then imported via the redundant `MUA_analysis.src.RD_analysis...` prefix, which can never resolve from that setup — all four were completely broken. Fixed to `src.RD_analysis...`, matching their own path setup.
- `analysis.sh` and two docstrings still referenced the pre-move `src.train.utils.*` path. Fixed to `src.RD_analysis.*`.

All files in this directory now import cleanly (verified) from either supported working directory.

**Note:** `docs/stability_analysis.md` still refers to some of these files by their old names (`plot.py`, `multiple_testing.py`) in a couple of places — worth a follow-up pass to sync it with this README.

Separately, `analysis_vec.py`/`analysis_rdm.py` were reorganized to load all their hyperparameters (data path, save-path templates, ROIs, thresholds, correlation-mode settings) from the TOML configs in `configs/` instead of hardcoding them with commented-out alternatives in `__main__`, selected via `--mode`. No analysis logic changed — every mode's resolved paths were checked against the exact strings the original hardcoded/commented code would have produced, and the full control flow was dry-run end-to-end with the heavy functions stubbed out to confirm it executes identically. One behavioral note: previously `window_mode=True` was hardcoded regardless of which data-path line was active, which meant the (then-active) no-sliding-window data was actually being written to sliding-window-style output paths — a likely leftover inconsistency. Each mode now consistently uses its own matching output paths instead (`no_window` now saves under `no-window/...`, not `sliding_vecs/...`/`sliding_rdm/...`).

## Open question — needs your call

`utils/` currently holds validation/diagnostic scripts plus one general-purpose plotting tool (`plot_corr_matrix.py`). "Utils" doesn't really describe what's in there — it's specifically the pre-stimulus-artifact investigation tooling. Options:
1. Rename `utils/` → `validation/` (or `diagnostics/`) to describe its actual contents.
2. Move `plot_corr_matrix.py` out to sit alongside `analysis_vec.py`/`analysis_rdm.py` at the top level, since it's a general inspection tool rather than a validation script, leaving `utils/` (renamed or not) purely for the four validation scripts.
3. Leave as-is.

Let me know which you'd like — nothing further has been moved without asking, per your instruction.
