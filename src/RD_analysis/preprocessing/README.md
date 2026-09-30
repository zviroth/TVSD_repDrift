# preprocessing

A standalone copy of the two raw-data preprocessing scripts from
`Dimensionality-and-Connectivity-TVSD`, together with only the dependencies
they actually use, so they can be run directly from here without needing the
rest of that repository on `sys.path`.

## Contents

```
preprocessing/
├── data_loader_from_raw.py   entry point: raw MUA -> normalized, region-averaged .pkl
├── make_dummy_mua.py         entry point: synthetic ground-truth MUA generator (see script docstring)
├── core/                     trimmed CONFIG/runtime facade (monkey/channel/z-score resolution)
│   ├── constants.py
│   ├── config.py
│   └── runtime.py
└── data/
    └── databuilder.py        trimmed DataBuilder (raw loading + the 3 normalization modes actually used)
```

`core/` and `data/` are trimmed copies of `Dimensionality-and-Connectivity-TVSD/core/` and
`Dimensionality-and-Connectivity-TVSD/data/databuilder.py`, keeping only what
`data_loader_from_raw.py` and `make_dummy_mua.py` call. Each trimmed file's docstring
lists exactly what was dropped (train-mode support, Semedo/RRR path builders, the
trial-matrix-building `DataManager`, `TrainDataBuilder`, unused normalization modes) and
points back at the original file if a future script here needs any of it back.
**Function bodies that were kept are unchanged from the originals** — this was a
dependency-extraction pass, not a rewrite.

`make_dummy_mua.py` has one real code change: `plot_dummy_pv_tv_correlation_over_time`
imported `compute_gapwise_correlation_from_repetitions` from the old
`src/train/utils/Spearman.py`, which no longer exists after this project's earlier
rename to `RD_analysis/pairwise_corr.py`. That import now uses the same
try/absolute-import / try/relative-import / sys.path-fallback pattern used
elsewhere in `RD_analysis`, so it resolves correctly regardless of which
directory you run from.

## How to run

Both scripts work as plain standalone scripts — run directly, from any working directory:

```bash
python /path/to/RD_analysis/preprocessing/data_loader_from_raw.py

python /path/to/RD_analysis/preprocessing/make_dummy_mua.py \
  --input <sliding-window pickle from data_loader_from_raw.py> \
  --output <dummy output path> \
  --mode signal_noise --target-pv-corr 0.6 --target-tv-corr 0.6
```

This works because Python adds a script's own containing directory to `sys.path[0]`
when you run it directly (`python path/to/script.py`), so the sibling `core`/`data`
packages here resolve regardless of your current working directory.

Both were verified end-to-end against the real project data as part of this
extraction: `data_loader_from_raw.py` reproduced the same
`no_sliding_window_ori_window_monkey_F_per-rep-baseline0-100.pkl` output structure
as running the original in `Dimensionality-and-Connectivity-TVSD`, and
`make_dummy_mua.py --mode signal_noise --target-pv-corr 0.6 --target-tv-corr 0.6
--plot-corr ...` recovered a correlation of exactly 0.6, confirming the fixed
import resolves to the correct, working function.

**Output paths are unchanged from the originals** — both scripts still write to the
same `test_data/...` locations as before relocation. That root is no longer
hardcoded, though: it now comes from `../path_config.py` (`TEST_DATA_ROOT`,
loaded from `../configs/paths.toml`) — see the "Setup" section of
[`../README.md`](../README.md) to point it at your own machine.
