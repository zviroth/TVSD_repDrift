"""
Constants needed by data_loader_from_raw.py / make_dummy_mua.py, trimmed from
Dimensionality-and-Connectivity-TVSD/core/constants.py.

Dropped vs. the original (unused by these two scripts): train-mode fields
(TRAIN_*, DEFAULT_N_BINS, ANALYSIS_TYPES*), RRR/Semedo/plot directory names,
DEFAULT_CV_*_SPLITS / DEFAULT_N_PERMS, MONKEY_N_DROP_PHYSICAL,
REGION_NAME_TO_ID. See the original file if you need those back.
"""
from __future__ import annotations
import os
import sys
from pathlib import Path
from typing import Final, Dict, Tuple
import numpy as np

# Bootstrap: this file lives 2 levels under RD_analysis/ (preprocessing/core/),
# so add RD_analysis/ to sys.path to import the plain, top-level path_config.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import path_config

MONKEY_N = "monkey_N"
MONKEY_F = "monkey_F"
MONKEYS = [MONKEY_N, MONKEY_F]

BASE_DIR: Final[Path] = Path(path_config.TEST_DATA_ROOT)
LOGICAL_TO_PHYSICAL_MAPPING_FILENAME: Final[str] = "1024chns_mapping_20220105.mat"

NUM_CHANNELS: Final[int] = 1024              # Total electrodes in the array
NUM_REPETITIONS: Final[int] = 30             # Repetitions per stimulus (test set)

VALID_ZSCORE_INDICES = {1, 2, 3, 4, 5}

ZSCORE_INFO: Dict[int, Tuple[str, str]] = {
    1: ("No Z-Score",                         "1_without_z_score"),
    2: ("Original Z-Score",                   "2_original_z_score"),
    3: ("Z-Score per Electrode (global)",     "3_z_score_per_electrode_over_all_days"),
    4: ("Z-Score per Electrode + Repetition", "4_z_score_per_electrode_and_repetition"),
    5: ("Z-Score per image",                  "5_z_score_per_image"),
}

MAIN_DATA_FILES: Dict[int, str] = {
    1: "test_trials_full_data.pkl",
    2: "test_trials_zscore_original.pkl",
    3: "test_trials_zscore_global.pkl",
    4: "test_trials_zscore_per_repetition.pkl",
    5: "test_trials_zscore_per_image.pkl",
}

REGION_ID_TO_NAME: Dict[int, str] = {1: "V1", 2: "V4", 3: "IT"}

# Default (non-sliding) region windows, per the TVSD article's evoked window.
# data_loader_from_raw.py normally overrides these per-call with its own
# region_windows dict; this is only the fallback used when one isn't given.
REGION_WINDOWS: Dict[int, Tuple[int, int]] = {
    1: (125, 225),  # V1
    2: (150, 250),  # V4
    3: (175, 275),  # IT
}


def _build_rois_from_physical_by_monkey() -> Dict[str, np.ndarray]:
    """Per-channel region labels (1=V1, 2=V4, 3=IT), in PHYSICAL electrode order."""
    def physical_rois_monkey_n() -> np.ndarray:
        rois = np.zeros(NUM_CHANNELS, dtype=int)
        rois[:512]    = 1  # V1
        rois[512:768] = 2  # V4
        rois[768:]    = 3  # IT
        return rois

    def physical_rois_monkey_f() -> np.ndarray:
        rois = np.zeros(NUM_CHANNELS, dtype=int)
        rois[:512]    = 1  # V1
        rois[512:832] = 3  # IT
        rois[832:]    = 2  # V4
        return rois

    return {
        MONKEY_F: physical_rois_monkey_f(),
        MONKEY_N: physical_rois_monkey_n(),
    }


ROIS_PHYSICAL_BY_MONKEY = _build_rois_from_physical_by_monkey()
