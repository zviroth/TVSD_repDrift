"""
CONFIG facade needed by data_loader_from_raw.py / make_dummy_mua.py, trimmed
from Dimensionality-and-Connectivity-TVSD/core/config.py to test-mode only.

Dropped vs. the original (unused by these two scripts): train-mode / n_bins
support, is_train_mode(), get_n_groups(), cv_outer/inner_splits,
n_permutations. See the original file if you need those back.
"""
from __future__ import annotations
from pathlib import Path
import functools
import numpy as np
from scipy.io import loadmat
from . import constants


@functools.lru_cache(maxsize=None)
def _load_mapping(monkey_name: str) -> np.ndarray:
    """Load the per-monkey 1024-channel mapping (MATLAB 1-based -> Python 0-based), cached by monkey name."""
    mat_path = constants.BASE_DIR / monkey_name / constants.LOGICAL_TO_PHYSICAL_MAPPING_FILENAME
    print(f"[loading] channel mapping for {monkey_name} from: {mat_path}")
    mat = loadmat(mat_path)
    mapping = mat["mapping"].flatten() - 1  # 1-based MATLAB -> 0-based Python
    return mapping


class CONFIG:
    """Resolves the data path for one (monkey, z-score index) pair and
    exposes the channel mapping / physical ROI labels. Test-mode only."""

    def __init__(self, monkey_name: str, zscore_index: int):
        if monkey_name not in constants.ROIS_PHYSICAL_BY_MONKEY:
            raise ValueError(f"Monkey name '{monkey_name}' is not recognized. - {list(constants.ROIS_PHYSICAL_BY_MONKEY)}")
        if zscore_index not in constants.VALID_ZSCORE_INDICES:
            raise ValueError(f"Z-score index '{zscore_index}' must be one of {sorted(constants.VALID_ZSCORE_INDICES)}.")

        z_folder = constants.ZSCORE_INFO[zscore_index][1]
        data_path = constants.BASE_DIR / monkey_name / z_folder
        print(f"[data path] {data_path}")
        data_path.mkdir(parents=True, exist_ok=True)

        self.mapping = _load_mapping(monkey_name)

        self.monkey_name = monkey_name
        self.zscore_code = zscore_index
        self.data_path = data_path
        self.need_mapping = True

        self.main_data_file_path = data_path / constants.MAIN_DATA_FILES[zscore_index]

        print(f"[configured] {monkey_name}, Z-Score = '{constants.ZSCORE_INFO[zscore_index][0]}'")

    def get_monkey_name(self):
        return self.monkey_name

    def get_mapping(self):
        return self.mapping

    def get_data_path(self):
        return self.data_path

    def get_zscore_title(self):
        return constants.ZSCORE_INFO[self.zscore_code][0]

    def get_zscore_code(self):
        return self.zscore_code

    def get_main_data_file_path(self):
        return self.main_data_file_path

    def get_rois(self):
        rois = constants.ROIS_PHYSICAL_BY_MONKEY[self.monkey_name]
        if self.need_mapping:
            return rois[self.mapping]
        return rois
