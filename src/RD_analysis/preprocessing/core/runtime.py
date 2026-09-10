"""
Runtime facade needed by data_loader_from_raw.py / make_dummy_mua.py, trimmed
from Dimensionality-and-Connectivity-TVSD/core/runtime.py.

Dropped vs. the original: .paths (core/paths.py's Semedo/RRR/dim-corr path
builders) and .data_manager (data/data_manager/*.py's trial-matrix builder) -
neither script nor DataBuilder calls into either, so both were left out here
rather than reproduced unused. See the original core/runtime.py, core/paths.py
and data/data_manager/ if a future script under this directory needs them.
"""
from .config import CONFIG


class RUNTIME:
    def __init__(self):
        self._cfg = None
        self._monkey_name = None
        self._z_score_index = None

    @property
    def cfg(self):
        return self._cfg

    @property
    def monkey_name(self):
        return self._monkey_name

    @property
    def z_score_index(self):
        return self._z_score_index

    def update(self, monkey_name: str, z_score_index: int):
        self._monkey_name = monkey_name
        self._z_score_index = z_score_index
        self._cfg = CONFIG(monkey_name, z_score_index)


runtime = RUNTIME()
