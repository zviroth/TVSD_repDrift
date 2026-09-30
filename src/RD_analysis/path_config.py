"""
Central path configuration, loaded once from configs/paths.toml.

To point this codebase at a different machine/directory layout, edit ONLY
configs/paths.toml's `project_root` - every script under RD_analysis that
needs a path derives it from this module instead of hardcoding it.
"""
import os
import toml

_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "paths.toml")


def _resolve(raw: dict) -> dict:
    """Resolve the {key}-style cross-references in configs/paths.toml (e.g.
    mua_analysis_root = "{project_root}/MUA_analysis") via repeated
    str.format() passes, until nothing changes. Order-independent: handles
    chains (a value referencing a value that itself references another)
    regardless of the order keys are defined in the TOML file."""
    resolved = dict(raw)
    for _ in range(len(resolved)):
        changed = False
        for key, value in resolved.items():
            if isinstance(value, str) and "{" in value:
                new_value = value.format(**resolved)
                if new_value != value:
                    resolved[key] = new_value
                    changed = True
        if not changed:
            break
    return resolved


# Fully-resolved {name: absolute_path} dict - also usable directly as the
# extra kwargs for any mode-config .format() call (str.format() silently
# ignores kwargs a given template doesn't reference).
PATHS = _resolve(toml.load(_CONFIG_PATH)["paths"])

PROJECT_ROOT = PATHS["project_root"]
MUA_ANALYSIS_ROOT = PATHS["mua_analysis_root"]
DATA_ROOT = PATHS["data_root"]
TEST_DATA_ROOT = PATHS["test_data_root"]
TVSD_ROOT = PATHS["tvsd_root"]
CHANNEL_MAP_TOML_PATH = PATHS["channel_map_toml_path"]

# Fixed location within this repo (not machine-specific, so not in
# paths.toml): the trimmed core/data packages that used to be imported from
# the external Dimensionality-and-Connectivity-TVSD repo now live here.
# sys.path.insert(0, PREPROCESSING_ROOT) makes `core`/`data` resolve as
# top-level packages from there, same as the external repo used to provide.
PREPROCESSING_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "preprocessing")
