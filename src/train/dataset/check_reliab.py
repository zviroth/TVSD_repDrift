import os
import numpy as np

MAT_PATH = {
    "F": "/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/TVSD/monkeyF/THINGS_normMUA.mat",
    "N": "/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/TVSD/monkeyN/THINGS_normMUA.mat",
}

def load_reliab(path: str) -> np.ndarray:
    # まず v7.3 (HDF5) として開く（確実）
    try:
        import h5py
        with h5py.File(path, "r") as f:
            if "reliab" not in f:
                raise KeyError(f"'reliab' not found. Available keys: {list(f.keys())}")
            arr = f["reliab"][()]
        arr = np.array(arr, dtype=np.float64)
        return np.squeeze(arr)
    except Exception as e_h5:
        # HDF5 でなければ従来MATとして読む
        try:
            from scipy.io import loadmat
            m = loadmat(path)
            if "reliab" not in m:
                raise KeyError(f"'reliab' not found. Available keys: {list(m.keys())}")
            arr = np.array(m["reliab"], dtype=np.float64)
            return np.squeeze(arr)
        except Exception as e_scipy:
            raise RuntimeError(
                f"Failed to load {path} with both h5py and scipy.\n"
                f"h5py error: {repr(e_h5)}\n"
                f"scipy error: {repr(e_scipy)}"
            )

def guess_electrode_axis(arr: np.ndarray) -> int:
    a = np.squeeze(arr)
    if a.ndim == 1:
        return 0
    if a.ndim == 2:
        return int(np.argmax(a.shape))
    shapes = list(a.shape)
    cand = [i for i, s in enumerate(shapes) if 500 <= s <= 2000]
    if cand:
        return max(cand, key=lambda i: shapes[i])
    return int(np.argmax(shapes))

def mean_reliability(arr: np.ndarray, electrode_axis: int) -> np.ndarray:
    a = np.squeeze(arr)
    axes = tuple(i for i in range(a.ndim) if i != electrode_axis)
    return np.nanmean(a, axis=axes) if axes else a

def summarize(x: np.ndarray):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    fin = x[np.isfinite(x)]
    if fin.size == 0:
        return {"n_finite": 0}
    return {
        "n_finite": int(fin.size),
        "min": float(np.min(fin)),
        "p01": float(np.percentile(fin, 1)),
        "p10": float(np.percentile(fin, 10)),
        "median": float(np.median(fin)),
        "p90": float(np.percentile(fin, 90)),
        "p99": float(np.percentile(fin, 99)),
        "max": float(np.max(fin)),
        "frac_ge_0p3": float(np.mean(fin >= 0.3)),
    }

def main():
    for monkey, path in MAT_PATH.items():
        print("=" * 80)
        print(f"[{monkey}] {path}")
        if not os.path.exists(path):
            print("  ERROR: file not found")
            continue

        reliab = load_reliab(path)
        ea = guess_electrode_axis(reliab)
        mr = mean_reliability(reliab, electrode_axis=ea)

        print(f"  reliab shape={reliab.shape}, electrode_axis={ea}")
        s = summarize(mr)
        if s.get("n_finite", 0) == 0:
            print("  No finite values in mean reliability.")
            continue

        print("  mean reliability (per electrode) summary:")
        print(f"    n_finite          : {s['n_finite']}")
        print(f"    min/median/max    : {s['min']:.4g} / {s['median']:.4g} / {s['max']:.4g}")
        print(f"    p01/p10/p90/p99   : {s['p01']:.4g} / {s['p10']:.4g} / {s['p90']:.4g} / {s['p99']:.4g}")
        print(f"    fraction >= 0.3   : {s['frac_ge_0p3']:.4f}")

if __name__ == "__main__":
    main()
