"""
Relocated here from Dimensionality-and-Connectivity-TVSD/make_dummy_mua.py so
it can run standalone from RD_analysis/preprocessing/. Only change vs. the
original: plot_dummy_pv_tv_correlation_over_time's import of
compute_gapwise_correlation_from_repetitions now points at its current
location (RD_analysis/pairwise_corr.py) instead of the old, since-renamed
src/train/utils/Spearman.py. Everything else, including this docstring's
references to permutation.py/Spearman.py below (both now under RD_analysis/,
one directory up from this file), is unchanged from the original.

Dummy MUA generator for validating the PV / TV computation code itself
(src/train/utils/permutation.py, Spearman.py, in ../MUA_analysis) against
data with a KNOWN ground-truth correlation, rather than eyeballing real data.

Recap of what PV and TV mean in this codebase, for response[rep, image, channel]:
  PV(image, rep_i, rep_j) = Pearson corr ACROSS CHANNELS of
                             response[rep_i, image, :] vs response[rep_j, image, :]
  TV(channel, rep_i, rep_j) = Pearson corr ACROSS IMAGES of
                               response[rep_i, :, channel] vs response[rep_j, :, channel]

Two modes:
  'random': pure i.i.d. noise, no structure at all. PV and TV should both
      come out ~0 for every window - a null/no-effect check.
  'signal_noise': response = A[image] + B[channel] + noise[rep, image, channel].
      A[image] is added identically to every channel of that image, on every
      repetition -> a channel-constant offset, so PV (a within-image,
      across-channel comparison) is exactly invariant to it, but it's what
      makes a channel's response pattern across images reproducible, i.e.
      drives TV. B[channel] is the mirror image: image-constant, invisible
      to TV, but what makes the channel-wise pattern for a given image
      reproducible across repetitions, i.e. drives PV. Because each only
      touches one metric, target_pv_corr and target_tv_corr can be set
      INDEPENDENTLY in the same dataset:
          E[PV] = sigma_B^2 / (sigma_B^2 + noise_std^2) = target_pv_corr
          E[TV] = sigma_A^2 / (sigma_A^2 + noise_std^2) = target_tv_corr
      Exact in population expectation (A/B are each rescaled to their exact
      target sample std after drawing, removing the dominant finite-sample
      bias source); the pipeline's own averaging across all images/channels
      per gap lands very close to the target.

--profile: instead of a flat target correlation, use a raised-cosine (Hann)
bump over the sliding-window time axis - baseline_corr outside
[peak_time - half_width, peak_time + half_width], smooth rise to exactly
peak_corr (= --target-pv-corr / --target-tv-corr) at peak_time, smooth fall
back to baseline_corr at the edges. Computed per-window from that window's
own midpoint time (region_windows[1]), so PV/TV are still flat WITHIN a
window across image/electrode pairs - only the per-window target varies.
Since each window in the input pkl is generated independently (no smooth
continuity in time is modeled), the raised-cosine only controls the WIDTH
of the per-window random draw, not its literal value - so single raw
(image, channel) traces will NOT reliably trace out a clean bump by eye
(see plot_dummy_pv_tv_correlation_over_time below for the check that does).

Three outputs, all optional:
  --plot-metric-view (with --metric pv|tv): a raw-trace plot for explaining
      the data layout to someone else - 'pv' fixes one random image and
      shows a few random channels (what PV for that image is computed
      from); 'tv' fixes one random channel and shows a few random images
      (what TV for that channel is computed from). NOTE: this cannot show
      the correlation itself by eye - correlation is a comparison BETWEEN
      REPETITIONS of the whole channel-vector (PV) or image-vector (TV), not
      something visible in any single cell's own trace.
  --plot-corr: the definitive check - x=window time, y=the ACTUAL computed
      PV/TV correlation for that window, via the real pipeline's own
      correlation function (compute_gapwise_correlation_from_repetitions).
      Uses all channels/images in the dummy file, not analysis_vec.py's
      reliability-filtered subset (that's tied to a separate project's
      config.toml/reliab file) - since every channel is equally "reliable"
      by construction here, this only changes sample size/noise, not the
      expected value.

Usage (--input is only used as a template for shape/structure - ALL of
test_MUA_reps is replaced):

  python make_dummy_mua.py --input <path> --output <path> --mode random

  python make_dummy_mua.py --input <path> --output <path> --mode signal_noise \\
      --profile --peak-time 70 --half-width 20 \\
      --target-pv-corr 0.6 --target-tv-corr 0.6 \\
      --metric pv --plot-metric-view <path> --plot-corr <path>
"""
from __future__ import annotations

import argparse
import copy
import pickle
from pathlib import Path

import numpy as np


def _rho_to_sigma(rho: float, noise_std: float) -> float:
    if not (0.0 <= rho < 1.0):
        raise ValueError(f"target correlation must be in [0, 1), got {rho}")
    if rho == 0.0:
        return 0.0
    return noise_std * np.sqrt(rho / (1.0 - rho))


def _generate_signal_noise_mua(
    rng: np.random.Generator,
    n_reps: int,
    n_images: int,
    n_channels: int,
    target_pv_corr: float,
    target_tv_corr: float,
    noise_std: float,
    signal_scale: np.ndarray | None = None,
) -> np.ndarray:
    """response = A[image] + B[channel] + noise[rep, image, channel]; see
    module docstring. A and B are rescaled to their exact target sample std
    after drawing - since each is reused across every rep/image or
    rep/channel comparison (unlike noise, drawn fresh per cell and averaging
    out on its own), any gap between their realized and target sample
    variance would otherwise be a persistent bias in every PV/TV value.

    signal_scale, if given, is a length-n_reps array multiplying the shared
    A+B template per repetition - used to simulate drift (see make_dummy_mua)."""
    sigma_a = _rho_to_sigma(target_tv_corr, noise_std)  # drives TV
    sigma_b = _rho_to_sigma(target_pv_corr, noise_std)  # drives PV

    a = rng.standard_normal(n_images)
    a = (a - a.mean()) / a.std() * sigma_a if sigma_a > 0 else np.zeros(n_images)
    b = rng.standard_normal(n_channels)
    b = (b - b.mean()) / b.std() * sigma_b if sigma_b > 0 else np.zeros(n_channels)
    noise = rng.standard_normal((n_reps, n_images, n_channels)) * noise_std
    #if you extract the image1, then all channels are extracted, and they are made with sigma_b, so it will have the target correlation

    shared = a[None, :, None] + b[None, None, :]  # the one shared template every repetition starts from
    if signal_scale is not None:
        shared = shared * signal_scale[:, None, None]  # shrink that template rep-by-rep to simulate drift

    return shared + noise


def _profile_corr(t: float, peak_time: float, half_width: float, peak_corr: float, baseline_corr: float) -> float:
    """Raised-cosine (Hann) bump: baseline_corr for |t-peak_time| >= half_width,
    smooth rise to exactly peak_corr at t=peak_time, smooth fall back to
    exactly baseline_corr at the edges."""
    dist = abs(t - peak_time)
    if dist >= half_width:
        return baseline_corr
    bump = 0.5 * (1.0 + np.cos(np.pi * dist / half_width))  # 1 at dist=0, 0 at dist=half_width
    return baseline_corr + bump * (peak_corr - baseline_corr)


def _window_time(item: dict) -> float:
    """Representative time (ms) for one sliding-window item: the midpoint of
    region_windows[1]'s (start, end) - pre-stimulus sliding windows in this
    codebase use the same (start, end) for every region, so region 1 (V1) is
    as good a representative as any."""
    s, e = item["region_windows"][1]
    return 0.5 * (s + e)


def _find_peak_window_idx(data: list[dict], peak_time: float) -> int:
    """The single window whose midpoint is closest to peak_time - shared by
    drift placement AND correlation-peak reporting, so both always agree on
    which window "the peak" means. Ties (peak_time exactly between two window
    midpoints) go to the earlier window, since min() keeps the first-seen
    minimum and windows are iterated in increasing-time order."""
    return min(range(len(data)), key=lambda i: abs(_window_time(data[i]) - peak_time))


def make_dummy_mua(
    input_path: Path,
    output_path: Path,
    seed: int = 0,
    mode: str = "random",
    target_pv_corr: float = 0.5,
    target_tv_corr: float = 0.5,
    noise_std: float = 1.0,
    pv_profile: dict | None = None,
    tv_profile: dict | None = None,
    drift_strength: float | None = None,
    peak_time: float = 70.0,
) -> Path:
    """pv_profile / tv_profile, if given, are dicts of {peak_time, half_width,
    peak_corr, baseline_corr} (see _profile_corr) - when set, they REPLACE the
    flat target_pv_corr / target_tv_corr with a value computed per-item from
    that window's own time (_window_time). Only used by mode='signal_noise'.

    drift_strength, if given, simulates simple degradation WITHIN the single
    window nearest peak_time: the shared PV/TV signal shrinks linearly across
    that window's own repetitions, from full strength at repetition 0 down to
    (1 - drift_strength) at the last repetition - so later repetitions
    correlate less with earlier ones, even though every OTHER window stays flat."""
    rng = np.random.default_rng(seed)

    with input_path.open("rb") as f:
        data = pickle.load(f)

    # find the single window closest to peak_time, since drift is only applied there
    peak_idx = _find_peak_window_idx(data, peak_time) if drift_strength is not None else None

    dummy = []
    for idx, item in enumerate(data):
        new_item = copy.deepcopy(item)
        mua = np.asarray(new_item["test_MUA_reps"])
        n_reps, n_images, n_channels = mua.shape

        if mode == "random":
            new_mua = rng.standard_normal(mua.shape)
        elif mode == "signal_noise":
            item_pv_corr = target_pv_corr if pv_profile is None else _profile_corr(_window_time(item), **pv_profile)
            item_tv_corr = target_tv_corr if tv_profile is None else _profile_corr(_window_time(item), **tv_profile)
            # linearly shrink the shared signal from rep 0 to the last rep, only in the peak window
            signal_scale = np.linspace(1.0, 1.0 - drift_strength, n_reps) if idx == peak_idx else None
            new_mua = _generate_signal_noise_mua(
                rng, n_reps, n_images, n_channels,
                target_pv_corr=item_pv_corr, target_tv_corr=item_tv_corr, noise_std=noise_std,
                signal_scale=signal_scale,
            )
        else:
            raise ValueError(f"Unknown mode: {mode!r}. Use 'random' or 'signal_noise'.")

        new_item["test_MUA_reps"] = new_mua.astype(mua.dtype, copy=False)
        dummy.append(new_item)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as f:
        pickle.dump(dummy, f)

    return output_path


def _plot_raw_value_series(dummy_path: Path, save_path: Path, series: list[tuple[int, int]], title_suffix: str) -> Path:
    """Shared drawing routine: one subplot per (image, channel) pair in
    `series`, x = window time, every repetition drawn as a faint grey line,
    mean-across-repetitions in bold red. Shows the data was generated
    correctly (right scale, no NaNs, right time range) - NOT the PV/TV
    correlation itself, which is a cross-channel/cross-image comparison
    between repetitions, invisible in any single cell's own trace."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with Path(dummy_path).open("rb") as f:
        data = pickle.load(f)

    times = [_window_time(item) for item in data]
    order = sorted(range(len(data)), key=lambda i: times[i])
    times_sorted = [times[i] for i in order]
    n_reps = np.asarray(data[0]["test_MUA_reps"]).shape[0]

    fig, axes = plt.subplots(len(series), 1, figsize=(7, 1.8 * len(series)), sharex=True, squeeze=False)
    axes = axes[:, 0]

    for ax, (img, ch) in zip(axes, series):
        line = np.stack([np.asarray(data[i]["test_MUA_reps"])[:, img, ch] for i in order], axis=1)
        for rep in range(n_reps):
            ax.plot(times_sorted, line[rep, :], color="gray", alpha=0.3, linewidth=1)
        ax.plot(times_sorted, line.mean(axis=0), color="tab:red", linewidth=2, label="mean across reps")
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_ylabel(f"img={img}\nch={ch}", fontsize=8)

    axes[0].legend(fontsize=7, loc="upper right")
    axes[-1].set_xlabel("window time (ms)")
    fig.suptitle(f"Dummy MUA raw values vs window time - one line per repetition ({title_suffix})", fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=140)
    plt.close(fig)
    return save_path


def plot_dummy_metric_view(dummy_path: Path, save_path: Path, metric: str,
                            n_series: int = 5, plot_seed: int | None = None) -> Path:
    """metric='pv': ONE random image, `n_series` random channels - what PV
    for that image is computed from. metric='tv': ONE random channel,
    `n_series` random images - what TV for that channel is computed from
    (still can't be used to see the correlation itself by eye - see
    plot_dummy_pv_tv_correlation_over_time for that).

    save_path gets a _pv or _tv suffix inserted automatically, so the same
    base path can be reused for both metrics without collisions.

    plot_seed=None (default) picks a fresh random image/channel EVERY call -
    deliberately not tied to the data-generation seed. Pass plot_seed for a
    reproducible choice."""
    if metric not in ("pv", "tv"):
        raise ValueError(f"metric must be 'pv' or 'tv', got {metric!r}")

    with Path(dummy_path).open("rb") as f:
        data = pickle.load(f)
    n_reps, n_images, n_channels = np.asarray(data[0]["test_MUA_reps"]).shape
    rng = np.random.default_rng(plot_seed)

    if metric == "pv":
        fixed_image = int(rng.integers(n_images))
        varying = rng.choice(n_channels, size=n_series, replace=False)
        series = [(fixed_image, int(ch)) for ch in varying]
        label = f"image={fixed_image}"
    else:
        fixed_channel = int(rng.integers(n_channels))
        varying = rng.choice(n_images, size=n_series, replace=False)
        series = [(int(img), fixed_channel) for img in varying]
        label = f"channel={fixed_channel}"

    save_path = Path(save_path)
    save_path = save_path.with_stem(f"{save_path.stem}_{metric}")
    return _plot_raw_value_series(dummy_path, save_path, series, f"{Path(dummy_path).name}, {label}")


def plot_dummy_pv_tv_correlation_over_time(dummy_path: Path, save_path: Path, corr_mode: str = "Pearson",
                                            peak_time: float | None = None) -> Path:
    """The definitive check, not an eyeballed proxy: x = window time, y = the
    ACTUAL computed PV/TV correlation for that window, using the SAME core
    function (compute_gapwise_correlation_from_repetitions) the real
    pipeline's PV_tuning_vec_analysis calls internally to get its "Observed
    PV/Tuning mean" line - directly comparable to (though not laid out
    identically as) analysis_vec.py's own per-window plots, which put
    repetition GAP on the x-axis for one window at a time, not time across
    windows. Each window's per-gap values are averaged into one number here
    since the dummy data's target correlation is constant across gaps.

    Uses ALL channels/images in the dummy file, without analysis_vec.py's
    reliability-based channel filtering (tied to a separate project's
    config.toml/reliab file) - since every channel is equally "reliable" by
    construction in this synthetic data, that only changes sample size/noise,
    not the expected value.

    peak_time, if given, is marked with a vertical line at the SAME window
    make_dummy_mua's drift_strength would target (via _find_peak_window_idx)
    - so "the peak window" is never ambiguous between the two, even when
    peak_time falls exactly between two window midpoints."""
    try:
        from MUA_analysis.src.RD_analysis.pairwise_corr import compute_gapwise_correlation_from_repetitions
    except ImportError:
        try:
            from src.RD_analysis.pairwise_corr import compute_gapwise_correlation_from_repetitions
        except ImportError:
            import os
            import sys
            # Bootstrap: this file lives 1 level under RD_analysis/
            # (preprocessing/), so add RD_analysis/ to sys.path to import the
            # plain, top-level path_config for MUA_ANALYSIS_ROOT.
            sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            import path_config
            sys.path.insert(0, path_config.MUA_ANALYSIS_ROOT)
            from src.RD_analysis.pairwise_corr import compute_gapwise_correlation_from_repetitions

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with Path(dummy_path).open("rb") as f:
        data = pickle.load(f)

    times, pv_means, tv_means = [], [], []
    for item in data:
        roi_data = np.transpose(np.asarray(item["test_MUA_reps"]), (1, 0, 2))  # (images, reps, channels)
        gaps, pv_vals_by_gap, tuning_vals_by_gap, pv_mean_by_gap, tuning_mean_by_gap, _, _ = \
            compute_gapwise_correlation_from_repetitions(roi_data, mode=corr_mode)
        nonzero_gaps = [g for g in gaps if g > 0]
        pv_means.append(np.nanmean([pv_mean_by_gap[g] for g in nonzero_gaps]))
        tv_means.append(np.nanmean([tuning_mean_by_gap[g] for g in nonzero_gaps]))
        times.append(_window_time(item))

    # resolve "the peak window" with the exact same rule drift uses, before sorting reorders indices
    peak_window_time = _window_time(data[_find_peak_window_idx(data, peak_time)]) if peak_time is not None else None

    order = np.argsort(times)
    times = np.asarray(times)[order]
    pv_means = np.asarray(pv_means)[order]
    tv_means = np.asarray(tv_means)[order]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(times, pv_means, "o-", color="tab:blue", label="PV correlation")
    ax.plot(times, tv_means, "o-", color="tab:orange", label="TV correlation")
    ax.axhline(0, color="black", linewidth=0.5)
    if peak_window_time is not None:
        ax.axvline(peak_window_time, color="tab:red", linestyle="--", linewidth=1,
                   label=f"peak/drift window (mid={peak_window_time:.0f}ms)")
    ax.set_xlabel("window time (ms)")
    ax.set_ylabel(f"{corr_mode} correlation (mean across repetition gaps)")
    ax.set_title(f"Computed PV/TV correlation vs window time\n({Path(dummy_path).name})", fontsize=10)
    ax.legend()
    plt.tight_layout()

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=140)
    plt.close(fig)
    return save_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create dummy MUA pickle with random or ground-truth-known PV/TV correlation structure."
    )
    parser.add_argument("--input", required=True, type=Path, help="Path to the processed MUA pickle to copy structure from.")
    parser.add_argument("--output", required=True, type=Path, help="Path to write the dummy pickle.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducible dummy values.")
    parser.add_argument(
        "--mode", choices=["random", "signal_noise"], default="random",
        help="'random': pure i.i.d. noise, PV and TV should both read ~0. "
             "'signal_noise': target_pv_corr and target_tv_corr set independently in the same dataset.",
    )
    parser.add_argument("--target-pv-corr", type=float, default=0.5, help="Target PV (across-channel) correlation.")
    parser.add_argument("--target-tv-corr", type=float, default=0.5, help="Target TV (across-image) correlation.")
    parser.add_argument("--noise-std", type=float, default=1.0, help="Noise standard deviation for 'signal_noise' mode.")
    parser.add_argument(
        "--profile", action="store_true",
        help="Instead of one flat target correlation, use a raised-cosine bump over the sliding-window "
             "time axis peaking at --peak-time (see module docstring).",
    )
    parser.add_argument("--peak-time", type=float, default=70.0, help="Profile peak time in ms (used with --profile).")
    parser.add_argument("--half-width", type=float, default=20.0,
                         help="Profile half-width in ms - e.g. peak-time=70, half-width=20 -> "
                              "elevated correlation across [50, 90] (used with --profile).")
    parser.add_argument("--baseline-corr", type=float, default=0.0,
                         help="Profile baseline correlation outside the bump (used with --profile).")
    parser.add_argument(
        "--drift-strength", type=float, default=None,
        help="If given, simulate simple degradation ONLY in the window nearest --peak-time: the "
             "shared PV/TV signal shrinks linearly across that window's repetitions, from full "
             "strength at repetition 0 to (1 - drift-strength) at the last repetition.",
    )

    parser.add_argument("--metric", choices=["pv", "tv"], default=None,
                         help="If given (with --plot-metric-view), save the raw-trace explainer view for "
                              "this metric - 'pv': one random image, several random channels; "
                              "'tv': one random channel, several random images.")
    parser.add_argument("--plot-metric-view", type=Path, default=None,
                         help="Output path for --metric's plot (a _pv or _tv suffix is added automatically).")
    parser.add_argument("--plot-n-series", type=int, default=5, help="Number of channels/images shown for --metric.")
    parser.add_argument("--plot-seed", type=int, default=None,
                         help="Seed for --metric's random choice, for reproducibility. Omit for a fresh "
                              "random choice every run (default).")
    parser.add_argument(
        "--plot-corr", type=Path, default=None,
        help="If given, save the definitive check: x=window time, y=the ACTUAL computed PV/TV "
             "correlation for that window (via the real pipeline's own correlation function).",
    )
    args = parser.parse_args()

    pv_profile = tv_profile = None
    if args.profile:
        common = dict(peak_time=args.peak_time, half_width=args.half_width, baseline_corr=args.baseline_corr)
        pv_profile = dict(peak_corr=args.target_pv_corr, **common)
        tv_profile = dict(peak_corr=args.target_tv_corr, **common)

    out = make_dummy_mua(
        args.input, args.output, seed=args.seed, mode=args.mode,
        target_pv_corr=args.target_pv_corr, target_tv_corr=args.target_tv_corr,
        noise_std=args.noise_std, pv_profile=pv_profile, tv_profile=tv_profile,
        drift_strength=args.drift_strength, peak_time=args.peak_time,
    )
    print(f"Saved dummy MUA to {out}")

    if args.metric is not None and args.plot_metric_view is not None:
        plot_path = plot_dummy_metric_view(
            out, args.plot_metric_view, metric=args.metric,
            n_series=args.plot_n_series, plot_seed=args.plot_seed,
        )
        print(f"Saved {args.metric} raw-trace view to {plot_path}")

    if args.plot_corr is not None:
        mark_peak_time = args.peak_time if (args.profile or args.drift_strength is not None) else None
        plot_path = plot_dummy_pv_tv_correlation_over_time(out, args.plot_corr, peak_time=mark_peak_time)
        print(f"Saved computed PV/TV correlation plot to {plot_path}")


if __name__ == "__main__":
    main()
