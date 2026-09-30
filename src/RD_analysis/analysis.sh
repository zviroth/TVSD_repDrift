
# To point this pipeline at your own machine, edit configs/paths.toml's
# `project_root` (nothing in this script itself is machine-specific). Run
# from the MUA_analysis/ directory.

#data building
python src/RD_analysis/preprocessing/data_loader_from_raw.py

vec_mode="full_sliding_window"  # options: full_sliding_window, full_sliding_window_evoked_norm, etc... (please check the config file in configs/analysis_vec_modes.toml for all options)
rdm_mode="full_sliding_window"  # options: full_sliding_window, full_sliding_window_evoked_norm, etc... (please check the config file in configs/analysis_vec_modes.toml for all options)

#vec analysis (--mode selects a profile from configs/analysis_vec_modes.toml: full_sliding_window, no_window, dummy1, dummy2)
python -m src.RD_analysis.analysis_vec --mode $vec_mode 2>&1 | tee Data/analysis_validated/output_vec_sliding_30_10_FN.log

#rdm analysis (--mode selects a profile from configs/analysis_rdm_modes.toml: full_sliding_window, no_window, dummy1)
python -m src.RD_analysis.analysis_rdm --mode $rdm_mode 2>&1 | tee Data/analysis_validated/output_rdm_sliding_30_10_FN.log

#making dummy synthetic designed data
# python src/RD_analysis/preprocessing/make_dummy_mua.py \
#   --input "preprocessed_data/monkey_F/inspect_data/sliding_norm_ori_window_monkey_F_per-rep-baseline0-100_30_10.pkl" \
#   --output ""preprocessed_data/monkey_F/0-100_sliding_window_DUMMY_signal_noise_profile_peak70_pv06_tv06_30_10.pkl" \
#   --mode signal_noise --profile --peak-time 70 --half-width 20 \
#   --target-pv-corr 0.6 --target-tv-corr 0.6 --baseline-corr 0.0 --seed 0 \
#   --metric tv \
#   --plot-metric-view "preprocessed_data/monkey_F/0-100_sliding_window_DUMMY_signal_noise_profile_peak70_pv06_tv06_30_10_view.png" \
#   --plot-n-series 5 \
#   --plot-corr "preprocessed_data/monkey_F/0-100_sliding_window_DUMMY_signal_noise_profile_peak70_pv06_tv06_30_10_corr.png" \
#   --drift-strength 0.7

# visual matrix inspection
# python -m src.RD_analysis.utils.plot_corr_matrix \
#   --corr_data_path "Data/analysis/sliding_vecs/analyzed_vec_sum_30_10_FN.pkl" \
#   --window_id 0 --roi V1 --metric pv --vmin 0 --vmax 0.08 \
#   --save_path "Data/analysis/corr_mat_inspection/test_corr_matrix_pv.png"