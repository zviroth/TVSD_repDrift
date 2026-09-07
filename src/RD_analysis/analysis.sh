#data building
python /Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Dimensionality-and-Connectivity-TVSD/data_loader_from_raw.py


#vec analysis (--mode selects a profile from configs/analysis_vec_modes.toml: full_sliding_window, no_window, dummy1, dummy2)
python -m src.RD_analysis.analysis_vec --mode no_window 2>&1 | tee /Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis_validated/output_vec_sliding_30_10_FN.log

#rdm analysis (--mode selects a profile from configs/analysis_rdm_modes.toml: full_sliding_window, no_window, dummy1)
python -m src.RD_analysis.analysis_rdm --mode no_window 2>&1 | tee /Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis_validated/output_rdm_sliding_30_10_FN.log

#making dummy synthetic designed data
python /Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Dimensionality-and-Connectivity-TVSD/make_dummy_mua.py \
  --input "/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/test_data/monkey_F/inspect_data/sliding_norm_ori_window_monkey_F_per-rep-baseline0-100_30_10.pkl" \
  --output "/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/test_data/monkey_F/0-100_sliding_window_DUMMY_signal_noise_profile_peak70_pv06_tv06_30_10.pkl" \
  --mode signal_noise --profile --peak-time 70 --half-width 20 \
  --target-pv-corr 0.6 --target-tv-corr 0.6 --baseline-corr 0.0 --seed 0 \
  --metric tv \
  --plot-metric-view "/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/test_data/monkey_F/0-100_sliding_window_DUMMY_signal_noise_profile_peak70_pv06_tv06_30_10_view.png" \
  --plot-n-series 5 \
  --plot-corr "/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/test_data/monkey_F/0-100_sliding_window_DUMMY_signal_noise_profile_peak70_pv06_tv06_30_10_corr.png" \
  --drift-strength 0.7

# visual matrix inspection
python -m src.RD_analysis.utils.plot_corr_matrix \
  --corr_data_path "/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/sliding_vecs/analyzed_vec_sum_30_10_FN.pkl" \
  --window_id 0 --roi V1 --metric pv --vmin 0 --vmax 0.08 \
  --save_path "/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/corr_mat_inspection/test_corr_matrix_pv.png"