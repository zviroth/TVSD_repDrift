#data building
python /Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Dimensionality-and-Connectivity-TVSD/data_loader_from_raw.py


#vec analysis
python -m src.train.utils.analysis_vec 2>&1 | tee /Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/output_vec_sliding_30_10_FN.log

#rdm analysis
python -m src.train.utils.analysis_rdm 2>&1 | tee /Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/output_rdm_sliding_30_10_FN.log

