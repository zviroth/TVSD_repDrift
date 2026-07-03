import os
import numpy as np
import toml
import pickle
from collections import defaultdict
try:
    from src.train.dataset.load_mat import load_mat_file
except ImportError:
    from load_mat import load_mat_file

from src.train.utils.plot import (
        _plot_correlation_analysis,
        PV_tuning_vec_analysis,
        RDM_analysis,
        correct_and_plot_rdm_analysis,
        correct_and_plot_vector_analysis,
    )

import logging
logger = logging.getLogger(__name__)


def analyze_fluctuations(monkey_ID, ROI=None, reliab_threshold=0.3, data_path=None, toml_path='/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/MUA_analysis/src/train/config/config.toml'):

    #0. Load all normalized data
    if data_path.lower().endswith('.mat'): #for single analysis
        all_data = [load_mat_file(data_path)]
        full_reliab = all_data[0]['reliab']
    elif data_path.lower().endswith('.pkl'): #time window shifting analysis
        import pickle
        with open(data_path, 'rb') as f:
            all_data = pickle.load(f)
        full_reliab = load_mat_file(f"/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/TVSD/monkey{monkey}/THINGS_normMUA_{monkey}.mat")['reliab']
    else:
        raise ValueError(f"Unsupported file type: {data_path}")
    
    logger.info(f"Loaded data from {data_path}. Keys: {list(all_data[0].keys())}, with threshold: {reliab_threshold}. Given monkey ID: {monkey_ID}")
    
    preprocessed_out = []
    for data in all_data:
        #2. extract ROI data and the reliability map
        cfg = toml.load(toml_path)
        index_start, index_end = cfg[f"map_{monkey_ID}"][ROI]
        reliab = full_reliab[:, index_start-1:index_end]
        ROI_data = data['test_MUA_reps'][:, :, index_start-1:index_end]
        logger.info(f"data of ROI:{ROI} are from {index_start} to {index_end}. sliced data: {reliab.shape}. ROI data: {ROI_data.shape}")

        #3. calculate reliable electrodes map
        mean_reliab = np.mean(reliab, axis=0)  # shape: (n_neurons,)
        logger.info(f"Calculated mean reliability across pairs. Shape: {mean_reliab.shape}")
        channel_mask = mean_reliab >= reliab_threshold
        logger.info(f"sum of electrodes above {reliab_threshold}: {np.sum(channel_mask)}, shape: {channel_mask.shape}")
        
        if monkey_ID == 'N' and ROI == 'V1':
            channel_mask[0:64] = False  # Remove the first 64 electrodes
            logger.info(f"Manually remove the first array: 0-63: sum is {np.sum(channel_mask)}")  # +1 for 1-based indexing

        #4. apply mask to the data
        ROI_data_masked = ROI_data[:, :, channel_mask] #repetition, images, electrodes
        ROI_data_masked = np.swapaxes(ROI_data_masked, 0, 1)
        logger.info(f"Applied channel mask to ROI data. Masked data shape: {ROI_data_masked.shape}")

        preprocessed_out.append(ROI_data_masked)

        # _plot_correlation_analysis(
        #     ROI_data_masked,
        #     f"{monkey_ID} {ROI}",
        #     f"/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/correlation_analysis_{monkey_ID}_{ROI}.png"
        # )

    return preprocessed_out


if __name__ == "__main__":

    # /Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/test_data/monkey_F/custom_window_mua_monkey_F.pkl
    stim_imgs = load_mat_file("/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/TVSD/stim_imgs_info.mat")
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        force=True,
    )
    
    rdm_settings = [
                    {"rdm_compare_mode": "euclidean", "rdm_metric": "Pearson", 'rdm_mode': 'Spearman'}, 
                    {"rdm_compare_mode": "Spearman", "rdm_metric": "Pearson", 'rdm_mode': 'Spearman'},
                    {"rdm_compare_mode": "euclidean", "rdm_metric": "euclidean", 'rdm_mode': 'Spearman'},
                    {"rdm_compare_mode": "Spearman", "rdm_metric": "euclidean", 'rdm_mode': 'Spearman'}
                    ]
    
    analyzed_vec_sums = []
    analyzed_rdm_sums = []
    all_processed_data = defaultdict(dict)
    window_size = 30
    step_size = 10

    for setting in rdm_settings:
        logger.info(f"Processing setting: mode={setting.keys}")
        # for monkey, norm_mode in [('F', 'per-rep'), ('N', 'per-rep')]:
        for monkey, norm_mode in [('F', 'per-image'), ('N', 'per-image')]:

            # processed_data_path = f"/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/test_data/monkey_{monkey}/sliding_window_mua_monkey_{monkey}_{norm_mode}_{window_size}_{step_size}.pkl"
            processed_data_path = f"/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/test_data/monkey_{monkey}/full_sliding_window_mua_monkey_{monkey}_{norm_mode}_{window_size}_{step_size}.pkl"
            
            # processed_data_path = f"/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/test_data/monkey_{monkey}/original_mua_monkey_{monkey}_{norm_mode}.pkl"

            #Dummy: 
            # processed_data_path = "/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/test_data/monkey_F/full_sliding_window_DUMMY_30_10.pkl"
            
            
            manual_category = [item['manual_category'] for item in stim_imgs["test_imgs"]]
            for roi in ['V1', 'V4', 'IT']:
                processed_data = analyze_fluctuations( #-> it returns the list. for single analysis, (1,) shaped list
                    monkey,
                    ROI=roi,
                    reliab_threshold=0.3,
                    data_path=processed_data_path
                )
                for window_id, data in enumerate(processed_data): #data: (100, 30, 157)
                    if monkey not in all_processed_data[window_id]:
                        all_processed_data[window_id][monkey] = {}
                    all_processed_data[window_id][monkey][roi] = data #-> {window_id: {monkeyF: data(reps, image_ids, channels), monkeyN: data}}
                    # print(f"[debug] - roi_to_data_masked[roi]: {all_processed_data}") #{0: {'F': array(... }

            rdm_results = []

            #2. calculate all statistics
            for window_id, data in all_processed_data.items(): #run analysis for each settings, #{window_id: {monkeyF: data['V1', 'V4', 'IT'], monkeyN: data['V1', 'V4', 'IT']}}
                print(f"[debug] - window_id: {window_id}, keys: {data[monkey].keys(), data.keys()}, data: {np.array(data[monkey]['V1']).shape}")
                #window_id: 0, keys: (dict_keys(['V1', 'V4', 'IT']), dict_keys(['F'])), data: (100, 30, 332)
                
                rdm_stats, analyzed_rdm_sum = RDM_analysis(
                    monkey_to_roi_data_masked=data,
                    save_path=f"/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/sliding_rdm/{window_size}_{step_size}/rdm_{monkey}_{norm_mode}_window{window_id}_{setting['rdm_metric']}_{setting['rdm_compare_mode']}_{setting['rdm_mode']}.png",
                    # save_path=f"/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/no-window/rdm/{monkey}_{norm_mode}_window{window_id}_{setting['rdm_metric']}_{setting['rdm_compare_mode']}_{setting['rdm_mode']}.png",
                    rois=('V1', 'V4', 'IT'),
                    monkey_order=(monkey), #it doesn't matter in current code
                    mode=setting['rdm_mode'], #-> between metric and all time gap
                    n_permutations=1000,
                    rdm_metric=setting['rdm_metric'], #-> among all PVs: ['Pearson', 'Spearman', 'Euclidean']
                    rdm_compare_mode=setting['rdm_compare_mode'], #among all RDM matrices: ['Pearson', 'Spearman', 'Euclidean']
                )
                rdm_results.append(rdm_stats)
                analyzed_rdm_sums.append({'result': rdm_stats, 'monkey': monkey, 'norm_mode': norm_mode, 'setting': setting, 'window_id': window_id, 'analyzed_rdm_sum': analyzed_rdm_sum})

            #3. conduct multiple statistical comparison correction and plot -> save only last window plot
            correct_and_plot_rdm_analysis(
                rdm_results, 
                save_path=f"/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/sliding_rdm/{window_size}_{step_size}/perm/rdm_perm_{monkey}_{norm_mode}_window{window_id}_{setting['rdm_metric']}_{setting['rdm_compare_mode']}_{setting['rdm_mode']}.png", 
                # save_path=f"/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/no-window/rdm/perm/rdm_perm_{monkey}_{norm_mode}_window{window_id}_{setting['rdm_metric']}_{setting['rdm_compare_mode']}_{setting['rdm_mode']}.png",
                mode=setting['rdm_mode'], 
                monkey_order=(monkey), 
                rois=("V1", "V4", "IT"),
                rdm_compare_mode=setting['rdm_compare_mode'], #To decide right-tail or left-tail: [euclidean, Spearman, Pearson]
                multi_p_correction=False,
                original_p_threshold=0.05,
                norm_mode=norm_mode,
               )   
    
    out_pkl = f'/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/sliding_rdm/analyzed_rdm_sum_per_image_{window_size}_{step_size}_FN.pkl'
    # out_pkl = f'/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/no-window/rdm/analyzed_rdm_sum_FN.pkl'
    os.makedirs(os.path.dirname(out_pkl), exist_ok=True)
    with open(out_pkl, 'wb') as f:
        pickle.dump(analyzed_rdm_sums, f)
    logger.info(f"Saved analyzed_rdm_sum to {out_pkl}")