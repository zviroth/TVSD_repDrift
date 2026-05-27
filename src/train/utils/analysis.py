import os
import numpy as np
import toml

try:
    from src.train.dataset.load_mat import load_mat_file
except ImportError:
    from load_mat import load_mat_file

from src.train.utils.plot import (
        _plot_correlation_analysis,
        PV_tuning_vec_analysis,
        RDM_analysis,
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
        full_reliab = load_mat_file(f'/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/TVSD/monkey{monkey}/THINGS_normMUA_{monkey}.mat')['reliab']
    else:
        raise ValueError(f"Unsupported file type: {data_path}")
    
    logger.info(f"Loaded data from {data_path}. Keys: {list(all_data[0].keys())}, with threshold: {reliab_threshold}. Given monkey ID: {monkey_ID}")
    
    preprocessed_out = []
    for data in all_data:
        #2. extract ROI data and the reliability map
        cfg = toml.load(toml_path)
        index_start, index_end = cfg[f"map_{monkey_ID}"][ROI]
        reliab = full_reliab[:, index_start-1:index_end]
        print("data: ", data.keys())
        ROI_data = data['test_MUA_reps'][:, :, index_start-1:index_end]
        logger.info(f"data of ROI:{ROI} are from {index_start} to {index_end}. sliced data: {reliab.shape}. ROI data: {ROI_data.shape}")

        #3. calculate reliable electrodes map
        mean_reliab = np.mean(reliab, axis=0)  # shape: (n_neurons,)
        logger.info(f"Calculated mean reliability across pairs. Shape: {mean_reliab.shape}")
        channel_mask = mean_reliab >= reliab_threshold
        logger.info(f"sum of electrodes above {reliab_threshold}: {np.sum(channel_mask)}")

        #4. apply mask to the data
        ROI_data_masked = ROI_data[:, :, channel_mask] #repetition, images, electrodes
        ROI_data_masked = np.swapaxes(ROI_data_masked, 0, 1)
        logger.info(f"Applied channel mask to ROI data. Masked data shape: {ROI_data_masked.shape}")

        preprocessed_out.append(ROI_data_masked)

        # _plot_correlation_analysis(
        #     ROI_data_masked,
        #     f"{monkey_ID} {ROI}",
        #     f'/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/correlation_analysis_{monkey_ID}_{ROI}.png'
        # )

    return preprocessed_out


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        force=True,
    )
    from collections import defaultdict
    all_processed_data = defaultdict(dict)
    #task: implement PROPER correction across multiple time windows for PV and TV
    settings = [{'mode':'Spearman', 'subfolder': 'moving_window_n4_per-window-correction', 'split_corr_factor': 1},
                # {'mode':'Spearman', 'subfolder': 'moving_window_n4_global-correction', 'split_corr_factor': 4},
                {'mode':'Pearson', 'subfolder': 'moving_window_n4_per-window-correction', 'split_corr_factor': 1},]
                # {'mode':'Pearson', 'subfolder': 'moving_window_n4_global-correction', 'split_corr_factor': 4}]
    
    for setting in settings:
        logger.info(f"Processing setting: mode={setting['mode']}, subfolder={setting['subfolder']}, split_corr_factor={setting['split_corr_factor']}")
        for monkey in ['F']:
            stim_imgs = load_mat_file("/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/TVSD/stim_imgs_info.mat")
            manual_category = [item['manual_category'] for item in stim_imgs["test_imgs"]]
            for roi in ['V1', 'V4', 'IT']:
                processed_data_path = f"/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/test_data/monkey_{monkey}/2_original_z_score/test_trials_zscore_original.pkl"
                processed_data_path = f"/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/test_data/monkey_{monkey}/all_region_window_mua_monkey{monkey}.pkl"
                # processed_data_path = f'/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/TVSD/monkey{monkey}/THINGS_normMUA_{monkey}.mat'
                processed_data = analyze_fluctuations( #-> it returns the list. for single analysis, (1,) shaped list
                    monkey,
                    ROI=roi,
                    reliab_threshold=0.3,
                    data_path=processed_data_path
                )
                for setting_id, data in enumerate(processed_data):
                    # print(f"[debug] - {np.array(data).shape}") #(100, 30, 157)
                    if monkey not in all_processed_data[setting_id]:
                        all_processed_data[setting_id][monkey] = {}
                    all_processed_data[setting_id][monkey][roi] = data #-> {window_id: {monkeyF: data(reps, image_ids, channels), monkeyN: data}}
                    # print(f"[debug] - roi_to_data_masked[roi]: {all_processed_data}") #{0: {'F': array(... }

            for setting_id, data in all_processed_data.items(): #run analysis for each settings
                print(f"[debug] - setting_id: {setting_id}, keys: {data[monkey].keys(), data.keys()}, data: {np.array(data[monkey]['V1']).shape}")
                #setting_id: 0, keys: (dict_keys(['V1', 'V4', 'IT']), dict_keys(['F'])), data: (100, 30, 332)
                
                PV_tuning_vec_analysis(
                    monkey_ID=monkey,
                    roi_to_data_masked=data[monkey],
                    manual_category=manual_category,
                    mode=setting['mode'],
                    split_corr_factor=setting['split_corr_factor'],
                    save_path=f'/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/{setting["mode"]}-based/{setting["subfolder"]}/tuning_curve_correlation_{monkey}_window{setting_id}.png', #results contain all region outputs
                    # exclude=['Plant', 'Others'],
                )

        for setting_id, data in all_processed_data.items(): #{window_id: {monkeyF: data['V1', 'V4', 'IT'], monkeyN: data['V1', 'V4', 'IT']}}
            print(f"[debug] - window_id: {setting_id} - {data.keys()}")
            RDM_analysis(
                monkey_to_roi_data_masked=data,
                save_path=f'/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/{setting["mode"]}-based/{setting["subfolder"]}/rdm_elapsed_time_FN_window{setting_id}.png',
                roi_order=('V1', 'V4', 'IT'),
                monkey_order=('F', 'N'),
                mode=setting['mode'],
                split_corr_factor=setting['split_corr_factor'],
                n_permutations=1000,
            )
