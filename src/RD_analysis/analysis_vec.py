import os
import numpy as np
import toml
import pickle
from collections import defaultdict
try:
    from src.train.dataset.load_mat import load_mat_file
except ImportError:
    try:
        from MUA_analysis.src.train.dataset.load_mat import load_mat_file
    except ImportError:
        from load_mat import load_mat_file

try:
    from MUA_analysis.src.RD_analysis.vec import (
        _plot_correlation_analysis,
        PV_tuning_vec_analysis,
        correct_and_plot_vector_analysis,
    )
except ImportError:
    from src.RD_analysis.vec import (
        _plot_correlation_analysis,
        PV_tuning_vec_analysis,
        correct_and_plot_vector_analysis,
    )

try:
    from MUA_analysis.src.RD_analysis.rdm import (
        RDM_analysis,
        correct_and_plot_rdm_analysis,
    )
except ImportError:
    from src.RD_analysis.rdm import (
        RDM_analysis,
        correct_and_plot_rdm_analysis,
    )

try:
    from MUA_analysis.src.RD_analysis import path_config
except ImportError:
    from src.RD_analysis import path_config

import logging
logger = logging.getLogger(__name__)


def analyze_fluctuations(monkey_ID, ROI=None, reliab_threshold=0.3, data_path=None, toml_path=path_config.CHANNEL_MAP_TOML_PATH):

    #0. Load all normalized data
    if data_path.lower().endswith('.mat'): #for single analysis
        all_data = [load_mat_file(data_path)]
        full_reliab = all_data[0]['reliab']
    elif data_path.lower().endswith('.pkl'): #time window shifting analysis
        import pickle
        with open(data_path, 'rb') as f:
            all_data = pickle.load(f)
        full_reliab = load_mat_file(f"{path_config.TVSD_ROOT}/monkey{monkey}/THINGS_normMUA_{monkey}.mat")['reliab']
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
        #     f"/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis_validated/correlation_analysis_{monkey_ID}_{ROI}.png"
        # )

    return preprocessed_out


if __name__ == "__main__":
    import argparse

    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument(
        "--config",
        default=os.path.join(os.path.dirname(__file__), "configs", "analysis_vec_modes.toml"),
        help="Path to the mode-config TOML file.",
    )
    pre_args, _ = pre_parser.parse_known_args()

    full_cfg = toml.load(pre_args.config)
    valid_modes = [k for k in full_cfg.keys() if k not in ("global", "vec_settings")]

    parser = argparse.ArgumentParser(
        description="Run the PV/TV stability analysis pipeline.",
        parents=[pre_parser],
    )
    parser.add_argument(
        "--mode", required=True, choices=valid_modes,
        help="Which data-mode profile to run (a top-level key in --config).",
    )
    args = parser.parse_args()

    global_cfg = full_cfg["global"]
    global_cfg = {
        k: (v.format(**path_config.PATHS) if isinstance(v, str) else v)
        for k, v in global_cfg.items()
    }
    vec_settings = full_cfg["vec_settings"]
    mode_cfg = full_cfg[args.mode]

    stim_imgs = load_mat_file(global_cfg["stim_imgs_path"])

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        force=True,
    )

    analyzed_vec_sums = []
    all_processed_data = defaultdict(dict)
    window_size = mode_cfg["window_size"]
    step_size = mode_cfg["step_size"]
    if "dummy" in mode_cfg:
        dummy_tag = mode_cfg["dummy_tag"]
    else:
        dummy_tag = ""

    for setting in vec_settings:
        logger.info(f"Processing setting: mode={setting.keys}")
        for monkey, norm_mode in mode_cfg["monkeys"]:

            processed_data_path = mode_cfg["processed_data_path"].format(
                monkey=monkey, norm_mode=norm_mode, window_size=window_size, step_size=step_size,
                **path_config.PATHS,
            )

            manual_category = [item['manual_category'] for item in stim_imgs["test_imgs"]]
            for roi in global_cfg["rois"]:
                processed_data = analyze_fluctuations( #-> it returns the list. for single analysis, (1,) shaped list
                    monkey,
                    ROI=roi,
                    reliab_threshold=global_cfg["reliab_threshold"],
                    data_path=processed_data_path,
                    toml_path=global_cfg["channel_map_toml_path"],
                )
                for window_id, data in enumerate(processed_data): #data: (100, 30, 157)
                    if monkey not in all_processed_data[window_id]:
                        all_processed_data[window_id][monkey] = {}
                    all_processed_data[window_id][monkey][roi] = data #-> {window_id: {monkeyF: data(reps, image_ids, channels), monkeyN: data}}
                    # print(f"[debug] - roi_to_data_masked[roi]: {all_processed_data}") #{0: {'F': array(... }

            pv_results = []
            tv_results = []

            #2. calculate all statistics
            for window_id, data in all_processed_data.items(): #run analysis for each settings, #{window_id: {monkeyF: data['V1', 'V4', 'IT'], monkeyN: data['V1', 'V4', 'IT']}}
                print(f"[debug] - window_id: {window_id}, keys: {data[monkey].keys(), data.keys()}, data: {np.array(data[monkey]['V1']).shape}")
                #window_id: 0, keys: (dict_keys(['V1', 'V4', 'IT']), dict_keys(['F'])), data: (100, 30, 332)
                
                save_path = mode_cfg["save_path"].format(
                    monkey=monkey, norm_mode=norm_mode, dummy_tag=dummy_tag,
                    window_size=window_size, step_size=step_size, window_id=window_id,
                    **path_config.PATHS,
                ) #results contain all region outputs

                pv_stats, tv_stats, analyzed_vec_sum = PV_tuning_vec_analysis( #return 3 rois for each
                    monkey_ID=monkey,
                    roi_to_data_masked=data[monkey],
                    manual_category=manual_category,
                    mode=setting['vec_mode'],
                    vec_metric=setting['vec_metric'],
                    save_path=save_path,
                    # exclude=['Plant', 'Others'],
                )
                pv_results.append(pv_stats)
                tv_results.append(tv_stats)
                analyzed_vec_sums.append({'stats': [pv_stats, tv_stats],'result': analyzed_vec_sum, 'norm_mode': norm_mode, 'monkey': monkey, 'setting': setting, 'window_id': window_id})
                
            #3. conduct multiple statistical comparison correction and plot -> save only last window plot

            save_path_pv = mode_cfg["save_path_pv"].format(
                monkey=monkey, norm_mode=norm_mode, dummy_tag=dummy_tag,
                window_size=window_size, step_size=step_size, vec_mode=setting["vec_mode"],
                **path_config.PATHS,
            )
            save_path_tv = mode_cfg["save_path_tv"].format(
                monkey=monkey, norm_mode=norm_mode, dummy_tag=dummy_tag,
                window_size=window_size, step_size=step_size, vec_mode=setting["vec_mode"],
                **path_config.PATHS,
            )

            correct_and_plot_vector_analysis(
                pv_results,
                rois=tuple(global_cfg["rois"]),
                monkey_ID=monkey,
                save_path=save_path_pv,
                mode=setting['vec_mode'],
                vec_type='PV',
                exclude_set=[],
                multi_p_correction=global_cfg["multi_p_correction"],
                original_p_threshold=global_cfg["original_p_threshold"],
                norm_mode=norm_mode,
            )

            correct_and_plot_vector_analysis(
                tv_results,
                rois=tuple(global_cfg["rois"]),
                monkey_ID=monkey,
                save_path=save_path_tv,
                mode=setting['vec_mode'],
                vec_type='TV',
                exclude_set=[],
                multi_p_correction=global_cfg["multi_p_correction"],
                original_p_threshold=global_cfg["original_p_threshold"],
                norm_mode=norm_mode
            )

    out_pkl = mode_cfg["out_pkl"].format(
        window_size=window_size, step_size=step_size, dummy_tag=dummy_tag, norm_mode=norm_mode,
        **path_config.PATHS,
    )

    with open(out_pkl, 'wb') as f:
        pickle.dump(analyzed_vec_sums, f)
    logger.info(f"Saved analyzed_vec_sum to {out_pkl}")