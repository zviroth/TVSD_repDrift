# DAY=$(date +"%-d")
# SUFFIX="th"
# if [[ $DAY == 1 || $DAY == 21 || $DAY == 31 ]]; then SUFFIX="st"
# elif [[ $DAY == 2 || $DAY == 22 ]]; then SUFFIX="nd"
# elif [[ $DAY == 3 || $DAY == 23 ]]; then SUFFIX="rd"
# fi

# DATE=$(date +"%b_${DAY}${SUFFIX}_%H%M")

MONKEY='F'
ROIS=('IT')
DEVICE='cuda'

# BASE="/content/drive/MyDrive/Yu_folder" #/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/MUA_analysis
BASE="/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis" #for local environment
RESULT_PATH="${BASE}/Data" #Jan_11th_2311_N_all: monkeyN, Jan_2nd_1241_F_all: monkeyF

for ROI in "${ROIS[@]}"; do
  for array_ID in "array0"; do

    #for summary folder
    # MODEL_PATH="${BASE}/Data/Model_results/${MONKEY}"
    # PARAMETER_path="${BASE}/Data/HPO_results/${MONKEY}"

    #for specific day training result
    # MODEL_PATH="/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/Result_from_colab/model_outputs/original_decay/${array_ID}"
    # PARAMETER_path="/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/Result_from_colab/grid_results"

    MODEL_PATH="/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/Mar_28th_2347/training/model_outputs" #need to add checkpoints name in the program
    PARAMETER_path="/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/Mar_28th_2347/training/grid_results"
    
    #create saving directory
    RF_SAVE_PATH="${BASE}/Data/RF_estimation/${MONKEY}/Result_from_colab/per-array-Optuna/${array_ID}"
    mkdir -p "$RF_SAVE_PATH"
    cp "${BASE}"/MUA_analysis/src/RF_infer/RF_inference_indv_colab.sh "${RF_SAVE_PATH}/RF_inference_indv_colab.sh"
    
    python -m RF_infer.RF_inference_indv \
      --RF_save_path "$RF_SAVE_PATH" \
      --monkey_ID "$MONKEY" \
      --ROI "$ROI" \
      --data_path "${BASE}/Data/processed_data/data_${MONKEY}_${ROI}.pkl" \
      --parameter_path $PARAMETER_path \
      --model_path "$MODEL_PATH" \
      --device "$DEVICE" \
      --seed 0 \
      --stim_size 500 \
      --mask_size 128 \
      --shift_x 100 \
      --shift_y 100
  done
done