# DAY=$(date +"%-d")
# SUFFIX="th"
# if [[ $DAY == 1 || $DAY == 21 || $DAY == 31 ]]; then SUFFIX="st"
# elif [[ $DAY == 2 || $DAY == 22 ]]; then SUFFIX="nd"
# elif [[ $DAY == 3 || $DAY == 23 ]]; then SUFFIX="rd"
# fi

# DATE=$(date +"%b_${DAY}${SUFFIX}_%H%M")

MONKEY='F'
ROIS=('V1' 'V4' 'IT')
DEVICE='cuda'

BASE="/content/drive/MyDrive/Yu_folder"
RESULT_PATH="${BASE}/Data" #Jan_11th_2311_N_all: monkeyN, Jan_2nd_1241_F_all: monkeyF

RF_SAVE_PATH="${BASE}/Data/RF_estimation/${MONKEY}"
mkdir -p "$RF_SAVE_PATH"
cp "${BASE}"/MUA_analysis/src/RF_infer/RF_inference_indv_colab.sh "${RF_SAVE_PATH}/RF_inference_indv_colab.sh"

MODEL_DIR="${RESULT_PATH}/model_outputs"

for ROI in "${ROIS[@]}"; do

#   MODEL_PATH=$(ls "${MODEL_DIR}/${MONKEY}_${ROI}_"*.pt 2>/dev/null | head -n 1)
#   echo "Using model: $MODEL_PATH"
  MODEL_PATH="${BASE}/Data/Model_results/${MONKEY}"
  PARAMETER_path="${BASE}/Data/HPO_results/${MONKEY}"
  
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
    # --pixperdeg 28.9 #monkey N
done