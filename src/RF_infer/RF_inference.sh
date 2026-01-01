

# RF_save_path='/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/RF_estimation'
# MONKEY_NAME='F'
# ROI='v1'
# LAYERS='mixed3b'

# data_filename='/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/processed_data/data_F_v1.pkl'
# parameter_path='/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/training/grid_results/params_F_v1.pkl'
# train_score_path='/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/training/score/score_F_v1.pkl'
# model_path='/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/training/loss/saved/long/F_v1.pt'
# device='mps'


# python -m RF_infer.RF_inference \
#   --RF_save_path $RF_save_path \
#   --monkey_names $MONKEY_NAME \
#   --roi_names $ROI \
#   --layers $LAYERS \
#   --data_path $data_filename \
#   --parameter_path $parameter_path \
#   --train_score_path $train_score_path \
#   --model_path $model_path \
#   --device $device \
#   --seed 0 \
#   --pixperdeg 25.92 \
#   --stim_size 500 \
#   --mask_size 128 \
#   --shift_x 0 \
#   --shift_y 0 \


MONKEY='F'
ROIS=('V1' 'V4' 'IT')
DATE='Dec_31st'
LAYERS='mixed3b'
BASE="/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis"
RF_SAVE_PATH="${BASE}/Data/RF_estimation/${DATE}"
DEVICE='mps'

mkdir -p "$RF_SAVE_PATH"

MODEL_DIR="${BASE}/Data/training/model_outputs/${DATE}"

for ROI in "${ROIS[@]}"; do

  MODEL_PATH=$(ls "${MODEL_DIR}/${MONKEY}_${ROI}_"*.pt 2>/dev/null | head -n 1)
  echo "Using model: $MODEL_PATH"
  
  python -m RF_infer.RF_inference \
    --RF_save_path "$RF_SAVE_PATH" \
    --monkey_names "$MONKEY" \
    --roi_names "$ROI" \
    --data_path "${BASE}/Data/processed_data/data_${MONKEY}_${ROI}.pkl" \
    --parameter_path "${BASE}/Data/training/grid_results/Dec_30th_use_reliab/params_${MONKEY}_${ROI}.pkl" \
    --train_score_path "${BASE}/Data/training/score/${DATE}/score_${MONKEY}_${ROI}.pkl" \
    --model_path "$MODEL_PATH" \
    --device "$DEVICE" \
    --seed 0 \
    --pixperdeg 25.92 \
    --stim_size 500 \
    --mask_size 128 \
    --shift_x 0 \
    --shift_y 0
done





