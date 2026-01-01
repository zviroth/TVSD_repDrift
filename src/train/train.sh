MONKEY='F'
ROIS=('V1' 'V4' 'IT')
DATE='Dec_31st'

BASE="/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis"
SRC="${BASE}/MUA_analysis/src/train/train_neural_model.py"
CONFIG="${BASE}/MUA_analysis/src/train/config/config.toml"
LAYERS_LIST="${BASE}/Data/model_configs/inceptionv1_layers.txt"

LAYER='layer3'

for ROI in "${ROIS[@]}"; do
  DATA_PATH="${BASE}/Data/processed_data/data_${MONKEY}_${ROI}.pkl"
  LOSS_SAVE_PATH="${BASE}/Data/training/loss/${DATE}/loss_figures_${MONKEY}_${ROI}.png"
  SCORE_PATH="${BASE}/Data/training/score/${DATE}/score_${MONKEY}_${ROI}.pkl"
  GRID_PATH="${BASE}/Data/training/grid_results/Dec_30th_use_reliab/params_${MONKEY}_${ROI}.pkl"
  OUTPUT_PATH="${BASE}/Data/training/model_outputs/${DATE}/" #need to add checkpoints name in the program
  LOG_PATH="/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/training/logs/${DATE}/run_${MONKEY}_${ROI}.log"


  mkdir -p "$(dirname "$LOSS_SAVE_PATH")" "$(dirname "$SCORE_PATH")" "$(dirname "$GRID_PATH")" "$OUTPUT_PATH" "$(dirname "$LOG_PATH")"

  python "$SRC" \
    --ROI "$ROI" \
    --monkey_ID "$MONKEY" \
    --data_path "$DATA_PATH" \
    --loss_save_path "$LOSS_SAVE_PATH" \
    --score_path "$SCORE_PATH" \
    --output_path "$OUTPUT_PATH" \
    --config "$CONFIG" \
    --layers_list "$LAYERS_LIST" \
    --layer "$LAYER" \
    --grid_output "$GRID_PATH" \
    --grid_save_epochs 10 \
    --train \
    2>&1 | tee "$LOG_PATH"
    # --use_Oputuna \
    # --train \
    # --grid_search \
    # --grid_debug \
    # --use_CV
done