MONKEY='F'
ROI='V1'   # ←ここだけ変えればOK

BASE="/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis"
SRC="${BASE}/MUA_analysis/src/train/train_neural_model.py"
CONFIG="${BASE}/MUA_analysis/src/train/config/config.toml"
LAYERS_LIST="${BASE}/Data/model_configs/inceptionv1_layers.txt"

LAYER='layer3'

DATA_PATH="${BASE}/Data/processed_data/data_${MONKEY}_${ROI}.pkl"
LOSS_SAVE_PATH="${BASE}/Data/training/loss/debug/loss_figures_${MONKEY}_${ROI}.png"
SCORE_PATH="${BASE}/Data/training/score/debug/score_${MONKEY}_${ROI}.pkl"
GRID_PATH="${BASE}/Data/training/grid_results/Dec_29th/params_${MONKEY}_${ROI}.pkl"
# GRID_PATH='/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/training/grid_results/exp/params_F_v1_2.pkl'
OUTPUT_PATH="${BASE}/Data/training/model_outputs/debug/"

LOG_PATH="${BASE}/Data/training/logs/debug/run_${MONKEY}_${ROI}.log"

mkdir -p "$(dirname "$LOSS_SAVE_PATH")" "$(dirname "$SCORE_PATH")" "$OUTPUT_PATH" "$(dirname "$LOG_PATH")"

python "$SRC" \
  --ROI V1 \
  --monkey_ID F \
  --data_path "$DATA_PATH" \
  --loss_save_path "$LOSS_SAVE_PATH" \
  --score_path "$SCORE_PATH" \
  --output_path "$OUTPUT_PATH" \
  --config "$CONFIG" \
  --layers_list "$LAYERS_LIST" \
  --layer "$LAYER" \
  --grid_output "$GRID_PATH" \
  --grid_save_epochs 2 \
  --train \
  2>&1 | tee "$LOG_PATH"
