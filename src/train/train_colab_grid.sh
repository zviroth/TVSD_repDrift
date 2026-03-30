DAY=$(date +"%-d")
SUFFIX="th"
if [[ $DAY == 1 || $DAY == 21 || $DAY == 31 ]]; then SUFFIX="st"
elif [[ $DAY == 2 || $DAY == 22 ]]; then SUFFIX="nd"
elif [[ $DAY == 3 || $DAY == 23 ]]; then SUFFIX="rd"
fi

DATE=$(date +"%b_${DAY}${SUFFIX}_%H%M")
DATE="Mar_28th_2347"

MONKEY='F'
# ROIS=('V1' 'V4' 'IT')
ROIS=('IT')
# FIXED_LAYERS=('conv2d1' 'conv2d2' 'mixed3a' 'mixed3b' 'mixed4a' 'mixed4b' 'mixed4c' 'mixed4d' 'mixed4e' 'mixed5a' 'mixed5b')
FIXED_LAYERS=('mixed5a' 'mixed5b')

# BASE="/content/drive/MyDrive/Yu_folder" #/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/MUA_analysis
BASE="/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis" #for local environment
SRC="${BASE}/MUA_analysis/src/train/train_neural_model.py"
CONFIG="${BASE}/MUA_analysis/src/train/config/config.toml"
LAYERS_LIST="${BASE}/Data/model_configs/inceptionv1_layers.txt"

# 1. [GridSearch] HPO for each ROI, arrays are treated together for efficincy
# for ROI in "${ROIS[@]}"; do
#     DATA_PATH="${BASE}/Data/processed_data/data_${MONKEY}_${ROI}.pkl"
#     LOSS_SAVE_PATH="${BASE}/Data/${DATE}/training/loss/loss_figures_${MONKEY}_${ROI}.png"
#     SCORE_PATH="${BASE}/Data/${DATE}/training/score/score_${MONKEY}_${ROI}.pkl"
#     GRID_PATH="${BASE}/Data/${DATE}/training/grid_results/params_${MONKEY}_${ROI}.pkl"
#     OUTPUT_PATH="${BASE}/Data/${DATE}/training/model_outputs/" #need to add checkpoints name in the program
#     LOG_PATH="${BASE}/Data/${DATE}/training/logs/run_${MONKEY}_${ROI}_HPO.log"

#     mkdir -p "$(dirname "$LOSS_SAVE_PATH")" "$(dirname "$SCORE_PATH")" "$(dirname "$GRID_PATH")" "$OUTPUT_PATH" "$(dirname "$LOG_PATH")"

#     python "$SRC" \
#         --ROI "$ROI" \
#         --monkey_ID "$MONKEY" \
#         --data_path "$DATA_PATH" \
#         --loss_save_path "$LOSS_SAVE_PATH" \
#         --score_path "$SCORE_PATH" \
#         --output_path "$OUTPUT_PATH" \
#         --config "$CONFIG" \
#         --layers_list "$LAYERS_LIST" \
#         --grid_output "$GRID_PATH" \
#         --use_grid_search \
#         --train_per_array \
#         --train_on_good_neurons \
#         --fixed_layer 'ALL' \
#         --reliab_threshold 0.3 \
#         2>&1 | tee "$LOG_PATH"
#         # --manual_parameter_json "${BASE}/Data/comaprison_best_params/top_params_array_1.json" \
# done

# 2. [Optuna] HPO for each ROI, arrays are treated together for efficincy
for ROI in "${ROIS[@]}"; do
    for FIX_LAYER in "${FIXED_LAYERS[@]}"; do
        DATA_PATH="${BASE}/Data/processed_data/data_${MONKEY}_${ROI}.pkl"
        LOSS_SAVE_PATH="${BASE}/Data/${DATE}/training/loss/loss_figures_${MONKEY}_${ROI}.png"
        SCORE_PATH="${BASE}/Data/${DATE}/training/score/score_${MONKEY}_${ROI}.pkl"
        GRID_PATH="${BASE}/Data/${DATE}/training/grid_results/params_${MONKEY}_${ROI}.pkl"
        OUTPUT_PATH="${BASE}/Data/${DATE}/training/model_outputs/" #need to add checkpoints name in the program
        LOG_PATH="${BASE}/Data/${DATE}/training/logs/run_${MONKEY}_${ROI}_train.log"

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
            --grid_output "$GRID_PATH" \
            --use_Optuna \
            --train_per_array \
            --train \
            --fixed_layer "$FIX_LAYER" \
            --reliab_threshold 0.3 \
            --train_on_good_neurons \
            2>&1 | tee "$LOG_PATH"
    done
done

# 3. Training on each ROI, each layer = num_of_ROIs * num_of_layers * num_of_arrays
# for ROI in "${ROIS[@]}"; do
#     for FIX_LAYER in "${FIXED_LAYERS[@]}"; do
#         DATA_PATH="${BASE}/Data/processed_data/data_${MONKEY}_${ROI}.pkl"
#         LOSS_SAVE_PATH="${BASE}/Data/${DATE}/training/loss/loss_figures_${MONKEY}_${ROI}.png"
#         SCORE_PATH="${BASE}/Data/${DATE}/training/score/score_${MONKEY}_${ROI}.pkl"
#         GRID_PATH="${BASE}/Data/${DATE}/training/grid_results/params_${MONKEY}_${ROI}_${FIX_LAYER}.pkl"
#         OUTPUT_PATH="${BASE}/Data/${DATE}/training/model_outputs/" #need to add checkpoints name in the program
#         LOG_PATH="${BASE}/Data/${DATE}/training/logs/run_${MONKEY}_${ROI}_train.log"

#         # mkdir -p "$(dirname "$LOSS_SAVE_PATH")" "$(dirname "$SCORE_PATH")" "$(dirname "$GRID_PATH")" "$OUTPUT_PATH" "$(dirname "$LOG_PATH")"

#         python "$SRC" \
#             --ROI "$ROI" \
#             --monkey_ID "$MONKEY" \
#             --data_path "$DATA_PATH" \
#             --loss_save_path "$LOSS_SAVE_PATH" \
#             --score_path "$SCORE_PATH" \
#             --output_path "$OUTPUT_PATH" \
#             --config "$CONFIG" \
#             --layers_list "$LAYERS_LIST" \
#             --grid_output "$GRID_PATH" \
#             --train_per_array \
#             --train \
#             --fixed_layer "$FIX_LAYER" \
#             --reliab_threshold 0.3 \
#             --train_on_good_neurons \
#             # 2>&1 | tee "$LOG_PATH"
#     done
# done
