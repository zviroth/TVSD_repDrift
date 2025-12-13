
MONKEY='F'
ROI='v1'

DATA_PATH="/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/processed_data/data_${MONKEY}_${ROI}.pkl"
LOSS_SAVE_PATH="/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/training/loss/loss_figures_${MONKEY}_${ROI}.png"
SCORE_PATH="/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/training/score/score_${MONKEY}_${ROI}.pkl"
CONFIG='/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/MUA_analysis/_code/lucent-things/train/config/config.toml'
LAYERS_LIST='/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/model_configs/inceptionv1_layers.txt'
LAYER='layer3'

#change based on the ROI and monkey IDs
GRID_PATH="/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/training/grid_results/params_${MONKEY}_${ROI}.pkl"
OUTPUT_PATH="/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/training/model_outputs/"

python /Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/MUA_analysis/_code/lucent-things/train/train_neural_model.py \
    --data_path $DATA_PATH \
    --loss_save_path $LOSS_SAVE_PATH \
    --score_path $SCORE_PATH \
    --output_path $OUTPUT_PATH \
    --config $CONFIG \
    --layers_list $LAYERS_LIST \
    --layer $LAYER \
    --grid_output $GRID_PATH \
    --layer_in_train mixed3b \
    --train \
    --grid_save_epochs 3 \
    # 2>&1 | tee "/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/training/model_outputs/run_F_v1.log/run_${MONKEY}_${ROI}.log"
    # --grid_search \
    # --grid_debug \