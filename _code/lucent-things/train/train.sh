DATA_PATH='/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/monkeyF/v1/data_V1.pkl'
LOSS_SAVE_PATH='/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Results/lucent-things/monkeyF/v1/loss_figures.png'
LAYER_FILENAME='/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/results'
CONFIG='/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/TVSD/_code/lucent-things/train/config/config.toml'
LAYERS='/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/model_configs/inceptionv1_layers.txt'

OUTPUT_PATH='/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/outputs'

python _code/lucent-things/train/train_neural_model.py \
    --data_path $DATA_PATH \
    --loss_save_path $LOSS_SAVE_PATH \
    --layer_filename $LAYER_FILENAME \
    --output_path $OUTPUT_PATH \
    --config $CONFIG \
    --layers $LAYERS \
    --grid_search \
    --grid_debug