

RF_save_path='/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/RF_estimation'
MONKEY_NAME='F'
ROI='v1'
LAYERS='mixed3b'

data_filename='/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/processed_data/data_F_v1.pkl'
parameter_path='/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/training/grid_results/params_F_v1.pkl'
train_score_path='/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/training/score/score_F_v1.pkl'
# model_path='/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/training/model_outputs/F_v1_mixed3b.pt'
model_path='/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/training/loss/saved/long/F_v1.pt'
device='mps'


python -m RF_infer.RF_inference \
  --RF_save_path $RF_save_path \
  --monkey_names $MONKEY_NAME \
  --roi_names $ROI \
  --layers $LAYERS \
  --data_path $data_filename \
  --parameter_path $parameter_path \
  --train_score_path $train_score_path \
  --model_path $model_path \
  --device $device \
  --seed 0 \
  --pixperdeg 25.92 \
  --stim_size 500 \
  --mask_size 128 \
  --shift_x 0 \
  --shift_y 0 \