
BASE_PATH='/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/RF_inference'
MONKEY_NAME='F'
ROI='v1'
LAYERS='mixed3b'

python -m RF_infer.RF_inference \
  --gen_path $BASE_PATH \
  --monkey_names $MONKEY_NAME \
  --roi_names $ROI \
  --layers $LAYERS \
  --seed 0 \
  --pixperdeg 25.92 \
  --stim_size 500 \
  --mask_size 128 \
  --shift_x 100 \
  --shift_y 100 \