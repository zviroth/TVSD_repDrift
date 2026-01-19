# ROIS=("V1" "V4" "IT")
ROIS=("V4" "IT")
MONKEYS=("N")
BASE="/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis"

TOML_PATH="${BASE}/MUA_analysis/src/train/config/config.toml"
THINGS_PATH="${BASE}/TVSD/THINGS/object_images"

for MONKEY_ID in "${MONKEYS[@]}"; do
    for ROI in "${ROIS[@]}"; do
        NORM_MUA_PATH="${BASE}/TVSD/monkey${MONKEY_ID}/THINGS_normMUA.mat"
        THINGS_IMGS_MAT_PATH="${BASE}/TVSD/monkey${MONKEY_ID}/_logs/things_imgs.mat"
        OUTPUT_PATH="${BASE}/Data/processed_data/data_${MONKEY_ID}_${ROI}.pkl"

        python ${BASE}/MUA_analysis/src/train/dataset/extract_data.py \
            --ROI ${ROI} \
            --monkey_ID ${MONKEY_ID} \
            --toml_path ${TOML_PATH} \
            --THINGS_path ${THINGS_PATH} \
            --things_imgs_mat ${THINGS_IMGS_MAT_PATH} \
            --norm_MUA_mat ${NORM_MUA_PATH} \
            --output_path ${OUTPUT_PATH} \
            #--split_data --test_percent 0.2 --seed xxx --img_size xxx
    done
done