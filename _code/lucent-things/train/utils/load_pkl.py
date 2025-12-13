import pickle
import numpy as np

# 読み込みたいファイル名を指定
file_path = '/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/training/score/score_F_v1.pkl'

# 'rb' (read binary) モードでファイルを開き、pickle.load() で読み込む
with open(file_path, 'rb') as f:
    loaded_data = pickle.load(f)

# 読み込んだデータを表示
print(np.array(loaded_data['val_corrs']).shape)