# Analysis to estimate Receptive field of visual cortex

### Introduction
This code is made based on this project(https://gin.g-node.org/paolo_papale/TVSD), used in the TVSD paper(https://doi.org/10.1016/j.neuron.2024.12.003).
The code consists below features:
- **Preprocess code**: the code does preprocess the THINGS image data and MUA data(support provided pre-processed data by authors). The code devide data into train and validation data. Curerntly just take 40 data for validation.
- **Training code**: the code trains linear mapping model between image latents and MUA analysis averaged in time(therefore, 1 value). The image latents is retrieved from the certain layer of Inception V1 model. In the training, you can give multiple layers, and the code will train model based on the best layer to predict MUA value.
- **RF inference code**: the code inference the Receptive Field, which visualize the spatial weights converting image latnets to the MUA value, optimized in the training.

### How to run
In this branch, I assume that you run the code on Macbook, using Apple silicon. In this code implementation, Macbook Pro, M3 silicon, 16GB VRAM worked.
```
# create your own env
python -m venv train
source train/bin/activate

# get THINGS image
pip install osfclient
mkdir THINGS
osf -p jum2f fetch osfstorage/images_THINGS.zip THINGS/images_THINGS.zip
osf -p jum2f fetch osfstorage/password_images.txt THINGS/osfstorage/password_images.txt
unzip THINGS/images_THINGS.zip #set password shown in password_images.txt

# get MUA dataset via Gin-node
brew tap g-node/pkg
brew install g-node/pkg/gin-cli
gin login
gin get paolo_papale/TVSD
gin get-content TVSD/monkeyF/THINGS_normMUA.mat #pre-processed MUA dataset

# start analysis
git clone https://github.com/chanyu867/MUA_analysis

# create train and validation data (modify path based on your environment)
python MUA_analysis/_code/lucent-things/train/dataset/extract_data.py

# train model
chmod u+x MUA_analysis/_code/lucent-things/train/train.sh

# infer RF for each good neurons
cd _code/lucent-things
chmod u+x RF_infer/RF_inference.sh
RF_infer/RF_inference.sh

```

### Showcase of the results (on progress)
Currently here shows the results from small trainings.

- Loss function
<img width="640" height="480" alt="loss_figures_F_v1" src="https://github.com/user-attachments/assets/f6eee2f8-8dc6-4c46-9c58-e6ffb27efa86" />

- Optimized spatial weights
<img width="700" height="596" alt="Screenshot 2025-12-14 at 14 54 55" src="https://github.com/user-attachments/assets/36f9a32b-19a0-4c7a-8243-92a79e244741" />
