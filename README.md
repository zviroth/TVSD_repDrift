# Analysis to estimate Receptive field of visual cortex

### Introduction
This repository builds upon the TVSD project(https://gin.g-node.org/paolo_papale/TVSD), which was introduced in the TVSD paper(Papale et al., Neuron, 2024; https://doi.org/10.1016/j.neuron.2024.12.003). The codebase provides a pipeline for estimating receptive fields (RFs) of visual cortical neurons(V1, V4, and IT) using image features extracted from InceptionV1 model and multi-unit activity (MUA) recordings. It consists of the following main components:

- **Preprocessing**
This module preprocesses the THINGS image dataset and the corresponding MUA data (either raw data or the preprocessed data provided by the authors). The data are split into training and validation sets; currently, 40 images are reserved for validation.

- **Training**
This module trains a linear mapping model between image latent representations and time-averaged MUA responses (a single scalar value per recording site). Image features are extracted from a specified layer of the Inception V1 model. Multiple layers can be provided, and the model automatically selects the layer that best predicts the MUA responses.

- **Receptive Field (RF) Estimation**
This module infers receptive fields by visualizing the spatial weights that map image features to predicted MUA responses. These spatial weights are learned during training and provide an estimate of the spatial receptive field structure of each recording site.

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
cd MUA_analysis
pip install -r requirements.txt
cd src

# create train and validation data (modify paths based on your environment)
python train/dataset/extract_data.py

# train model
chmod u+x MUA_analysis/_code/lucent-things/train/train.sh

# infer RF for each good neurons
chmod u+x RF_infer/RF_inference.sh
RF_infer/RF_inference.sh

```

### Examples of outputs (in progress)
Currently here shows the results from small trainings.

Loss function plot of small model training:
<img width="640" height="480" alt="loss_figures_F_v1" src="https://github.com/user-attachments/assets/f6eee2f8-8dc6-4c46-9c58-e6ffb27efa86" />

Optimized spatial weights:
<img width="714" height="284" alt="Screenshot 2025-12-15 at 22 14 26" src="https://github.com/user-attachments/assets/dc722af9-234c-4c42-a915-441e0f6769d8" />

