<img width="2076" height="512" alt="image" src="https://github.com/user-attachments/assets/7c754963-4904-4dc1-af37-fce9e35a04de" /><img width="2076" height="512" alt="image" src="https://github.com/user-attachments/assets/b63f6f89-a1a6-499d-8047-9fa022b227c6" />

# MUA Analysis Pipeline

This repository supports two distinct analysis pipelines for processing multi-unit activity (MUA) recordings from the visual cortex. 

The primary project focuses on Representational Drift (RD) analysis over time. Additionally, this git repository also supports a secondary codebase for estimating the Receptive Fields (RFs) of visual cortical neurons, which is detailed in the second half of this document.

---

## Part 1: Representational Drift (RD) Analysis

### Introduction
This project investigates whether "representational drift"—the continuous change in neural activity patterns across repeated sensory stimulus presentations—depends on ongoing visual processing dynamics. The pipeline analyzes an extensive public dataset of longitudinal spiking-activity recordings (V1, V4, and IT regions) from two monkeys (Subjects F and N).

### Methodology
To quantify the stability of neural activity, the codebase computes three complementary metrics using a high-temporal-resolution sliding window approach:
*   **Population Vector (PV):** Quantifies the stability of the neural activity pattern evoked by the same stimulus.
*   **Tuning Vector (TV):** Quantifies the stability of locally clustered neurons.
*   **Representational Dissimilarity Matrix (RDM):** Quantifies the stability of the internal visual representation structure.
*   **Sliding Window Configuration:** Uses a 30ms window size with a 10ms step, starting from 0 to 300ms to capture both the pre-stimulus baseline and the evoked periods.
*   **Statistical Testing:** Significance for all metrics is assessed via a Mantel-style permutation test (default 1000 permutations) by shuffling repetition IDs.

### How to Run the RD Pipeline

**1. Build the sliding-window normalized data:**
```bash
# 0. Download all the data
pip install -U huggingface_hub
hf auth xxx
hf download xxx

# 1. preprocess the data
python Dimensionality-and-Connectivity-TVSD/data_loader_from_raw.py

# 2. Run the PV, TV, and RDM analyses:
# The --mode argument selects which data variant to run (e.g., no_window for the fixed window, or full_sliding_window for the sliding-window analysis).
#Available modes, channel ranges, and parameters (like the 0.3 reliability threshold) are defined in configs/analysis_vec_modes.toml and configs/analysis_rdm_modes.toml.
# The scripts will output a per-window PNG and collect the full results into analyzed_vec_sum_*.pkl and analyzed_rdm_sum_*.pkl files.

python -m src.RD_analysis.analysis_vec --mode [give supported modes by toml file]
python -m src.RD_analysis.analysis_rdm --mode [give supported modes by toml file]

# 3. Generate summary figures:
python src/RD_analysis/meta/re-plot-vec.py
python src/RD_analysis/meta/re-plot-rdm.py
python src/RD_analysis/meta/re-plot-vec-no-window.py
python src/RD_analysis/meta/re-plot-rdm-no-window.py
```

## Part 2: Analysis to Estimate Receptive Field of Visual Cortex
### Introduction
This module builds upon the TVSD project (Papale et al., Neuron, 2024), providing a pipeline for estimating receptive fields (RFs) of visual cortical neurons (V1, V4, and IT) using image features extracted from the InceptionV1 model and MUA recordings. It consists of the following main components:  

Preprocessing: Preprocesses the THINGS image dataset and the corresponding MUA data. The data are split into training and validation sets, with 40 images reserved for validation.  

Training: Trains a linear mapping model between image latent representations and time-averaged MUA responses. Image features are extracted from the Inception V1 model, and the model automatically selects the layer that best predicts the MUA responses.  

Receptive Field (RF) Estimation: Infers receptive fields by visualizing the spatial weights that map image features to predicted MUA responses, providing an estimate of the spatial RF structure of each recording site.  
How to Run the RF Pipeline
Note: This implementation assumes you are running the code on a Macbook using Apple silicon (tested on MacBook Pro, M3 silicon, 16GB VRAM).

### How to run

```Bash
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
gin get-content TVSD/monkeyN/THINGS_normMUA.mat

# start analysis
git clone [https://github.com/chanyu867/MUA_analysis](https://github.com/chanyu867/MUA_analysis)
cd MUA_analysis
pip install -r requirements.txt
cd src

# create train and validation data (modify paths based on your environment)
python train/dataset/extract_data.py

# train model
chmod u+x train/train.sh
train/train.sh

# infer RF for each good neurons
chmod u+x RF_infer/RF_inference.sh
RF_infer/RF_inference.sh
```
