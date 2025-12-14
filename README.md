# Analysis to infer Receptive field of visual cortex

### introduction
This code is made based on this project(https://gin.g-node.org/paolo_papale/TVSD), used in the TVSD paper(https://doi.org/10.1016/j.neuron.2024.12.003).
The code consists below features:
- Preprocess the THINGS image data and MUA data(support provided pre-processed data by authors). The code devide data into train and validation data. Curerntly just take 40 data for validation.
- Train linear mapping model between image latents and MUA analysis averaged in time(therefore, 1 value). The image latents is retrieved from the certain layer of Inception V1 model. In the training, you can give multiple layers, and the code will train model based on the best layer to predict MUA value.
- Receptive Field inference code, which visualize the spatial weights converting image latnets to the MUA value, optimized in the training.


### Showcase of the results (in progress)
- Loss function
<img width="640" height="480" alt="loss_figures_F_v1" src="https://github.com/user-attachments/assets/f6eee2f8-8dc6-4c46-9c58-e6ffb27efa86" />

- Optimized spatial weights
<img width="700" height="596" alt="Screenshot 2025-12-14 at 14 54 55" src="https://github.com/user-attachments/assets/36f9a32b-19a0-4c7a-8243-92a79e244741" />
