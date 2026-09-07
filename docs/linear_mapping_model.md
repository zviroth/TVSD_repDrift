# Linear Mapping Model: InceptionV1 → MUA (Receptive Field Estimation)

**Status:** handoff document written for the next student picking up this project.
**Code location:** `MUA_analysis/src/train/` (training pipeline) and `MUA_analysis/src/RF_infer/` (receptive-field inference/visualization).
**Entry point:** `MUA_analysis/src/train/train.sh`

---

## 1. Quick overview

This project trains an encoding model that predicts multi-unit activity (MUA) responses in monkey visual cortex (V1, V4, IT) from images, using features extracted from a frozen, ImageNet-pretrained **InceptionV1** network. Once trained, the model's learned per-neuron spatial weights are interpreted as an estimate of that neuron's **receptive field (RF)** — its region of visual space and preferred features — without ever showing the animal explicit RF-mapping stimuli (bars, gratings, etc.).

The pipeline has three stages, each with its own script:

| Stage | Script | What it does |
|---|---|---|
| 1. Data extraction | `dataset/extract_data.py` | Builds `data_{monkey}_{ROI}.pkl`: aligned (image, MUA) pairs from the TVSD dataset's *train* split (~22,248 single-presentation images) |
| 2. Hyperparameter search + training | `train_neural_model.py` → `train.py` | Finds the best InceptionV1 layer / learning rate / regularization weights, then trains the final per-neuron readout weights |
| 3. RF inference | `RF_infer/RF_inference.sh` | Visualizes/quantifies the learned spatial weights as receptive fields |

The whole thing is orchestrated by `train.sh`, which loops over ROIs and calls `train_neural_model.py` with different flag combinations for each stage.

---

## 2. Motivation

Mapping the receptive field of a visual neuron traditionally requires presenting many controlled stimuli (bars, gratings, dense noise) and reverse-correlating the response. The TVSD dataset (Papale et al., *Neuron*, 2024) instead provides large-scale MUA recordings from V1/V4/IT while the animal passively viewed thousands of natural images from the THINGS image set — no RF-mapping stimuli included.

The idea implemented here (following the general "goal-driven encoding model" approach, e.g. Klindt et al. 2017-style factorized readouts) is: if a linear read-out from a pretrained vision network's intermediate features can predict a neuron's response to arbitrary natural images well, then the *spatial weighting* that readout learned is a data-driven estimate of that neuron's receptive field — recovered "for free" from the passive-viewing data, without dedicated RF stimuli. This also gives a natural way to ask *which layer* of a hierarchical vision model best explains each brain region (a coarse test of representational hierarchy correspondence, e.g. "does V1 prefer early layers, IT later ones").

---

## 3. Methods in detail and how to run

### 3.1 Data pipeline

`dataset/extract_data.py` loads `THINGS_normMUA_{monkey}.mat` (the pre-processed MUA release from the TVSD dataset) and the corresponding THINGS image metadata, and produces `data_{monkey}_{ROI}.pkl` containing:

- `train_mua`, `test_mua`: MUA sliced to the given ROI's channel range (from `config.toml`'s `[map_F]` / `[map_N]` tables, 1-indexed inclusive ranges)
- `train_img`, `test_img`: the corresponding images, resized to 224×224 and normalized with standard ImageNet mean/std (`transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])`), ready to feed into InceptionV1
- image path lists / labels for traceability

Run per monkey/ROI, e.g.:
```bash
python train/dataset/extract_data.py \
    --ROI IT --monkey_ID F \
    --toml_path train/config/config.toml \
    --norm_MUA_mat <path>/TVSD/monkeyF/THINGS_normMUA_F.mat \
    --things_imgs_mat <path>/TVSD/stim_imgs_info.mat \
    --THINGS_path <path to unzipped THINGS images> \
    --output_path <path>/Data/processed_data/data_F_IT.pkl
```

**Note:** this uses the TVSD **train** split (single presentation per image, ~22k images) — a completely different dataset slice from the **test** split (100 images × 30 repetitions) used by the [PV/TV/RDM stability analysis project](stability_analysis.md). The two projects share the raw MUA source but not the derived data files.

### 3.2 Reliability masking

Not every recorded channel is a "good" neuron. `dataset/check_signal.py`'s `get_good_neurons()` computes each channel's mean reliability from the `reliab` field of `THINGS_normMUA_{monkey}.mat` (split-half/pair reliability, averaged across pairs) and keeps channels whose mean reliability is ≥ `reliab_threshold` (0.3 throughout the codebase). This mask is applied when `--train_on_good_neurons` is passed, restricting both hyperparameter search and training to reliable channels only.

### 3.3 Model architecture (`neural_model.py::Model`)

The backbone is a **frozen** ImageNet-pretrained InceptionV1 (`lucent`'s `inceptionv1(pretrained=True)`, wrapped in `helper.py::fix_parameters` which sets `requires_grad=False` on every backbone parameter — the backbone is never fine-tuned). A forward hook (`FeatureExtractor`) taps the output of one chosen layer (e.g. `mixed4c`), giving a feature map of shape `(batch, C, H, W)`.

On top of that frozen feature map, each neuron gets its own **factorized (separable) linear readout** — a standard trick for keeping the number of free parameters manageable when `H×W×C` is large:

- `w_s` — a **spatial** weight per neuron, one value per `(H×W)` position, shared across all `C` channels, constrained non-negative via `torch.abs(w_s)` before use (a receptive field mask shouldn't have negative "location" weight)
- `w_f` — a **feature** weight per neuron, one value per channel `C`, shared across all spatial positions

```python
x = F.relu(self.ann_bn(x))                    # BatchNorm (no affine) + ReLU on the tapped feature map
x = x.view(...).permute(...)                   # reshape to (batch, 1, H*W, C)
x = F.conv2d(x, torch.abs(self.w_s))           # apply each neuron's spatial mask -> (batch, n_neurons, C, 1)... 
x = torch.mul(x, self.w_f)                     # weight by each neuron's feature vector
x = torch.sum(x, -1, keepdim=True)             # sum over channels -> one scalar per neuron
```
The result is, per neuron, `prediction = Σ_hw Σ_c |w_s[hw]| · w_f[c] · feature[hw, c]` — i.e. a rank-1 (per neuron) spatial-by-feature weighting of the tapped layer's activation map. Weights are Xavier-initialized (`Model.initialize()`).

### 3.4 Loss function

```python
loss = MSE(prediction, MUA)
     + smoothing_laplacian_loss(w_s, weight=smooth_weight)   # penalizes non-smooth spatial RFs
     + sparse_weight * ||w_f||_1                              # encourages a sparse feature weighting
```
- `smoothing_laplacian_loss` (`helper.py`) reshapes `w_s` back to a 2D `H×W` grid and convolves it with a discrete Laplacian kernel `[[0,-1,0],[-1,-4,-1],[0,-1,0]]`, penalizing large second-derivative (roughness) — this is what keeps the recovered RF spatially coherent rather than a scattered noise pattern.
- The `w_f` L1 penalty is a standard sparsity prior — most channels of a given layer shouldn't matter for a given neuron.
- Weight decay (L2, via Adam's `weight_decay`) is a third, separate regularization knob searched independently.

### 3.5 Hyperparameter search — three mutually exclusive modes

Selected via CLI flags on `train_neural_model.py` (all implemented in `obtain_parameters.py`):

1. **`--use_grid_search`**: exhaustive grid over `layer × learning_rate × smooth_weight × sparse_weight × weight_decay` (candidate values from `config.toml`), each combination trained for a short `grid_epochs` (120) run, scored by **median Pearson correlation across neurons** on a held-out batch. Intermediate results saved per layer; the winning combination (and full grid) saved to `--grid_output`.
2. **`--use_Optuna`**: Bayesian/TPE hyperparameter search (150 trials) over the same hyperparameters (log-uniform ranges), optionally with a persistent SQLite study (`--optuna_storage`) so a search can be resumed across sessions. If `--fixed_layer` is given, only the other hyperparameters are searched for that one layer (and the code will try to *resume* a matching study by name if one exists in storage).
3. **Neither flag set**: load a previously-computed grid/Optuna result from `--grid_output` and just pick the best entry (optionally filtered to one `--fixed_layer`, and — if `--train_per_array` is set — to the best parameters for that specific 64-channel array's own reliable channels, not the ROI-wide average).

### 3.6 Per-array training (`--train_per_array`)

An ROI can have hundreds of channels; `--train_per_array` splits training into 64-channel physical-array chunks (the same array granularity used throughout this codebase, e.g. `RF_infer/npc.py`'s `64*(array_id):64*(array_id+1)` convention) and runs hyperparameter search + training separately per array. This keeps the `w_s`/`w_f` parameter count per model manageable and lets different arrays land on different best layers/hyperparameters.

### 3.7 Final training loop (`train.py::train_model`)

- Optimizer: **Adam** on `[w_s, w_f]` only (backbone has no grad) with `weight_decay`.
- LR schedule: `StepLR`, decaying by `lr_decay_gamma` every `lr_decay_step=333` epochs (hardcoded in `train_neural_model.py`, not read from config despite `config.toml` having its own `lr_decay_step`-shaped intent).
- `nb_epochs=1000` (from `config.toml`), each epoch = one random batch of `batch_size=100` images (`np.random.choice`, without replacement within a batch, fresh draw each epoch).
- **Validation split**: the *first 40 images* of the ROI's train split are reserved as validation (`val_img = train_img[:40]`), the rest used for training — this is a fixed, non-random split, not k-fold.
- Every `save_epochs=100` epochs, `output_inv.py::run_validation_step` computes validation loss + median Pearson correlation across neurons on that fixed 40-image set, updates and saves the loss curve PNG (`--loss_save_path`).
- At the end: final validation correlations saved to `--score_path`; model weights saved to `--output_path` (named `{monkey}_{array_id or "all"}_{ROI}_{layer}.pt`).
- **Requires GPU or Apple-silicon MPS** — `train_model` explicitly calls `exit()` if `device.type == "cpu"`. Hyperparameter search (`obtain_parameters.py`) does not have this hard exit, but would be very slow on CPU.

### 3.8 How to run end-to-end

```bash
# 0. environment (see repo README.md for full details)
python -m venv train && source train/bin/activate
pip install -r requirements.txt

# 1. get THINGS images (OSF) and TVSD MUA (gin) - see README.md

# 2. build per-ROI train/val data
python train/dataset/extract_data.py --ROI IT --monkey_ID F ...   # repeat per ROI/monkey

# 3. hyperparameter search + training
chmod u+x train/train.sh
train/train.sh

# 4. receptive-field inference
chmod u+x RF_infer/RF_inference.sh
RF_infer/RF_inference.sh
```

**Important gotcha for the next student:** `train.sh` currently runs **only stages 1 and 2** (grid search, then Optuna search) — stage 3 ("Training on each ROI, each layer"), which actually calls the final `train_model` with `--train`, is **commented out** in the current version of `train.sh` (lines 85–114). Running `train.sh` as-is will search for hyperparameters but will **not** produce a trained, saved model. To actually train, either uncomment stage 3 or add `--train` (and drop `--use_grid_search`/`--use_Optuna`, keeping `--fixed_layer` and `--grid_output` pointed at the already-searched results) to a new stage. Also note `train.sh`'s `ROIS` and `FIXED_LAYERS` arrays are currently restricted to `('IT',)` / `('mixed4c',)` — the other ROIs/layers are commented out, presumably left that way after the last targeted run rather than a full sweep.

`train.sh` is written for a Colab path (`BASE="/content/drive/MyDrive/Yu_folder"`) by default; swap in the local path (commented out just above it) when running on a workstation.

### 3.9 Downstream: RF inference and comparison

- `RF_infer/RF_inference.sh` (and `RF_inference_indv.py`) load a trained model's weights and visualize/quantify the spatial RF (`w_s`, reshaped back to the feature map's `H×W` grid) — e.g. fitting a 2D Gaussian to estimate RF center/size (see `helper.py::fitgaussian`, `moments`), and reporting per-neuron feature-vs-reliability comparisons (`compare_corrs_reliab.py`).
- `src/plots/` has cross-layer/cross-array comparison utilities: `best_layer_in_arrays.py` (which InceptionV1 layer best explains each array), `P_corrs_per_layer.py`, `align_array.py`.

---

## 4. Results so far

*(Figures below are placeholders — swap in the real output PNGs from your own training runs.)*

**Training loss curve** (`--loss_save_path` output, updated every `save_epochs`):

![placeholder loss curve](images/placeholder_loss_curve.png)

**RF center comparison across regions** (from RF inference; V1 RFs expected to be smaller/more foveal, IT larger, per known cortical magnification):

![placeholder RF centers](images/placeholder_rf_centers.png)

The repo `README.md` already documents example outputs for monkey F (loss curve, V1; RF-center scatter across all regions) hosted on GitHub — worth pulling into this doc directly once you have current-run figures to replace the placeholders above.

---

## 5. Further necessary steps

*(Left brief — expand as priorities become clearer.)*

- Uncomment / properly wire up stage 3 of `train.sh` so a full run actually produces trained models, not just hyperparameter search results.
- Run the full `ROIS = ('V1','V4','IT')` × all candidate layers sweep (currently restricted to IT / `mixed4c` only) to get a complete cross-region, cross-layer comparison.
- The only "test" reported is a fixed 40-image validation split per ROI — no proper held-out generalization report yet; consider whether TVSD's separate test split (100 images × 30 reps) could serve as an independent generalization check.
- Decide on and document the final chosen hyperparameters per ROI/array once search is complete, rather than re-deciding per run.
- Quantify RF size/position statistics per region systematically (not just the qualitative scatter plot) and connect to known V1/V4/IT receptive field size literature.
- Align the reliability-threshold and channel-masking conventions with the [stability analysis project](stability_analysis.md) so both projects treat "good neurons" identically.
