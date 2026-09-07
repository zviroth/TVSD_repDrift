> [!info] General info
> - **Name**: Yu Irie (email: yirie867@gmail.com)
> - **Program**: Erasmus Mundus Master degree program, NeuroData 2025-2027
> - **Duration**: 2025 December - 2026 June
> - **Supervisor**: Dr. Zvi Roth

## 1. Abstract

While sensory stimuli are classically thought to evoke consistent neural responses, recent studies demonstrate that corresponding activity patterns continuously change across repeated presentations, a phenomenon known as "representational drift" [1,2,3]. No single mechanism appears to drive it; proposed contributing factors include baseline shifts [3], changes in firing rate [4], and stimulus-statistics-dependent effects [5], among others. A major open question in this topic is whether this drift depends on ongoing visual processing, such as feedforward versus feedback dynamics. To address this, we analyzed an extensive public dataset of longitudinal spiking-activity recordings (multi-unit activity) from the visual cortex (V1, V4, and IT) of two monkeys(ID: F and N) [6]. By implementing a sliding-window approach with high temporal resolution (30 ms), we evaluated neural stability using three complementary metrics: Population Vector (PV), Tuning Vector (TV), and Representational Dissimilarity Matrix (RDM). The analyses revealed significant representational instability over time, with temporal dynamics varying between subjects. For TV and PV following stimulus onset, Monkey N exhibited a delayed onset of instability—showing a shorter delay in V1 and V4, and a longer delay in IT—potentially reflecting the arrival latency of input signals across these areas. In contrast, Monkey F exhibited a weaker hierarchical trend, instead displaying constant instability that began during the pre-stimulus period. In the RDM analysis, both monkeys displayed unstable time windows—despite prior studies reporting this metric as broadly stable—implying that the preservation of internal representations may be highly dependent on the specific time window analyzed. However, the distribution of these unstable windows varied considerably across subjects and analysis parameters (e.g., the specific metrics used to construct the RDM). Furthermore, consistent with the PV and TV results, significant instability was observed even during the pre-stimulus period under certain settings. To determine whether these pre-stimulus fluctuations reflect genuine biological phenomena or represent methodological artifacts, further investigation is required. Potential next steps include cross-referencing our specific time windows with foundational studies that previously reported RDM stability [3] and investigating whether the pre-stimulus fluctuations stem from pipeline artifacts, specifically potential physical sensor drift from the Utah array or temporal misalignments during trial aggregation.
<div style="page-break-after: always;"></div>

## 2. Methods

### 2.1 Details of data

- **Monkeys**: two animals, monkey F and monkey N.
- **MUA (multi-unit activity)**: the pooled spiking activity recorded near each electrode tip, reflecting the combined firing of multiple nearby neurons rather than spike-sorted single units.
- **Sampling rate**: the MUA provided by the dataset is pre-binned at 1 ms resolution (300 samples spanning the 300 ms peri-stimulus window used throughout this project, see §2.2); the raw recording sampling rate upstream of this binning is not used directly in this codebase — confirm against the TVSD article if needed.
- **Areas (ROIs)**: V1, V4, and IT.
- **Number of electrodes**: 1024 channels per monkey (`constants.NUM_CHANNELS`). For monkey N, a contiguous block of 64 channels (physical indices 0–63) is dropped as non-functional (near-zero variance across all trials).
- **Task**: passive viewing under fixation. The test split used throughout this project consists of 100 images, each shown 30 times (repetitions) across the recording sessions.

### 2.2 Preprocessing

**Steps by `data_loader_from_raw.py`**

1. Loading raw data
	- Loads the pickled, trial-by-trial raw (unnormalized) MUA via `DataBuilder.load_raw_data()`: 100 images × 30 repetitions × 1024 channels × 300 samples (0–300ms peri-stimulus time, 100ms pre-stimulus baseline followed by 200ms post-onset).
2. Normalization
	- Per-repetition normalization (the original TVSD article used per-day normalization instead; the code supports both modes, switchable via the `norm_mode` variable).
	- Normalization duration: 0–100ms (pre-stimulus baseline), pooled over all 100 images (called "test images" in the article) within each repetition block.
3. Extract MUA values with sliding window
	- Sliding window size: 30ms
	- Sliding window step: 10ms
	- Starting from 0 to 300ms, so the processed file includes windows within the pre-stimulus period as well as the evoked period.

**Steps by `analysis_vec.py` (func: `analyze_fluctuations`)**
4. Thresholding electrodes by reliability (> 0.3)
	- Reliability is computed in the original MATLAB preprocessing (`norm_MUA.m`) as `1 - pdist(..., 'correlation')` between every pair of the 30 repetitions' responses, for each channel — i.e., the Pearson correlation between each repetition pair (30 repetitions → C(30,2) = 435 pairs). The mean across all 435 pairs gives each channel's overall reliability score, and channels with mean reliability ≥ 0.3 are retained for analysis.

Once preprocessing is done, we compute three metrics to quantify the stability of neural activity: the **population vector** to quantify the stability of the neural activity pattern evoked by the same stimulus, the **tuning vector** to quantify the stability of locally clustered neurons (since MUA reflects the pooled activity of multiple neurons), and the **representational dissimilarity matrix** to quantify the stability of the internal visual representation structure.

### 2.3 Population Vector (PV)

![[Pasted image 20260818121408.png]]

The population vector (PV) for a given image is the pattern of MUA responses across electrodes; PV correlation asks whether this pattern is reproducible across repetitions of the same image. For each image, we first form a vector of MUA values across electrodes for every repetition, then compute the Pearson correlation between every pair of the 30 repetitions, giving one 30×30 correlation matrix per image. Averaging these matrices across all images yields a single 30×30 PV correlation matrix. Finally, we compute the Pearson or Spearman correlation between repetition-gap size and PV correlation value to obtain an "observed correlation coefficient," and test its significance with a Spearman permutation test (shuffling the repetition IDs, 1000 times).

Formally: **PV**`(image, rep_i, rep_j)` = Pearson/Spearman correlation **across channels** between `response[rep_i, image, :]` and `response[rep_j, image, :]`, averaged over all 100 images → one `n_reps × n_reps` matrix (`pv_mat`).

  <div style="page-break-after: always;"></div>


### 2.4 Tuning Vector (TV)

![[Pasted image 20260818141520.png]]
The tuning vector (TV) for a given electrode is the pattern of MUA responses across all 100 images; TV correlation asks whether an electrode's image preference is reproducible across repetitions. The calculation mirrors PV: for each electrode, we form a vector of MUA values across all 100 images for every repetition, then compute the Pearson correlation between every pair of the 30 repetitions, giving one 30×30 correlation matrix per electrode. Averaging across all reliable electrodes yields a single 30×30 TV correlation matrix. As with PV, we then compute the observed Pearson/Spearman correlation coefficient (switchable) between repetition-gap size and TV correlation value, and assess its significance with the same Spearman permutation test (N=1000).

Formally: **TV**`(channel, rep_i, rep_j)` = correlation **across images** between `response[rep_i, :, channel]` and `response[rep_j, :, channel]`, averaged over all reliable channels → `tuning_mat`.

  

### 2.5 Representational Dissimilarity Matrix (RDM)

![[Pasted image 20260818142234.png]]

The representational dissimilarity matrix (RDM) captures the full image-by-image dissimilarity structure within a single repetition; RDM comparison asks whether this overall representational geometry is reproducible across repetitions. We first compute the population vector for each image within each repetition, then calculate either the Pearson correlation or the Euclidean distance between every pair of images' population vectors, giving one 100×100 RDM per repetition. We then compare RDMs across repetitions using either Spearman correlation or Euclidean distance between their upper-triangle vectors, yielding a single 30×30 RDM-similarity matrix. Finally, we compute the Spearman correlation between this similarity value and repetition-gap size to obtain an "observed correlation coefficient," tested via the same permutation test (N=1000). Combining the two choices at each stage (Pearson/Euclidean to build each RDM, Spearman/Euclidean to compare RDMs) gives four variants of the RDM instability analysis.

Formally: **RDM**: for one repetition, the full `100×100` pairwise-image dissimilarity matrix (`1 - correlation`, or Euclidean distance, between each pair of images' population vectors). RDMs from different repetitions are then compared to each other via a second-order correlation (Spearman/Euclidean of their upper-triangle vectors) → `sim_mat` (`n_reps × n_reps`, same shape/role as `pv_mat`/`tuning_mat`).

### 2.6 Permutation test

For all three metrics, significance is assessed with a Mantel-style permutation test on the Spearman correlation between matrix value and repetition gap: the repetition labels are shuffled (keeping the observed matrix itself fixed) to build a null distribution of correlation values, then `p = (k+1)/(n_permutations+1)` (left-tailed, testing for a decline with increasing gap). With the default `n_permutations=1000`, the smallest reachable p-value is `1/1001 ≈ 0.000999`.

<div style="page-break-after: always;"></div>


### 2.7 How to run the pipeline

```bash
# 1. build the sliding-window normalized data
python Dimensionality-and-Connectivity-TVSD/data_loader_from_raw.py

# 2. run PV/TV and RDM analyses
python -m src.RD_analysis.analysis_vec --mode [give supported modes by toml file]
python -m src.RD_analysis.analysis_rdm --mode [give supported modes by toml file]

# 3. generate the summary figure shown in this document
python src/RD_analysis/meta/re-plot-vec.py
python src/RD_analysis/meta/re-plot-rdm.py

python src/RD_analysis/meta/re-plot-vec-no-window.py
python src/RD_analysis/meta/re-plot-rdm-no-window.py

# Note:
# All the variables necessary to give to the program is organized by the toml file, under MUA_analysis/src/RD_analysis/configs.
```

`--mode` selects which data variant to run (e.g. `no_window` for the single fixed window matching the article's evoked period, or `full_sliding_window` for the sliding-window analysis); the available modes and their settings are defined in `configs/analysis_vec_modes.toml` and `configs/analysis_rdm_modes.toml`.

Internally, `analysis_vec.py`/`analysis_rdm.py` load the sliding-window pickle, slice each ROI's channel range and reliability mask (§2.2), then for each window call `PV_tuning_vec_analysis`/`RDM_analysis` (`vec.py`/`rdm.py`), which computes the gap-wise correlation matrices, runs the permutation test (§2.6), and saves a per-window PNG. Every window's full result (including the raw `n_reps × n_reps` matrix) is collected into `analyzed_vec_sum_*.pkl` / `analyzed_rdm_sum_*.pkl`. `correct_and_plot_vector_analysis`/`correct_and_plot_rdm_analysis` can optionally apply Holm–Bonferroni correction (`holm_bonferroni.py`) across all windows' p-values — this is disabled by default (`multi_p_correction=False`) in both scripts, so the p-values reported below are not corrected for the number of windows and ROIs tested.

### 2.8 Key parameters

| Parameter                       | Value                               | Where                                                                      |
| ------------------------------- | ----------------------------------- | -------------------------------------------------------------------------- |
| Sliding window size / step      | 30ms / 10ms                         | `data_loader_from_raw.py`                                                  |
| Reliability threshold           | 0.3                                 | hardcoded in `analyze_fluctuations()` calls                                |
| Permutation count               | 1000 (default)                      | `vec.py::PV_tuning_vec_analysis`, `rdm.py::RDM_analysis`                   |
| Multiple-comparisons correction | disabled                            | `multi_p_correction=False` in both `analysis_vec.py` and `analysis_rdm.py` |
| ROI channel ranges              | `config.toml` `[map_F]` / `[map_N]` |                                                                            |

## 3. Current progress

> [!success] progress
> - ✅ Conducted instability analysis with and without sliding window
> - ✅ Conducted validation of analysis pipeline

### 3.1 Tuning Vector (TV)

#### 3.1.1 Instability analysis without sliding window

Previous studies report that TV is unstable over time [2]. To check whether this dataset and our main analysis code reproduce that finding, we conducted a TV analysis on the single window where visual-stimulus-related information should be present, as defined by the original TVSD article (V1: 125–225ms [25–125ms after stimulus onset], V4: 150–250ms [50–150ms after onset], IT: 175–275ms [75–175ms after onset]). Note that the original article normalized this period using the average of the same duration across images within each recording day, while here we normalized using the pre-stimulus (0–100ms) average across images within each repetition.

The analysis showed that TV was significantly unstable over time for both monkeys. Monkey F showed the strongest significance in all three areas. Monkey N showed a different pattern, with weaker significance (i.e., more stable tuning) in higher visual areas. Previous studies report that the extent of drift does not depend on the visual cortex hierarchy [2]; our result for Monkey N does not agree with this, while our result for Monkey F does.

![[Combined_Gapwise_Shaded_TV_Spearman_Pearson.png]]
  

#### 3.1.2 Instability analysis with sliding window

To address our main question — the relationship between ongoing visual processing and representational drift — we repeated the same analysis within each small (30ms) sliding time window. To summarize which time windows reach significance and what correlation values they show, we plot window start time on the x-axis against correlation value on the y-axis. For example, a point plotted at x = 0 corresponds to the correlation computed within the 0–30ms window. Significant windows are marked with asterisks above the line graph. See Appendix 1 for details on how to read this figure.

During the pre-stimulus period, the average correlation coefficient is close to 0. This is expected, since there is no stimulus-related information in this period, so there should be no consistent activity pattern across repetitions. However, some windows in this period were classified as significant by the permutation test, especially in Monkey F, across all three areas (blue asterisks in the figure below). This result is unexpected, and the cause has not yet been identified. This needs further investigation (see Section 4).


![[Combined_TV_Spearman_Pearson_30_F.png]]

<div style="page-break-after: always;"></div>

### 3.2 Population Vector (PV)
#### 3.2.1 Instability analysis without sliding window

Previous studies report that PV is unstable over time [2]. To check whether this dataset and our main analysis code reproduce that finding, we conducted a PV analysis on the same single window used for the TV analysis above (V1: 125–225ms, V4: 150–250ms, IT: 175–275ms), using the same normalization.

The analysis showed that PV was significantly unstable over time for both monkeys. Unlike the TV result, PV did not show an area-dependent pattern: all three regions showed similarly strong significance. Previous studies report that the extent of drift does not depend on the visual cortex hierarchy [2]; our PV result agrees with this.

![[Combined_Gapwise_Shaded_PV_Spearman_Pearson.png]]

#### 3.2.2 Instability analysis with sliding window

To address our main question, we repeated the same analysis within each small (30ms) sliding time window. One can read the figure in the same way as the sliding window method of TV analysis. 

During the pre-stimulus period, the average correlation coefficient is close to 0, with small fluctuations. Significant windows are marked during this period, especially in Monkey F. After stimulus onset, Monkey F showed strong significance throughout the whole post-stimulus period. This may suggest that, in Monkey F, PV instability does not depend on elapsed time since stimulus onset, though this is based on one monkey. Monkey N showed a delayed onset of significance: in V1 and V4, strong significance started at the 130–160ms window, a 30ms delay relative to stimulus onset. In IT, the strongest significance started at the 160–190ms window, a 60ms delay.

![[Combined_PV_Spearman_Pearson_30_F.png]]

<div style="page-break-after: always;"></div>


### 3.3 Representational Dissimilarity Analysis (RDM)

#### 3.3.1 Instability analysis without sliding window
Previous studies report that RDM is stable over time [3]. To check whether this dataset and our main analysis code reproduce that finding, we conducted an RDM analysis on the same single window used for the PV and TV analyses above. The four RDM analysis variants (Pearson-built vs. Euclidean-built RDM, compared via Spearman correlation vs. Euclidean distance) showed a wide range of results, from no significance to strong significance.

**Pearson-built RDM**
The Pearson-built RDM construction, which is the method most frequently utilized in previous studies, revealed no consistent instability patterns across subjects. When comparing RDMs via Spearman correlation (top row), Monkey F exhibited moderate significance (p < 0.01) in V4 and IT, whereas Monkey N showed moderate significance in V1 exclusively. The Euclidean comparison (bottom row) yielded an identical regional breakdown: Monkey F displayed strong significance (p < 0.001) only in V4, and small significance in IT(p < 0.05). Monkey N showed small significance (p < 0.05) in V1. Overall, both comparison methods consistently agreed on the specific regions of significant instability—V4 and IT for Monkey F, and V1 for Monkey N—but differed in their respective statistical strengths. For example, the Euclidean comparison produced stronger significance in Monkey F's V4, while the Spearman comparison yielded stronger results for Monkey N's V1 and IT.

![[Combined_Gapwise_Shaded_RDM_BuiltPearson.png]]

**Euclidean-built RDM**
When evaluating the Euclidean-built RDMs, the Spearman comparison (top row) yielded no consistent pattern across subjects. Under this metric, Monkey F exhibited weak significance (p < 0.05) solely in IT, while Monkey N displayed weak significance exclusively in V1. Conversely, the Euclidean comparison (bottom row) revealed a more consistent regional pattern. Specifically, Monkey F demonstrated no significant instability in any area, whereas Monkey N exhibited moderate to strong significance across all three regions, with the strongest effect observed in V1 (p < 0.001). ==Overall, unlike the Pearson-built RDMs, the two comparison methods for the Euclidean-built RDMs produced fundamentally different results==, failing to align on which subject-area combinations exhibited significant instability.

![[Combined_Gapwise_Shaded_RDM_BuiltDistance.png]]

#### 3.3.2 Instability analysis with sliding window

To address our main question, we repeated the same analysis within each small (30ms) sliding time window. The figure can be read in the same way as the TV analysis above.

**Pearson-built RDM**
When evaluating Pearson-built RDMs across sliding windows, both subjects exhibited significant instability both before and after stimulus onset. Under the Spearman comparison (top row), Monkey F showed pre-onset significance across all areas (IT > V1 > V4) and post-onset significance localized to V4 (peaking at 140–170 ms) and IT (peaking at 190–220 ms). Monkey N displayed strong, broad post-onset significance in V1, with sporadic effects elsewhere. Under the Euclidean comparison (bottom row), Monkey F's strong, sustained significance was restricted strictly to the post-onset period in V4 and IT. Meanwhile, Monkey N exhibited strong pre-onset significance in IT, with weak, broad effects in other areas regardless of stimulus timing. Overall, Monkey F consistently demonstrated post-onset significance in V4 and IT across both comparison methods. Conversely, Monkey N's instability patterns were heavily method-dependent, concentrating in V1 for the Spearman comparison and in IT (primarily pre-onset) for the Euclidean comparison.

![[Combined_RDM_BuiltPearson 2.png]]

**Euclidean-built RDM**
For the Euclidean-built RDMs, the Spearman comparison (top row) revealed that Monkey F exhibited strong post-onset significance concentrated in V4 and IT (peaking at 140–170 ms and 170–200 ms, respectively), which aligns with the Pearson-built results. Monkey N, on the other hand, showed moderate, broad significance in V1 around 150–180 ms, with only sporadic significance elsewhere. When analyzed via Euclidean comparison (bottom row), Monkey N demonstrated widespread, sustained significance across all three areas, marked by high pre-stimulus significance, a dip near stimulus onset, and a subsequent post-onset rebound. Monkey F showed two distinct peaks of strong significance under this metric in V4: one pre-stimulus (30–60 ms) and one post-onset (starting at 130–160 ms).

![[Combined_RDM_BuiltDistance 1.png]]
<div style="page-break-after: always;"></div>

### 3.4 Summary of significantly unstable windows

#### 3.4.1 Tuning Vector and Population Vector

Stacked asterisks denote significant instability across time windows. Color intensity distinguishes the subjects (darker: Monkey F; lighter: Monkey N). The top row (green) and bottom row (purple) summarize the Population Vector and Tuning Vector analyses, respectively.


![[Asterisk_Summary_Spearman_Pearson.png]]
#### 3.4.2 RDM analysis

As previously described, color intensity denotes the subject (darker: Monkey F; lighter: Monkey N), and color indicates the specific analysis setting (e.g., green for Pearson-based RDM with Spearman comparison). Monkey F demonstrated relatively stable results, showing pre-stimulus significance in V1 under only one condition, followed by delayed significance in the other two areas post-stimulus onset. In contrast, Monkey N displayed high variance across settings, showing post-stimulus significance in V1 and sporadic significance elsewhere. Uniquely, the 'Distance-built, Euclidean compared' setting yielded robust and consistent significance across all time windows and regions. However, the distribution of the highest significance seems it's concentrated around post stimulus.

![[Asterisk_Summary_RDM.png]]

### 3.5 Validation of analysis pipeline

The sliding-window analysis showed very strong significance for both PV and TV even in the pre-stimulus period. Since no stimulus-evoked signal can exist before stimulus onset, this result is unexpected. To investigate, we tested the data and code separately by feeding the pipeline dummy data and custom (manipulated) versions of the real data, for which the expected output is known in advance.

#### 3.5.1 Validation on the data

The authors of the TVSD article provide already-processed data using per-day normalization, for the original (non-sliding) time window used in Sections 3.1.1 and 3.2.1 above. We applied the same preprocessing steps to the raw data used in this project and compared the result against the author-provided data, to confirm that my preprocessing is correct.

The plot below shows the correlation between the author-provided preprocessed data and my own preprocessing of the same raw data. The correlation is close to 1 for both monkeys, confirming that the preprocessing is correct.

```bash
### for monkeyF
Pearson Correlation:  0.999565
Mean Absolute Error:  0.009916

### for monkeyN
Pearson Correlation:  0.999585
Mean Absolute Error:  0.009852
```

![[Pasted image 20260805084328.png]]

#### 3.5.2 Validation on the analysis pipeline

We tested whether the permutation test works correctly by giving it a completely random array as input. If the test works correctly, it should report no significance. As figures below, there is no significance. only TV in V1 showed one asterisk, but it's likely due to multiple run of the tests. Note that the RDM analysis has not yet been tested with dummy data.

![[Combined_PV_Spearman_Pearson_F_dummy.png]]

![[Combined_TV_Spearman_Pearson_F_dummy.png]]


To further check the permutation test, we plotted all 1000 null correlation lines (in red) together with the observed line, for a single pre-stimulus window in Monkey F where both PV and TV showed strong significance. The null lines are flat and centered near zero, as expected for random permutations, while the observed line declines across the repetition gap in both metrics.

The matrix shows the expected pattern: pairs of repetitions with a larger gap have a smaller correlation value, consistent with the decline already seen in the figures above. 

Based on these validation on the pipeline, we concluded that the code itself is not problematic, and we agreed on that these observed phenomena is likely something in the data, either true biological phenomena or artificial fluctuation such as electrode physical movements.

![[vec_analysis_F_per-rep-baseline0-100_window0 3.png]]
![[Pasted image 20260806123147.png]]

## 4. Further research direction

- During the pre-stimulus period, we observed instability in the Population Vector (PV) and Tuning Vector (TV) under certain conditions, although this effect was occasionally restricted to a single subject or specific brain areas. Interestingly, our analysis revealed Representational Dissimilarity Matrix (RDM) instability in certain time windows, contradicting primary studies that have previously reported RDM stability. To better understand this discrepancy, future work should carefully compare the specific time windows utilized in those foundational studies with our own.
- We suspect two potential sources of artifacts within the data and analysis pipeline. Both require further testing to verify their actual presence and impact:
	- **Potential sensor drift:** The neural data was recorded using a Utah array. It is possible that the array physically drifted over time, which _could_ introduce drift-like variance into the recordings.
	- **Temporal misalignment in the pipeline:** The current pipeline aggregates data based on repetition ID. However, a shared repetition ID does not guarantee that the stimuli were presented on the same recording day (e.g., repetition 3 of Image 1 might have been recorded on Day 1, whereas repetition 3 of Image 2 was recorded on Day 2). While day ID visualizations highlight this misalignment, we have not yet verified whether it introduces significant artifacts into the data. Testing the results after correcting for this mismatch will be a crucial next step to determine its actual effect
- Finally, to ensure a fair and accurate interpretation of the data, results derived from different metrics must be evaluated within a shared conceptual framework. For reference, a comparison between Pearson correlation and Euclidean distance for the RDM analysis is included in the Appendix.

## Appendix

- How to read the sliding window analysis figures
![[Pasted image 20260818145639.png]]
- How to compare the Pearson-made RDMs and Euclidean Distance-made RDMs

![[Pasted image 20260906233838.png]]
![[Pasted image 20260906135242.png]]

### REFERENCE

- [1]: Eppler, Jens-Bastian et al. “Representational drift reflects ongoing balancing of stochastic changes by Hebbian learning.” _Proceedings of the National Academy of Sciences of the United States of America_vol. 123,5 (2026): e2503046123. doi:10.1073/pnas.2503046123
- [2]: Deitch, Daniel et al. “Representational drift in the mouse visual cortex.” _Current biology : CB_ vol. 31,19 (2021): 4327-4339.e6. doi:10.1016/j.cub.2021.07.062
- [3]: Roth, Zvi N, and Elisha P Merriam. “Representations in human primary visual cortex drift over time.” _Nature communications_ vol. 14,1 4422. 21 Jul. 2023, doi:10.1038/s41467-023-40144-w  
- [4]: Sotomayor-Gómez, Boris et al. “Firing rates in visual cortex show representational drift, while temporal spike sequences remain stable.” _Cell reports_ vol. 44,4 (2025): 115547. doi:10.1016/j.celrep.2025.115547
- [5]: Marks, Tyler D, and Michael J Goard. “Stimulus-dependent representational drift in primary visual cortex.” _Nature communications_ vol. 12,1 5169. 27 Aug. 2021, doi:10.1038/s41467-021-25436-3  
- [6]: Papale, Paolo et al. “An extensive dataset of spiking activity to reveal the syntax of the ventral stream.” _Neuron_ vol. 113,4 (2025): 539-553.e5. doi:10.1016/j.neuron.2024.12.003