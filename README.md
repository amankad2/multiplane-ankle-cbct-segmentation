# Multi-Plane U-Net Segmentation of Ankle CBCT Images

**Course:** ME.210.707 Deep Learning for Medical Imaging  
**Project:** Segmentation of the Distal Tibiofibular Joint in CBCT

## Project Overview

This project looks at whether combining predictions from different imaging planes can improve ankle bone segmentation in cone-beam computed tomography (CBCT) images.

Two separate 2D U-Net models were trained using axial and sagittal slices to segment three ankle bones: the fibula, tibia, and talus. The predictions from both models were reconstructed into the original 3D image space and combined using equal-weight probability fusion.

The main goal was to determine whether combining the two models improves segmentation accuracy, particularly around the tibia–fibula interface where the bones are close together and more difficult to distinguish.

The project also compared boundary accuracy, examined where the models disagreed, and tested how Gaussian noise affected their predictions.

## Dataset

The project used `AnkleDataset_DS4.npz`, a course-provided dataset containing 40 ankle CBCT scans and their corresponding segmentation masks.

The dataset was divided into three groups using random seed 42:

| Dataset Split | Number of Scans |
|---|---:|
| Training | 28 |
| Validation | 6 |
| Testing | 6 |

The exact scan assignments are provided in `configs/dataset_splits.json` and `configs/dataset_splits.csv`.

The segmentation labels were standardized as follows:

| Label | Class |
|---|---|
| 0 | Background |
| 1 | Fibula |
| 2 | Tibia |
| 3 | Talus |

During preprocessing, image intensities were clipped to the range [-1000, 2000] and normalized to [0, 1]. Images were saved as `float32`, while segmentation masks were saved as `uint8`.

Axial slices were padded to 128 × 128 and sagittal slices to 128 × 144. Padding was used instead of resizing so that the original image dimensions could be restored after inference.

The original CBCT dataset is not included in this repository. Access to the course-provided dataset is required to reproduce preprocessing and training.

## Methods

### U-Net Architecture and Training

Two separate 2D U-Net models were trained, one using axial slices and the other using sagittal slices.

Both models used the same architecture and training settings:

- One input channel and four output classes
- Base channel width of 32
- Batch size of 8
- Adam optimizer with a learning rate of 0.0001
- Combined cross-entropy and soft Dice loss
- Weighted sampling to increase the representation of slices containing bone, particularly the fibula
- 15 training epochs

The checkpoint with the best validation performance was saved for each model and used for the final evaluation.

The U-Net architecture is defined in `model_utils.py`, while the dataset and slice-processing functions are in `data_utils.py`.

### Multi-Plane Probability Fusion

After training, both models were used to generate segmentation predictions for the same 3D CBCT scans.

Each model produced four class probabilities for every pixel. These predictions were reconstructed into the original 3D volume and then combined using equal weights:

**Fused probability = 0.5 × Axial probability + 0.5 × Sagittal probability**

The final segmentation label for each voxel was determined by whichever class had the highest fused probability.

This approach combined information from both imaging planes without requiring an additional fusion model.

## Evaluation

The models were evaluated on six held-out test scans. The validation scans were also used for additional experiments and comparisons.

The evaluation included:

- Dice scores for each bone and mean foreground Dice
- Dice and label confusion around the tibia–fibula interface
- Hausdorff distance at the 95th percentile (HD95)
- Average symmetric surface distance (ASSD)
- Analysis of disagreements between axial and sagittal predictions
- Paired bootstrap confidence intervals
- Robustness testing using Gaussian noise

For the interface analysis, a region was defined based on the ground-truth distance to both the tibia and fibula. The main analysis used a five-voxel threshold, with additional thresholds tested to examine whether the results were consistent.

HD95 and ASSD were measured in voxel-coordinate units because the effective voxel spacing and anatomical orientation of the processed dataset have not been independently verified.

## Results

### Whole-Volume Segmentation

The mean foreground Dice scores across the six test scans were:

| Model | Mean Foreground Dice |
|---|---:|
| Axial U-Net | 0.9039 |
| Sagittal U-Net | 0.9567 |
| Multi-Plane Fusion | **0.9604** |

Fusion achieved the highest average Dice, although the improvement over sagittal segmentation was relatively small.

### Tibia–Fibula Interface

The models were also compared specifically around the tibia–fibula interface.

| Model | Mean Interface Dice |
|---|---:|
| Axial U-Net | 0.9393 |
| Sagittal U-Net | 0.9220 |
| Multi-Plane Fusion | **0.9596** |

Fusion showed a larger improvement in this region than in the whole-volume comparison.

This suggests that combining predictions from both planes may be particularly useful in areas where neighboring bones are difficult to separate.

### Boundary Accuracy

Boundary accuracy was evaluated using HD95 and ASSD.

| Model | Mean HD95 | Mean ASSD |
|---|---:|---:|
| Axial U-Net | 1.9923 | 0.4706 |
| Sagittal U-Net | 1.1165 | 0.2022 |
| Multi-Plane Fusion | **1.0813** | **0.1904** |

Fusion achieved the lowest average boundary distances for both metrics.

These values are reported in voxel-coordinate units rather than millimeters.

### Statistical Uncertainty

Paired bootstrap resampling was performed across the six test scans to estimate uncertainty in the differences between models.

Fusion showed clearer improvements relative to axial segmentation. However, several confidence intervals comparing fusion against sagittal segmentation included zero.

This means that although fusion generally achieved better average results, the analysis does not establish that it consistently outperforms sagittal segmentation across all metrics.

The small number of test scans also limits how confidently these results can be generalized.

### Gaussian Noise Robustness

The effect of Gaussian noise on segmentation accuracy was evaluated using the six validation scans.

Noise was added to the normalized images at standard deviations of 0.01 and 0.03, with three noise realizations for each level.

| Model | Clean Dice | Dice at σ = 0.03 |
|---|---:|---:|
| Axial U-Net | 0.9056 | 0.8788 |
| Sagittal U-Net | 0.9353 | 0.9271 |
| Multi-Plane Fusion | **0.9436** | **0.9310** |

Fusion maintained the highest average Dice under both noise levels. However, the sagittal model experienced the smallest decrease in performance relative to clean images.

The error bars also showed variation across the six validation scans, with overlapping standard deviations between models. These differences should therefore be interpreted cautiously rather than as evidence of statistical significance.

Overall, fusion maintained good segmentation accuracy under the tested noise conditions, but it was not consistently more resistant to noise than sagittal segmentation.

## Repository Structure

```text
├── configs/
│   ├── preprocessing_config.json
│   ├── dataset_splits.json
│   └── dataset_splits.csv
├── data/
│   └── processed_dataset_manifest.csv
├── models/
│   ├── axial_unet_best.pth
│   └── sagittal_unet_best.pth
├── notebooks/
│   ├── dataset_exploration.ipynb
│   ├── preprocessing.ipynb
│   ├── axial_unet_training.ipynb
│   ├── sagittal_unet_training.ipynb
│   ├── multiplane_fusion.ipynb
│   ├── final_test_evaluation.ipynb
│   ├── project_reproducibility_audit.ipynb
│   └── input_robustness_evaluation.ipynb
├── results/
├── data_utils.py
├── model_utils.py
└── requirements.txt
```

## Environment Setup

The project was developed using Python and PyTorch in Google Colab.

The main libraries used were PyTorch, NumPy, Pandas, SciPy, Matplotlib, and nbformat.

To install the listed dependencies, run:

```bash
pip install -r requirements.txt
```

The dependency versions were recorded from a working Colab environment. They may not exactly match the environment used during the original training runs, and PyTorch installation requirements may differ depending on whether a CPU or GPU is being used.

The notebooks currently use the following Google Drive project path:

```python
PROJECT_ROOT = Path("/content/drive/MyDrive/DLMI_Final_Project")
```

If running the project somewhere else, this path must be updated to match the local directory structure.

## Reproducing the Project

The notebooks are organized in the order they were developed. The steps below describe how to reproduce the main experiments.

### 1. Dataset Exploration and Preprocessing

First, obtain the course-provided `AnkleDataset_DS4.npz` and place it in the location expected by the preprocessing notebook.

Run:

1. `notebooks/dataset_exploration.ipynb`
2. `notebooks/preprocessing.ipynb`

These notebooks examine the dataset, standardize the segmentation labels, normalize the image intensities, and prepare the processed volumes for training.

The processed scans are saved in `data/processed/volumes/` with filenames such as `scan_001.npz`.

Each processed file contains an `image` array and a `mask` array.

The preprocessing settings and dataset splits are available in `configs/`. A portable version of the processed dataset manifest is included in `data/processed_dataset_manifest.csv`.

The original notebooks use Google Drive paths, so the manifest and directory references may need to be updated when reproducing the project in another environment.

### 2. Model Training

Run:

1. `notebooks/axial_unet_training.ipynb`
2. `notebooks/sagittal_unet_training.ipynb`

These notebooks train the two U-Net models and save their best-performing checkpoints.

The trained models are already provided in:

- `models/axial_unet_best.pth`
- `models/sagittal_unet_best.pth`

The checkpoints are stored using Git LFS. Git LFS should be installed before cloning the repository so that the complete checkpoint files are downloaded.

If only the evaluation needs to be reproduced, the provided checkpoints can be used without retraining.

### 3. Multi-Plane Fusion and Test Evaluation

Run:

1. `notebooks/multiplane_fusion.ipynb`
2. `notebooks/final_test_evaluation.ipynb`

The fusion notebook reconstructs the axial and sagittal probability predictions and combines them using equal-weight averaging.

The final evaluation notebook compares all three methods using whole-volume Dice, interface metrics, boundary distances, model disagreement, and paired bootstrap analysis.

The corresponding CSV files and figures are saved under `results/fusion/` and `results/final_test/`.

### 4. Reproducibility Audit and Robustness Evaluation

Run:

1. `notebooks/project_reproducibility_audit.ipynb`
2. `notebooks/input_robustness_evaluation.ipynb`

The reproducibility audit checks dataset integrity, model checkpoints, and saved evaluation results.

The robustness notebook tests the effect of Gaussian noise on the frozen axial and sagittal models and their fused predictions.

The robustness experiment also reuses inference functions from `multiplane_fusion.ipynb`, so that notebook must remain in the expected location.

Saved results are available in `results/reproducibility_audit/` and `results/robustness/`.

## Limitations

There are several limitations to consider when interpreting the results.

First, the dataset contains only 40 CBCT scans, including six held-out test scans. While the models performed well on this dataset, a larger and more diverse test cohort would be needed to determine how well they generalize.

Second, the anatomical orientation and effective voxel spacing of the processed volumes have not been independently verified. As a result, the boundary distance metrics cannot be interpreted directly in millimeters.

Third, the tibia–fibula interface analysis focuses on segmentation accuracy within a predefined region. It does not directly measure clinical tibiofibular spacing or determine whether the predictions are accurate enough for surgical use.

Finally, the robustness experiment used synthetic Gaussian noise on validation scans rather than real CBCT acquisition artifacts or images from different scanners.

These results demonstrate the performance of the models under the conditions tested, but they do not establish clinical readiness.

## Conclusion

Combining axial and sagittal U-Net predictions improved the average segmentation performance on the held-out test scans, particularly around the tibia–fibula interface.

Fusion also achieved the lowest average boundary distances and maintained the highest segmentation Dice under the tested Gaussian noise conditions.

However, the improvement over sagittal segmentation was relatively small for whole-volume Dice, and the uncertainty analysis did not establish consistent superiority across all metrics.

Overall, the results suggest that combining information from different imaging planes can be useful for ankle CBCT segmentation, especially in anatomically challenging regions. Further evaluation on larger and more diverse datasets would be needed to determine how well this approach generalizes.

## References and Acknowledgments

This project was completed for ME.210.707 Deep Learning for Medical Imaging at Johns Hopkins University.

The ankle CBCT dataset was provided through the course.

Ronneberger, O., Fischer, P., and Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI, 234–241.
