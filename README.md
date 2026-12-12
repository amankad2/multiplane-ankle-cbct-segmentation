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

### Dataset Organization

The original dataset is stored as a single NumPy archive, `AnkleDataset_DS4.npz`.

Each scan contains a three-dimensional CBCT image and separate anatomical segmentation masks for the fibula, tibia, and talus.

The preprocessing notebook converts these masks into a standardized four-class segmentation and saves each processed scan as a separate `.npz` file.

Processed scans are stored using filenames such as:

- `scan_001.npz`
- `scan_002.npz`
- ...
- `scan_040.npz`

Each processed file contains:

- `image`: Normalized 3D CBCT image stored as `float32`.
- `mask`: Standardized four-class segmentation stored as `uint8`.

The dataset split assignments, preprocessing configuration, and a portable processed dataset manifest are included in the repository.

The original CBCT dataset and the complete set of processed volumes are not included in GitHub. Access to the course-provided dataset is required to regenerate the processed scans using the preprocessing notebook.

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
- Qualitative segmentation comparisons using training, validation, and test examples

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

Fusion showed clearer improvements relative to axial segmentation. However, the confidence intervals comparing fusion against sagittal segmentation included zero for the evaluated metrics.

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

### Qualitative Segmentation Results

Qualitative comparisons were generated using training, validation, and test scans.

The training analysis used Scans 1 and 29 to identify relatively high- and low-Dice examples based on fused segmentation performance.

- Training Scan 1, Slice 110: Mean fused Dice of 1.0000.
- Training Scan 29, Slice 62: Mean fused Dice of 0.6451.

These slice-level scores were calculated across anatomical classes present in the reference slices. The examples were selected from the two evaluated training scans rather than the entire training dataset.

Additional qualitative figures include a sagittal validation example from Scan 27 and held-out test comparisons from Scans 7 and 40.

The Scan 40 analysis illustrates model disagreement and remaining segmentation errors around the tibia–fibula interface.

## Repository Structure

```text
├── .gitattributes
├── README.md
├── requirements.txt
├── data_utils.py
├── model_utils.py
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
│   ├── input_robustness_evaluation.ipynb
│   └── training_qualitative_visualization.ipynb
└── results/
    ├── axial_training_history.csv
    ├── sagittal_training_history.csv
    ├── axial_per_scan_validation_metrics.csv
    ├── sagittal_per_scan_validation_metrics.csv
    ├── figures/
    │   ├── axial_best_model_segmentation_example.png
    │   ├── sagittal_best_model_segmentation_example.png
    │   ├── axial_loss_curve.png
    │   ├── axial_dice_curve.png
    │   ├── sagittal_loss_curve.png
    │   ├── sagittal_dice_curve.png
    │   └── training_qualitative/
    │       ├── training_high_dice_example.png
    │       └── training_low_dice_example.png
    ├── final_test/
    ├── fusion/
    ├── metrics/
    ├── reproducibility_audit/
    └── robustness/
```

The repository contains the source code, notebooks, model checkpoints, configuration files, saved evaluation metrics, and selected figures.

The complete processed image volumes are not uploaded because they can be regenerated from the course-provided dataset.

## Environment Setup

The project was developed in Google Colab using Python 3.13.18 and PyTorch. GPU acceleration was used for model training and inference when available.

### Software Dependencies

The main software dependencies are listed in `requirements.txt`.

| Library | Specified Version |
|---|---|
| Python | 3.13.18 |
| PyTorch | 2.14.1 |
| NumPy | 2.4.6 |
| Pandas | 2.2.3 |
| SciPy | 1.16.3 |
| Matplotlib | 3.10.0 |
| scikit-learn | 1.6.1 |
| nbformat | 5.11.1 |

Python 3.13.18 and scikit-learn 1.6.1 were confirmed in the current Google Colab environment.

The remaining library versions were retained from the existing dependency file. They may not exactly match the versions used during the original training runs.

The complete dependency combination has not been independently tested in a fresh environment.

### Installing Dependencies

To install the listed Python dependencies, run:

```bash
pip install -r requirements.txt
```

PyTorch installation requirements may vary depending on the operating system, Python version, and available CPU or GPU hardware.

Google Colab already provides many commonly used Python libraries. The notebooks also use Colab-specific features for Google Drive access, so they are primarily designed to run in that environment.

For current installation instructions and hardware-specific builds of PyTorch, refer to:

https://pytorch.org/get-started/locally/

### Google Drive Project Directory

The original notebooks use the following project directory:

```python
PROJECT_ROOT = Path(
    "/content/drive/MyDrive/DLMI_Final_Project"
)
```

The project files must be placed in the corresponding Google Drive directory for the notebooks to run without path changes.

The original dataset is expected at:

```text
/content/drive/MyDrive/DLMI/Datasets/Project02_AnkleBoneSegmentation/AnkleDataset_DS4.npz
```

The original preprocessing notebook uses this path directly.

If the dataset is stored elsewhere, update `DATA_DIR` and `DATASET_PATH` in `notebooks/preprocessing.ipynb`.

### GitHub and Google Drive Folder Differences

The repository contains portable copies of the configuration files under `configs/`, but the original Google Colab notebooks save and load their working files from the Google Drive project directories.

The main working directories used by the notebooks are:

```text
DLMI_Final_Project/
├── data/
│   ├── processed/
│   │   ├── volumes/
│   │   ├── processed_dataset_manifest.csv
│   │   └── preprocessing_config.json
│   └── splits/
│       ├── dataset_splits.json
│       ├── dataset_splits.csv
│       └── axial_train_slice_index.csv
├── models/
├── results/
├── notebooks/
├── data_utils.py
└── model_utils.py
```

Additional slice-index files are generated during preprocessing for both viewing planes and the training, validation, and test partitions.

The directory structure shown above describes the main working files and does not list every generated output.

When reproducing the project using Google Colab, the paths should match those expected by the notebooks. Simply cloning the GitHub repository into a different folder will require updating the path definitions or copying the project files to the expected Google Drive directory.

## Reproducing the Project

The notebooks are organized in the order they were developed. The following steps describe how to reproduce the main experiments.

### 1. Dataset Exploration and Preprocessing

Obtain the course-provided `AnkleDataset_DS4.npz` and place it at the dataset location expected by the notebooks.

Run:

1. `notebooks/dataset_exploration.ipynb`
2. `notebooks/preprocessing.ipynb`

These notebooks examine the dataset, standardize the segmentation labels, normalize the image intensities, and prepare the processed volumes for training.

The preprocessing notebook also uses scikit-learn to create the scan-level dataset partitions.

The processed scans are saved in:

```text
DLMI_Final_Project/data/processed/volumes/
```

Each processed file contains an `image` array and a `mask` array.

The preprocessing notebook also generates:

- Processed dataset manifest
- Dataset split files
- Axial and sagittal slice indices
- Preprocessing configuration
- Dataset validation results

The portable dataset manifest and configuration files are included in the GitHub repository.

Some saved manifest paths refer to the original Google Drive environment and may need to be updated when reproducing the project elsewhere.

### 2. Model Training

Run:

1. `notebooks/axial_unet_training.ipynb`
2. `notebooks/sagittal_unet_training.ipynb`

These notebooks train the two U-Net models and save their best-performing checkpoints.

Both models were trained for 15 epochs using the same architecture and comparable training settings.

The selected checkpoints correspond to:

| Model | Selected Epoch | Best Validation Dice |
|---|---:|---:|
| Axial U-Net | 9 | 0.9244 |
| Sagittal U-Net | 14 | 0.9465 |

The trained models are provided in:

- `models/axial_unet_best.pth`
- `models/sagittal_unet_best.pth`

If only the evaluation needs to be reproduced, the provided checkpoints can be used without retraining.

### 3. Downloading the Trained Checkpoints

The model checkpoints are stored using Git Large File Storage (Git LFS).

Install Git LFS before cloning the repository to ensure that the complete checkpoint files can be downloaded.

```bash
git lfs install
git clone https://github.com/amankad2/multiplane-ankle-cbct-segmentation.git
cd multiplane-ankle-cbct-segmentation
git lfs pull
```

The expected checkpoint sizes are approximately:

- Axial checkpoint: 93.27 MB
- Sagittal checkpoint: 93.28 MB

A small text file containing a Git LFS pointer is not the complete checkpoint.

The full model files are required to load the trained parameters.

### 4. Multi-Plane Fusion and Final Test Evaluation

Run:

1. `notebooks/multiplane_fusion.ipynb`
2. `notebooks/final_test_evaluation.ipynb`

The fusion notebook reconstructs the axial and sagittal probability predictions and combines them using equal-weight averaging.

The final evaluation notebook compares all three methods using:

- Whole-volume Dice
- Tibia–fibula interface metrics
- Boundary distances
- Model disagreement
- Paired bootstrap analysis

The corresponding CSV files and figures are saved under:

- `results/fusion/`
- `results/final_test/`

The evaluation uses the frozen model checkpoints and does not require retraining.

### 5. Reproducibility Audit and Robustness Evaluation

Run:

1. `notebooks/project_reproducibility_audit.ipynb`
2. `notebooks/input_robustness_evaluation.ipynb`

The reproducibility audit checks dataset integrity, model checkpoints, and saved evaluation results.

The robustness notebook tests how Gaussian noise affects the predictions from the frozen axial and sagittal models and their fused segmentation.

The robustness experiment uses the six validation scans, with noise standard deviations of 0.01 and 0.03 and three realizations per noise level.

The robustness notebook reuses inference functions from `multiplane_fusion.ipynb`, so that notebook must remain in its expected location.

Saved results are available in:

- `results/reproducibility_audit/`
- `results/robustness/`

### 6. Training Qualitative Visualization

Run:

1. `notebooks/training_qualitative_visualization.ipynb`

This notebook was created to generate additional qualitative segmentation examples from the training dataset for the final technical report.

It uses the existing axial and sagittal U-Net checkpoints and evaluates two training scans:

- Scan 1
- Scan 29

The axial and sagittal predictions are reconstructed into the original 3D volume and combined using equal-weight probability fusion.

Eligible axial slices are selected based on the presence of foreground anatomy, including the fibula. Slice-level Dice scores are then used to select relatively high- and low-Dice examples from the two evaluated scans.

The selected examples were:

| Example | Scan | Slice | Mean Fused Dice |
|---|---:|---:|---:|
| Higher Dice | 1 | 110 | 1.0000 |
| Lower Dice | 29 | 62 | 0.6451 |

These examples illustrate variation in segmentation accuracy within the selected training scans. They are not estimates of held-out model performance.

The notebook generates two five-panel figures comparing:

1. Original CBCT image
2. Ground-truth segmentation
3. Axial U-Net prediction
4. Sagittal U-Net prediction
5. Multi-plane fused prediction

The figures are saved in:

```text
results/figures/training_qualitative/
```

The corresponding files are:

- `training_high_dice_example.png`
- `training_low_dice_example.png`

This notebook does not perform additional training or modify the original model checkpoints.

## Reproducibility Notes

The project uses a fixed random seed of 42 for dataset splitting and the original training procedures.

The same scan-level partitions were used for both U-Nets to avoid overlap between training, validation, and test scans.

All reported final test results were generated using the selected model checkpoints and fixed equal-weight fusion.

The repository includes the configuration files, saved metrics, figures, and model parameters needed to inspect the reported results.

However, complete regeneration of all experiments requires access to the original course-provided dataset and a compatible software environment.

Some notebooks use absolute Google Drive paths, and these must be adjusted if the project is run in a different location.

The effective voxel spacing and anatomical orientation of the downsampled dataset remain unverified. Boundary distance metrics are therefore reported in voxel-coordinate units rather than millimeters.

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
