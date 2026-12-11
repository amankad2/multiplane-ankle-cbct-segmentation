# Multi-Plane U-Net Segmentation of Ankle CBCT Images

**Course:** ME.210.707 – Deep Learning for Medical Imaging  
**Project:** Segmentation of the Distal Tibiofibular Joint in CBCT

## Project Overview

This project investigates whether combining predictions from two orthogonal imaging planes improves the segmentation of ankle bones in cone-beam computed tomography (CBCT).

Separate 2D U-Net models were trained using axial and sagittal slices to segment the fibula, tibia, and talus. Their predictions were reconstructed into the original three-dimensional voxel grid and combined using equal-weight probability fusion.

The evaluation focuses on overall segmentation accuracy, the tibia–fibula interface, anatomical boundary accuracy, model disagreement, and sensitivity to synthetic Gaussian noise.

## Dataset

The project uses `AnkleDataset_DS4.npz`, a course-provided dataset containing 40 ankle CBCT volumes and corresponding segmentation annotations.

The dataset was divided into scan-level partitions using random seed 42:

| Partition | Scans |
|---|---:|
| Training | 28 |
| Validation | 6 |
| Testing | 6 |

The exact scan assignments are provided in `configs/dataset_splits.json` and `configs/dataset_splits.csv`.

Segmentation labels were standardized as follows:

| Label | Class |
|---|---|
| 0 | Background |
| 1 | Fibula |
| 2 | Tibia |
| 3 | Talus |

Image intensities were clipped to the range [-1000, 2000] and normalized to [0, 1]. Images were stored as `float32` and segmentation masks as `uint8`.

Axial slices were padded to 128 × 128 and sagittal slices to 128 × 144, preserving the original spatial dimensions for later reconstruction.

The course-provided dataset is not included in this repository. Access to the original data is required to reproduce preprocessing and training.

## Methods

### Model Architecture and Training

Two independent 2D U-Nets were trained, one for axial slices and one for sagittal slices.

Both networks used:

- One input channel and four output classes.
- Base channel width of 32.
- Batch size of 8.
- Adam optimization with learning rate 0.0001.
- Combined cross-entropy and soft Dice loss.
- Weighted foreground sampling during training.
- Fifteen training epochs.

The best validation checkpoint was retained for each model.

The model architecture and dataset utilities are implemented in `model_utils.py` and `data_utils.py`.

### Multi-Plane Probability Fusion

Each trained U-Net predicts four class probabilities for every input pixel.

The 2D probability predictions are reconstructed into the original three-dimensional image grid. The two probability volumes are then combined using:

**Fused probability = 0.5 × Axial probability + 0.5 × Sagittal probability**

The final segmentation is obtained by selecting the class with the highest fused probability at each voxel.

No additional fusion network was trained.

## Evaluation

Evaluation was performed on six held-out test scans, with additional validation-set analyses.

The principal evaluation measures include:

- Class-specific and mean foreground Dice.
- Tibia–fibula interface Dice and label confusion.
- Hausdorff distance at the 95th percentile (HD95).
- Average symmetric surface distance (ASSD).
- Axial–sagittal disagreement analysis.
- Paired bootstrap uncertainty intervals.
- Gaussian noise robustness evaluation.

The tibia–fibula interface was evaluated using a ground-truth-defined neighborhood around the two bones. The primary analysis used a five-voxel distance threshold.

HD95 and ASSD are reported in voxel-coordinate units because effective voxel spacing and orientation in the processed dataset have not been independently verified.

## Main Results

### Held-Out Test Performance

| Model | Mean Foreground Dice |
|---|---:|
| Axial U-Net | 0.9039 |
| Sagittal U-Net | 0.9567 |
| Multi-Plane Fusion | **0.9604** |

Mean tibia–fibula interface Dice was 0.9393 for axial, 0.9220 for sagittal, and **0.9596 for fusion**.

Fusion also achieved the lowest mean HD95 (1.0813 voxel-coordinate units) and ASSD (0.1904 voxel-coordinate units).

Paired bootstrap analysis supported improvements relative to axial segmentation, while uncertainty intervals for several fusion-versus-sagittal comparisons included zero. Therefore, the results do not establish statistically significant superiority over sagittal segmentation across all evaluated metrics.

### Gaussian Noise Robustness

Additional experiments introduced Gaussian noise to normalized image intensities on six validation scans.

| Model | Clean Dice | Dice at σ = 0.03 |
|---|---:|---:|
| Axial | 0.9056 | 0.8788 |
| Sagittal | 0.9353 | 0.9271 |
| Fused | **0.9436** | **0.9310** |

Fusion maintained the highest absolute Dice under both tested nonzero noise levels. However, sagittal segmentation exhibited the smallest average Dice degradation relative to clean images.

These results are exploratory because the robustness experiments used the original validation cohort rather than an independent test cohort.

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

The project was developed using Python, PyTorch, NumPy, Pandas, SciPy, Matplotlib, and Jupyter notebooks in Google Colab.

Install the listed dependencies using:

```bash
pip install -r requirements.txt
```

The dependency versions were recorded from a working Colab environment. PyTorch CPU/CUDA installation requirements may differ across systems, and the listed environment has not been independently verified as a complete reproduction of the original training environment.

The notebook workflows use Google Drive paths based on:

```python
PROJECT_ROOT = Path("/content/drive/MyDrive/DLMI_Final_Project")
```

Users running the notebooks elsewhere must adjust `PROJECT_ROOT` and ensure the required files exist in the expected directories.

## Reproducing the Project

### 1. Obtain the dataset

Obtain the course-provided `AnkleDataset_DS4.npz` through an authorized source.

Place it in the location expected by the preprocessing notebook, adjusting paths as necessary.

### 2. Run data exploration and preprocessing

Run the notebooks in this order:

1. `dataset_exploration.ipynb`
2. `preprocessing.ipynb`

Preprocessing generates standardized image/mask volumes and associated metadata.

Processed volumes should be placed under `data/processed/volumes/`, using filenames such as `scan_001.npz`.

Each processed volume contains `image` and `mask` arrays.

The portable manifest in `data/processed_dataset_manifest.csv` records relative paths and metadata. Existing notebooks may need their local manifest paths adjusted to match the reproduced directory structure.

### 3. Train the plane-specific models

Run:

1. `axial_unet_training.ipynb`
2. `sagittal_unet_training.ipynb`

These notebooks train the respective models and save their best-performing checkpoints.

Alternatively, use the pretrained checkpoints provided under `models/` to reproduce evaluation without retraining.

The checkpoints are tracked using Git LFS. Git LFS should be installed before cloning the repository to retrieve the complete model files.

### 4. Evaluate fusion and segmentation performance

Run:

1. `multiplane_fusion.ipynb`
2. `final_test_evaluation.ipynb`

These notebooks perform probability reconstruction and fusion, quantitative segmentation evaluation, interface analysis, surface-distance evaluation, and uncertainty analysis.

### 5. Review reproducibility and robustness

Run:

1. `project_reproducibility_audit.ipynb`
2. `input_robustness_evaluation.ipynb`

The reproducibility notebook verifies dataset and project consistency. The robustness notebook evaluates the effect of Gaussian intensity noise on frozen model predictions.

The robustness notebook reuses inference functions from `multiplane_fusion.ipynb`, so that notebook must remain available at the expected path.

Previously generated summary CSV files and figures are available in `results/`.

## Limitations

The dataset contains only 40 CBCT scans, with six scans reserved for independent testing. This limits the precision and generalizability of the findings.

The anatomical orientation and effective physical spacing of the processed volumes have not been independently verified. Consequently, the surface-distance measurements should not be interpreted as distances in millimeters.

The interface analysis uses a predefined ground-truth-based region and does not directly measure clinical tibiofibular spacing.

The robustness experiment evaluates synthetic Gaussian noise rather than real acquisition artifacts, scanner variation, or external domain shift.

The models are intended for research evaluation and are not validated for clinical use.

## Reproducibility

The repository includes the source code, notebooks, best model checkpoints, preprocessing settings, data partitions, evaluation results, and reproducibility audit summaries.

Original and processed CBCT image volumes are intentionally excluded. Authorized access to the source dataset is required for complete independent reproduction.

## References and Acknowledgments

This work was completed as part of ME.210.707, Deep Learning for Medical Imaging, at Johns Hopkins University.

The ankle CBCT dataset was provided through the course. The model architecture is based on the U-Net approach to biomedical image segmentation.

**Ronneberger, O., Fischer, P., and Brox, T. (2015).** U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI, 234–241.
