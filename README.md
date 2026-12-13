# MVTec Industrial Anomaly Detection

An end-to-end machine learning and computer vision project investigating
industrial visual anomaly detection, defect localization, model evaluation,
and practical quality inspection applications using the MVTec AD dataset.

The Bottle category is selected as the initial case study.

## Project Objectives

- Develop a reproducible industrial anomaly detection pipeline.
- Explore and analyze industrial image data and defect annotations.
- Investigate CNN-based and reconstruction-based anomaly detection methods.
- Compare model performance, defect localization, and computational costs.
- Analyze model limitations and potential improvements.
- Develop an interactive visual quality inspection application.

## Problem Statement

Traditional industrial quality inspection may rely on manual inspection
or predefined image processing rules, which can be difficult to scale
and adapt to previously unseen defects.

This project investigates machine learning approaches that learn normal
product characteristics and identify abnormal visual patterns without
requiring labeled examples of every possible defect during training.

## Dataset

The project uses the MVTec Anomaly Detection (MVTec AD) dataset,
a benchmark dataset designed for industrial visual anomaly detection.

- Source: [MVTec AD Official Dataset](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)
- Total product images: 5,354
- Categories: 15
- Initial category: Bottle
- License: CC BY-NC-SA 4.0

### Initial Case Study — Bottle

| Dataset Partition | Number of Images |
|---|---:|
| Normal training images | 209 |
| Normal test images | 20 |
| Defective test images | 63 |
| Total product images | 292 |
| Ground-truth masks | 63 |

Defect types:

- Broken large
- Broken small
- Contamination

The official training partition contains normal images only.
Defective test images and their pixel-level annotations are reserved
for model evaluation.

Additional product categories may be investigated in later experiments.

## Methodology

The project will investigate and compare multiple anomaly detection
approaches.

| Approach | Description | Status |
|---|---|---|
| CNN-based approach | Feature extraction and anomaly scoring | Candidate |
| Convolutional Autoencoder | Reconstruction-based anomaly detection | Baseline implemented and evaluated |
| Additional architectures | Selected through research and experimentation | To be determined |

Final model selection will depend on dataset characteristics,
experimental results, computational requirements, and project scope.

### Baseline v0.1 — EXP-001

A lightweight convolutional autoencoder learns to reconstruct normal bottle images. At inference, the channel-averaged squared reconstruction error forms a pixel-level anomaly map. The image-level anomaly score is the mean of the highest 1% of pixel errors, compared with a calibrated threshold.

```mermaid
flowchart LR
    A[Input image] --> B[Preprocessing]
    B --> C[Encoder]
    C --> D[Decoder]
    D --> E[Reconstruction]
    B --> F[Reconstruction error]
    E --> F
    F --> G[Anomaly map]
    F --> H[Top 1% score]
    H --> I[Threshold decision]
```

The initial model was trained for 10 epochs. Training loss decreased from 0.130509 to 0.004167, and validation loss from 0.124190 to 0.003678. These results establish a working baseline, not convergence or optimal anomaly detection performance.

## Baseline Results

Evaluation on the official Bottle test partition (83 images):

| Metric | EXP-001 |
|---|---:|
| Image-level AUROC | 0.6556 |
| Average precision (AP) | 0.8883 |
| Pixel-level AUROC (resized resolution) | 0.6289 |
| Anomaly precision | 91.18% |
| Anomaly recall | 49.21% |
| Anomaly F1-score | 0.6392 |
| Accuracy | 57.83% |
| False-positive rate | 15.00% |
| Anomaly threshold | 0.1051403 |

| Actual / Predicted | Normal | Anomaly |
|---|---:|---:|
| Normal | 17 | 3 |
| Anomaly | 32 | 31 |

| Defect category | Detected / Total | Recall |
|---|---:|---:|
| Broken large | 11 / 20 | 55.00% |
| Broken small | 16 / 22 | 72.73% |
| Contamination | 4 / 21 | 19.05% |

The baseline misses 32 of 63 defective images. Contamination is particularly challenging. High AP should be interpreted in light of the test set's high anomaly prevalence (63/83). Low reconstruction loss alone does not establish effective anomaly detection.

The official test results have already been inspected; future model selection should use a separate development protocol rather than repeatedly tune against this test set.

## Evaluation Strategy

The broader evaluation strategy includes (some metrics remain planned):

- Image-level AUROC and AUPRC
- Pixel-level AUROC
- Precision, recall, and F1-score
- Defect localization using IoU and Dice coefficient
- Inference latency
- Computational resource consumption
- Qualitative anomaly heatmap analysis

Evaluation metrics will be refined according to the selected models
and experimental protocols.

## Development Environment

Initial experiments are conducted locally on Apple Silicon using
PyTorch with Metal Performance Shaders (MPS) acceleration.

The implementation aims to support CPU, MPS, and CUDA environments.

| Component | Environment |
|---|---|
| Python | 3.12.15 |
| Platform | macOS / ARM64 |
| Deep learning framework | PyTorch |
| Local GPU backend | MPS |
| Cloud environment | Google Colab / CUDA (optional) |

### Environment Setup

```bash
git clone https://github.com/athenayun/mvtec-industrial-anomaly-detection.git

cd mvtec-industrial-anomaly-detection

python3.12 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

### Dataset Setup

Download the MVTec AD dataset from the official source and extract
the Bottle category into the `data/` directory.

See [Dataset Documentation](data/README.md) for details.

### Launch JupyterLab

```bash
jupyter lab
```

## Reproducing the Baseline

Run the notebooks in order, preserving the existing data split:

| Notebook | Purpose |
|---|---|
| `00_environment_setup.ipynb` | Environment verification |
| `01_dataset_exploration.ipynb` | Dataset exploration and EDA |
| `02_data_preparation.ipynb` | Data preparation |
| `02_data_preparation_continue.ipynb` | Complete baseline data preparation |
| `03_baseline_training.ipynb` | Train the autoencoder and save weights |
| `04_baseline_evaluation.ipynb` | Calibration and test evaluation |

The dataset audit verified 292 readable images, 63 valid binary defect masks, and no exact file or decoded-pixel duplicates, including across splits. Near-duplicate leakage has not been ruled out.

## Interactive Inspection Application

The Streamlit prototype accepts representative top-view bottle images and reports an anomaly score, threshold-based decision, reconstruction and reconstruction error map. It supports CPU inference without the original training dataset.

From the repository root:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Required local model artifacts:

- `artifacts/models/bottle_ae.pt`
- `artifacts/models/calibration.json`

If weights are unavailable, reproduce them using the training and evaluation notebooks. Distribution of trained weights is subject to license review.

The application has been tested locally. Streamlit Community Cloud deployment is planned, not yet verified. The prototype is intended for educational evaluation, not production quality decisions or arbitrary product images.

## Repository Structure

```text
mvtec-industrial-anomaly-detection/
├── app/                          # Reserved for application development
├── artifacts/
│   └── models/
│       ├── bottle_ae.pt           # Locally generated weights
│       ├── calibration.json
│       ├── history.csv
│       └── test_predictions.csv
├── configs/
├── data/
│   ├── README.md
│   └── bottle/                   # Local dataset, excluded from Git
├── docs/
├── experiments/
├── notebooks/
│   ├── 00_environment_setup.ipynb
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_data_preparation.ipynb
│   ├── 02_data_preparation_continue.ipynb
│   ├── 03_baseline_training.ipynb
│   └── 04_baseline_evaluation.ipynb
├── outputs/
├── src/
├── app.py
├── baseline.py
├── requirements.txt
├── requirements-dev.txt
├── .gitignore
└── README.md
```

The tree describes the local development layout; generated artifacts and empty directories may not appear in Git.

## Project Roadmap

- [x] Phase 1 — Project initialization and environment verification
- [x] Phase 2 — Dataset exploration and EDA
- [x] Phase 3 — Data preprocessing and experimental design (initial baseline)
- [x] Phase 4 — Convolutional Autoencoder baseline
- [ ] Phase 5 — Additional model research and implementation
- [ ] Phase 6 — Model evaluation and comparison (initial baseline evaluated)
- [ ] Phase 7 — Optimization and error analysis
- [ ] Phase 8 — Application and deployment (local prototype completed)
- [ ] Phase 9 — Documentation and presentation

Planned experiments include longer training with intermediate checkpoints, resolution comparisons, bottleneck optimization, and feature-based methods such as PatchCore and PaDiM. Model selection will consider detection performance, localization, inference latency and resource consumption.

## Project Status

**Baseline v0.1 — locally functional, experimental.** Initial EDA, data preparation, training, evaluation and local application testing are complete. Preserve EXP-001 weights and metrics before further experiments. Cloud deployment, teammate testing and model optimization remain pending.

## License and Acknowledgments

The MVTec AD dataset is provided by MVTec Software GmbH under the
Creative Commons Attribution-NonCommercial-ShareAlike 4.0
International license.

The original dataset is not intended for distribution through this repository. See the [dataset license](https://creativecommons.org/licenses/by-nc-sa/4.0/) for applicable conditions. Public distribution of trained weights and dataset-derived notebook outputs requires separate review; no permission beyond the dataset license is asserted here.

### Reference

Bergmann, P., Fauser, M., Sattlegger, D., and Steger, C.
"MVTec AD — A Comprehensive Real-World Dataset for Unsupervised
Anomaly Detection." CVPR, 2019.

The source code license will be determined as the project progresses.
