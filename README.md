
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

## Proposed Methodology

The project will investigate and compare multiple anomaly detection
approaches.

| Approach | Description | Status |
|---|---|---|
| CNN-based approach | Feature extraction and anomaly scoring | Candidate |
| Convolutional Autoencoder | Reconstruction-based anomaly detection | Planned |
| Additional architectures | Selected through research and experimentation | To be determined |

Final model selection will depend on dataset characteristics,
experimental results, computational requirements, and project scope.

## Evaluation Strategy

The planned evaluation includes:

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
python -m pip install -r requirements.txt
```

### Dataset Setup

Download the MVTec AD dataset from the official source and extract
the Bottle category into the `data/` directory.

See [Dataset Documentation](data/README.md) for details.

### Launch JupyterLab

```bash
jupyter lab
```

## Repository Structure

```text
mvtec-industrial-anomaly-detection/
├── configs/
├── data/
│   └── README.md
├── notebooks/
│   └── 00_environment_setup.ipynb
├── src/
├── experiments/
├── outputs/
├── app/
├── docs/
├── requirements.txt
├── .gitignore
└── README.md
```

The repository structure will evolve throughout project development.

## Project Roadmap

- [x] Phase 1 — Project initialization and environment verification
- [ ] Phase 2 — Dataset exploration and EDA
- [ ] Phase 3 — Data preprocessing and experimental design
- [ ] Phase 4 — Convolutional Autoencoder baseline
- [ ] Phase 5 — Additional model research and implementation
- [ ] Phase 6 — Model evaluation and comparison
- [ ] Phase 7 — Optimization and error analysis
- [ ] Phase 8 — Application and deployment
- [ ] Phase 9 — Documentation and presentation

## Project Status

Work in progress.

The local development environment and initial dataset have been
successfully verified. Model development and experimental evaluation
will be conducted in subsequent phases.

## License and Acknowledgments

The MVTec AD dataset is provided by MVTec Software GmbH under the
Creative Commons Attribution-NonCommercial-ShareAlike 4.0
International license.

The original dataset is not distributed through this repository.

### Reference

Bergmann, P., Fauser, M., Sattlegger, D., and Steger, C.
"MVTec AD — A Comprehensive Real-World Dataset for Unsupervised
Anomaly Detection." CVPR, 2019.

The source code license will be determined as the project progresses.
