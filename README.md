# PolypCheck

**Investigating Predictive Uncertainty and Segmentation Failures in Deep Learning-Based Polyp Segmentation**

PolypCheck is an academic research project investigating the performance of deep-learning-based colorectal polyp segmentation models and whether predictive uncertainty can help identify potentially incorrect segmentation predictions.

The project uses the Kvasir-SEG dataset for model development and internal evaluation. External evaluation using CVC-ClinicDB is planned, subject to written dataset access approval.

> **Research status:** Internal experiments and uncertainty analysis completed. External validation pending dataset approval.

## Research Question

How much does a polyp segmentation model degrade when evaluated on images from a different medical dataset, and can model uncertainty help identify potentially incorrect segmentations?

## Research Objectives

- Develop a reproducible polyp segmentation pipeline.
- Evaluate a U-Net model with a ResNet34 encoder.
- Investigate the effect of training augmentation.
- Explore Monte Carlo Dropout for predictive uncertainty estimation.
- Examine the relationship between uncertainty estimates and segmentation errors.
- Investigate external dataset generalization when approved data becomes available.

## Technology Stack

- Python 3.11
- PyTorch
- segmentation-models-pytorch
- U-Net with ResNet34 encoder
- Albumentations
- OpenCV
- NumPy and Pandas
- Scikit-learn
- Matplotlib
- Pytest

## Datasets

### Kvasir-SEG

Used for model development, training, validation and internal testing.

Dataset split:

| Subset | Images |
|---|---:|
| Training | 700 |
| Validation | 150 |
| Internal testing | 150 |
| **Total** | **1,000** |

The split uses random seed 42.

### CVC-ClinicDB

Planned external evaluation dataset.

CVC-ClinicDB will be used exclusively for external evaluation after written approval. It will not be used for model training, hyperparameter tuning or model selection.

**External evaluation has not yet been performed.**

## Experimental Design

Three experiments were conducted:

1. **Baseline:** U-Net with a ResNet34 encoder.
2. **Training augmentation:** Baseline architecture with training augmentation.
3. **MC Dropout:** Augmented model with dropout probability 0.2 for uncertainty estimation.

MC Dropout evaluation uses 30 stochastic forward passes per image.

## Internal Evaluation Results

Results on the 150-image Kvasir-SEG internal test set:

| Experiment | Dice | IoU | Precision | Recall |
|---|---:|---:|---:|---:|
| Baseline | 0.8726 | 0.8047 | 0.8954 | 0.8916 |
| Augmentation | 0.8934 | 0.8296 | 0.9229 | 0.8932 |
| MC Dropout | 0.8791 | 0.8124 | 0.8844 | 0.9175 |

Metrics represent mean per-image performance.

### Uncertainty Analysis

Four uncertainty measures were investigated:

- Predictive variance
- Predictive entropy
- Expected entropy
- Mutual information

Segmentation failure was explored using multiple Dice thresholds: 0.50, 0.60, 0.70 and 0.80.

Expected entropy achieved the highest observed AUROC across these four exploratory thresholds. However, uncertainty estimates were not sufficiently reliable to identify every poor segmentation.

These findings are exploratory and do not establish clinical reliability or safety.

## Statistical Analysis

The project includes:

- 2,000-sample image-level bootstrap confidence intervals.
- Paired bootstrap comparisons between model experiments.
- Uncertainty-error Spearman correlation analysis.
- Failure-threshold sensitivity analysis.
- Qualitative analysis of the six worst-performing internal test cases.

The confidence intervals capture variation across test images, not variation across independently trained model seeds.

## Visual Results

Generated research figures are available in `results/figures/`:

- `model_performance_comparison.png`
- `uncertainty_comparison.png`
- `failure_cases_mc_dropout.png`

## Project Structure

```text
PolypCheck/
├── configs/
│   ├── baseline.yaml
│   ├── augmentation.yaml
│   └── mc_dropout.yaml
├── src/
│   └── polyp/
│       ├── data.py
│       ├── loaders.py
│       ├── model.py
│       ├── train.py
│       ├── evaluate.py
│       ├── evaluate_uncertainty.py
│       ├── losses.py
│       └── metrics.py
├── tests/
├── results/
│   └── figures/
├── splits/
├── analyze_internal_statistics.py
├── analyze_failure_thresholds.py
├── inspect_worst_cases.py
├── plot_model_comparison.py
├── plot_uncertainty_comparison.py
├── visualize_failure_cases.py
├── requirements.txt
└── README.md
```

## Installation

Python 3.11 is recommended.

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```cmd
.venv\Scripts\activate
```

Install PyTorch and torchvision using a compatible installation command for your CPU or CUDA environment.

Install the remaining dependencies:

```bash
pip install -r requirements.txt
```

## Running Tests

Run the automated test suite:

```bash
python -m pytest tests -v
```

The current test suite contains 17 passing tests.

## Reproducibility

- Random seed: 42
- Input image size: 256 × 256
- Batch size: 8
- Encoder: ResNet34
- Optimizer: AdamW
- Initial learning rate: 0.0001
- Loss: Binary Cross-Entropy + Dice
- Evaluation threshold: 0.5
- MC Dropout samples: 30

Experiment configurations are provided in the `configs/` directory.

Raw datasets, model checkpoints and generated result artifacts are not included in the public Git repository.

## Limitations

- Internal evaluation uses one dataset and one fixed train/validation/test split.
- Experiments use one training seed.
- Image-level bootstrap intervals do not capture training-seed variability.
- Failure thresholds are exploratory and are not clinically validated.
- Uncertainty estimation does not guarantee detection of incorrect segmentations.
- External cross-dataset validation remains pending CVC-ClinicDB approval.
- This research does not establish clinical utility.

## Project Status

- [x] Development environment
- [x] Dataset audit and preparation
- [x] Reproducible dataset split
- [x] Data loading and preprocessing pipeline
- [x] U-Net model implementation
- [x] Baseline training
- [x] Augmentation experiment
- [x] MC Dropout experiment
- [x] Internal evaluation
- [x] Statistical analysis
- [x] Uncertainty analysis
- [x] Failure-case visualization
- [x] Automated tests


## Disclaimer

PolypCheck is an academic research project. It is not a medical device, diagnostic system or clinically validated tool. Its outputs must not be used to make medical decisions.