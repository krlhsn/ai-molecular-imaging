<p align="center">
  <img src="assets/molecular-imaging-banner.svg" alt="AI in Molecular Imaging: synthetic PET-like demonstration" width="100%">
</p>

<h1 align="center">AI in Molecular Imaging</h1>

<p align="center">
  A synthetic PET-like research sandbox for low-dose imaging, lesion segmentation, radiomics and multimodal machine-learning experiments.
</p>

---

## Overview

This project began as a reproducible Python demonstration inspired by the research themes in my July 2026 report, *Artificial Intelligence Integration in Molecular Imaging: Transforming Diagnosis and Precision Medicine*, prepared for the Stanford Radiology Molecular Imaging Mini Fellowship.

The core experiment generates synthetic PET-like activity images, simulates dose-dependent Poisson counting noise, and compares a conventional intensity-threshold baseline with a random-forest pixel classifier. The repository has since been extended with research prototypes covering 2D radiomics, synthetic imaging/clinical/molecular feature fusion, explainability, federated learning, and optional deep-learning segmentation architectures.

The extensions make the broader research ideas executable and inspectable, but they remain educational prototypes. Every image, record, molecular marker and outcome in these demonstrations is synthetic. None of the models has been evaluated on patient data or clinically validated.

Read the [project story](PROJECT_STORY.md) for the motivation and design choices, the [research context and scope note](docs/RESEARCH_CONTEXT.md) for the relationship to the fellowship report, and the [research extensions guide](docs/RESEARCH_EXTENSIONS.md) for commands and module details.

## What it includes

| Component | Implementation |
| --- | --- |
| Synthetic PET-like image generation | 96 × 96 phantoms with a body-shaped region, normal high-uptake region and synthetic lesions |
| Dose-dependent acquisition | Poisson counting-noise simulation |
| Baseline segmentation | Gaussian smoothing, fixed intensity threshold and random-forest pixel classification |
| Deep learning and transformers | Optional PyTorch U-Net and patch-token transformer segmentation prototypes |
| Radiomics | Illustrative 2D first-order, shape and GLCM texture features |
| Imaging/clinical/molecular integration | Logistic-regression feature-fusion demonstration using fictional records and simulated outcomes |
| Explainable AI | Model-agnostic permutation feature importance |
| Federated learning | Multi-site FedAvg logistic-regression simulation |
| Reproducible checks | Unit tests and a GitHub Actions test workflow |

## Getting started

### Core requirements

- Python 3.10 or newer
- NumPy
- SciPy
- scikit-learn

### Install core dependencies

```bash
python -m pip install -r requirements.txt
```

### Run the original PET-like experiment

```bash
python molimage.py
```

The default run evaluates relative dose settings of `1.0`, `0.5`, `0.25` and `0.1`. Each dose gets its own random-forest model trained by the built-in synthetic simulator.

Choose dose levels explicitly:

```bash
python molimage.py --doses 1.0 0.5 0.25 0.1
```

### Run the additional research demonstrations

```bash
python -m research_extensions.demo_research_extensions
```

This command extracts radiomic features from a synthetic phantom, fits a model using synthetic imaging/clinical/molecular variables, reports permutation importance, and runs a multi-site federated-learning simulation.

### Run the deep-learning segmentation models

Install the optional PyTorch dependency:

```bash
python -m pip install -r requirements-advanced.txt
```

Train the U-Net prototype:

```bash
python -m research_extensions.deep_learning --model unet --epochs 8
```

Train the patch-token transformer prototype:

```bash
python -m research_extensions.deep_learning --model transformer --epochs 8
```

Both models are trained from scratch on generated 96 × 96 synthetic images and evaluated on a separate generated synthetic test split. They are not pretrained or trained on clinical scans. CPU training may take some time; a supported CUDA device can be selected with `--device cuda`.

See [docs/RESEARCH_EXTENSIONS.md](docs/RESEARCH_EXTENSIONS.md) for module details, parameters and scope limitations.

### Run the tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The core CI matrix runs the main unit tests and the NumPy/scikit-learn research-extension demo across Python 3.10–3.13. A separate CI job installs the optional PyTorch dependency and smoke-tests both segmentation architectures plus the U-Net training loop.

## Core experiment method

### 1. Build a synthetic image

Each 96 × 96 phantom contains an elliptical body region, one normal high-uptake organ-like region and one to three circular synthetic lesions. The clean activity image is lightly Gaussian-smoothed. The synthetic lesion mask is retained as the reference mask for software evaluation.

### 2. Simulate dose-dependent noise

The acquisition step draws Poisson counts from the clean activity image. The expected count scale is 20 times the relative dose value; sampled counts are divided by that scale to return an image on the original activity scale. A smaller relative dose therefore produces noisier measurements in this simplified model.

### 3. Compare baseline segmentation approaches

The threshold baseline applies Gaussian smoothing with sigma `1.2`, then labels pixels above 0.41 times the maximum smoothed-image intensity.

The random forest receives six features per pixel: raw noisy intensity, Gaussian-filtered versions at sigma `1`, `2` and `4`, a size-5 median-filtered intensity, and a Gaussian gradient-magnitude feature. It uses 40 trees and a maximum depth of 12. A separate model is trained for each dose setting.

### 4. Evaluate overlap and uptake error

Dice overlap compares each predicted mask with the synthetic reference mask. The score is calculated as:

**Dice score = (2 × number of overlapping pixels) ÷ (number of pixels in the predicted mask + number of pixels in the reference mask).**

A score of 0 means there is no overlap; a score of 1 means the masks match perfectly. When both masks are empty, the implementation returns `1.0` by convention.

The reported uptake error is the absolute relative difference between the mean noisy intensity inside the forest-predicted mask and the mean clean intensity inside the reference lesion mask. It is omitted for a test phantom when the forest predicts no positive pixels.

## Radiomics and multimodal research prototypes

The radiomics module calculates a limited set of first-order intensity descriptors, 2D shape descriptors and grey-level co-occurrence matrix texture descriptors. It is provided to demonstrate a transparent extraction workflow; it is **not IBSI-compliant or benchmark-verified**.

The multimodal module combines synthetic image-derived features with fictional clinical-like variables and synthetic molecular-marker values. A logistic-regression model estimates a mathematically simulated binary outcome. This is an example of feature fusion, not a clinical outcome model and not analysis of real genomic data.

## Explainability and federated-learning prototypes

The explainability module computes permutation importance on a held-out synthetic test split. It estimates how much the fitted model's predictive score changes when one feature is shuffled. It does not establish causality or fully explain an individual prediction.

The federated-learning module simulates several sites training local logistic-regression updates and combining parameters with sample-weighted Federated Averaging (FedAvg). Data remain in each simulated site during the demonstration, but the example does **not** implement secure aggregation, differential privacy or a formal privacy guarantee.

## Deep learning and transformer prototypes

The optional PyTorch module includes a compact U-Net and a patch-token transformer segmentation model. Both can be trained and evaluated on synthetic images through a command-line interface. This demonstrates model construction and a basic training loop; it does not establish that either architecture works on real PET/SPECT data.

## Reproducibility and original baseline results

The core script uses NumPy's seeded random generator. Training defaults to seed `0`; evaluation defaults to seed `1000`. The original baseline experiment uses 40 generated phantoms for training and 20 newly generated phantoms for evaluation at each dose.

The following values are the recorded outputs for the original core experiment. They are synthetic demonstration results, not clinical performance estimates. They should not be compared directly with the newer research prototypes, which have their own commands and evaluation runs.

| Relative dose | Threshold Dice | Forest Dice | Uptake error |
| ---: | ---: | ---: | ---: |
| 1.00 | 0.429 | 0.926 | 3.7% |
| 0.50 | 0.316 | 0.865 | 4.0% |
| 0.25 | 0.416 | 0.859 | 5.0% |
| 0.10 | 0.465 | 0.752 | 10.5% |

## Project structure

```text
ai-molecular-imaging/
├── .github/workflows/tests.yml
├── assets/molecular-imaging-banner.svg
├── docs/
│   ├── CLINICAL_EVALUATION_PLAN.md
│   ├── RESEARCH_CONTEXT.md
│   └── RESEARCH_EXTENSIONS.md
├── research_extensions/
│   ├── deep_learning.py
│   ├── demo_research_extensions.py
│   ├── explainability.py
│   ├── federated.py
│   ├── multimodal.py
│   └── radiomics.py
├── tests/
│   ├── test_deep_learning.py
│   ├── test_molimage.py
│   └── test_research_extensions.py
├── .gitignore
├── CITATION.cff
├── LICENSE
├── PROJECT_STORY.md
├── PUBLISHING.md
├── README.md
├── molimage.py
├── requirements-advanced.txt
├── requirements-dev.txt
└── requirements.txt
```

## Limitations and responsible use

- All images, masks, records, clinical-like variables, molecular-marker values and outcomes in the demonstrations are synthetic. No patient data or clinical scans are used.
- The radiomics implementation is a limited 2D educational feature set. It has not been verified against IBSI reference values and must not be described as IBSI-compliant.
- The multimodal outcome label is generated by a known simulation rule. It is not a patient outcome, response prediction or evidence of biological association.
- Permutation importance describes model reliance in a particular test sample. It is not causal evidence and can be unstable when features are correlated.
- The FedAvg example is a local simulation. It has no secure aggregation, differential privacy or formal privacy guarantee.
- The U-Net and transformer models are compact prototypes trained from scratch on the synthetic simulator. They have no external clinical testing.
- The core phantom geometry, uptake values, lesion shapes, noise model and relative dose scale are deliberately simplified.
- Training and testing use variants of the same procedural simulator. The generated test examples are separate, but this is not independent real-world or external testing.
- The fixed 41%-of-maximum baseline is an illustrative heuristic, not a clinical segmentation recommendation.
- Dice measures mask overlap, not clinical utility. The uptake-error calculation compares a predicted-region measurement with the clean reference-lesion mean and is conditional on the forest predicting at least one pixel.

**Clinical validation has not been performed.** A real clinical evaluation would require a suitable patient cohort, documented acquisition protocols, an appropriate reference standard, ethics and data-governance approvals, a pre-specified analysis and independent external testing. A planning framework is provided in [docs/CLINICAL_EVALUATION_PLAN.md](docs/CLINICAL_EVALUATION_PLAN.md).

Do not use this software for patient care, diagnosis, treatment planning or any clinical decision. Do not commit patient data or other sensitive health information to this public repository.

## Possible next steps

Potential research directions include verifying radiomic calculations against IBSI reference values, improving robustness of the segmentation models, adding uncertainty estimation, evaluating secure aggregation and differential privacy, and arranging a properly governed external clinical study with qualified collaborators. These steps require additional implementation, evidence and oversight; they are not claimed as completed here.

## Author

**Kamrul Hassan**

## License

Released under the [MIT License](LICENSE).

---

*From synthetic activity maps to inspectable machine-learning experiments.*
