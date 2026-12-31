<p align="center">
  <img src="assets/molecular-imaging-banner.svg" alt="AI in Molecular Imaging: synthetic PET-like demonstration" width="100%">
</p>

<h1 align="center">AI in Molecular Imaging</h1>

<p align="center">
  A synthetic PET-like experiment exploring low-dose image noise, lesion segmentation and quantitative uptake error.
</p>

---

## Overview

This project is a small, reproducible Python demonstration inspired by the research themes in my July 2026 report, *Artificial Intelligence Integration in Molecular Imaging: Transforming Diagnosis and Precision Medicine*, prepared for the Stanford Radiology Molecular Imaging Mini Fellowship.

It narrows that broad research topic to one illustrative computational experiment: generate synthetic PET-like activity images, simulate dose-dependent Poisson counting noise, and compare two lesion-segmentation approaches. A conventional intensity-threshold baseline is compared with a random-forest pixel classifier trained on procedurally generated examples.

The project is intended to make image-processing and machine-learning ideas concrete and inspectable. It does not implement a clinical PET reconstruction pipeline, deep learning, radiomics, multimodal patient modelling or precision-medicine decision support.

Read the [project story](PROJECT_STORY.md) for the motivation and design choices. The [research context and scope note](docs/RESEARCH_CONTEXT.md) explains how this experiment relates to the broader report and which research themes are not implemented in this repository.

## What it does

| Component | Purpose |
| --- | --- |
| Synthetic phantom generation | Creates a 2D elliptical body, a normal high-uptake region and one to three synthetic lesions. |
| Dose-dependent acquisition | Applies Poisson counting noise; lower relative dose produces fewer simulated counts. |
| Gaussian denoising | Smooths the noisy image before the threshold baseline is calculated. |
| Threshold segmentation | Creates a baseline mask using 41% of the smoothed image maximum. |
| Random-forest segmentation | Classifies pixels using six intensity and filter-derived feature maps. |
| Quantitative evaluation | Reports Dice overlap and an exploratory mean-uptake error for detected regions. |

## Getting started

### Requirements

- Python 3.10 or newer
- NumPy
- SciPy
- scikit-learn

### Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Run the experiment

```bash
python molimage.py
```

The default run evaluates four relative dose settings: `1.0`, `0.5`, `0.25` and `0.1`. Each dose gets its own random-forest model trained by the built-in synthetic simulator.

Choose dose levels explicitly:

```bash
python molimage.py --doses 1.0 0.5 0.25 0.1
```

### Run the tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## Method

### 1. Build a synthetic image

Each 96 × 96 phantom contains an elliptical body region, one normal high-uptake organ-like region and one to three circular synthetic lesions. The clean activity image is lightly Gaussian-smoothed. The ground-truth lesion mask is retained for evaluation.

### 2. Simulate dose-dependent noise

The acquisition step draws Poisson counts from the clean activity image. The expected count scale is 20 times the relative dose value; sampled counts are divided by that scale to return an image on the original activity scale. A smaller relative dose therefore produces noisier measurements in this simplified model.

### 3. Compare segmentation approaches

The threshold baseline applies Gaussian smoothing with sigma `1.2`, then labels pixels above 0.41 times the maximum smoothed-image intensity.

The random forest receives six features per pixel: raw noisy intensity, Gaussian-filtered versions at sigma `1`, `2` and `4`, a size-5 median-filtered intensity, and a Gaussian gradient-magnitude feature. It uses 40 trees and a maximum depth of 12. A separate model is trained for each dose setting.

### 4. Evaluate overlap and uptake error

Dice overlap compares each predicted mask with the synthetic ground-truth lesion mask:

$$
\mathrm{Dice}(A,B)=\frac{2\lvert A\cap B\rvert}{\lvert A\rvert+\lvert B\rvert}
$$

Here, \(A\) is the predicted mask and \(B\) is the ground-truth lesion mask. The Dice score ranges from 0 (no overlap) to 1 (perfect overlap). When both masks are empty, the implementation returns `1.0` by convention.

The reported uptake error is the absolute relative difference between the mean noisy intensity inside the forest-predicted mask and the mean clean intensity inside the ground-truth lesion mask. It is omitted for a test phantom when the forest predicts no positive pixels.

## Reproducibility and reported results

The code uses NumPy's seeded random generator. Training defaults to seed `0`; evaluation defaults to seed `1000`. The default experiment uses 40 generated phantoms for training and 20 newly generated phantoms for evaluation at each dose.

The following values were reproduced by running the included default script in the build environment. They are synthetic demonstration outputs, not clinical performance estimates. Small differences may occur with different dependency versions or execution environments.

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
├── docs/RESEARCH_CONTEXT.md
├── tests/test_molimage.py
├── .gitignore
├── CITATION.cff
├── LICENSE
├── PROJECT_STORY.md
├── PUBLISHING.md
├── README.md
├── requirements-dev.txt
├── requirements.txt
└── molimage.py
```

## Limitations and responsible use

- All images and lesion masks are procedurally generated synthetic 2D examples; no patient data or clinical scans are used.
- This is not a PET scanner model, image-reconstruction system, medical device or diagnostic tool.
- Phantom geometry, uptake values, lesion shapes, noise model and relative dose scale are deliberately simplified.
- Training and evaluation use the same procedural simulator. Test phantoms are newly generated, but this is not external or real-world validation.
- A separate random forest is trained for each dose; this experiment does not test generalisation across unseen dose levels.
- The fixed 41%-of-maximum baseline is an illustrative heuristic, not a clinical segmentation recommendation.
- Dice measures mask overlap, not clinical utility. The uptake-error calculation compares a predicted-region measurement with the clean ground-truth lesion mean and is conditional on the forest predicting at least one pixel.
- Results depend on the synthetic data-generation process and implementation choices. They cannot be interpreted as evidence of performance on real PET or SPECT data.

Do not use this software for patient care, diagnosis, treatment planning or any clinical decision.

## Possible next steps

These are future ideas, not current features:

1. Add visual output for representative synthetic phantoms, noisy images, masks and error cases.
2. Compare additional transparent baselines and assess sensitivity to threshold and noise assumptions.
3. Explore a small U-Net only after defining a suitable training and validation design.
4. Add explainability visualisations for the random-forest features and predictions.
5. Consider a properly governed public PET dataset only after checking its licence, provenance, annotations and intended research use.

## Author

**Kamrul Hassan**

## License

Released under the [MIT License](LICENSE).

---

*From synthetic activity maps to measurable segmentation experiments.*
