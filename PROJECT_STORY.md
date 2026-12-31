# Project Story

## From a molecular-imaging research question to a computational research sandbox

My July 2026 report, *Artificial Intelligence Integration in Molecular Imaging: Transforming Diagnosis and Precision Medicine*, explored how AI could support analysis of molecular-imaging data. It discussed automated image analysis, lesion detection, image enhancement, radiomics, treatment-response prediction and theranostics, alongside challenges involving data quality, explainability, privacy and clinical evaluation.

I wanted to turn those themes into code that could be run, inspected and tested rather than leaving them only as broad research ideas. The project began with a deliberately narrow question: in a simplified synthetic PET-like image, how does a basic thresholding method compare with a random-forest pixel classifier when simulated acquisition becomes noisier? It has since grown into a small research sandbox with additional demonstrations of radiomics, multimodal feature fusion, explainability, federated learning and deep-learning segmentation.

## The core imaging experiment

The original program generates 96 × 96 two-dimensional phantoms containing a body-shaped region, a normal high-uptake organ-like region and one to three synthetic lesions. It simulates counting noise with a Poisson distribution. Lower relative dose settings reduce the expected count scale and produce noisier measurements.

Two baseline segmentation approaches are compared: a Gaussian-smoothed 41%-of-maximum threshold and a random forest trained on six image-derived features for each pixel. Their predicted masks are compared with the synthetic reference mask using Dice overlap. The script also reports an exploratory uptake-error measure for cases where the forest predicts a positive region.

## Extending the research themes

The additional modules make selected ideas from the report executable:

- **Deep learning and transformers:** an optional PyTorch U-Net and a patch-token transformer can be trained from scratch to segment synthetic phantoms.
- **Radiomics:** a 2D extractor calculates first-order intensity, basic shape and GLCM texture descriptors.
- **Multimodal integration:** a synthetic cohort combines image-derived features with fictional clinical-like variables and generated molecular-marker values, then fits a simple outcome model.
- **Explainability:** permutation importance provides a model-agnostic view of which input features the fitted synthetic model relies on.
- **Federated learning:** a multi-site FedAvg simulation shows how local model updates can be combined without pooling the generated site datasets in the demonstration.

These are research prototypes, not finished clinical systems. The radiomics feature set is limited and has not been verified against IBSI reference values. The multimodal variables and outcomes are simulated. Permutation importance is not causal explanation. The federated example does not include secure aggregation or differential privacy.

## Design lessons

The experiment makes its assumptions visible. The threshold baseline is affected by the normal high-uptake region; the forest is trained and tested using the same procedural simulator; and the uptake-error calculation is conditional on a positive prediction. The expanded modules bring their own assumptions, including synthetic feature distributions, simplified model architectures and a simulated multi-site environment.

Keeping these boundaries visible is part of the project. A model that runs is not automatically a reliable research method, and a synthetic test score is not evidence of patient-level performance. The tests check software behaviour and deterministic properties; they do not establish diagnostic accuracy or clinical utility.

## What comes next

Further technical work could verify radiomic calculations against IBSI reference values, improve robustness and uncertainty estimation, and strengthen the federated simulation with secure aggregation and differential privacy. Any move toward real imaging or clinical outcomes would require a separate, properly governed study with qualified collaborators, appropriate data permissions, a defensible reference standard and independent external testing. The repository includes a [clinical evaluation plan](docs/CLINICAL_EVALUATION_PLAN.md), but no clinical validation has been performed.

For now, this project is an inspectable collection of synthetic experiments that connects several molecular-imaging AI concepts to working Python prototypes without presenting simulated results as clinical evidence.

---

**Project:** [AI in Molecular Imaging on GitHub](https://github.com/krlhsn/ai-molecular-imaging)

**Course context:** Stanford Radiology Molecular Imaging Mini Fellowship, Summer 2026

**Author:** Kamrul Hassan

**Responsible use:** This repository is an educational research sandbox using synthetic images and fictional records. It is not a validated medical-imaging algorithm or clinical tool and must not be used for diagnosis, treatment planning or patient-care decisions.
