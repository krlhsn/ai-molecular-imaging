# Project Story

## From a molecular-imaging research question to a small computational experiment

My July 2026 report, *Artificial Intelligence Integration in Molecular Imaging: Transforming Diagnosis and Precision Medicine*, explored how AI could support analysis of molecular-imaging data. It discussed automated image analysis, lesion detection, image enhancement, radiomics, treatment-response prediction and theranostics, alongside challenges involving data quality, explainability, privacy and clinical validation.

I wanted to turn one part of that broad discussion into a compact experiment that could be run, inspected and tested in Python. This project therefore asks a deliberately narrow question: in a simplified synthetic PET-like image, how does a basic thresholding method compare with a random-forest pixel classifier when simulated acquisition becomes noisier?

## What I built

The program generates 96 × 96 two-dimensional phantoms containing a body-shaped region, a normal high-uptake organ-like region and one to three synthetic lesions. It simulates counting noise with a Poisson distribution. Lower relative dose settings reduce the expected count scale and produce noisier measurements.

Two segmentation approaches are compared: a Gaussian-smoothed 41%-of-maximum threshold and a random forest trained on six image-derived features for each pixel. Their predicted masks are compared with the synthetic lesion mask using Dice overlap. The script also reports an exploratory uptake-error measure for cases where the forest predicts a positive region.

## Design lessons

The experiment makes its assumptions visible. The threshold baseline is affected by the normal high-uptake region; the forest is trained and tested using the same procedural simulator; and the uptake-error calculation is conditional on a positive prediction. These details matter when interpreting the summary scores.

Keeping the implementation small makes the data-generation, feature construction, training and evaluation steps easier to inspect. The tests check basic properties of the phantom, feature matrix, Dice calculation and dose/noise relationship.

## Scope

This is not a clinical PET pipeline, a validated medical-imaging algorithm or a reproduction of a hospital workflow. The phantom is synthetic and two-dimensional. The model is a random forest, not a deep-learning architecture. The project does not use patient scans, genomic data, clinical outcomes or radiotracer kinetics.

The broader fellowship report discusses topics that are not implemented here, including transformer architectures, radiomics-based outcome prediction, multimodal clinical/genomic integration, explainable AI, federated learning and personalised dosimetry. Those remain research topics rather than features of this code.

## Possible next steps

Future work could add visualisations of representative phantoms and error cases, compare additional baselines, test sensitivity to simulation assumptions, and explore explainability for the random-forest features. Any move toward real imaging data would require separate attention to dataset licensing, provenance, annotations, validation and domain expertise.


---

**Project:** [AI in Molecular Imaging on GitHub](https://github.com/krlhsn/ai-molecular-imaging)

**Course context:** Stanford Radiology Molecular Imaging Mini Fellowship, Summer 2026

**Author:** Kamrul Hassan

**Responsible use:** This is an educational research demonstration using synthetic PET-like images, not a validated medical-imaging algorithm or clinical tool. It must not be used for diagnosis, treatment planning or patient-care decisions.
