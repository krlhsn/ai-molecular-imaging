# Clinical Evaluation: What Would Be Required

## Current status

**Clinical validation has not been performed.** This repository currently contains synthetic demonstrations only. It does not use patient images, clinical records, genomic samples or real treatment outcomes. Its internal synthetic test scores are software-development results, not evidence of clinical effectiveness, safety or generalisability.

A real clinical study cannot be manufactured from the current simulator or completed by changing documentation. It requires an appropriate dataset, qualified clinical collaborators, ethics and governance approvals, a pre-specified protocol and independent evaluation.

## Proposed evaluation pathway

The following is a planning framework, not an approved study protocol.

1. **Define the intended use.** State the imaging modality, target population, clinical setting, intended user, task and whether the system is research-only, assistive or intended to inform a clinical decision.
2. **Obtain appropriate governance.** Work with the relevant institutions to secure ethics review, data-use permissions, privacy review and any required regulatory advice before accessing patient-level data.
3. **Choose fit-for-purpose data.** Identify a documented PET or other molecular-imaging cohort with acquisition metadata, appropriate image quality, lesion annotations and any outcome variables required by the research question. Record inclusion and exclusion criteria.
4. **Define the reference standard.** Specify who creates or adjudicates lesion annotations, their expertise, annotation tools and how disagreement or uncertainty is handled.
5. **Pre-specify the analysis.** Freeze preprocessing, feature extraction, model selection, threshold selection, patient-level splitting, outcome definitions and primary metrics before examining the final test set.
6. **Prevent information leakage.** Keep all scans and repeated examinations from a participant in one partition. Use a separate institution or time period for external testing when the data and intended use support it.
7. **Evaluate more than a single score.** For segmentation, consider lesion-wise sensitivity, precision, Dice, boundary metrics and false-positive burden. For prediction, assess discrimination, calibration, confidence intervals and clinically meaningful subgroup performance. Match metrics to the intended use.
8. **Assess robustness and fairness.** Examine scanner/protocol variation, image quality, missing data, site effects and relevant subgroups. Investigate failure cases instead of reporting only aggregate performance.
9. **Report transparently.** Follow relevant reporting guidance, including the CLAIM 2024 update for medical-imaging AI. For clinical prediction-model studies, consider TRIPOD+AI where applicable.
10. **Seek independent review.** Have qualified imaging, statistics, clinical and data-governance experts review the protocol, analysis and conclusions before any clinical interpretation.

## Reporting references

- [CLAIM 2024 update: Checklist for Artificial Intelligence in Medical Imaging](https://pmc.ncbi.nlm.nih.gov/articles/PMC11304031/)
- [TRIPOD+AI statement](https://www.tripod-statement.org/)
- [Image Biomarker Standardisation Initiative (IBSI)](https://theibsi.github.io/)

## What this repository can currently support

This repository can test code paths, demonstrate model architectures on synthetic examples, verify deterministic functions and illustrate evaluation methods. It cannot establish clinical utility, clinical safety, diagnostic accuracy on patients or performance in a real hospital workflow.

No patient data should be added to this public repository. Any future real-data work must follow the data owner's access rules and institutional governance; sensitive data should not be committed to GitHub.
