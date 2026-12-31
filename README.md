# AI in Molecular Imaging

A synthetic PET-like Python demonstration exploring dose-dependent Poisson noise, lesion segmentation and quantitative uptake error.

**Research and education only. Synthetic 2D data. Not for clinical use.**

See `PROJECT_STORY.md` for the project background and `docs/RESEARCH_CONTEXT.md` for the relationship to the July 2026 research report.

## Run

```bash
python -m pip install -r requirements.txt
python molimage.py
```

Run tests with `python -m pip install -r requirements-dev.txt && python -m pytest -q`.

The experiment compares a smoothed 41%-of-maximum threshold with a dose-specific random-forest pixel classifier. It uses procedurally generated phantoms only; it does not use patient scans or establish clinical performance.

See the project documentation for methods, reproducibility, limitations and responsible-use boundaries.