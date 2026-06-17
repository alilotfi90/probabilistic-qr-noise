# Probabilistic Analysis of QR Factorization under Gaussian Noise

Reproducible code, figures, and manuscript for the paper

> **Probabilistic Analysis of Least Squares, Orthogonal Projection, and QR
> Factorization Algorithms Subject to Gaussian Noise**
> A. Lotfi, J. Langou, M. Meysami.

## Contents
- `qrpr-revised.tex`, `qrpr-revised.pdf` — manuscript source and PDF.
- `references.bib` — bibliography.
- `figures/` — all figures used in the paper.
- `tables/` — generated LaTeX tables.
- `scripts/` — simulation code that reproduces every figure and table:
  - `run_validation_simulations.py` — Section 4–6 validation figures and the
    summary table (fixed sample sizes; run directly).
  - `run_comprehensive_experiments.py` — append-column, single-step, and
    multi-step QR experiments (command-line interface, e.g.
    `--preset standard --seed 20260215`).
  - `run_motivation_simulations.py` — model-motivation diagnostics
    (float32 inner-product normality, span-confined model vs float32 MGS,
    damage-score correlation).
- `data/`, `notes/` — generated summaries and internal revision notes.

## Reproducing
```bash
python scripts/run_validation_simulations.py
python scripts/run_comprehensive_experiments.py --preset standard --outdir results_standard --seed 20260215
python scripts/run_motivation_simulations.py --scale standard --seed 20260615
```
Requirements: see `requirements.txt` (NumPy, SciPy, Matplotlib).

## Building the manuscript
```bash
pdflatex qrpr-revised
bibtex   qrpr-revised
pdflatex qrpr-revised
pdflatex qrpr-revised
```
