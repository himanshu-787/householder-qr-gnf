# HQR-GNF IEEE-Style LaTeX Project Report

Modular LaTeX source code for the MA402 (Non-Convex Optimization) group project report at IIIT Raichur.

## Structure
- `main.tex` — Master document (official IIIT Raichur cover page, clickable Table of Contents, Arabic Chapters 1–8, IEEE bibliography).
- `references.bib` — Verified IEEEtran BibTeX citations with DOIs.
- `chapters/` — Modular `.tex` files (`01_introduction.tex` through `08_conclusion.tex`).
- `figures/` — TikZ vector diagrams (`architecture/`, `methodology/`, `diagrams/`), official IIIT Raichur logo (`diagrams/iiitr_logo.png`), and Matplotlib vector PDFs (`graphs/`).
- `tables/` — Verified LaTeX tables generated from experimental logs.
- `output/MA402_Project_Report_Final.pdf` — Compiled PDF deliverable (12 pages, within the 15-page limit).

## Compilation Instructions

### Option 1: Using Tectonic (Recommended — Single Command)
```bash
tectonic -X compile main.tex --outdir output
mv output/main.pdf output/MA402_Project_Report_Final.pdf
```

### Option 2: Using Standard TeX Live / MiKTeX (`pdflatex` + `bibtex`)
```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
