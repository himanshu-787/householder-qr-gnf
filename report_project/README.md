# HQR-GNF IEEE-Style LaTeX Project Report

Modular LaTeX source code for the MA402 (Non-Convex Optimization) group project report at IIIT Raichur.

## Structure
- `main.tex` — Master document (IIIT Raichur cover page, Roman frontmatter TOC/LoF/LoT/Abbreviations/Nomenclature, Arabic Chapters 1–8, IEEE bibliography).
- `references.bib` — Verified IEEEtran BibTeX citations with DOIs.
- `chapters/` — Modular `.tex` files (`01_introduction.tex` through `08_conclusion.tex`).
- `figures/` — TikZ vector diagrams (`architecture/`, `methodology/`, `diagrams/`) and Matplotlib vector PDFs (`graphs/`).
- `tables/` — Verified LaTeX tables generated from experimental logs.
- `output/final_report.pdf` — Compiled PDF deliverable.

## Compilation Instructions

### Option 1: Using Tectonic (Recommended — Single Command)
```bash
tectonic -X compile main.tex --outdir output
mv output/main.pdf output/final_report.pdf
```

### Option 2: Using Standard TeX Live / MiKTeX (`pdflatex` + `bibtex`)
```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
