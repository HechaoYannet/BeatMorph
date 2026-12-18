# BeatMorph Academic Paper (LaTeX Project)

This directory contains the publication-ready English LaTeX manuscript, verified BibTeX references, and reproducible figure generation scripts for **BeatMorph**.

- **Full Code & Project Repository**: https://github.com/HechaoYannet/BeatMorph
- **Open-Source Model Weights**: https://modelscope.cn/models/UnSultan/BeatMorph
- **Online Interactive Demo (Studio)**: https://modelscope.cn/studios/UnSultan/BeatMorph

## Structure

```text
paper/
├── main.tex                              # Two-column conference manuscript root
├── references.bib                        # Verified BibTeX bibliography
├── sections/
│   ├── 01_introduction.tex
│   ├── 02_related_work.tex
│   ├── 03_problem_and_data.tex
│   ├── 04_note_generation.tex
│   ├── 05_choreography_and_preview.tex
│   ├── 06_experiments.tex
│   ├── 07_limitations_conclusion.tex
│   └── 08_appendix.tex
├── figures/
│   ├── fig1_architecture.{pdf,png}       # Hybrid Nano Banana + vector teaser/pipeline
│   ├── fig2_evolution_and_alibi.{pdf,png}
│   ├── fig3_consistency_and_z2.{pdf,png}
│   ├── fig4_liner_eval_and_rlvr.{pdf,png}
│   └── assets/                           # Cropped Nano Banana visual elements
└── scripts/
    └── generate_figures.py               # Reproducible figure builder from runs/ JSONs
```

## Regenerating Figures

From the repository root:

```bash
uv run python paper/scripts/generate_figures.py
```

## Compiling the PDF

Compile directly with TeX Live / MiKTeX (or upload `paper/` to Overleaf):

```bash
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
