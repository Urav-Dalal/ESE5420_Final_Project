# NeurIPS-style early draft

## PDF

Compiled draft: [`draft.pdf`](draft.pdf)

Uses the official **NeurIPS 2026** style (`neurips_2026.sty` from the course zip), preprint mode so authors are shown.

## Build

From this `paper/` directory (needs `neurips_2026.sty` and `figures/`):

```bash
pdflatex draft.tex
pdflatex draft.tex
```

Or compile with tectonic / Overleaf.

## Content source

Numbers come from `../results/` after `python ../experiments_draft.py` (OOF thresholds, CV-selected repairs, paired bootstrap differences, rescored test).
