#!/usr/bin/env bash
# End-to-end reproduction of the R2 mission artifacts:
#   data -> experiments -> figures -> paper -> gates.
# CPU-only; full run takes ~4 minutes. Requires Python 3.13+, pdflatex, git.
set -euo pipefail
cd "$(dirname "$0")"

PY=".venv/Scripts/python.exe"
[ -x "$PY" ] || PY="python3"

# Offline-friendly: uncomment to (re)install pinned dependencies.
# "$PY" -m pip install -r requirements.txt

# Fashion-MNIST is downloaded automatically by torchvision on first run
# (cached under data/fmnist/, gitignored).

# 1) Experiments: 35 Layer-B training runs + 50 Layer-A controller runs -> results/metrics.json (~2 min)
"$PY" src/experiment.py

# 2) Figures: 4 pure-code figures (pdf+png) + programmatic layout audit -> paper/figures/, results/layout_audit.json
"$PY" scripts/generate_figures.py

# 3) Paper: compile twice (labels/refs settle) -> paper/main.pdf
pdflatex -interaction=nonstopmode -output-directory=paper paper/main.tex
pdflatex -interaction=nonstopmode -output-directory=paper paper/main.tex

# 4) Gates: run all nine automated checks
for g in G1 G2 G3 G4 G5 G6 G7 G8 G9; do
  "$PY" scripts/verify.py "$g"
done
