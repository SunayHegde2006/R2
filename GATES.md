# Gates: R2 cross-domain research mission (Phases 0-4)

OWNS: data/**, src/**, results/**, paper/**, scripts/**, GATES.md, README.md, requirements.txt, CITATION.cff, reproduce.sh, .venv/**, pip_install.log

Scope: End-to-end autonomous research mission: calibrate hardware, discover and verify a cross-domain hypothesis via Lacuna MCP, run multi-seed local experiments, generate 4 pure-code figures, compile a LaTeX paper PDF, and package a publication-ready git repo.

- [x] G1: All eight required Python packages import cleanly inside .venv (Python 3.13)
  CHECK: .venv/Scripts/python.exe scripts/verify.py G1
  EXPECT: G1 PASS
  EVIDENCE: 2026-12-10 verify.py G1 -> "G1 PASS: torch 2.15.0+cpu cuda False" (all 8 packages import in Python 3.13 venv)

- [x] G2: TeX toolchain present: pdflatex and bibtex run and report versions
  CHECK: .venv/Scripts/python.exe scripts/verify.py G2
  EXPECT: G2 PASS
  EVIDENCE: 2026-12-10 verify.py G2 -> "G2 PASS: pdflatex + bibtex runnable" (TeX Live 2026)

- [x] G3: data/lacuna/proposals_and_sources.json exists, is valid JSON, holds >=5 fully-inspected hypotheses, >=3 source papers with verified identifiers (arXiv/DOI/URL + title), and >=2 linked datasets/resources with URLs
  CHECK: .venv/Scripts/python.exe scripts/verify.py G3
  EXPECT: G3 PASS
  EVIDENCE: 2026-12-10 verify.py G3 -> "G3 PASS: 6 hypotheses, 8 papers, 2 resources" (raw MCP JSON preserved in data/lacuna/raw/)

- [x] G4: results/experimental_protocol.md exists and contains the required sections: formal hypothesis + math formulation, baseline definitions, ablation matrix, verified citations
  CHECK: .venv/Scripts/python.exe scripts/verify.py G4
  EXPECT: G4 PASS
  EVIDENCE: 2026-12-10 verify.py G4 -> "G4 PASS" (protocol frozen before any run; formal hypothesis + math formulation, baseline definitions, ablation matrix, verified citations all present)

- [x] G5: results/metrics.json exists; >=3 conditions x >=3 seeds; every run record has finite accuracy/loss, positive wall-clock latency, and recorded peak memory; no NaN/missing values anywhere
  CHECK: .venv/Scripts/python.exe scripts/verify.py G5
  EXPECT: G5 PASS
  EVIDENCE: 2026-12-10 verify.py G5 -> "G5 PASS: 7 conditions x 5+ seeds, 35 runs" (all values finite; peak memory 832.77 MB via psutil peak_wset; scientific metrics bit-identical across two independent full re-runs — first-run record bundled as results/metrics_run1.json, diff vs results/metrics.json is latency_s only)

- [x] G6: paper/figures contains fig1-fig4 as both .pdf and .png, each file >=10KB, and results/layout_audit.json reports zero overlapping text labels and zero clipped axes
  CHECK: .venv/Scripts/python.exe scripts/verify.py G6
  EXPECT: G6 PASS
  EVIDENCE: 2026-12-10 verify.py G6 -> "G6 PASS: 8 figure files >=10KB, audit clean" (bytes pdf/png: 40025/182406, 206806/460873, 30620/145951, 25034/88446; layout_audit.json: 0 overlapping labels, 0 clipped axes)

- [x] G7: paper/main.pdf exists (>=40KB); paper/main.log shows zero "!" errors, zero undefined citations, zero undefined references, zero overfull hboxes; all four figures are included via \includegraphics
  CHECK: .venv/Scripts/python.exe scripts/verify.py G7
  EXPECT: G7 PASS
  EVIDENCE: 2026-12-10 verify.py G7 -> "G7 PASS: main.pdf 689KB, log clean" (8 pages; zero ! errors, zero undefined citations/references, zero overfull hboxes; all four figures included via \includegraphics)

- [x] G8: Repo package complete: README.md embeds all four .png figures, requirements.txt non-empty, CITATION.cff parses as YAML with title+authors, reproduce.sh exists, git repo has >=1 commit and a clean working tree
  CHECK: .venv/Scripts/python.exe scripts/verify.py G8
  EXPECT: G8 PASS
  EVIDENCE: 2026-12-10 verify.py G8 -> "G8 PASS: all present" (README embeds 4 PNGs; requirements.txt 12 pinned deps; CITATION.cff valid YAML; reproduce.sh present; git repo on main with commits 8065963 + a55789c, clean tree)
